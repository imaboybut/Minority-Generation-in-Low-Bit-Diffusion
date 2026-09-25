"""Quantized ADM UNet (TFMQ-DM on top of Q-Diffusion): every Conv/Linear becomes a QuantModule,
ResBlocks become QuantResBlocks (BRECQ block reconstruction units), the attention matmuls
quantize both operands, and activation quantizers keep one grid per timestep."""
import logging
from collections import OrderedDict

import torch
import torch.nn as nn

from guided_diffusion.nn import checkpoint, timestep_embedding
from guided_diffusion.unet import QKMatMul, ResBlock, SMVMatMul, TimestepBlock
from .quant_layer import AdaRoundQuantizer, QuantModule, UniformAffineQuantizer

logger = logging.getLogger(__name__)


class BaseQuantBlock(nn.Module):
    def __init__(self, act_quant_params):
        super().__init__()
        self.use_weight_quant = False
        self.use_act_quant = False
        self.act_quantizer = UniformAffineQuantizer(**act_quant_params)
        self.ignore_reconstruction = False

    def set_quant_state(self, weight_quant=False, act_quant=False):
        if self.ignore_reconstruction:
            weight_quant = act_quant = False
        self.use_weight_quant, self.use_act_quant = weight_quant, act_quant
        for m in self.modules():
            if isinstance(m, QuantModule):
                m.set_quant_state(weight_quant, act_quant)


class QuantResBlock(BaseQuantBlock, TimestepBlock):
    def __init__(self, res, act_quant_params):
        super().__init__(act_quant_params)
        for k in ("in_layers", "updown", "h_upd", "x_upd", "emb_layers", "out_layers", "skip_connection",
                  "use_scale_shift_norm", "use_checkpoint"):
            setattr(self, k, getattr(res, k))

    def forward(self, x, emb=None, split=0):
        args = (x, emb, split) if split != 0 else (x, emb)
        return checkpoint(self._forward, args, self.parameters(), self.use_checkpoint)

    def _forward(self, x, emb, split=0):
        if self.updown:
            in_rest, in_conv = self.in_layers[:-1], self.in_layers[-1]
            h = in_conv(self.h_upd(in_rest(x)))
            x = self.x_upd(x)
        else:
            h = self.in_layers(x)
        emb_out = self.emb_layers(emb).type(h.dtype)
        while len(emb_out.shape) < len(h.shape):
            emb_out = emb_out[..., None]
        if self.use_scale_shift_norm:
            scale, shift = torch.chunk(emb_out, 2, dim=1)
            h = self.out_layers[0](h) * (1 + scale) + shift
            h = self.out_layers[1:](h)
        else:
            h = self.out_layers(h + emb_out)
        if split != 0 and hasattr(self.skip_connection, "split"):
            return self.skip_connection(x, split=split) + h
        return self.skip_connection(x) + h


class QuantQKMatMul(BaseQuantBlock):
    def __init__(self, act_quant_params):
        super().__init__(act_quant_params)
        self.scale = None
        self.act_quantizer_q = UniformAffineQuantizer(**act_quant_params)
        self.act_quantizer_k = UniformAffineQuantizer(**act_quant_params)

    def forward(self, q, k):
        if self.use_act_quant:
            return torch.einsum("bct,bcs->bts", self.act_quantizer_q(q * self.scale), self.act_quantizer_k(k * self.scale))
        return torch.einsum("bct,bcs->bts", q * self.scale, k * self.scale)

    def set_quant_state(self, weight_quant=False, act_quant=False):
        self.use_act_quant = act_quant and not self.ignore_reconstruction


class QuantSMVMatMul(BaseQuantBlock):
    def __init__(self, act_quant_params, sm_abit=8):
        super().__init__(act_quant_params)
        self.act_quantizer_v = UniformAffineQuantizer(**act_quant_params)
        self.act_quantizer_w = UniformAffineQuantizer(**{**act_quant_params, "n_bits": sm_abit, "always_zero": True})

    def forward(self, weight, v):
        if self.use_act_quant:
            return torch.einsum("bts,bcs->bct", self.act_quantizer_w(weight), self.act_quantizer_v(v))
        return torch.einsum("bts,bcs->bct", weight, v)

    def set_quant_state(self, weight_quant=False, act_quant=False):
        self.use_act_quant = act_quant and not self.ignore_reconstruction


class QuantModel(nn.Module):
    def __init__(self, model, weight_quant_params, act_quant_params, sm_abit=8):
        super().__init__()
        self.model = model
        self.sm_abit = sm_abit
        self._refactor(self.model, weight_quant_params, act_quant_params)

    def _refactor(self, module, wq, aq):
        for name, child in module.named_children():
            if isinstance(child, (nn.Conv2d, nn.Conv1d, nn.Linear)):
                setattr(module, name, QuantModule(child, wq, aq))
            elif isinstance(child, ResBlock):
                setattr(module, name, QuantResBlock(child, aq))
                self._refactor(getattr(module, name), wq, aq)
            elif isinstance(child, QKMatMul):
                setattr(module, name, QuantQKMatMul(aq))
            elif isinstance(child, SMVMatMul):
                setattr(module, name, QuantSMVMatMul(aq, sm_abit=self.sm_abit))
            else:
                self._refactor(child, wq, aq)

    def set_quant_state(self, weight_quant=False, act_quant=False):
        for m in self.model.modules():
            if isinstance(m, (QuantModule, BaseQuantBlock)):
                m.set_quant_state(weight_quant, act_quant)

    def set_running_stat(self, flag):
        for m in self.model.modules():
            if isinstance(m, QuantModule):
                m.set_running_stat(flag)
            elif isinstance(m, QuantQKMatMul):
                m.act_quantizer_q.running_stat = m.act_quantizer_k.running_stat = flag
            elif isinstance(m, QuantSMVMatMul):
                m.act_quantizer_w.running_stat = m.act_quantizer_v.running_stat = flag

    def apply_tfmq_quant_scope(self):
        """TFMQ keeps the final output convolution of ADM in full precision."""
        name, last = [(n, m) for n, m in self.model.named_modules() if isinstance(m, QuantModule)][-1]
        last.disable_weight_quant = last.disable_act_quant = last.ignore_reconstruction = True
        last.use_weight_quant = last.use_act_quant = False
        return f"model.{name}"

    def quant_modules(self):
        return [(f"model.{n}", m) for n, m in self.model.named_modules() if isinstance(m, QuantModule)]

    # ------------------------------------------------------- per-timestep activation grids
    def forward(self, x, timesteps, y=None):
        if hasattr(self, "tfmq_act_timesteps"):
            self.select_act_state(timesteps)
        return self.model(x, timesteps, y=y)

    def select_act_state(self, timesteps):
        """TFMQ: the activation grid of the calibrated timestep nearest to the batch timestep."""
        t = int(timesteps.flatten()[0].item())
        self.tfmq_index_ref[0] = int(torch.argmin((self.tfmq_act_timesteps - t).abs()).item())

    def act_state_index(self):
        return self.tfmq_index_ref[0] if hasattr(self, "tfmq_index_ref") else 0

    def num_act_states(self):
        return len(self.tfmq_act_timesteps) if hasattr(self, "tfmq_act_timesteps") else 1

    def attach_act_tables(self, ckpt):
        """Pack the per-timestep activation states `act_k` of a TFMQ checkpoint into tables that
        the quantizers index with the shared `tfmq_index_ref`."""
        keys = sorted([k for k in ckpt if k.startswith("act_")], key=lambda k: int(k[4:]))
        device = next(self.parameters()).device
        self.tfmq_act_timesteps = torch.tensor(ckpt["meta"]["act_timesteps"], dtype=torch.long)
        assert len(self.tfmq_act_timesteps) == len(keys)
        self.tfmq_index_ref = [0]
        modules = dict(self.named_modules())
        n = 0
        for entry in ckpt[keys[0]]:
            if not entry.endswith(".delta"):
                continue
            qname = entry[: -len(".delta")]
            aq = modules[qname]
            delta = torch.stack([torch.as_tensor(ckpt[k][entry], dtype=torch.float32) for k in keys])
            zp = torch.stack([torch.as_tensor(ckpt[k][qname + ".zero_point"], dtype=torch.float32) for k in keys])
            aq.tfmq_delta_table, aq.tfmq_zero_point_table = delta.to(device), zp.to(device)
            aq.tfmq_index_ref = self.tfmq_index_ref
            aq.inited = True
            n += 1
        logger.info("attached %d per-timestep activation tables x %d states", n, len(keys))
        return n

    def act_state_dict(self):
        """Current activation grids of every initialised activation quantizer."""
        state = OrderedDict()
        for name, m in self.model.named_modules():
            if "act_quantizer" in name and isinstance(m, UniformAffineQuantizer) and m.delta is not None:
                state[f"model.{name}.delta"] = torch.as_tensor(m.delta).detach().cpu().clone()
                state[f"model.{name}.zero_point"] = torch.as_tensor(m.zero_point).detach().cpu().clone().float()
        return state

    def reset_act_quantizers(self):
        for name, m in self.model.named_modules():
            if "act_quantizer" in name and isinstance(m, UniformAffineQuantizer):
                m.delta = m.zero_point = m.x_min = m.x_max = None
                m.inited = False


class TemporalInformationBlock:
    """TFMQ-DM temporal information block: the time embedding and every ResBlock embedding
    projection, reconstructed jointly against the full-precision embeddings."""

    def __init__(self, qnn):
        self.time_embed = qnn.model.time_embed
        self.model_channels = qnn.model.model_channels
        self.emb_layers = []
        for m in qnn.model.modules():
            if isinstance(m, QuantResBlock):
                self.emb_layers.append(m.emb_layers)
                for child in m.emb_layers.modules():
                    if isinstance(child, QuantModule):
                        child.quant_emb = True

    def quant_modules(self):
        mods = []
        for block in [self.time_embed, *self.emb_layers]:
            mods += [m for m in block.modules() if isinstance(m, QuantModule)]
        return mods

    def set_quant_state(self, weight_quant=False, act_quant=False):
        for m in self.quant_modules():
            m.set_quant_state(weight_quant, act_quant)

    def __call__(self, timesteps):
        emb = self.time_embed(timestep_embedding(timesteps, self.model_channels))
        return tuple(layer(emb) for layer in self.emb_layers)


def build_quant_model(fp_model, weight_bit, act_bit, sm_abit=8, w_scale_method="mse"):
    """Wrap an FP UNet: per-channel weight quantizers, per-tensor activation quantizers (TFMQ
    per-timestep grids), split skip connections, last layer in full precision."""
    fp_model.split = True
    wq = dict(n_bits=weight_bit, channel_wise=True, scale_method=w_scale_method)
    aq = dict(n_bits=act_bit, channel_wise=False, scale_method="mse", leaf_param=True)
    qnn = QuantModel(fp_model, wq, aq, sm_abit=sm_abit).to(next(fp_model.parameters()).device)
    qnn.eval()
    qnn.apply_tfmq_quant_scope()
    return qnn


def convert_adaround(qnn):
    for _, m in qnn.quant_modules():
        if m.ignore_reconstruction or m.disable_weight_quant:
            continue
        for attr, sl in (("weight_quantizer", slice(0, m.split) if m.split else slice(None)),
                         ("weight_quantizer_0", slice(m.split, None))):
            if hasattr(m, attr) and not isinstance(getattr(m, attr), AdaRoundQuantizer):
                setattr(m, attr, AdaRoundQuantizer(getattr(m, attr), m.org_weight.data[:, sl]))


def load_tfmq_checkpoint(qnn, path, image_size=64):
    """Restore a calibrated TFMQ model: AdaRound weights, then the per-timestep activation grids."""
    device = next(qnn.parameters()).device
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    x = torch.randn(1, 3, image_size, image_size, device=device)
    t = torch.tensor([999], device=device)
    qnn.set_quant_state(True, False)
    with torch.no_grad():
        qnn(x, t)  # creates split quantizers, initialises weight grids
    convert_adaround(qnn)
    weight = {k: v for k, v in ckpt["weight"].items() if "act_quantizer" not in k}
    missing, unexpected = qnn.load_state_dict(weight, strict=False)
    assert not unexpected, unexpected[:5]
    qnn.set_quant_state(True, True)
    with torch.no_grad():
        qnn(x, t)  # initialises activation quantizers (overwritten by the tables below)
    qnn.attach_act_tables(ckpt)
    qnn.select_act_state(t)
    qnn.eval()
    return qnn
