"""Fake quantization of one layer (Q-Diffusion / TFMQ-DM style): uniform affine quantizers,
AdaRound weight quantizer and the Conv/Linear wrapper computing Q^w(W) Q(a)."""
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F


def round_ste(x):
    """round() with a straight-through gradient."""
    return (x.round() - x).detach() + x


def lp_loss(pred, tgt, p=2.0):
    return (pred - tgt).abs().pow(p).sum(1).mean()


class StraightThrough(nn.Module):
    def forward(self, x):
        return x


class UniformAffineQuantizer(nn.Module):
    """Eq. (4): Q(v) = delta * (clip(round(v / delta) + z, 0, 2^b - 1) - z).

    Weights use a per-output-channel grid found by an MSE search; activations use one per-tensor
    grid per timestep (TFMQ). The per-timestep grids are attached by QuantModel as
    `tfmq_delta_table[k]`, `tfmq_zero_point_table[k]` and selected through the shared
    `tfmq_index_ref[0]`; `grid()` returns the grid of the current state. (delta, z) are never
    differentiated: gradients pass straight through the rounding."""

    def __init__(self, n_bits=8, channel_wise=False, scale_method="mse", leaf_param=False, always_zero=False):
        super().__init__()
        self.n_bits = n_bits
        self.n_levels = 2 ** n_bits
        self.channel_wise = channel_wise
        self.scale_method = scale_method
        self.leaf_param = leaf_param  # activation quantizer: keeps running min/max for the calibration
        self.always_zero = always_zero
        self.delta, self.zero_point = None, None
        self.inited = False
        self.running_stat = False
        self.x_min, self.x_max = None, None

    def grid(self):
        if hasattr(self, "tfmq_delta_table"):
            i = self.tfmq_index_ref[0]
            return self.tfmq_delta_table[i], self.tfmq_zero_point_table[i]
        delta = self.delta.detach() if torch.is_tensor(self.delta) else self.delta
        zp = self.zero_point.detach() if torch.is_tensor(self.zero_point) else self.zero_point
        return delta, zp

    def forward(self, x):
        if not self.inited:
            self.delta, self.zero_point = self.init_quantization_scale(x, self.channel_wise)
            self.inited = True
        if self.running_stat:
            self.act_momentum_update(x)
        delta, zero_point = self.grid()
        x_int = round_ste(x / delta) + zero_point
        x_quant = torch.clamp(x_int, 0, self.n_levels - 1)
        return (x_quant - zero_point) * delta

    def act_momentum_update(self, x, act_range_momentum=0.95):
        self.x_min = self.x_min * act_range_momentum + x.data.min() * (1 - act_range_momentum)
        self.x_max = self.x_max * act_range_momentum + x.data.max() * (1 - act_range_momentum)
        delta = (self.x_max - self.x_min) / (self.n_levels - 1) if not self.always_zero \
            else self.x_max / (self.n_levels - 1)
        self.delta = torch.clamp(delta, min=1e-8)
        self.zero_point = (-self.x_min / self.delta).round() if not self.always_zero else 0

    def init_quantization_scale(self, x, channel_wise=False):
        if channel_wise:
            x_clone = x.clone().detach()
            n_channels = x_clone.shape[0]
            delta = x_clone.abs().reshape(n_channels, -1).max(dim=-1)[0]
            zero_point = delta.clone()
            for c in range(n_channels):
                delta[c], zero_point[c] = self.init_quantization_scale(x_clone[c], channel_wise=False)
            shape = (-1,) + (1,) * (x.ndim - 1)
            return delta.view(*shape), zero_point.view(*shape)
        if self.leaf_param:
            self.x_min, self.x_max = x.data.min(), x.data.max()
        if "max" in self.scale_method:
            x_min, x_max = min(x.min().item(), 0), max(x.max().item(), 0)
            delta = float(x.max().item() - x.min().item()) / (self.n_levels - 1)
            if delta < 1e-8:
                warnings.warn(f"Quantization range close to zero: [{x_min}, {x_max}]")
                delta = 1e-8
            zero_point = round(-x_min / delta) if not self.always_zero else 0
            return torch.tensor(delta).type_as(x), zero_point
        if self.scale_method == "mse":  # LAPQ-style range search minimising the L_2.4 error
            x_max, x_min = x.max(), x.min()
            best_score, delta, zero_point = 1e10, None, None
            for i in range(80):
                new_max, new_min = x_max * (1.0 - i * 0.01), x_min * (1.0 - i * 0.01)
                x_q = self.quantize(x, new_max, new_min)
                score = (x - x_q).abs().pow(2.4).mean()
                if score < best_score:
                    best_score = score
                    delta = (new_max - new_min) / (2 ** self.n_bits - 1) if not self.always_zero \
                        else new_max / (2 ** self.n_bits - 1)
                    zero_point = (-new_min / delta).round() if not self.always_zero else 0
            return delta, zero_point
        raise NotImplementedError(self.scale_method)

    def quantize(self, x, max, min):
        delta = (max - min) / (2 ** self.n_bits - 1) if not self.always_zero else max / (2 ** self.n_bits - 1)
        zero_point = (-min / delta).round() if not self.always_zero else 0
        x_quant = torch.clamp(torch.round(x / delta) + zero_point, 0, self.n_levels - 1)
        return (x_quant - zero_point) * delta

    def extra_repr(self):
        return f"bit={self.n_bits}, scale_method={self.scale_method}, channel_wise={self.channel_wise}"


class AdaRoundQuantizer(nn.Module):
    """Weight quantizer with a learned rounding direction (AdaRound). After calibration the
    rounding is hard: x_int = floor(x / delta) + [alpha >= 0]. (delta, zero_point) are buffers so
    that a calibrated checkpoint restores the exact deployed grid."""

    def __init__(self, uaq, weight_tensor):
        super().__init__()
        self.n_bits, self.n_levels = uaq.n_bits, uaq.n_levels
        self.register_buffer("delta", uaq.delta.detach().clone())
        self.register_buffer("zero_point", torch.as_tensor(uaq.zero_point).detach().clone().float())
        self.soft_targets = False
        self.gamma, self.zeta, self.beta = -0.1, 1.1, 2 / 3
        rest = (weight_tensor / self.delta) - torch.floor(weight_tensor / self.delta)
        self.alpha = nn.Parameter(-torch.log((self.zeta - self.gamma) / (rest - self.gamma) - 1))

    def forward(self, x):
        x_floor = torch.floor(x / self.delta)
        x_int = x_floor + (self.get_soft_targets() if self.soft_targets else (self.alpha >= 0).float())
        x_quant = torch.clamp(x_int + self.zero_point, 0, self.n_levels - 1)
        return (x_quant - self.zero_point) * self.delta

    def get_soft_targets(self):
        return torch.clamp(torch.sigmoid(self.alpha) * (self.zeta - self.gamma) + self.gamma, 0, 1)

    def extra_repr(self):
        return f"bit={self.n_bits}, adaround"


class QuantModule(nn.Module):
    """Conv / Linear computing Q^w(W) Q(a). A `split` module (decoder block whose input is the
    concatenation [h, skip]) holds one weight and one activation quantizer per branch."""

    def __init__(self, org_module, weight_quant_params, act_quant_params, disable_act_quant=False):
        super().__init__()
        self.weight_quant_params = weight_quant_params
        self.act_quant_params = act_quant_params
        if isinstance(org_module, (nn.Conv2d, nn.Conv1d)):
            self.fwd_kwargs = dict(stride=org_module.stride, padding=org_module.padding,
                                   dilation=org_module.dilation, groups=org_module.groups)
            self.fwd_func = F.conv2d if isinstance(org_module, nn.Conv2d) else F.conv1d
        else:
            self.fwd_kwargs = dict()
            self.fwd_func = F.linear
        self.weight = org_module.weight
        self.org_weight = org_module.weight.data.clone()
        self.bias = org_module.bias
        self.org_bias = org_module.bias.data.clone() if org_module.bias is not None else None
        self.use_weight_quant = False
        self.use_act_quant = False
        self.disable_weight_quant = False
        self.disable_act_quant = disable_act_quant
        self.ignore_reconstruction = False
        self.quant_emb = False  # time-embedding projection (reconstructed by the TFMQ temporal block)
        self.weight_quantizer = UniformAffineQuantizer(**weight_quant_params)
        self.act_quantizer = UniformAffineQuantizer(**act_quant_params)
        self.split = 0
        self.extra_repr = org_module.extra_repr

    def forward(self, input, split=0):
        if split != 0 and self.split == 0:
            self.split = split
            self.weight_quantizer_0 = UniformAffineQuantizer(**self.weight_quant_params)
            self.act_quantizer_0 = UniformAffineQuantizer(**self.act_quant_params)
        if self.use_act_quant and not self.disable_act_quant:
            if self.split != 0:
                input = torch.cat([self.act_quantizer(input[:, :self.split]),
                                   self.act_quantizer_0(input[:, self.split:])], dim=1)
            else:
                input = self.act_quantizer(input)
        if self.use_weight_quant and not self.disable_weight_quant:
            if self.split != 0:
                weight = torch.cat([self.weight_quantizer(self.weight[:, :self.split]),
                                    self.weight_quantizer_0(self.weight[:, self.split:])], dim=1)
            else:
                weight = self.weight_quantizer(self.weight)
            bias = self.bias
        else:
            weight, bias = self.org_weight, self.org_bias
        return self.fwd_func(input, weight, bias, **self.fwd_kwargs)

    def set_quant_state(self, weight_quant=False, act_quant=False):
        self.use_weight_quant = weight_quant and not self.disable_weight_quant and not self.ignore_reconstruction
        self.use_act_quant = act_quant and not self.disable_act_quant and not self.ignore_reconstruction

    def act_quantizers(self):
        return [self.act_quantizer] + ([self.act_quantizer_0] if self.split != 0 else [])

    def weight_quantizers(self):
        """[(quantizer, input-channel slice)]"""
        if self.split != 0:
            return [(self.weight_quantizer, slice(0, self.split)), (self.weight_quantizer_0, slice(self.split, None))]
        return [(self.weight_quantizer, slice(None))]

    def set_running_stat(self, running_stat):
        for aq in self.act_quantizers():
            aq.running_stat = running_stat
