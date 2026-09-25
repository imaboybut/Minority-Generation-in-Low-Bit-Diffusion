"""AdaRound / BRECQ reconstruction (Q-Diffusion) and the TFMQ temporal-block reconstruction."""
import logging

import torch

from .quant_layer import AdaRoundQuantizer, QuantModule, lp_loss
from .quant_model import BaseQuantBlock, QuantQKMatMul, QuantSMVMatMul

logger = logging.getLogger(__name__)


class _Stop(Exception):
    pass


class _Saver:
    def __init__(self):
        self.inp, self.out = None, None

    def __call__(self, module, inputs, output):
        self.inp, self.out = inputs, output
        raise _Stop


def cache_layer_io(qnn, unit, cali_data, batch_size=8):
    """(quantized input, full-precision output) of `unit` over the calibration set (AdaRound asym)."""
    device = next(qnn.parameters()).device
    xs, ts = cali_data
    saver = _Saver()
    inps, outs = [], []
    qnn.eval()
    for i in range(0, len(xs), batch_size):
        x, t = xs[i:i + batch_size].to(device), ts[i:i + batch_size].to(device)
        handle = unit.register_forward_hook(saver)
        with torch.no_grad():
            qnn.set_quant_state(False, False)
            try:
                qnn(x, t)
            except _Stop:
                pass
            out = saver.out.detach().cpu()
            qnn.set_quant_state(True, False)
            try:
                qnn(x, t)
            except _Stop:
                pass
            inp = tuple(v.detach().cpu() for v in saver.inp)
        handle.remove()
        inps.append(inp)
        outs.append(out)
    qnn.set_quant_state(False, False)
    unit.set_quant_state(True, False)
    qnn.train()
    inps = tuple(torch.cat([b[j] for b in inps]) for j in range(len(inps[0])))
    return inps, torch.cat(outs)


class _TempDecay:
    def __init__(self, t_max, start, start_b, end_b):
        self.t_max, self.start, self.start_b, self.end_b = t_max, start, start_b, end_b

    def __call__(self, t):
        if t < self.start:
            return self.start_b
        rel = (t - self.start) / (self.t_max - self.start)
        return self.end_b + (self.start_b - self.end_b) * max(0.0, 1 - rel)


def _to_adaround(m):
    for attr, sl in (("weight_quantizer", slice(0, m.split) if m.split else slice(None)),
                     ("weight_quantizer_0", slice(m.split, None))):
        if hasattr(m, attr):
            q = getattr(m, attr)
            if not isinstance(q, AdaRoundQuantizer):
                q = AdaRoundQuantizer(q, m.org_weight.data[:, sl])
                setattr(m, attr, q)
            q.soft_targets = True


def _adaround_params(modules):
    """(quantizers whose rounding is optimised, quantizers entering the rounding regulariser)"""
    opt, reg = [], []
    for m in modules:
        opt.append(m.weight_quantizer)
        reg.append(m.weight_quantizer)
        if m.split:
            opt.append(m.weight_quantizer_0)
    return opt, reg


def reconstruct(qnn, unit, cali_data, batch_size=32, iters=20000, weight=0.01, b_range=(20, 2), warmup=0.2, p=2.0):
    """Learn the rounding of `unit` (one QuantModule or one QuantResBlock) so that its output on
    quantized inputs matches the full-precision output (BRECQ objective + AdaRound regulariser)."""
    if isinstance(unit, QuantModule):
        modules = [unit]
    else:
        modules = [m for m in unit.modules() if isinstance(m, QuantModule)
                   and not m.disable_weight_quant and not m.ignore_reconstruction and not m.quant_emb]
    if not modules:
        return
    qnn.set_quant_state(False, False)
    unit.set_quant_state(True, False)
    for m in modules:
        _to_adaround(m)
    quantizers, reg_quantizers = _adaround_params(modules)
    optimizer = torch.optim.Adam([q.alpha for q in quantizers])
    inps, outs = cache_layer_io(qnn, unit, cali_data)
    device = next(qnn.parameters()).device
    temp = _TempDecay(iters, warmup * iters, *b_range)
    for it in range(iters):
        idx = torch.randperm(len(outs))[:batch_size]
        cur_inp = tuple(v[idx].to(device) for v in inps)
        cur_out = outs[idx].to(device)
        optimizer.zero_grad()
        rec_loss = lp_loss(unit(*cur_inp), cur_out, p=p)
        if it < warmup * iters:
            round_loss = torch.zeros((), device=device)
        else:
            b = temp(it)
            round_loss = sum(weight * (1 - ((q.get_soft_targets() - 0.5).abs() * 2).pow(b)).sum() for q in reg_quantizers)
        (rec_loss + round_loss).backward()
        optimizer.step()
        if (it + 1) % 1000 == 0:
            logger.info("  it %d rec %.4f round %.4f", it + 1, float(rec_loss), float(round_loss))
    for q in quantizers:
        q.soft_targets = False
    torch.cuda.empty_cache()


def reconstruct_tib(qnn, tib, cali_data, batch_size=32, iters=20000, weight=0.01, b_range=(20, 2), warmup=0.2, p=2.4):
    """TFMQ temporal information block: reconstruct time_embed + all embedding projections jointly."""
    device = next(qnn.parameters()).device
    _, ts = cali_data
    modules = [m for m in tib.quant_modules() if not m.ignore_reconstruction and not m.disable_weight_quant]
    tib.set_quant_state(False, False)
    with torch.no_grad():
        targets = [torch.cat(o) for o in zip(*[tib(ts[i:i + batch_size].to(device)) for i in range(0, len(ts), batch_size)])]
        targets = [o.cpu() for o in targets]
    for m in modules:
        _to_adaround(m)
    quantizers, reg_quantizers = _adaround_params(modules)
    optimizer = torch.optim.Adam([q.alpha for q in quantizers])
    temp = _TempDecay(iters, warmup * iters, *b_range)
    tib.set_quant_state(True, False)
    for it in range(iters):
        idx = torch.randperm(len(ts))[:batch_size]
        preds = tib(ts[idx].to(device))
        rec_loss = sum(lp_loss(pr, tg[idx].to(device), p=p) for pr, tg in zip(preds, targets))
        if it < warmup * iters:
            round_loss = torch.zeros((), device=device)
        else:
            b = temp(it)
            round_loss = sum(weight * (1 - ((q.get_soft_targets() - 0.5).abs() * 2).pow(b)).sum() for q in reg_quantizers)
        optimizer.zero_grad()
        (rec_loss + round_loss).backward()
        optimizer.step()
        if (it + 1) % 1000 == 0:
            logger.info("  tib it %d rec %.4f round %.4f", it + 1, float(rec_loss), float(round_loss))
    for q in quantizers:
        q.soft_targets = False
    torch.cuda.empty_cache()


def reconstruct_model(qnn, tib, cali_data, **kwargs):
    """Walk the UNet: time embedding -> temporal block, ResBlocks -> block reconstruction, other
    Conv/Linear layers -> layer reconstruction (attention matmuls carry no weights)."""
    def walk(module, prefix):
        for name, child in module.named_children():
            full = f"{prefix}.{name}" if prefix else name
            if full == "time_embed":
                logger.info("reconstruct temporal information block")
                reconstruct_tib(qnn, tib, cali_data, **{k: v for k, v in kwargs.items() if k != "p"})
            elif isinstance(child, QuantModule):
                if child.ignore_reconstruction:
                    logger.info("skip %s (full precision)", full)
                else:
                    logger.info("reconstruct layer %s", full)
                    reconstruct(qnn, child, cali_data, **kwargs)
            elif isinstance(child, (QuantQKMatMul, QuantSMVMatMul)):
                continue
            elif isinstance(child, BaseQuantBlock):
                logger.info("reconstruct block %s", full)
                reconstruct(qnn, child, cali_data, **kwargs)
            else:
                walk(child, full)
    walk(qnn.model, "")
