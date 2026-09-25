"""Plug-in repair of high-noise clean predictions for a deployed low-bit diffusion model (Sec. 5).

Everything acts on a TFMQ QuantModel whose weights, weight quantizers and per-timestep
activation grids stay frozen. The repair is active only inside the gate `Repair.enabled()`,
which the sampler enters for the minority-score branch (gaussian_diffusion.compute_mg_grad);
the ordinary reverse update always runs the stock quantized model.

    saliency         Eq. (10)-(11): first-order sensitivity of every activation quantizer to the
                     high-noise clean-prediction error, from one backward pass per batch
    error_curve      cumulative error as the ranked sites are restored one at a time (Fig. 4)
    knee             F.2: K = the knee of that curve
    refine_grids     Sec. 5.1 / F.2: one extra activation bit at the K sites, same calibrated range
    attach_adapter   Sec. 5.2 / F.3: low-rank correction on the deployed grid, Eq. (12),
                     and a per-channel activation affine with a per-timestep scalar
    fuse_adapter     deployment: the repaired weights as a second b-bit weight set (App. C.1)
    noise_gap        RMS(eps_repaired - eps_fp) on fixed inputs; stored with the adapter and
                     re-checked when the sampler loads it
"""
import contextlib
import math

import torch as th
import torch.nn as nn

from qdiff import round_ste

ADAPTER_KEYS = ("lora_A", "lora_B", "act_scale", "act_shift", "act_scale_t")


# --------------------------------------------------------------------------- basics
def tweedie(diffusion, model, x_t, t):
    """(eps_theta(x_t, t), x0_hat(x_t)) of `model`, Eq. (2), without clipping."""
    out = diffusion.p_mean_variance(model, x_t, t, clip_denoised=False)
    return out["eps"], out["pred_xstart"]


def high_noise_timesteps(diffusion, alpha_max=0.1):
    """T_hn = {t : alpha_t <= alpha_max} on the sampler schedule, Eq. (7)."""
    return [t for t in range(diffusion.num_timesteps) if diffusion.alphas_cumprod[t] <= alpha_max]


def candidate_sites(qmodel):
    """Weight-quantized modules with a quantized input: each carries one activation quantizer, or
    two for the decoder skip connections whose input concatenates two branches."""
    return [(n, m) for n, m in qmodel.quant_modules() if m.use_act_quant and not m.disable_act_quant]


class Repair:
    """Gate shared by every wrapper installed below."""

    def __init__(self):
        self.active = False

    @contextlib.contextmanager
    def enabled(self):
        prev, self.active = self.active, True
        try:
            yield
        finally:
            self.active = prev


# --------------------------------------------------------------------------- Sec. 5.1
def saliency(fp, qmodel, diffusion, images, timesteps, batch_size=8, n_t=8, seed=0):
    """S_l = E < d d_clean / d Q_l(a_l), e_l >, e_l = Q_l(a_l) - a_l  (Eq. 11).

    d_clean = ||x0_hat_q(x_t) - x0_hat_fp(x_t)||^2 (= (1 - a_t)/a_t ||eps_q - eps_fp||^2, Eq. 6);
    for every image batch, `n_t` timesteps are drawn from `timesteps` (T_hn) with one forward
    corruption each, and one backward pass scores all quantizers at once. Both quantizers of a
    split site are summed. Returns [(site, score)] in descending order."""
    sites = candidate_sites(qmodel)
    scores = {n: 0.0 for n, _ in sites}

    def hook(name):
        def h(mod, inp, out):
            e = (out - inp[0]).detach()
            if out.requires_grad:
                out.register_hook(lambda g, e=e: scores.__setitem__(name, scores[name] + (g * e).sum().item()))
        return h

    handles = [aq.register_forward_hook(hook(n)) for n, m in sites for aq in m.act_quantizers()]
    device = next(qmodel.parameters()).device
    gen = th.Generator().manual_seed(seed)
    count = 0
    for i in range(0, len(images), batch_size):
        x0 = images[i:i + batch_size].to(device)
        for j in th.randperm(len(timesteps), generator=gen)[:n_t].tolist():
            t = th.full((len(x0),), timesteps[j], device=device, dtype=th.long)
            x_t = diffusion.q_sample(x0, t, noise=th.randn(x0.shape, generator=gen).to(device))
            with th.no_grad():
                x0_fp = tweedie(diffusion, fp, x_t, t)[1]
            x_t.requires_grad_(True)
            d_clean = (tweedie(diffusion, qmodel, x_t, t)[1] - x0_fp).pow(2).flatten(1).sum(1).mean()
            d_clean.backward()
            count += 1
    for h in handles:
        h.remove()
    return sorted(((n, s / count) for n, s in scores.items()), key=lambda kv: -kv[1])


class NoiseGapSet:
    """Fixed (x_t, t, eps_fp) pairs on which RMS(eps_q - eps_fp) is measured."""

    def __init__(self, fp, diffusion, images, timesteps, batch_size=8, n_t=8, seed=0):
        self.diffusion = diffusion
        self.items = []
        device = next(fp.parameters()).device
        gen = th.Generator().manual_seed(seed)
        with th.no_grad():
            for i in range(0, len(images), batch_size):
                x0 = images[i:i + batch_size].to(device)
                for j in th.randperm(len(timesteps), generator=gen)[:n_t].tolist():
                    t = th.full((len(x0),), timesteps[j], device=device, dtype=th.long)
                    x_t = diffusion.q_sample(x0, t, noise=th.randn(x0.shape, generator=gen).to(device))
                    self.items.append((x_t, t, tweedie(diffusion, fp, x_t, t)[0]))

    @th.no_grad()
    def __call__(self, qmodel):
        mse = [(tweedie(self.diffusion, qmodel, x_t, t)[0] - eps_fp).pow(2).mean() for x_t, t, eps_fp in self.items]
        return th.stack(mse).mean().sqrt().item()


def error_curve(qmodel, gap_set, ranking, n_max):
    """RMS(eps_q - eps_fp) over T_hn as the top-N ranked sites are restored to full precision,
    N = 0..n_max (Fig. 4)."""
    named = dict(qmodel.named_modules())
    saved = []
    curve = [gap_set(qmodel)]
    for name in ranking[:n_max]:
        for aq in named[name].act_quantizers():
            saved.append((aq, aq.forward))
            aq.forward = lambda x: x
        curve.append(gap_set(qmodel))
    for aq, fwd in saved:
        aq.forward = fwd
    return curve


def exhaustive_scan(qmodel, gap_set):
    """Single-site gains D(base) - D(site restored) for every candidate site (App. B)."""
    base = gap_set(qmodel)
    gains = []
    for name, m in candidate_sites(qmodel):
        saved = [(aq, aq.forward) for aq in m.act_quantizers()]
        for aq, _ in saved:
            aq.forward = lambda x: x
        gains.append((name, base - gap_set(qmodel)))
        for aq, fwd in saved:
            aq.forward = fwd
    return sorted(gains, key=lambda kv: -kv[1])


def knee(curve, ratio=0.1):
    """K at the knee: the marginal reduction of the next site drops below `ratio` x that of the
    first site (F.2: an order of magnitude)."""
    gains = [curve[i] - curve[i + 1] for i in range(len(curve) - 1)]
    K = 1
    while K < len(gains) and gains[K] >= ratio * gains[0]:
        K += 1
    return K


def refine_grids(qmodel, sites, repair):
    """One extra activation bit at `sites` (F.2). The refined grid keeps the calibrated range of
    the deployed (per-timestep) grid and doubles its number of levels:
    delta' = delta (2^b - 1) / (2^(b+1) - 1) ~ delta / 2, z' = z delta / delta'. No calibration."""
    named = dict(qmodel.named_modules())
    n = 0
    for name in sites:
        for aq in named[name].act_quantizers():
            levels = 2.0 ** (aq.n_bits + 1) - 1
            r = (2.0 ** aq.n_bits - 1) / levels

            def refined(x, aq=aq, orig=aq.forward, r=r, levels=levels):
                if not repair.active:
                    return orig(x)
                delta, zp = aq.grid()
                delta, zp = delta * r, zp / r
                return (th.clamp(round_ste(x / delta) + zp, 0, levels) - zp) * delta

            aq.forward = refined
            n += 1
    return n


# --------------------------------------------------------------------------- Sec. 5.2
def _repaired_weight(wq, m, sl, scale, repair):
    """Eq. (12): W_repair = Q^w(Q^w(W) + BA) on the frozen grid of `wq`. `codes` are the integer
    codes of the deployed weights; BA / delta is added, rounded to nearest (straight-through
    gradient) and clipped to the same b-bit range."""
    orig = wq.forward
    with th.no_grad():
        codes = th.round(orig(m.weight[:, sl]) / wq.delta)
    cache = {}

    def f(w):
        if not repair.active:
            return orig(w)
        if "fused" in cache:
            return cache["fused"]
        d = ((m.lora_B @ m.lora_A) * scale).view_as(m.weight)[:, sl]
        q = th.clamp(round_ste(codes + d / wq.delta) + wq.zero_point, 0, wq.n_levels - 1)
        return (q - wq.zero_point) * wq.delta

    f.cache = cache
    wq.forward = f
    return f


def _affine(aq, qmodel, repair):
    """a -> s Q((a - beta) / s) + beta with s = gamma * s_t: a learned per-channel scale and
    offset of the activation grid, with one scalar per timestep state (F.3). Folds into the
    quantizer scale / zero point at deployment; the bit width is unchanged."""
    orig = aq.forward

    def f(x):
        if not repair.active:
            return orig(x)
        shape = (1, -1) + (1,) * (x.ndim - 2)
        s = aq.act_scale.clamp_min(1e-2).view(shape) * aq.act_scale_t[qmodel.act_state_index()].clamp_min(1e-2)
        b = aq.act_shift.view(shape)
        return orig((x - b) / s) * s + b

    return f


def attach_adapter(qmodel, repair, rank=16, alpha=16):
    """Attach the adapter phi to every weight-quantized module (B: zeros, A: Kaiming-uniform,
    update scaled by alpha / rank) and the activation affine (identity init) to every activation
    quantizer. Returns the trainable parameters. Call after `refine_grids`."""
    params = []
    fns = []
    K = qmodel.num_act_states()
    for name, m in qmodel.quant_modules():
        dev = m.weight.device
        if m.use_weight_quant and not m.disable_weight_quant:
            co, ci = m.weight.shape[0], m.weight[0].numel()
            r = min(rank, co, ci)
            m.lora_A = nn.Parameter(th.empty(r, ci, device=dev))
            nn.init.kaiming_uniform_(m.lora_A, a=math.sqrt(5))
            m.lora_B = nn.Parameter(th.zeros(co, r, device=dev))
            for wq, sl in m.weight_quantizers():
                fns.append(_repaired_weight(wq, m, sl, alpha / r, repair))
            params += [m.lora_A, m.lora_B]
        if m.use_act_quant and not m.disable_act_quant:
            C = m.weight.shape[1]
            widths = [C] if m.split == 0 else [m.split, C - m.split]
            for aq, c in zip(m.act_quantizers(), widths):
                aq.act_scale = nn.Parameter(th.ones(c, device=dev))
                aq.act_shift = nn.Parameter(th.zeros(c, device=dev))
                aq.act_scale_t = nn.Parameter(th.ones(K, device=dev))
                aq.forward = _affine(aq, qmodel, repair)
                params += [aq.act_scale, aq.act_shift, aq.act_scale_t]
    qmodel._repair_weight_fns = fns
    return params


def fuse_adapter(qmodel, repair):
    """Project the low-rank factors once: the repaired weights become a second b-bit weight set
    that the gate swaps in (App. C.1)."""
    with repair.enabled(), th.no_grad():
        for f in qmodel._repair_weight_fns:
            f.cache.pop("fused", None)
            f.cache["fused"] = f(None).clone()


def adapter_state(qmodel):
    return {n: p.detach().cpu().clone() for n, p in qmodel.named_parameters() if n.rsplit(".", 1)[-1] in ADAPTER_KEYS}


def load_adapter_state(qmodel, state):
    params = dict(qmodel.named_parameters())
    missing = [k for k in state if k not in params]
    assert not missing, f"adapter keys not in the model: {missing[:3]}"
    with th.no_grad():
        for k, v in state.items():
            params[k].copy_(v.to(params[k].device))
    return len(state)


def install_adapter(qmodel, repair, ckpt):
    """Deployment: refined grids at the stored sites, factors loaded and fused."""
    refine_grids(qmodel, ckpt["sites"], repair)
    params = attach_adapter(qmodel, repair, ckpt["rank"], ckpt["alpha"])
    load_adapter_state(qmodel, ckpt["adapter"])
    fuse_adapter(qmodel, repair)
    for p in params:
        p.requires_grad_(False)


@th.no_grad()
def noise_gap(fp, qmodel, diffusion, x0, noise, t, repair=None):
    """RMS(eps_q(x_t, t) - eps_fp(x_t, t)) with x_t = q_sample(x0, t, noise); with `repair`, the
    repaired model is evaluated (F.3)."""
    device = next(fp.parameters()).device
    tt = th.full((len(x0),), int(t), device=device, dtype=th.long)
    x_t = diffusion.q_sample(x0.to(device), tt, noise=noise.to(device))
    eps_fp = tweedie(diffusion, fp, x_t, tt)[0]
    with (repair.enabled() if repair is not None else contextlib.nullcontext()):
        eps_q = tweedie(diffusion, qmodel, x_t, tt)[0]
    return (eps_q - eps_fp).pow(2).mean().sqrt().item()
