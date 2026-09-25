"""Gaussian diffusion (openai/guided-diffusion) with the self-guided minority sampler (SGMS,
Um & Ye 2024) in `compute_mg_grad`. `score_branch` is a context-manager factory that wraps the
minority-score computation; the plug-in repair installs itself there (see repair.py)."""
import contextlib
import enum
import math

import numpy as np
import torch as th


def get_named_beta_schedule(schedule_name, num_diffusion_timesteps):
    if schedule_name == "linear":
        scale = 1000 / num_diffusion_timesteps
        return np.linspace(scale * 0.0001, scale * 0.02, num_diffusion_timesteps, dtype=np.float64)
    if schedule_name == "cosine":
        return betas_for_alpha_bar(num_diffusion_timesteps, lambda t: math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2)
    raise NotImplementedError(f"unknown beta schedule: {schedule_name}")


def betas_for_alpha_bar(num_diffusion_timesteps, alpha_bar, max_beta=0.999):
    betas = []
    for i in range(num_diffusion_timesteps):
        t1 = i / num_diffusion_timesteps
        t2 = (i + 1) / num_diffusion_timesteps
        betas.append(min(1 - alpha_bar(t2) / alpha_bar(t1), max_beta))
    return np.array(betas)


class ModelVarType(enum.Enum):
    FIXED_SMALL = enum.auto()
    FIXED_LARGE = enum.auto()
    LEARNED_RANGE = enum.auto()


class GaussianDiffusion:
    """epsilon-prediction diffusion. `t` indexes the (possibly respaced) schedule of this object."""

    def __init__(self, *, betas, model_var_type):
        self.model_var_type = model_var_type
        betas = np.array(betas, dtype=np.float64)
        self.betas = betas
        assert len(betas.shape) == 1 and (betas > 0).all() and (betas <= 1).all()
        self.num_timesteps = int(betas.shape[0])

        alphas = 1.0 - betas
        self.alphas_cumprod = np.cumprod(alphas, axis=0)
        self.alphas_cumprod_prev = np.append(1.0, self.alphas_cumprod[:-1])
        self.sqrt_alphas_cumprod = np.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = np.sqrt(1.0 - self.alphas_cumprod)
        self.sqrt_recip_alphas_cumprod = np.sqrt(1.0 / self.alphas_cumprod)
        self.sqrt_recipm1_alphas_cumprod = np.sqrt(1.0 / self.alphas_cumprod - 1)
        self.posterior_variance = betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        self.posterior_log_variance_clipped = np.log(np.append(self.posterior_variance[1], self.posterior_variance[1:]))
        self.posterior_mean_coef1 = betas * np.sqrt(self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        self.posterior_mean_coef2 = (1.0 - self.alphas_cumprod_prev) * np.sqrt(alphas) / (1.0 - self.alphas_cumprod)
        self.score_branch = contextlib.nullcontext  # replaced by the repair gate (repair.py)

    # ----------------------------------------------------------------- forward process
    def q_sample(self, x_start, t, noise=None):
        """x_t ~ q(x_t | x_0) = N(sqrt(a_t) x_0, (1 - a_t) I)."""
        if noise is None:
            noise = th.randn_like(x_start)
        return (_extract_into_tensor(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start
                + _extract_into_tensor(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise)

    def q_posterior_mean_variance(self, x_start, x_t, t):
        posterior_mean = (_extract_into_tensor(self.posterior_mean_coef1, t, x_t.shape) * x_start
                          + _extract_into_tensor(self.posterior_mean_coef2, t, x_t.shape) * x_t)
        posterior_variance = _extract_into_tensor(self.posterior_variance, t, x_t.shape)
        posterior_log_variance_clipped = _extract_into_tensor(self.posterior_log_variance_clipped, t, x_t.shape)
        return posterior_mean, posterior_variance, posterior_log_variance_clipped

    # ----------------------------------------------------------------- reverse process
    def p_mean_variance(self, model, x, t, clip_denoised=True, model_kwargs=None):
        """Mean/variance of p(x_{t-1} | x_t) and the Tweedie estimate `pred_xstart` (Eq. 2)."""
        if model_kwargs is None:
            model_kwargs = {}
        B, C = x.shape[:2]
        assert t.shape == (B,)
        model_output = model(x, t, **model_kwargs)

        if self.model_var_type == ModelVarType.LEARNED_RANGE:
            model_output, model_var_values = th.split(model_output, C, dim=1)
            min_log = _extract_into_tensor(self.posterior_log_variance_clipped, t, x.shape)
            max_log = _extract_into_tensor(np.log(self.betas), t, x.shape)
            frac = (model_var_values + 1) / 2
            model_log_variance = frac * max_log + (1 - frac) * min_log
            model_variance = th.exp(model_log_variance)
        else:
            model_variance, model_log_variance = {
                ModelVarType.FIXED_LARGE: (np.append(self.posterior_variance[1], self.betas[1:]),
                                           np.log(np.append(self.posterior_variance[1], self.betas[1:]))),
                ModelVarType.FIXED_SMALL: (self.posterior_variance, self.posterior_log_variance_clipped),
            }[self.model_var_type]
            model_variance = _extract_into_tensor(model_variance, t, x.shape)
            model_log_variance = _extract_into_tensor(model_log_variance, t, x.shape)

        pred_xstart = self._predict_xstart_from_eps(x_t=x, t=t, eps=model_output)
        if clip_denoised:
            pred_xstart = pred_xstart.clamp(-1, 1)
        model_mean, _, _ = self.q_posterior_mean_variance(x_start=pred_xstart, x_t=x, t=t)
        return {"mean": model_mean, "variance": model_variance, "log_variance": model_log_variance,
                "pred_xstart": pred_xstart, "eps": model_output}

    def _predict_xstart_from_eps(self, x_t, t, eps):
        return (_extract_into_tensor(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t
                - _extract_into_tensor(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape) * eps)

    def _predict_eps_from_xstart(self, x_t, t, pred_xstart):
        return ((_extract_into_tensor(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t - pred_xstart)
                / _extract_into_tensor(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape))

    def p_sample(self, model, x, t, clip_denoised=True, model_kwargs=None, mg_kwargs=None):
        """One ancestral step x_t -> x_{t-1}; with `mg_kwargs`, the SGMS minority guidance is added
        to the mean every `inter_rate` steps."""
        out = self.p_mean_variance(model, x, t, clip_denoised=clip_denoised, model_kwargs=model_kwargs)
        noise = th.randn_like(x)
        nonzero_mask = (t != 0).float().view(-1, *([1] * (len(x.shape) - 1)))
        t_now = int(t[0].item())
        if mg_kwargs is not None and mg_kwargs["mg_scale"] != 0 and t_now % mg_kwargs["inter_rate"] == 0:
            out["mean"] = self.compute_mg_grad(model, out, x, t, model_kwargs, mg_kwargs)
        sample = out["mean"] + nonzero_mask * th.exp(0.5 * out["log_variance"]) * noise
        return {"sample": sample, "pred_xstart": out["pred_xstart"]}

    def compute_mg_grad(self, model, out, x, t, model_kwargs, mg_kwargs):
        """SGMS minority score and guidance (Um & Ye 2024).

        J = d(x0_hat(x_t), x0_hat(x_s)) where x0_hat(x_t) is the Tweedie estimate at the current
        step (gradient-enabled forward), x_s is its re-corruption to the scoring level
        s = p_ratio * T and the second estimate is computed without gradients. The gradient of J
        w.r.t. x_t (L-inf normalised) times mg_scale * variance is added to the reverse mean.
        The whole computation runs inside `self.score_branch()`, where the repair is enabled."""
        with self.score_branch():
            with th.enable_grad():
                x_in = x.detach().requires_grad_(True)
                x0 = self.p_mean_variance(model, x_in, t, clip_denoised=mg_kwargs["mg_clip_denoised"],
                                          model_kwargs=model_kwargs)["pred_xstart"]
            with th.no_grad():
                tp = th.full((len(x),), int(self.num_timesteps * mg_kwargs["p_ratio"]), device=x.device, dtype=th.long)
                x_s = self.q_sample(x0, tp)
                x0_hat = self.p_mean_variance(model, x_s, tp, clip_denoised=mg_kwargs["mg_clip_denoised"],
                                              model_kwargs=model_kwargs)["pred_xstart"]
            with th.enable_grad():
                if mg_kwargs["loss_lpips"] is not None:
                    ms = mg_kwargs["loss_lpips"](x0, x0_hat).view(-1)
                else:
                    ms = (x0 - x0_hat).flatten(1).norm(p=2, dim=1)
                ms_grad = th.autograd.grad(ms.sum(), x_in)[0]
        if mg_kwargs["use_normed_grad"]:
            ms_grad = ms_grad / ms_grad.abs().amax(dim=(1, 2, 3), keepdim=True)
        return out["mean"] + out["variance"] * mg_kwargs["mg_scale"] * ms_grad

    def p_sample_loop(self, model, shape, noise=None, clip_denoised=True, model_kwargs=None, device=None,
                      progress=False, mg_kwargs=None):
        if device is None:
            device = next(model.parameters()).device
        img = noise if noise is not None else th.randn(*shape, device=device)
        indices = list(range(self.num_timesteps))[::-1]
        if progress:
            from tqdm.auto import tqdm
            indices = tqdm(indices)
        for i in indices:
            t = th.tensor([i] * shape[0], device=device)
            with th.no_grad():
                img = self.p_sample(model, img, t, clip_denoised=clip_denoised, model_kwargs=model_kwargs,
                                    mg_kwargs=mg_kwargs)["sample"]
        return img


def _extract_into_tensor(arr, timesteps, broadcast_shape):
    res = th.from_numpy(arr).to(device=timesteps.device)[timesteps].float()
    while len(res.shape) < len(broadcast_shape):
        res = res[..., None]
    return res.expand(broadcast_shape)
