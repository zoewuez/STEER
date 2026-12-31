"""Gaussian step kernels and densities shared by the baselines."""
import numpy as np
import torch


def log_norm_prob(x, mu, std):
    std = std.expand(x.shape)
    return -0.5 * ((x - mu) / std).pow(2).sum(-1) - (std.log() + np.log(2 * np.pi) / 2).sum(-1)


def ref_std(t, scale=1.0):
    """Marginal std of the analytical reference N(0, scale^2 I) under the same noising process."""
    return (scale ** 2 + t ** 2) ** 0.5


def step_kernel(t_hi, t_lo, kernel="em"):
    """One VE step between noise levels t_hi > t_lo: (drift coefficient, backward std, forward std)."""
    if kernel == "em":
        dt = abs(t_hi - t_lo)
        return 2 * t_hi * dt, (2 * dt * t_hi) ** 0.5, (2 * dt * t_lo) ** 0.5
    if kernel == "posterior":
        v = t_hi ** 2 - t_lo ** 2
        return v, v ** 0.5 * t_lo / t_hi, v ** 0.5
    raise ValueError(kernel)


def edm_grid(steps, tmin=1e-3, tmax=80.0, rho=7):
    return (tmin ** (1 / rho) + np.arange(steps) / (steps - 1) * (tmax ** (1 / rho) - tmin ** (1 / rho))) ** rho


def ess(logw):
    w = logw.softmax(-1)
    return 1 / (w ** 2).sum(-1)


def resample(x, logw, force=False, threshold=0.75, clip=0.999, generator=None):
    """Multinomially resample the chains whose ESS falls below threshold * N (all chains if force)."""
    n = logw.shape[-1]
    w = logw.softmax(-1)
    w = torch.minimum(w, torch.quantile(w, clip, dim=-1, keepdim=True)) + 1e-10
    idx = torch.multinomial(w, n, replacement=True, generator=generator)
    do = torch.ones_like(w[:, 0], dtype=torch.bool) if force else ess(logw) < threshold * n
    x = torch.where(do[:, None, None], x.gather(1, idx[..., None].expand_as(x)), x)
    return x, torch.where(do[:, None], torch.zeros_like(logw), logw)


def pick(x, logw):
    """Draw one particle per chain by weight."""
    k = torch.multinomial(logw.softmax(-1), 1)
    return x.gather(1, k[..., None].expand(-1, -1, x.shape[-1]))[:, 0]
