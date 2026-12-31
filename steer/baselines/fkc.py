"""Feynman-Kac Correctors (Skreta et al., 2025)."""
import torch

from .kernels import pick, resample, step_kernel


def fkc(score, d, N, ts, beta, n_chains, kernel="em", return_all=False):
    """n_chains independent runs of N particles annealing (p_t)^beta."""
    x = torch.randn(n_chains, N, d) * ts[-1] / beta ** 0.5
    logw = torch.zeros(n_chains, N)
    for i in range(len(ts) - 1, 0, -1):
        c, sd_b, _ = step_kernel(ts[i], ts[i - 1], kernel)
        s = score(x, ts[i])
        logw = logw + beta * (beta - 1) / 2 * c * (s ** 2).sum(-1)
        x = x + beta * s * c + sd_b * torch.randn_like(x)
        x, logw = resample(x, logw, force=i == 1)
    return x if return_all else pick(x, logw)
