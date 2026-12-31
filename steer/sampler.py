"""STEER: replica-exchange sampling of a tempered diffusion model (DDPM / VP form)."""
import torch

from .acceptance import score_scale
from .energy import initial_log_p, log_p_increment


def ddpm_schedule(T=1000, alpha_bars=None):
    if alpha_bars is None:
        betas = torch.linspace(1e-4, 0.02, T) * 1000 / T
        alphas = 1 - betas
        return betas, alphas, alphas.cumprod(0)
    alphas = alpha_bars / torch.cat([alpha_bars.new_ones(1), alpha_bars[:-1]])
    return 1 - alphas, alphas, alpha_bars


def steer(score, log_ratio, d, lam_ladder, n_chains, T=1000, seed=0, alpha_bars=None, return_log_p=False,
          x_init=None, return_origin=False, accept_log=None, trace=None, posterior_var=False, wrap=None,
          return_all=False):
    """Sample p^lam for each lam in lam_ladder (coldest first) and return the coldest replica.

    score(y, sigma): the model's score in VE coordinates y = x / sqrt(alpha_bar).
    log_ratio(y_lo, y_hi, sigma): exact energy difference, for diagnostics; None uses the path energy.
    wrap: map onto a periodic domain (e.g. backbone angles), applied after the energy of each step.
    return_all returns every replica, (M, n_chains, d) in ladder order.
    """
    betas, alphas, alpha_bars = ddpm_schedule(T, alpha_bars)
    T = len(alpha_bars)
    lam_ladder = torch.as_tensor(lam_ladder)
    M = len(lam_ladder)
    gen = torch.Generator(device=torch.empty(0).device).manual_seed(seed)
    x = torch.randn(M, n_chains, d, generator=gen)
    if x_init is not None:
        x = x_init.reshape(M, n_chains, d).to(x).clone()
    origin = torch.arange(M)[:, None, None].expand(M, n_chains, 1).clone()
    log_p = prev = None

    for t in range(T - 1, -1, -1):
        ab = alpha_bars[t]
        y, sig = x / ab.sqrt(), ((1 - ab) / ab).sqrt()
        s = score(y.reshape(M * n_chains, d), sig).view(M, n_chains, d)
        if log_ratio is None and M > 1:
            log_p = initial_log_p(y, s) if prev is None else log_p + log_p_increment(prev, y, s, sig)
        if wrap is not None:
            x = wrap(x)
            y = x / ab.sqrt()

        c = score_scale(ab, lam_ladder)
        for j in range(M - 1):
            d_log_p = log_p[j + 1] - log_p[j] if log_ratio is None else log_ratio(y[j], y[j + 1], sig)
            if accept_log is not None:
                accept_log.append((t, j, ((c[j] - c[j + 1]) * d_log_p).clamp(max=0).exp().mean().item()))
            accept = (torch.rand(n_chains, generator=gen).log() < (c[j] - c[j + 1]) * d_log_p)[:, None]
            for v in (x, y, s, origin) + ((log_p[..., None],) if log_p is not None else ()):
                v[j], v[j + 1] = torch.where(accept, v[j + 1], v[j]), torch.where(accept, v[j], v[j + 1])
        prev = (y, s, sig)
        if trace is not None:
            trace.append((float(sig), y[0].detach().cpu().clone()))
        if return_log_p:
            last = (y.clone(), sig, log_p)

        eps = -(1 - ab).sqrt() * s / ab.sqrt() * c.view(M, 1, 1)
        x = (x - betas[t] / (1 - ab).sqrt() * eps) / alphas[t].sqrt()
        if t > 0:
            var = betas[t] * (1 - alpha_bars[t - 1]) / (1 - ab) if posterior_var else betas[t]
            x = x + var.sqrt() * torch.randn(x.shape, generator=gen)

    if trace is not None:
        trace.append((0.0, x[0].detach().cpu().clone()))
    out = (x if return_all else x[0],) + (last if return_log_p else ()) + ((origin[0, :, 0],) if return_origin else ())
    return out if len(out) > 1 else out[0]


def nfe(M, T=1000):
    """Score evaluations per sample."""
    return M * T
