"""SMC tempering with the Radon-Nikodym Corrector (RNC)."""
import torch

from .crepe import exact_bwd
from .kernels import log_norm_prob, pick, ref_std, resample, step_kernel


def rnc_log_weight(x, s, x_new, t, t_next, beta, s_new=0.0, fwd_lamb=0.0, bwd_lamb=1.0, with_reference=True,
                   ref_scale=1.0, kernel="em"):
    """Log-weight increment of one step t -> t_next drawn from the tempered kernel."""
    dt = (t - t_next).abs()
    c, sd_b, sd_f = step_kernel(t, t_next, kernel)
    dm_fwd = log_norm_prob(x, x_new, sd_f)
    dm_bwd = log_norm_prob(x_new, x + s * c, sd_b)
    sample_fwd = log_norm_prob(x, x_new + s_new * 2 * t_next * dt * beta * fwd_lamb, sd_f)
    sample_bwd = log_norm_prob(x_new, x + s * c * beta * bwd_lamb, sd_b)
    if not with_reference:
        return (sample_fwd - sample_bwd) + (dm_bwd - dm_fwd) * beta
    sd, sd_next = ref_std(t, ref_scale), ref_std(t_next, ref_scale)
    ref_fwd = log_norm_prob(x_new, 0, sd_next) + dm_fwd
    ref_bwd = log_norm_prob(x, 0, sd) + log_norm_prob(x_new, x - x / sd ** 2 * c, sd_b)
    return (sample_fwd - ref_fwd - sample_bwd + ref_bwd) + (dm_bwd - ref_bwd - dm_fwd + ref_fwd) * beta


def rnc_step(score, x, t, t_next, beta, fwd_lamb=0.0, bwd_lamb=1.0, with_reference=True, noise=torch.randn_like,
             ref_scale=1.0, kernel="em"):
    """One step towards p^beta and its log-weight increment."""
    c, sd_b, _ = step_kernel(t, t_next, kernel)
    s = score(x, t)
    x_new = x + s * c * beta * bwd_lamb + sd_b * noise(x)
    s_new = score(x_new, t_next) if fwd_lamb else 0.0
    return x_new, rnc_log_weight(x, s, x_new, t, t_next, beta, s_new, fwd_lamb, bwd_lamb, with_reference, ref_scale, kernel)


def rnc(score, d, N, ts, beta, n_chains=1, fwd_lamb=0.0, bwd_lamb=1.0, with_reference=True, noise=torch.randn_like,
        ref_scale=1.0, kernel="em"):
    """n_chains independent RNC runs of N particles annealing p_t to (p_t)^beta."""
    x = noise(torch.empty(n_chains, N, d)) * ts[-1] / beta ** 0.5
    logw = torch.zeros(n_chains, N)
    for i in range(len(ts) - 1, 0, -1):
        x, dw = rnc_step(score, x, torch.tensor(ts[i]), torch.tensor(ts[i - 1]), beta, fwd_lamb, bwd_lamb,
                         with_reference, noise, ref_scale, kernel)
        x, logw = resample(x, logw + dw, force=i == 1)
    return x


def smc(score, d, N, ts, beta, n_chains, log_p=None, ref_scale=1.0, kernel="em"):
    """n_chains independent SMC runs of N particles; returns one particle per run."""
    if log_p is None:
        return pick(rnc(score, d, N, ts, beta, n_chains, ref_scale=ref_scale, kernel=kernel), torch.zeros(n_chains, N))
    x = torch.randn(n_chains, N, d) * ts[-1] / beta ** 0.5
    logw = torch.zeros(n_chains, N)
    for i in range(len(ts) - 1, 0, -1):
        x, dw = exact_bwd(score, log_p, x, torch.tensor(ts[i]), torch.tensor(ts[i - 1]), beta, kernel=kernel)
        x, logw = resample(x, logw + dw, force=i == 1)
    return pick(x, logw)
