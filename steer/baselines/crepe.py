"""CREPE (He et al., 2026): replica exchange along the diffusion-time path, with RNE weights.

Vendored from the authors' release, with two additions: the `posterior` step kernel and the exact-energy
moves (exact_bwd / exact_fwd), used only where the toy's log-density is known.
"""
import math

import numpy as np
import torch

from .kernels import log_norm_prob, ref_std, step_kernel


def rne_bwd(score, x, t_cur, t_next, beta, fwd=0.0, bwd=1.0, with_reference=True, noise=torch.randn_like,
            ref_scale=1.0, kernel="em"):
    """One step down the ladder and its log-weight increment."""
    dt = (t_cur - t_next).abs()
    c, sd_b, sd_f = step_kernel(t_cur, t_next, kernel)
    s = score(x, t_cur)
    x_new = x + s * c * beta * bwd + sd_b * noise(x)
    s_new = score(x_new, t_next) if fwd else 0.0
    dm_fwd = log_norm_prob(x, x_new, sd_f)
    dm_bwd = log_norm_prob(x_new, x + s * c, sd_b)
    sample_fwd = log_norm_prob(x, x_new + s_new * 2 * t_next * dt * beta * fwd, sd_f)
    sample_bwd = log_norm_prob(x_new, x + s * c * beta * bwd, sd_b)
    if not with_reference:
        return x_new, (sample_fwd - sample_bwd) + (dm_bwd - dm_fwd) * beta
    ref_fwd = log_norm_prob(x_new, 0, ref_std(t_next, ref_scale)) + dm_fwd
    ref_bwd = log_norm_prob(x, 0, ref_std(t_cur, ref_scale)) + log_norm_prob(x_new, x - x / ref_std(t_cur, ref_scale) ** 2 * c, sd_b)
    return x_new, (sample_fwd - ref_fwd - sample_bwd + ref_bwd) + (dm_bwd - ref_bwd - dm_fwd + ref_fwd) * beta


def rne_fwd(score, x, t_cur, t_next, beta, fwd=0.0, bwd=1.0, with_reference=True, noise=torch.randn_like,
            ref_scale=1.0, kernel="em"):
    """One step up the ladder and its log-weight increment."""
    dt = (t_cur - t_next).abs()
    c, sd_b, sd_f = step_kernel(t_next, t_cur, kernel)
    s = score(x, t_cur) if fwd else 0.0
    x_new = x + sd_f * noise(x) + s * 2 * t_cur * dt * beta * fwd
    s_new = score(x_new, t_next)
    dm_fwd = log_norm_prob(x_new, x, sd_f)
    dm_bwd = log_norm_prob(x, x_new + s_new * c, sd_b)
    sample_fwd = log_norm_prob(x_new, x + s * 2 * t_cur * dt * beta * fwd, sd_f)
    sample_bwd = log_norm_prob(x, x_new + s_new * c * beta * bwd, sd_b)
    if not with_reference:
        return x_new, (sample_bwd - sample_fwd) + (dm_fwd - dm_bwd) * beta
    ref_fwd = log_norm_prob(x, 0, ref_std(t_cur, ref_scale)) + dm_fwd
    ref_bwd = log_norm_prob(x_new, 0, ref_std(t_next, ref_scale)) + log_norm_prob(x, x_new - x_new / ref_std(t_next, ref_scale) ** 2 * c, sd_b)
    return x_new, -(sample_fwd - ref_fwd - sample_bwd + ref_bwd) - (dm_bwd - ref_bwd - dm_fwd + ref_fwd) * beta


def exact_bwd(score, log_p, x, t_cur, t_next, beta, noise=torch.randn_like, kernel="em"):
    """rne_bwd with a known energy in place of the RNE estimate."""
    c, sd_b, sd_f = step_kernel(t_cur, t_next, kernel)
    s = score(x, t_cur)
    x_new = x + s * c * beta + sd_b * noise(x)
    sample_fwd = log_norm_prob(x, x_new, sd_f)
    sample_bwd = log_norm_prob(x_new, x + s * c * beta, sd_b)
    return x_new, (sample_fwd - sample_bwd) + (log_p(x_new, t_next) - log_p(x, t_cur)) * beta


def exact_fwd(score, log_p, x, t_cur, t_next, beta, noise=torch.randn_like, kernel="em"):
    """rne_fwd with a known energy in place of the RNE estimate."""
    c, sd_b, sd_f = step_kernel(t_next, t_cur, kernel)
    x_new = x + sd_f * noise(x)
    s = score(x_new, t_next)
    sample_fwd = log_norm_prob(x_new, x, sd_f)
    sample_bwd = log_norm_prob(x, x_new + s * c * beta, sd_b)
    return x_new, (sample_bwd - sample_fwd) + (log_p(x_new, t_next) - log_p(x, t_cur)) * beta


def levels(ts, gap):
    """Ladder levels (every gap-th grid point), their grid indices, local-move step sizes and times."""
    steps = len(ts)
    assert (steps - 1) % gap == 0, "steps - 1 must be divisible by gap"
    all_levels = np.linspace(0, steps - 1, (steps - 1) // gap + 1)
    idx = np.arange(steps)[::-1]
    dt = ts[idx] - ts[np.clip(idx - 1, 0, steps - 1)]
    dt[-1] = dt[-2]
    step_size = dt * ts[::-1]
    level_idx = all_levels.astype(int)[::-1].copy()
    used_step_sizes = step_size[::-1][all_levels.astype(int)][::-1].copy()
    return all_levels, level_idx, torch.tensor(used_step_sizes).reshape(-1, 1, 1), torch.tensor(ts[level_idx]).reshape(-1, 1, 1)


def initial_ladder(score, x, ts, all_levels, noise=torch.randn_like, kernel="em"):
    """Untempered descent from ts[-1] to ts[0], keeping the state at every ladder level."""
    ladder = [x]
    for i in range(len(ts) - 1, 0, -1):
        c, sd_b, _ = step_kernel(ts[i], ts[i - 1], kernel)
        x = x + score(x, ts[i]) * c + sd_b * noise(x)
        if i - 1 in all_levels:
            ladder.append(x)
    return torch.stack(ladder)


def half_sweep(score, samples, start_idx, ts, level_idx, used_step_sizes, time_steps, beta, gap, bwd, fwd,
               noise=torch.randn_like):
    """Local move on every level, refresh the top level, then propose swaps between alternating pairs."""
    used_step_sizes, time_steps = used_step_sizes.to(samples.dtype), time_steps.to(samples.dtype)
    samples = samples + score(samples, time_steps) * beta * used_step_sizes + (2 * used_step_sizes) ** 0.5 * noise(samples)
    samples[0] = noise(samples[0]) * ts[-1] / beta ** 0.5
    x1, x0 = samples[start_idx:-1:2], samples[start_idx + 1::2]
    idx_1, idx_0 = level_idx[start_idx:-1:2], level_idx[start_idx + 1::2]
    x1_original, x0_original = x1.clone(), x0.clone()
    w = 0
    for step in range(gap):
        t_cur = torch.tensor(ts[idx_1 - step], dtype=samples.dtype).reshape(-1, 1, 1)
        t_next = torch.tensor(ts[idx_1 - 1 - step], dtype=samples.dtype).reshape(-1, 1, 1)
        x1, dw = bwd(score, x1, t_cur, t_next, beta)
        w = w + dw
    for step in range(gap):
        t_cur = torch.tensor(ts[idx_0 + step], dtype=samples.dtype).reshape(-1, 1, 1)
        t_next = torch.tensor(ts[idx_0 + 1 + step], dtype=samples.dtype).reshape(-1, 1, 1)
        x0, dw = fwd(score, x0, t_cur, t_next, beta)
        w = w + dw
    mask = (torch.rand_like(w).log() < w)[..., None]
    samples[start_idx:-1:2] = torch.where(mask, x0, x1_original)
    samples[start_idx + 1::2] = torch.where(mask, x1, x0_original)
    return samples


def n_half_sweeps(n_samples, n_ladders, thin):
    return math.ceil(n_samples / n_ladders) * thin


def nfe(ts, gap, n_samples, n_ladders=1, thin=1):
    """Score evaluations per output sample."""
    L = len(levels(ts, gap)[1])
    pairs = lambda k: len(range(k % 2, L - 1, 2))
    per_ladder = (len(ts) - 1) + sum(L + pairs(k) * 2 * gap for k in range(n_half_sweeps(n_samples, n_ladders, thin)))
    return n_ladders * per_ladder / n_samples


def crepe(score, d, ts, beta, n_samples, n_ladders=1, gap=4, thin=1, log_p=None, ref_scale=1.0, kernel="em"):
    """Run n_ladders CREPE chains in parallel and keep the lowest level every thin-th half-sweep."""
    all_levels, level_idx, used_step_sizes, time_steps = levels(ts, gap)
    if log_p is None:
        bwd = lambda s, *a: rne_bwd(s, *a, ref_scale=ref_scale, kernel=kernel)
        fwd = lambda s, *a: rne_fwd(s, *a, ref_scale=ref_scale, kernel=kernel)
    else:
        bwd = lambda s, *a: exact_bwd(s, log_p, *a, kernel=kernel)
        fwd = lambda s, *a: exact_fwd(s, log_p, *a, kernel=kernel)

    samples = initial_ladder(score, torch.randn(n_ladders, d) * ts[-1] / beta ** 0.5, ts, all_levels, kernel=kernel)
    out = []
    for k in range(n_half_sweeps(n_samples, n_ladders, thin)):
        samples = half_sweep(score, samples, k % 2, ts, level_idx, used_step_sizes, time_steps, beta, gap, bwd, fwd)
        if (k + 1) % thin == 0:
            out.append(samples[-1].clone())
    return torch.cat(out)[:n_samples]
