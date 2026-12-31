"""Path energy: each replica carries an estimate of log p down its own trajectory.

Only the score evaluations the denoising step already makes are used, so swaps are free in NFE.
"""
import torch


def initial_log_p(y, s):
    """log p of each replica relative to replica 0 at the first level: trapezoid of the score across the ladder."""
    seg = (0.5 * (s[:-1] + s[1:]) * (y[1:] - y[:-1])).sum(-1)
    return torch.cat([torch.zeros_like(seg[:1]), seg.cumsum(0)])


def log_p_increment(prev, y, s, sig):
    """log p_b(y_b) - log p_a(y_a) for one step from (y_a, sig_a) to (y_b, sig_b).

    Split at the corner (y_b, sig_a): a trapezoid of the score along y_a -> y_b at a fixed level, then the
    level change at a fixed point through the heat equation d log p / d sig^2 = (div s + |s|^2) / 2.
    The noise prediction eps = -sig s is held fixed between the two levels, so s(y_b, sig_a) = s_b sig_b / sig_a
    and the divergence is a secant from the same two scores, probed by the step's own injected noise.
    prev = (y_a, s_a, sig_a).
    """
    ya, sa, siga = prev
    r = sig / siga
    s_ab = s * r
    dy = y - ya
    div_a = y.shape[-1] * ((s_ab - sa) * dy).sum(-1) / (dy ** 2).sum(-1).clamp_min(1e-30)
    div_b = div_a / r
    va, vb = siga ** 2, sig ** 2
    rate = lambda s_, div: 0.5 * (div + (s_ ** 2).sum(-1))
    move = (0.5 * (sa + s_ab) * dy).sum(-1)
    level = -0.5 * (rate(s_ab, div_a) * va + rate(s, div_b) * vb) * torch.log(torch.as_tensor(va / vb))
    return move + level


def path_integral(x_lo, x_hi, s_lo=None, s_hi=None, score_fn=None, n_interior=0):
    """log p(x_hi) - log p(x_lo) by the trapezoidal rule along the segment between them."""
    dx = x_hi - x_lo
    s_lo = score_fn(x_lo) if s_lo is None else s_lo
    s_hi = score_fn(x_hi) if s_hi is None else s_hi
    total = 0.5 * (s_lo + s_hi)
    if n_interior:
        u = torch.arange(1, n_interior + 1, dtype=dx.dtype, device=dx.device).view(-1, *[1] * dx.dim()) / (n_interior + 1)
        total = total + score_fn(x_lo + u * dx).sum(dim=0)
    return (total * dx).sum(dim=-1) / (n_interior + 1)
