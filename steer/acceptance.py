"""Temperature ladders and the tempering factor."""
import math

import torch

DEFAULT_M = 4
DEFAULT_STEPS = 100


def default_lam_end(lam1):
    """Hottest temperature of a ladder starting at lam1."""
    return 0.5 + 2 * lam1


def default_nfe(M=DEFAULT_M, steps=DEFAULT_STEPS):
    """Score evaluations per sample: swaps reuse each step's score."""
    return M * steps


def default_replicas(nfe, steps=DEFAULT_STEPS):
    return max(1, nfe // steps)


def score_scale(alpha, lam):
    """Factor on the noise prediction at alpha_bar = alpha for a replica at temperature lam."""
    return 1.0 / (alpha * lam + (1.0 - alpha))


def lambda_ladder(lam_start, lam_end, n_replicas, spacing="linear", device=None, dtype=None):
    dtype = dtype or torch.get_default_dtype()
    if n_replicas == 1:
        return torch.tensor([lam_start], device=device, dtype=dtype)
    if spacing == "linear":
        return torch.linspace(lam_start, lam_end, n_replicas, device=device, dtype=dtype)
    return torch.logspace(math.log10(lam_start), math.log10(lam_end), n_replicas, device=device, dtype=dtype)
