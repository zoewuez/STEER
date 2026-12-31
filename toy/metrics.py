"""Metrics against exact samples of the tempered target."""
import numpy as np
import torch

from gmm import mode_masses


def tv(a, b):
    return 0.5 * float(abs(a - b).sum())


def histogram_tv(x, ref, f, bins=100):
    """TV between histograms of f(x) and f(ref), bins from ref's range."""
    r, v = f(ref).cpu().numpy(), f(x.to(ref.device)).cpu().numpy()
    e = np.histogram_bin_edges(r, bins)
    return tv(np.histogram(r, e)[0] / len(r), np.histogram(np.clip(v, e[0], e[-1]), e)[0] / len(v))


def distance_tv(x, ref):
    """TV between the distributions of the distance between random pairs of samples."""
    return histogram_tv(x, ref, lambda y: (y - y[torch.randperm(len(y))]).norm(dim=-1))


def mode_tv(x, ref_masses, p):
    """TV between per-component masses of x and the reference."""
    return tv(mode_masses(x.to(p.mu.device), p), ref_masses)


def w2(x, ref, k=5000, seed=0):
    """Exact W2 (POT) between seeded random subsets of k points."""
    import ot
    g = torch.Generator().manual_seed(seed)
    a = x[torch.randperm(len(x), generator=g, device='cpu')[:k]].double().cpu().numpy()
    b = ref[torch.randperm(len(ref), generator=g, device='cpu')[:k]].double().cpu().numpy()
    return float(np.sqrt(ot.emd2([], [], ot.dist(a, b), numItermax=10 ** 7)))
