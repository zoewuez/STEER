"""Best-of-N planning with CREPE / SMC / FKC candidates, matched to STEER's NFE per candidate."""
import numpy as np
import torch

from steer.baselines import crepe, crepe_nfe, fkc, rnc


class Score:
    """The planner as a score s(y, sigma) on flattened plans, optionally with verifier guidance."""

    def __init__(self, diffusion, cond, apply_conditioning, guide=None, beta=1.0):
        self.model, self.action_dim = diffusion.model, diffusion.action_dim
        self.apply_conditioning = apply_conditioning
        self.shape = (diffusion.horizon, diffusion.transition_dim)
        self.d = self.shape[0] * self.shape[1]
        self.cond = {k: v[:1] for k, v in cond.items()}
        self.ab = diffusion.alphas_cumprod.float()
        self.log_sig = ((1 - self.ab) / self.ab).sqrt().log()
        self.T = len(self.ab)
        self.nfe = 0
        self.guide, self.beta = guide, beta

    def condition(self, x):
        return self.apply_conditioning(x, {k: v.expand(len(x), -1) for k, v in self.cond.items()}, self.action_dim)

    def index_of(self, sig):
        ls = sig.log().contiguous()
        i = torch.searchsorted(self.log_sig, ls).clamp(1, self.T - 1)
        w = ((ls - self.log_sig[i - 1]) / (self.log_sig[i] - self.log_sig[i - 1])).clamp(0, 1)
        return i - 1 + w

    def alpha_bar_at(self, k):
        lo = k.floor().long().clamp(0, self.T - 2)
        w = k - lo
        ab = 1 / (1 + (2 * (self.log_sig[lo] * (1 - w) + self.log_sig[lo + 1] * w)).exp())
        ab = torch.where(w == 0, self.ab[lo], ab)
        return torch.where(w == 1, self.ab[lo + 1], ab)

    def sigmas(self, n, rho=7.0, sig_max=80.0):
        """n VE noise levels, ascending, on the EDM grid."""
        lo, hi = self.log_sig[0].exp().item(), min(sig_max, self.log_sig[-1].exp().item())
        i = np.linspace(0, 1, n)
        return (lo ** (1 / rho) + i * (hi ** (1 / rho) - lo ** (1 / rho))) ** rho

    def __call__(self, y, t, guided=True):
        shp = y.shape
        sig = torch.as_tensor(t, device=y.device, dtype=torch.float32).expand(*shp[:-1], 1).reshape(-1)
        k = self.index_of(sig)
        ab = self.alpha_bar_at(k)
        guided = guided and self.guide is not None
        with torch.set_grad_enabled(guided):
            yf = y.reshape(-1, self.d).float().detach().requires_grad_(guided)
            x = self.condition((ab.sqrt()[:, None] * yf).view(-1, *self.shape))
            self.nfe += len(x)
            x0 = self.condition(self.model(x, None, k).clamp(-1, 1))
            s = (x0.detach().reshape(-1, self.d) - yf.detach()) / sig[:, None] ** 2
            if guided:
                log_p, edges, a_rho, a_mu = self.guide
                g_y, g_x0 = torch.autograd.grad(log_p(x0).sum(), (yf, x0))
                i = (torch.searchsorted(edges, sig.contiguous()) - 1).clamp(0, len(a_rho) - 1)
                G = a_rho[i, None] / ab[:, None] * g_y + a_mu[i, None] * g_x0.reshape(-1, self.d)
                s = s + G / self.beta
        return s.detach().to(y.dtype).reshape(shp)


def crepe_settings(score, nfe):
    """CREPE grid size, gap and half-sweeps spending the most of nfe score calls per sample."""
    best = None
    for L in range(5, nfe + 2):
        for gap in range(2, 9):
            if (L - 1) % gap:
                continue
            ts = score.sigmas(L)
            for thin in range(1, nfe):
                v = crepe_nfe(ts, gap, 1, 1, thin)
                if v > nfe:
                    break
                if best is None or (v, L) > (best[0], best[1]):
                    best = (v, L, gap, thin)
    if best is None:
        raise ValueError(f'no CREPE ladder fits in {nfe} NFE')
    return dict(zip(('nfe', 'L', 'gap', 'thin'), best))


def candidates(score, method, N, nfe, lam_start, seed):
    """N candidate plans (N, d), nfe score calls each.

    The samplers spend nfe - 1 calls and the last is a Tweedie denoise at the lowest level, so no leftover
    noise reaches the plan.
    """
    d, dev = score.d, score.ab.device
    beta = 1.0 / lam_start
    with torch.device(dev):
        torch.manual_seed(seed)
        if method == 'crepe':
            c = crepe_settings(score, nfe - 1)
            ts = score.sigmas(c['L'])
            y = crepe(score, d, ts, beta, N, N, c['gap'], c['thin'], kernel='posterior')
        elif method in ('smc', 'fkc'):
            ts = score.sigmas(nfe)
            if method == 'smc':
                y = rnc(score, d, N, ts, beta, 1, kernel='posterior')[0]
            else:
                y = fkc(score, d, N, ts, beta, 1, kernel='posterior', return_all=True)[0]
        else:
            raise ValueError(method)
        return y + float(ts[0]) ** 2 * score(y, float(ts[0]), guided=False)
