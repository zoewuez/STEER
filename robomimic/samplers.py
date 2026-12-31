"""STEER and the baselines on a Robomimic diffusion policy, at matched NFE per action chunk.

Drop this file into robomimic/robomimic/algo/ and call `sample` where the policy draws an action chunk.
"""
import math

import torch

import hparams as hp
from steer import lambda_ladder, steer
from steer import nfe as steer_nfe
from steer.baselines import crepe, crepe_nfe, fkc, smc

METHODS = hp.METHODS


class Sampler:
    """The policy's noise-prediction net as a score s(y, sigma), y = x / sqrt(alpha_bar).

    Levels between trained timesteps use a fractional timestep index, linear in log sigma.
    """

    def __init__(self, model, alphas_cumprod, shape, gap=hp.CREPE_GAP, seed=None):
        self.model, self.shape = model, shape
        self.d = math.prod(shape) if shape else None
        self.ab = alphas_cumprod
        self.sig = ((1 - self.ab) / self.ab).sqrt()
        self.log_sig = self.sig.log()
        self.T = len(self.ab)
        top = (self.T - 2) // gap * gap
        self.ts = self.sig[:top + 1].double().cpu().numpy()
        self.gap = gap
        self.seed = seed if seed is not None else int(torch.randint(2 ** 31, ()).item())
        self.calls = 0
        self.nfe = 0

    def index_of(self, sig):
        ls = sig.log().contiguous()
        i = torch.searchsorted(self.log_sig, ls).clamp(1, self.T - 1)
        w = ((ls - self.log_sig[i - 1]) / (self.log_sig[i] - self.log_sig[i - 1])).clamp(0, 1)
        return i - 1 + w

    def alpha_bar_at(self, k):
        lo = k.floor().long().clamp(0, self.T - 2)
        w = k - lo
        sig = (self.log_sig[lo] * (1 - w) + self.log_sig[lo + 1] * w).exp()
        ab = 1 / (1 + sig ** 2)
        ab = torch.where(w == 0, self.ab[lo], ab)
        return torch.where(w == 1, self.ab[lo + 1], ab)

    def score(self, y, t):
        t = torch.as_tensor(t, device=y.device, dtype=self.sig.dtype)
        tt = t.expand(*y.shape[:-1], 1).reshape(-1)
        k = self.index_of(tt)
        x = self.alpha_bar_at(k).sqrt()[:, None] * y.reshape(-1, self.d).to(self.sig.dtype)
        self.nfe += len(x)
        eps = self.model(x.view(-1, *self.shape), k).reshape(-1, self.d)
        return (-eps / tt[:, None]).to(y.dtype).reshape(y.shape)

    def steps_for(self, nfe, M):
        """Most DDPM steps whose STEER cost with M replicas fits in nfe."""
        return max(1, nfe // steer_nfe(M, 1))

    def thin_for(self, nfe):
        return max(1, max([k for k in range(1, 1000) if crepe_nfe(self.ts, self.gap, 1, 1, k) <= nfe] or [1]))

    def steer(self, lams, steps):
        self.calls += 1
        k = torch.linspace(0, self.T - 1, steps, device=self.ab.device, dtype=self.sig.dtype)
        with torch.device(self.ab.device):
            x = steer(self.score, None, self.d, lams, 1, seed=self.seed * 100003 + self.calls,
                      alpha_bars=self.alpha_bar_at(k))
        return x.view(1, *self.shape)

    def crepe(self, beta, thin):
        with torch.device(self.ab.device):
            x = crepe(self.score, self.d, self.ts, beta, 1, 1, self.gap, thin)
        return x.to(self.ab.dtype).view(1, *self.shape)

    def smc(self, beta, N):
        with torch.device(self.ab.device):
            x = smc(self.score, self.d, N, self.ts, beta, 1)
        return x.to(self.ab.dtype).view(1, *self.shape)

    def fkc(self, beta, N):
        with torch.device(self.ab.device):
            x = fkc(self.score, self.d, N, self.ts, beta, 1)
        return x.to(self.ab.dtype).view(1, *self.shape)


def settings(sampler, nfe=hp.NFE, M=hp.M):
    """Per-method settings that spend the same budget."""
    return dict(
        steer=M, steer_steps=sampler.steps_for(nfe, M),
        tsr_steps=sampler.steps_for(nfe, 1),
        smc=max(1, nfe // (len(sampler.ts) - 1)),
        crepe_thin=sampler.thin_for(nfe), crepe_gap=sampler.gap,
    )


def sample(sampler, method, lam_start=hp.LAM1, lam_end=hp.LAM_END, M=hp.M, n=None):
    n = settings(sampler) if n is None else n
    dev = sampler.ab.device
    if method in ('baseline', 'tsr'):
        lam = 1.0 if method == 'baseline' else lam_start
        return sampler.steer(lambda_ladder(lam, lam, 1, device=dev), n['tsr_steps'])
    if method == 'steer':
        return sampler.steer(lambda_ladder(lam_start, lam_end, M, hp.SPACING, device=dev), n['steer_steps'])
    if method == 'crepe':
        return sampler.crepe(1.0 / lam_start, n['crepe_thin'])
    if method == 'smc':
        return sampler.smc(1.0 / lam_start, n['smc'])
    if method == 'fkc':
        return sampler.fkc(1.0 / lam_start, n['smc'])
    raise ValueError(method)
