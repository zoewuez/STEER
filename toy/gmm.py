"""The 40-mode Gaussian mixture, its exact tempered samples, and the small denoiser trained on it."""
import os

import numpy as np
import torch


class GMM:
    def __init__(self, w, mu, sig):
        self.w, self.mu, self.sig = torch.tensor(w), torch.tensor(mu), torch.tensor(sig)
        self.d = self.mu.shape[1]

    def log_p(self, x, t=0.0):
        var = self.sig ** 2 + t ** 2
        sq = ((x ** 2).sum(-1, keepdim=True) - 2 * x @ self.mu.T + (self.mu ** 2).sum(-1)).clamp_min(0)
        return torch.logsumexp(self.w.log() - 0.5 * sq / var - 0.5 * self.d * torch.log(2 * np.pi * var), dim=-1)

    def score(self, x, t=0.0):
        x = x.detach().requires_grad_(True)
        return torch.autograd.grad(self.log_p(x, t).sum(), x)[0]

    def log_ratio(self, y_lo, y_hi, t):
        return self.log_p(y_hi, t) - self.log_p(y_lo, t)

    def sample(self, n, t=0.0):
        k = torch.multinomial(self.w, n, replacement=True)
        return self.mu[k] + (self.sig[k, None] ** 2 + t ** 2).sqrt() * torch.randn(n, self.d)


def fab_gmm(d=2, n_mixes=40, loc_scaling=40.0, log_var_scaling=1.0, seed=0):
    """FAB's GMM (lollcat/fab-torch), built the same way so the means match."""
    torch.manual_seed(seed)
    mu = ((torch.rand((n_mixes, d), dtype=torch.float32, device='cpu') - 0.5) * 2 * loc_scaling).double()
    sig = torch.nn.functional.softplus(torch.tensor(log_var_scaling, dtype=torch.float32)).item()
    return GMM([1 / n_mixes] * n_mixes, mu.tolist(), [sig] * n_mixes)


def sample_tempered(p, n, beta, bound, n_grid=1601):
    """Exact samples of p^beta, from a fine grid over [-bound, bound]^2."""
    g = torch.linspace(-bound, bound, n_grid)
    x = torch.cartesian_prod(*[g] * p.d).reshape(-1, p.d)
    k = torch.multinomial((beta * p.log_p(x)).softmax(0), n, replacement=True)
    return x[k] + (g[1] - g[0]) * (torch.rand(n, p.d) - 0.5)


def mode_masses(x, p):
    """Fraction of samples assigned to each component."""
    sq = ((x[:, None, :] - p.mu) ** 2).sum(-1)
    var = p.sig ** 2
    logr = p.w.log() - 0.5 * sq / var - 0.5 * p.d * var.log()
    k = logr.argmax(1)
    return torch.stack([(k == j).double().mean() for j in range(len(p.w))])


class Denoiser(torch.nn.Module):
    def __init__(self, d, sd, h=256):
        super().__init__()
        self.sd = sd
        self.f = torch.nn.Sequential(
            torch.nn.Linear(d + 1, h), torch.nn.SiLU(),
            torch.nn.Linear(h, h), torch.nn.SiLU(),
            torch.nn.Linear(h, h), torch.nn.SiLU(),
            torch.nn.Linear(h, d))

    def forward(self, x, t):
        t = torch.as_tensor(t).expand(*x.shape[:-1], 1)
        c = (t ** 2 + self.sd ** 2).sqrt()
        return self.sd ** 2 / c ** 2 * x + t * self.sd / c * self.f(torch.cat([x / c, t.log() / 4], -1))


def train(p, path=None, n_steps=200000, batch=4096):
    """Train (or load) the denoiser on p."""
    if path is not None and os.path.exists(path):
        ckpt = torch.load(path, map_location=torch.get_default_device(), weights_only=False)
        net = Denoiser(p.d, ckpt['sd'])
        net.load_state_dict(ckpt['state_dict'])
        return net.requires_grad_(False)

    sd = p.sample(100000).std().item()
    net = Denoiser(p.d, sd)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, n_steps)
    for _ in range(n_steps):
        x0 = p.sample(batch)
        t = (torch.rand(batch, 1) * (np.log(80.0) - np.log(1e-3)) + np.log(1e-3)).exp()
        loss = ((t ** 2 + sd ** 2) / (t * sd) ** 2 * (net(x0 + t * torch.randn_like(x0), t) - x0) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

    if path is not None:
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        torch.save({'sd': sd, 'state_dict': net.state_dict()}, path)
    return net.requires_grad_(False)


def denoiser_score(net):
    def score(x, t):
        t = torch.as_tensor(t)
        return (net(x, t) - x) / t ** 2
    return score
