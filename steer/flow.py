"""STEER and SMC inside a stock diffusers flow-matching pipeline (FLUX.1-dev, SD3).

The pipeline is unmodified: `SteerSDEScheduler` replaces the Euler ODE step with a DDPM ancestral step and
calls a hook on (latents, velocity) just before it, which is the one place that sees both. Requires
`diffusers`; nothing else in the library is touched.
"""
import math

import torch
from diffusers.schedulers.scheduling_flow_match_euler_discrete import (FlowMatchEulerDiscreteScheduler,
                                                                       FlowMatchEulerDiscreteSchedulerOutput)

from .acceptance import lambda_ladder, score_scale
from .baselines import resample, rnc_log_weight
from .energy import initial_log_p, log_p_increment


def initial_noise(seed, n_replicas, batch, shape, device):
    """The initial noise STEER draws for this seed, (n_replicas, batch, *shape)."""
    with torch.device(device):
        gen = torch.Generator(device=device).manual_seed(seed)
        return torch.randn(n_replicas, batch, int(torch.tensor(shape).prod()), generator=gen).view(n_replicas, batch, *shape)


class FlowSteer:
    """STEER (M > 1) or TSR (M = 1) on each step's latents and velocity.

    Flow coordinates x_s = (1 - s) x_0 + s eps, velocity v = eps - x_0; tempering scales the noise prediction
    by score_scale, and swaps use the path energy in VE coordinates y = x / (1 - s), sigma = s / (1 - s).
    Latents hold n_replicas * batch rows, replica-major. Use with a stochastic step: the secant divergence
    needs the step's injected noise as its probe. The tally starts below s_max, since every replica's
    tempering factor is 1 at s = 1 and the fixed-noise-prediction assumption breaks there.
    """

    def __init__(self, lam_start, lam_end, n_replicas, spacing, batch, seed, device, accept_log=None, s_max=1 - 1e-3):
        self.lams = lambda_ladder(lam_start, lam_end, n_replicas, spacing, device=device, dtype=torch.float64)
        self.M, self.B, self.s_max, self.accept_log = n_replicas, batch, s_max, accept_log
        self.gen = torch.Generator(device=device).manual_seed(seed)
        self.origin = torch.arange(n_replicas, device=device)[:, None].expand(n_replicas, batch).clone()
        self.log_p = self.prev = None

    def __call__(self, latents, v, s):
        M, B, s = self.M, self.B, float(s)
        x, vf = latents.double().view(M, B, -1), v.double().view(M, B, -1)
        eps = x + (1 - s) * vf
        if M > 1 and s < self.s_max:
            sig = s / (1 - s)
            y, score = x / (1 - s), -eps / sig
            self.log_p = initial_log_p(y, score) if self.prev is None else self.log_p + log_p_increment(self.prev, y, score, sig)
            c = score_scale(1 / (1 + sig ** 2), self.lams)
            for j in range(M - 1):
                d_log_p = self.log_p[j + 1] - self.log_p[j]
                if self.accept_log is not None:
                    self.accept_log.append((s, j, ((c[j] - c[j + 1]) * d_log_p).clamp(max=0).exp().mean().item()))
                accept = torch.rand(B, generator=self.gen, device=x.device).log() < (c[j] - c[j + 1]) * d_log_p
                for t in (x, vf, eps, y, score, self.origin[..., None], self.log_p[..., None]):
                    a = accept.view(B, *[1] * (t.dim() - 2))
                    t[j], t[j + 1] = torch.where(a, t[j + 1], t[j]), torch.where(a, t[j], t[j + 1])
            self.prev = (y, score, sig)
        abar = (1 - s) ** 2 / ((1 - s) ** 2 + s ** 2)
        factor = (1 - s) * (1 - self.lams) / (((1 - s) ** 2 + s ** 2) * (abar * self.lams + 1 - abar))
        v_t = vf + factor.view(M, 1, 1) * eps
        return x.view_as(latents).to(latents.dtype), v_t.view_as(v).to(v.dtype)


class FlowSMC:
    """SMC (RNC) in the same loop and step as FlowSteer, at n_particles rows and temperature lam.

    Adds the log-weight of the step just taken, resamples, and tempers the velocity so the step's noise
    prediction is beta * eps with beta = 1 / lam. Start the particles from noise / sqrt(beta).
    """

    def __init__(self, lam, n_particles, n_steps, seed, device, batch=1, s_max=1 - 1e-3):
        self.beta, self.N, self.B, self.n_steps, self.s_max = 1 / lam, n_particles, batch, n_steps, s_max
        self.gen = torch.Generator(device=device).manual_seed(seed)
        self.logw = torch.zeros(batch, n_particles, dtype=torch.float64, device=device)
        self.prev, self.k = None, 0

    def __call__(self, latents, v, s):
        N, B, sc = self.N, self.B, min(float(s), self.s_max)
        x, vf = latents.double().view(N, B, -1), v.double().view(N, B, -1)
        sig = sc / (1 - sc)
        eps = x + (1 - sc) * vf
        y, score = x / (1 - sc), -eps / sig
        if self.prev is not None:
            ya, sa, siga = self.prev
            t, tn = (torch.tensor(val, dtype=torch.float64, device=x.device) for val in (siga, sig))
            self.logw = self.logw + rnc_log_weight(ya, sa, y, t, tn, self.beta, kernel="posterior").T
            idx = torch.arange(N, device=x.device, dtype=torch.float64).expand(B, N)[..., None]
            idx, self.logw = resample(idx, self.logw, force=self.k == self.n_steps - 1, generator=self.gen)
            idx = idx[..., 0].long().T
            pick_ = lambda t_: t_.gather(0, idx[..., None].expand_as(t_))
            x, vf, eps, y, score = pick_(x), pick_(vf), pick_(eps), pick_(y), pick_(score)
        self.prev, self.k = (y, score, sig), self.k + 1
        v_t = vf + (self.beta - 1) / (1 - sc) * eps
        return x.view_as(latents).to(latents.dtype), v_t.view_as(v).to(v.dtype)


class FlowMatchDDPMScheduler(FlowMatchEulerDiscreteScheduler):
    """FlowMatchEuler's timesteps with a stochastic DDPM ancestral step in place of the Euler ODE step.

    Keeps the noise-level marginals and injects the per-step noise the secant path energy uses as its probe.
    Set `generator` for seeded noise.
    """

    generator = None
    t_max = 1 - 1e-3
    posterior_var = True

    def step(self, model_output, timestep, sample, *args, return_dict=True, **kwargs):
        if self.step_index is None:
            self._init_step_index(timestep)
        t = min(float(self.sigmas[self.step_index]), self.t_max)
        tn = min(float(self.sigmas[self.step_index + 1]), self.t_max)
        x, v = sample.double(), model_output.double()
        norm = lambda s: math.sqrt((1 - s) ** 2 + s ** 2)
        ab, ab_n = ((1 - s) ** 2 / norm(s) ** 2 for s in (t, tn))
        alpha = ab / ab_n
        beta = 1 - alpha
        eps = x + (1 - t) * v
        xd = x / norm(t)
        xd = (xd - beta / math.sqrt(1 - ab) * eps) / math.sqrt(alpha)
        if tn > 0:
            var = beta * (1 - ab_n) / (1 - ab) if self.posterior_var else beta
            xd = xd + math.sqrt(var) * torch.randn(x.shape, generator=self.generator, device=x.device, dtype=x.dtype)
        prev = (xd * norm(tn)).to(model_output.dtype)
        self._step_index += 1
        return FlowMatchEulerDiscreteSchedulerOutput(prev_sample=prev) if return_dict else (prev,)


class SteerSDEScheduler(FlowMatchDDPMScheduler):
    """FlowMatchDDPMScheduler with a hook (FlowSteer or FlowSMC) applied before each step."""

    hook = None

    def step(self, model_output, timestep, sample, *args, **kwargs):
        if self.step_index is None:
            self._init_step_index(timestep)
        if self.hook is not None:
            sample, model_output = self.hook(sample, model_output, float(self.sigmas[self.step_index]))
        return super().step(model_output, timestep, sample, *args, **kwargs)
