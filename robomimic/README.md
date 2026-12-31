# Robomimic: diffusion policies, no verifier

STEER applied directly during policy sampling on Robomimic's Can, Square and Tool Hang. There is no
verifier, no reward model and no post-hoc filtering: the policy executes whatever the sampler returns, so
any gain is attributable to the sampling itself.

## Setup

```bash
git clone https://github.com/ARISE-Initiative/robomimic && pip install -e robomimic
pip install robosuite torch
```

Train a diffusion policy as robomimic documents (`robomimic/scripts/train.py` with the DDPM config); the
paper subsamples the demonstrations, keeping 10% for Can and 75% for Square and Tool Hang.

## Install the sampler

Copy `samplers.py` and `hparams.py` into `robomimic/robomimic/algo/`, then add two hooks to
`robomimic/algo/diffusion_policy.py`:

```python
from robomimic.algo.samplers import Sampler, sample, settings

def set_sampling(self, method="baseline", lam_start=1.0, nfe=None, K=4, seed=None, M=None):
    T = self.noise_scheduler.config.num_train_timesteps
    assert self.algo_config.ddpm.enabled and self.algo_config.ddpm.num_inference_timesteps == T
    sampler = Sampler(None, self.noise_scheduler.alphas_cumprod.to(self.device), None, gap=K, seed=seed)
    ...                       # see hparams.py for the defaults
    self.sampling = dict(method=method, lam_start=lam_start, lam_end=lam_end, M=M,
                         sampler=sampler, n=settings(sampler, nfe, M))
```

and, where the policy draws an action chunk, replace the DDPM loop with:

```python
s = self.sampling["sampler"]
s.model = lambda x, t: net(sample=x, timestep=t, global_cond=obs_cond.expand(x.shape[0], -1))
s.shape, s.d = shape, shape[0] * shape[1]
x = sample(s, cfg["method"], cfg["lam_start"], cfg["lam_end"], cfg["M"], cfg["n"])
```

`Sampler` wraps the policy's noise-prediction net as a score and interpolates between trained timesteps,
so a method may take any number of steps on the trained schedule.

## Budget

`NFE = 400` score evaluations per action chunk for every method: STEER 4 replicas x 100 steps on the
ladder `0.8 -> 2.1`, TSR one chain of 400 steps. CREPE, SMC and FKC cannot land on 400 exactly — they get
the largest setting that fits — so each run records the NFE it actually spent. The paper reports 50
rollouts per task over five seeds.

## Files

`samplers.py` — `Sampler` and `sample` for all six methods. `hparams.py` — every setting, including the
rows of the reported table.
