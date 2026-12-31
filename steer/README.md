# `steer` — the method

STEER runs `M` diffusion chains at temperatures `lam_1 < ... < lam_M`, tempers each chain's score, and lets
neighbouring chains swap states under an energy-based acceptance rule. The chain at `lam_1` is the one
reported; the hotter chains explore and hand their discoveries down the ladder.

## Layout

| file | contents |
| --- | --- |
| `sampler.py` | `steer(...)`: the replica-exchange sampler on a DDPM/VP schedule |
| `energy.py` | the path energy used by swaps (`initial_log_p`, `log_p_increment`, `path_integral`) |
| `acceptance.py` | the ladder (`lambda_ladder`), the tempering factor (`score_scale`), the defaults |
| `flow.py` | the same method inside a stock `diffusers` flow-matching pipeline (FLUX.1-dev, SD3) |
| `baselines/` | CREPE, SMC (RNC) and FKC, matched to STEER's budget |

## Using it

```python
from steer import lambda_ladder, steer

lams = lambda_ladder(lam1=0.8, lam_end=2.1, n_replicas=4, spacing="linear")
x = steer(score, None, d, lams, n_chains=16, T=100)   # 4 x 100 = 400 score evaluations per sample
```

`score(y, sigma)` is the model's score in VE coordinates `y = x / sqrt(alpha_bar)`; pass the schedule's
`alpha_bars` to use a model's own grid. `steer` returns the coldest replica, or every replica with
`return_all=True`.

## Two things worth knowing

**Swaps are free.** The acceptance ratio needs `log p` differences, and each replica accumulates its own
estimate from the score the denoising step has already computed: a trapezoid along the step, then the
change of noise level through the heat equation, whose divergence term is a secant from the same two
scores. No extra score evaluations, no backpropagation, no exact divergence. So `M` replicas of `T` steps
cost `M * T` evaluations — exactly what one chain of `M * T` steps costs, which is how every comparison in
the paper is matched.

**The energy needs the step's noise.** The secant divergence uses the step's injected noise as its random
probe direction, so STEER wants a stochastic step. With a deterministic (ODE) step it only probes the flow
direction and the estimate degrades — hence `SteerSDEScheduler` in `flow.py`.

## Defaults

`M = 4` replicas and `lam_M = 2 * lam_1 + 0.5`, with the budget `NFE = M * 100` (images keep their own
29-step schedule, so `NFE = M * 29`). Performance is flat around the best `lam_M`, so the ladder does not
need tuning; see the appendix of the paper for the ablation these come from.
