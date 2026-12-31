# Toy: 40-mode Gaussian mixture

A 2-D mixture of 40 equally weighted, equal-variance Gaussians (FAB's GMM). Every mode carries the same
mass, so any unevenness in the samples comes from the sampler and not from the target. We sample
`p^(1/lam)` at `lam = 1/3` and compare against exact samples of the tempered mixture.

## Run

```bash
pip install torch numpy scipy pot
python run.py --score learned --out results/learned.json      # trains the denoiser on first use
python run.py --score exact   --out results/exact.json        # the mixture's own score
```

Both write one JSON row per (method, budget, seed). `--budgets` sets the NFE per sample; at each budget
STEER takes `M = NFE / 100` replicas of 100 steps, TSR one chain of `NFE` steps, and CREPE / SMC / FKC the
settings in `hparams.py`, so every method spends the same compute.

Useful flags: `--methods STEER TSR`, `--seeds 1 50`, `--n 50000` (samples per run, 50,000 in the paper),
`--exact-energy` (swap on the mixture's known energy instead of the path estimate — the diagnostic that
isolates the estimator's error), `--no-w2` (skip W2, which needs POT).

## Metrics

| metric | what it measures |
| --- | --- |
| `distance_tvd` | TV between the distributions of the distance between random pairs of samples |
| `mode_tvd` | TV between the per-mode masses and the true ones: mode-weight preservation |
| `w2` | exact W2 against exact tempered samples, over 5,000-point subsets |

## Files

`gmm.py` — the target, its exact tempered samples, and the small denoiser.
`metrics.py` — the three metrics. `hparams.py` — every setting. `run.py` — the sweep.

The toy's ladder grows with the budget (`lam_M = lam_1 * M / 2 + 0.5`) because here a larger budget buys
replicas; it agrees with the shared rule `2 * lam_1 + 0.5` at `M = 4`, the reported budget.
