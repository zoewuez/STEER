# STEER: Diverse Low-Temperature Diffusion Sampling through Replica Exchange

Reference implementation of **STEER** (Score Tempering with Exchange between Exploratory Replicas), a
training- and verifier-free inference-time sampler for diffusion models.

Low-temperature (sharpened) sampling raises fidelity but searches only around the current state, so it
collapses modes. STEER runs several chains at different temperatures in parallel and lets neighbouring
chains swap states under an energy-based acceptance rule, so a configuration discovered by a hot,
exploratory chain can be handed down to the cold chain that is reported. Sharper samples, without the
loss of diversity.

The swap energy is estimated from the score evaluations the denoising steps already make, so `M` replicas
of `T` steps cost exactly what one chain of `M * T` steps costs. Every comparison here is matched that way.

## Layout

| folder | what it is |
| --- | --- |
| [`steer/`](steer) | the method: the sampler, the path energy, the ladder, and the CREPE / SMC / FKC baselines |
| [`toy/`](toy) | 40-mode Gaussian mixture: mode-weight preservation against exact tempered samples |
| [`images/`](images) | FLUX.1-dev and SD3 on COCO prompts: the FID–CLIP frontier |
| [`proteins/`](proteins) | FoldingDiff backbones: designability against ProtFID |
| [`pointmaze/`](pointmaze) | PointMaze planning, with a verifier |
| [`robomimic/`](robomimic) | Robomimic diffusion policies, without a verifier |

Each folder has its own README with setup and commands, and an `hparams.py` holding every number that
experiment depends on.

## Install

```bash
pip install -e .            # the steer package and its torch/numpy dependency
```

Each experiment adds its own requirements (`diffusers` for images, `foldingdiff` for proteins, `robomimic`
and `ogbench` for control). The toy experiment needs nothing else and runs on a CPU, so it is the quickest
way to see the method work:

```bash
cd toy && python run.py --score exact --methods STEER TSR --budgets 400 --seeds 1 --n 5000
```

## The method in brief

Chains run at temperatures `lam_1 < ... < lam_M`, each tempered by scaling its noise prediction by
`1 / (alpha_bar * lam + 1 - alpha_bar)`. At every step, adjacent chains propose a swap, accepted with
probability `min(1, exp((c_i - c_j) * (log p_j - log p_i)))`. Each chain accumulates its own `log p`
estimate down its trajectory: a trapezoid of the score along the step, then the change of noise level
through the heat equation, whose divergence term is a secant from the same two scores, probed by the
step's own injected noise. No extra score evaluations, no backpropagation, no exact divergence.

Defaults are `M = 4` and `lam_M = 2 * lam_1 + 0.5`; performance is flat around the best `lam_M`, so the
ladder does not need tuning.

## Experiments to results

| result | where |
| --- | --- |
| mode coverage, distance TVD, W2 at matched NFE | `toy/run.py` |
| FID–CLIP frontier, precision/recall | `images/generate.py`, `images/evaluate.py` |
| designability against ProtFID | `proteins/run.py` + FoldingDiff's evaluation |
| planning success with a verifier | `pointmaze/` |
| policy success without a verifier | `robomimic/` |

The three control and protein folders integrate with large upstream codebases (robomimic, OGBench /
Diffuser, FoldingDiff). Rather than vendor those repositories, each folder holds the files STEER adds and
its README says where they go.

## Citation

```bibtex
@inproceedings{steer,
  title     = {Diverse Low-Temperature Diffusion Sampling through Replica Exchange},
  author    = {Wu, Zoe and Balim, Haldun and Du, Yilun},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```
