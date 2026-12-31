# PointMaze: planning with a verifier

Long-horizon planning on OGBench's `pointmaze-giant-navigate-v0` with a Diffuser-style temporal U-Net.
Unlike Robomimic, this setting has a verifier: it guides sampling (TFG) and picks the best of the `N`
candidate plans. STEER's `N` replicas are the candidates, so it composes with best-of-`N` rather than
replacing it.

## Setup

```bash
git clone https://github.com/seohongpark/ogbench && pip install -e ogbench
pip install torch gymnasium mujoco
```

You also need a Diffuser-style planner trained on the dataset (horizon 400, 256 diffusion steps,
`x_0`-parameterised) and the TFG search code the baselines use.

## Install the sampler

`tempering.py` holds STEER and TSR as a hook on the guided DDIM loop. Build it once per plan and call it
on each step's latents and `x_0` prediction, before the DDIM update:

```python
from tempering import Tempering

temper = Tempering(lam_start, lam_end, M=N, swap=True, device=device)
...
x0 = temper(x, x0, alpha_bar)     # swaps the replicas, then tempers each one's x0
```

`swap=False` is the ablation: the same ladder without exchange. `samplers.py` provides the CREPE / SMC /
FKC candidates at the same NFE per candidate, through the same planner score.

## Budget

32 score evaluations per candidate plan, at `N` in `{2, 4, 8, 16}` candidates, 40 rollouts per seed over
five seeds. Every method sees the same verifier and the same budget; the BFS tree-search baseline is run
from the same planner.

## Note on the swap energy

The planner is guided, so the state does not follow the model's own score alone and a per-trajectory
energy tally drifts. The default here is therefore the segment energy — a trapezoid between the two
replicas' current states — which depends only on where the two chains are now. `energy='trajectory'`
selects the tally used elsewhere.

## Files

`tempering.py` — STEER / TSR in the guided loop. `samplers.py` — the planner as a score, plus the
population baselines. `hparams.py` — every setting.
