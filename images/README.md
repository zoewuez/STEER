# Images: FLUX.1-dev and Stable Diffusion 3

Text-to-image sampling on COCO prompts. STEER runs inside the **unmodified** `diffusers` pipeline: the only
change is the scheduler, `SteerSDEScheduler`, which replaces the Euler ODE step with a DDPM ancestral step
and calls a hook on the latents and velocity just before it. Nothing in the library is patched.

## Setup

```bash
pip install torch diffusers transformers accelerate sentencepiece protobuf clean-fid pandas
huggingface-cli login            # FLUX.1-dev is a gated repo
```

Put a CSV of COCO prompts at `data/coco10k.csv` with columns `file_name,text`, and the matching COCO
val2014 images at `data/coco_val2014/` (the FID/CLIP reference). Paths live in `hparams.py`.

## Run

```bash
python generate.py --model flux --method steer --lam 0.95 --seed 0 --n 10000 --out runs/steer_lam0p95_s0
python generate.py --model flux --method tsr   --lam 0.95 --seed 0 --n 10000 --out runs/tsr_lam0p95_s0
python evaluate.py --images runs/steer_lam0p95_s0 --n 10000
```

`generate.py` skips images that already exist, so it can be resumed or run as several array jobs over
disjoint `--start` ranges. One GPU with ~40 GB is enough at 1024x1024.

## Budget

Every method spends `M * STEPS = 4 * 29 = 116` score evaluations per image:

| method | chains | steps each |
| --- | --- | --- |
| STEER | 4 replicas, ladder `lam -> 2 lam + 0.5` | 29 |
| TSR | 1 | 116 |
| SMC | 4 particles at `lam` | 29 |

Images are the one domain that does not use `NFE = M * 100`: a 1024x1024 transformer step is far too
expensive for 100 steps per replica, so the schedule keeps its usual 29 steps.

The paper reports the mean over five seeds of 10,000 prompts each, at `lam = 0.90, 0.95, 1.05`.

## Files

`flux.py` — the FLUX and SD3 wrappers and the sampling call. `generate.py` — prompts to images.
`evaluate.py` — FID, KID, CLIP, precision and recall. `hparams.py` — every setting.
