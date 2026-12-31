# Proteins: FoldingDiff backbone generation

Unconditional protein-backbone generation with FoldingDiff's backbone-angle DDPM. The state is periodic
(bond and torsion angles), so each step is wrapped to `[-pi, pi)` as FoldingDiff's own sampler does, and
the path energy integrates the step's continuous displacement before wrapping.

## Setup

```bash
git clone https://github.com/microsoft/foldingdiff && pip install -e foldingdiff
pip install torch huggingface_hub pandas
```

The checkpoint (`wukevin/foldingdiff_cath`) is pulled from the Hub on first use. For the designability and
ProtFID numbers you also need ProteinMPNN and OmegaFold, as FoldingDiff's own evaluation scripts do.

## Run

```bash
python run.py --method steer --lam1 0.5 --seed 0 --out runs/steer_l0p5_s0
python run.py --method tsr   --lam1 0.5 --seed 0 --out runs/tsr_l0p5_s0
```

Each run writes `sampled_pdb/*.pdb` and `records.json` (the NFE each backbone actually spent). `--lengths`
sets the backbone lengths; the default is the 15 lengths from 50 to 127 in `hparams.py`. The paper
aggregates 780 structures over `lam1` in `{0.5, 0.6, 0.7, 0.8, 0.9}` and five seeds.

## Budget

`NFE = M * 100 = 400` score evaluations per backbone: STEER takes 4 replicas of 100 steps on the ladder
`lam1 -> 2 lam1 + 0.5`, TSR one chain of 400 steps.

## Evaluation

Designability is the fraction of backbones whose designed sequence folds back to the same structure
(ProteinMPNN then OmegaFold, scTM > 0.5), and ProtFID measures distributional fidelity, which penalises
poor diversity. Both come from FoldingDiff's and ProtFID's own tooling and are not reimplemented here.

## Files

`sampling.py` — the model, its score, and `sample`. `run.py` — the sweep. `hparams.py` — every setting.
