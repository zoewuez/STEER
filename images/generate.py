"""Generate COCO-prompt images with STEER / TSR / SMC at matched NFE.

  python generate.py --model flux --method steer --lam 0.95 --seed 0 --n 10000 --out images/flux_lam0p95

Every method spends M * STEPS score evaluations per image: STEER runs M replicas of STEPS steps, TSR one
chain of M * STEPS steps, SMC M particles of STEPS steps.
"""
import argparse
import json
import os

import pandas as pd
import torch

import hparams as hp
from flux import MODELS


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', default='flux', choices=list(MODELS))
    ap.add_argument('--method', default='steer', choices=hp.METHODS)
    ap.add_argument('--lam', type=float, default=hp.LAM)
    ap.add_argument('--m', type=int, default=hp.M)
    ap.add_argument('--steps', type=int, default=hp.STEPS)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--n', type=int, default=hp.N_PROMPTS)
    ap.add_argument('--prompts', default=hp.PROMPTS)
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    df = pd.read_csv(a.prompts).iloc[:a.n]
    model = MODELS[a.model](device=a.device)
    json.dump(dict(model=a.model, method=a.method, lam=a.lam, M=a.m, steps=a.steps, nfe=a.m * a.steps,
                   seed=a.seed, size=hp.SIZE), open(os.path.join(a.out, 'config.json'), 'w'), indent=1)

    for i in range(a.start, len(df)):
        path = os.path.join(a.out, str(df.file_name.iloc[i]).replace('.jpg', '.png'))
        if os.path.exists(path):
            continue
        lat = model.sample(df.text.iloc[i], a.method, a.lam, a.m, a.steps, a.seed)
        model.decode(lat).save(path)
        if i % 100 == 0:
            print(f'{i + 1}/{len(df)} images, {model.nfe} NFE', flush=True)
            torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
