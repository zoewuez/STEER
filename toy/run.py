"""STEER vs TSR / CREPE / SMC / FKC on the 40-mode Gaussian mixture, at matched NFE.

  python run.py --score learned --out results/learned.json

Writes one JSON row per (method, budget, seed) with distance TVD, mode TVD and W2.
"""
import argparse
import json
import os

import torch

import hparams as hp
from gmm import denoiser_score, fab_gmm, mode_masses, sample_tempered, train
from metrics import distance_tv, mode_tv, w2
from steer import lambda_ladder, steer
from steer.baselines import crepe, crepe_nfe, edm_grid, fkc, smc

HERE = os.path.dirname(os.path.abspath(__file__))


def alpha_bars(T):
    return 1 / (1 + torch.as_tensor(edm_grid(T)) ** 2)


def sample(method, score, p, nfe, n, seed, exact_energy=False):
    """n samples of p^BETA with `nfe` score evaluations each."""
    d, beta = p.d, hp.BETA
    log_p = p.log_p if exact_energy else None
    m, lam1, lam_end, steps = hp.ladder_of(nfe)
    if method == 'STEER':
        ladder = lambda_ladder(lam1, lam_end, m, hp.SPACING)
        return steer(score, p.log_ratio if exact_energy else None, d, ladder, n, steps, seed,
                     alpha_bars=alpha_bars(steps))
    if method == 'TSR':
        return steer(score, None, d, lambda_ladder(lam1, lam1, 1), n, nfe, seed, alpha_bars=alpha_bars(nfe))
    if method == 'CREPE':
        ts = edm_grid(201)
        c = hp.CREPE
        thin = max(1, round(nfe / crepe_nfe(ts, c['gap'], hp.BATCH, c['n_ladders'])))
        return crepe(score, d, ts, beta, n, max(1, c['n_ladders'] * n // hp.BATCH), c['gap'], thin, log_p)
    particles = lambda steps_: max(1, round(nfe / (steps_ - 1)))
    if method == 'SMC':
        return in_chunks(lambda k: smc(score, d, particles(hp.SMC_STEPS), edm_grid(hp.SMC_STEPS), beta, k, log_p), n)
    if method == 'FKC':
        return in_chunks(lambda k: fkc(score, d, particles(hp.FKC_STEPS), edm_grid(hp.FKC_STEPS), beta, k), n)
    raise ValueError(method)


def in_chunks(f, n):
    k = min(10 * hp.BATCH, n)
    return torch.cat([f(k) for _ in range(n // k)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--score', default='learned', choices=['learned', 'exact'])
    ap.add_argument('--exact-energy', action='store_true', help='swap on the known energy instead of the path estimate')
    ap.add_argument('--methods', nargs='*', default=hp.METHODS)
    ap.add_argument('--budgets', nargs='*', type=int, default=hp.BUDGETS)
    ap.add_argument('--seeds', nargs='*', type=int, default=hp.SEEDS)
    ap.add_argument('--n', type=int, default=hp.N)
    ap.add_argument('--out', default='results/toy.json')
    ap.add_argument('--no-w2', action='store_true', help='skip W2 (needs POT)')
    a = ap.parse_args()

    torch.set_default_dtype(torch.float64)
    torch.set_default_device('cuda' if torch.cuda.is_available() else 'cpu')

    p = fab_gmm(**hp.TARGET)
    torch.manual_seed(0)
    truth = sample_tempered(p, hp.N_TRUTH, hp.BETA, hp.BOUNDS[1])
    ref_masses = mode_masses(sample_tempered(p, 200000, hp.BETA, hp.BOUNDS[1]), p)
    if a.score == 'exact':
        score = p.score
    else:
        score = denoiser_score(train(p, os.path.join(HERE, hp.CHECKPOINT), hp.TRAIN_STEPS))

    rows = []
    for method in a.methods:
        for nfe in a.budgets:
            for seed in a.seeds:
                torch.manual_seed(seed)
                x = sample(method, score, p, nfe, a.n, seed, a.exact_energy).cpu()
                row = dict(method=method, nfe=nfe, seed=seed, n=len(x),
                           distance_tvd=distance_tv(x, truth), mode_tvd=mode_tv(x, ref_masses, p))
                if not a.no_w2:
                    row['w2'] = w2(x, truth)
                rows.append(row)
                print(json.dumps(row), flush=True)

    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    json.dump(rows, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
