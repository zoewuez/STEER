"""Sample FoldingDiff backbones with STEER or TSR at a fixed NFE.

  python run.py --method steer --lam1 0.5 --seed 0 --out runs/steer_l0p5_s0

Writes OUT/sampled_pdb/*.pdb and OUT/records.json (one record per backbone, with the NFE it spent).
"""
import argparse
import json
import logging
import os
import time

import hparams as hp
import sampling as ss
from steer import default_lam_end


def name(method, M, lam1, lam_end, L, seed):
    return f'{method}_M{M}_l{lam1:g}_le{lam_end:g}_L{L}_s{seed}'.replace('.', 'p')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--method', default='steer', choices=['steer', 'tsr'])
    ap.add_argument('--out', required=True)
    ap.add_argument('--nfe', type=int, default=hp.NFE)
    ap.add_argument('--m', type=int, default=hp.M)
    ap.add_argument('--lam1', type=float, default=hp.LAM1)
    ap.add_argument('--lam-end', type=float, default=None)
    ap.add_argument('--lengths', nargs='*', type=int, default=[L for v in hp.LENGTHS.values() for L in v])
    ap.add_argument('--per-length', type=int, default=1, help='backbones per length')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO)

    M = 1 if a.method == 'tsr' else a.m
    lam_end = a.lam1 if M == 1 else (default_lam_end(a.lam1) if a.lam_end is None else a.lam_end)
    os.makedirs(a.out, exist_ok=True)
    rec_path = os.path.join(a.out, 'records.json')
    records = json.load(open(rec_path)) if os.path.exists(rec_path) else {}

    model, dset = ss.load(device=a.device)
    for L in a.lengths:
        for j in range(a.per_length):
            seed = a.seed + j
            key = name(a.method, M, a.lam1, lam_end, L, seed)
            if key in records:
                continue
            t0 = time.time()
            df, nfe = ss.sample(model, dset, L, a.method, a.nfe, M, a.lam1, lam_end, seed, a.device)
            ss.write_pdb(df, os.path.join(a.out, 'sampled_pdb', key + '.pdb'))
            records[key] = dict(method=a.method, M=M, lam1=a.lam1, lam_end=lam_end, length=L, nfe=nfe,
                                seed=seed, seconds=round(time.time() - t0, 2))
            json.dump(records, open(rec_path, 'w'), indent=1)
            logging.info(f'{key}: NFE {nfe}, {time.time() - t0:.1f}s')


if __name__ == '__main__':
    main()
