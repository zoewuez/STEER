"""STEER and TSR on FoldingDiff's backbone-angle DDPM.

The state is wrapped to [-pi, pi) after every step, as FoldingDiff's own sampler does. Each replica's path
energy integrates the step's continuous displacement before wrapping, a line integral on the lift where the
periodic log-density is single valued.
"""
import json
import os

import numpy as np
import pandas as pd
import torch
from huggingface_hub import snapshot_download

from foldingdiff import datasets as dsets
from foldingdiff import modelling, utils
from foldingdiff.angles_and_coords import create_new_chain_nerf

import hparams as hp
from steer import default_lam_end, lambda_ladder, steer


def load(model_id=hp.MODEL, device='cuda'):
    """The model and the dataset object carrying the noise schedule, feature names and mean offset."""
    path = snapshot_download(model_id) if utils.is_huggingface_hub_id(model_id) else model_id
    args = json.load(open(os.path.join(path, 'training_args.json')))
    model = modelling.BertForDiffusionBase.from_dir(path).to(device).eval()
    dset = dsets.NoisedAnglesDataset(
        dset=dsets.AnglesEmptyDataset.from_dir(path), dset_key='angles', timesteps=args['timesteps'],
        exhaustive_t=False, beta_schedule=args['variance_schedule'], nonangular_variance=1.0,
        angular_variance=args['variance_scale'])
    return model, dset


def grid(T, n_steps):
    """n_steps of the trained timesteps 0..T-1, evenly spaced."""
    return torch.linspace(0, T - 1, n_steps).round().long().unique()


def score_fn(model, dset, L, ts, device):
    """VE score s(y, sigma) for a length-L backbone, y = x / sqrt(alpha_bar)."""
    ab_all = torch.as_tensor(dset.alpha_beta_terms['alphas_cumprod'], dtype=torch.float64, device=device)
    sig_grid = ((1 - ab_all[ts]) / ab_all[ts]).sqrt()
    ang = torch.as_tensor(dset.feature_is_angular['angles'], device=device)
    F = len(ang)

    @torch.no_grad()
    def score(y, sig):
        k = (sig_grid.log() - torch.as_tensor(sig, dtype=torch.float64, device=device).log()).abs().argmin()
        t, ab = ts[k], ab_all[ts[k]]
        x = (ab.sqrt() * y).view(-1, L, F)
        x = torch.where(ang, utils.modulo_with_wrapped_range(x, -np.pi, np.pi), x)
        eps = model(x.float(), torch.full((len(x),), int(t), device=device),
                    attention_mask=torch.ones(x.shape[:2], device=device))
        return (-eps / sig_grid[k].float()).reshape(y.shape)

    return score, ab_all[ts].cpu()


def sample(model, dset, L, method, nfe=hp.NFE, M=hp.M, lam1=hp.LAM1, lam_end=None, seed=0, device='cuda'):
    """One backbone of length L: TSR (one chain of nfe steps) or STEER (M replicas of nfe // M steps).
    Returns (angles DataFrame, score evaluations used)."""
    M = 1 if method == 'tsr' else M
    lam_end = lam1 if M == 1 else (default_lam_end(lam1) if lam_end is None else lam_end)
    ts = grid(dset.timesteps, max(2, nfe // M)).to(device)
    score, ab = score_fn(model, dset, L, ts, device)
    F = len(dset.feature_is_angular['angles'])
    calls = []
    counted = lambda y, sig: calls.append(len(y)) or score(y, sig)

    prev = torch.tensor([]).type()
    torch.set_default_tensor_type(torch.cuda.FloatTensor if 'cuda' in str(device) else torch.FloatTensor)
    try:
        lams = lambda_ladder(lam1, lam_end, M, hp.SPACING, dtype=torch.float32)
        angular = torch.as_tensor(dset.feature_is_angular['angles'], device=device).repeat(L)
        wrap = lambda v: torch.where(angular, utils.modulo_with_wrapped_range(v, -np.pi, np.pi), v)
        x = steer(counted, None, L * F, lams, 1, len(ts), seed, alpha_bars=ab.float().to(device),
                  posterior_var=True, wrap=wrap)
    finally:
        torch.set_default_tensor_type(prev)

    ang = np.asarray(dset.feature_is_angular['angles'])
    a = x.view(L, F).cpu().numpy()
    a[:, ang] = utils.modulo_with_wrapped_range(a[:, ang], -np.pi, np.pi)
    a = a + dset.dset.get_masked_means()
    a[:, ang] = utils.modulo_with_wrapped_range(a[:, ang], -np.pi, np.pi)
    return pd.DataFrame(a, columns=dset.feature_names['angles']), sum(calls)


def write_pdb(df, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return create_new_chain_nerf(path, df)
