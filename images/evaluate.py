"""FID, KID, CLIP, precision and recall of a run's images against the COCO reference.

  python evaluate.py --images images/flux_lam0p95/steer_seed0 --n 10000
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
from cleanfid.fid import build_feature_extractor, frechet_distance, get_files_features
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

import hparams as hp

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'


class Metrics:
    def __init__(self, real_dir, prompts, cache):
        self.feat = build_feature_extractor('clean', device=torch.device(DEV))
        self.clip = CLIPModel.from_pretrained('openai/clip-vit-base-patch32').to(DEV).eval()
        self.proc = CLIPProcessor.from_pretrained('openai/clip-vit-base-patch32')
        if not os.path.exists(cache):
            files = [os.path.join(real_dir, f) for f in pd.read_csv(prompts).file_name]
            np.save(cache, get_files_features(files, self.feat, num_workers=8, batch_size=64, device=torch.device(DEV)))
        self.real = np.load(cache)
        self.mu, self.cov = self.real.mean(0), np.cov(self.real, rowvar=False)
        r = torch.tensor(self.real, device=DEV, dtype=torch.float64)
        krr = (r @ r.T / r.shape[1] + 1) ** 3
        self.krr = float((krr.sum() - krr.trace()) / (len(r) * (len(r) - 1)))

    def features(self, files):
        return get_files_features([str(f) for f in files], self.feat, num_workers=4, batch_size=32,
                                  device=torch.device(DEV), verbose=False)

    @torch.no_grad()
    def clip_scores(self, images, prompts):
        out = []
        for i in range(0, len(images), 32):
            b = self.proc(text=prompts[i:i + 32], images=images[i:i + 32], return_tensors='pt',
                          padding=True, truncation=True).to(DEV)
            o = self.clip(**b)
            out += (100 * torch.nn.functional.cosine_similarity(o.image_embeds, o.text_embeds)).clamp(min=0).tolist()
        return out

    def fid(self, f):
        return float(frechet_distance(f.mean(0), np.cov(f, rowvar=False), self.mu, self.cov))

    def kid(self, f):
        g, r = torch.tensor(f, device=DEV, dtype=torch.float64), torch.tensor(self.real, device=DEV, dtype=torch.float64)
        k = lambda a, b: (a @ b.T / a.shape[1] + 1) ** 3
        m, kgg = len(g), k(g, g)
        return float((kgg.sum() - kgg.trace()) / (m * (m - 1)) + self.krr - 2 * k(g, r).mean())

    def precision_recall(self, f, k=3):
        """Improved precision / recall (Kynkaanniemi et al., 2019) against the real images of the same prompts."""
        g = torch.tensor(f, device=DEV, dtype=torch.float64)
        r = torch.tensor(self.real[:len(f)], device=DEV, dtype=torch.float64)
        radius = lambda x: torch.cdist(x, x).kthvalue(k + 1, dim=1).values
        d = torch.cdist(g, r)
        return float((d <= radius(r)[None]).any(1).double().mean()), float((d.T <= radius(g)[None]).any(1).double().mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--images', required=True)
    ap.add_argument('--n', type=int, default=hp.N_PROMPTS)
    ap.add_argument('--prompts', default=hp.PROMPTS)
    ap.add_argument('--real-dir', default=hp.REAL_DIR)
    ap.add_argument('--real-cache', default='data/real_coco_clean.npy')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()

    df = pd.read_csv(a.prompts).iloc[:a.n]
    files = [os.path.join(a.images, str(f).replace('.jpg', '.png')) for f in df.file_name]
    missing = [f for f in files if not os.path.exists(f)]
    if missing:
        raise SystemExit(f'{len(missing)} images missing, first {missing[0]}')

    met = Metrics(a.real_dir, a.prompts, a.real_cache)
    f = met.features(files)
    clips = met.clip_scores([Image.open(p).convert('RGB') for p in files], list(df.text))
    precision, recall = met.precision_recall(f)
    row = dict(images=a.images, n=len(files), fid=met.fid(f), kid=met.kid(f), precision=precision, recall=recall,
               clip=float(np.mean(clips)), clip_se=float(np.std(clips) / np.sqrt(len(clips))))
    print(json.dumps(row, indent=1))
    json.dump(row, open(a.out or os.path.join(a.images, 'metrics.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
