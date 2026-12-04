"""Pool-level evaluation of the tilt pools of the SMC-pool batch against pi*_0 (GPU, 0 NFE of the diffusion model).

Pools as in smcpool_fit.py (smc1, smcA with the SMC masses m_i; ctl1, ctlA, old, new with equal masses), per
(class, N, r):
  fid_target  FID-2048 between the mass-weighted Inception statistics of the pool and those of pi*_0
              (downstream.target_reference). The weighted covariance is divided by 1 - sum m_i^2, which for equal
              masses is the unbiased sample covariance; at N = 50 its rank is at most 49, so FIDs are compared
              within one N only.
  log_r_dev   sum_i m_i lambda r(x_i) - E_{pi*_0}[lambda r], with r from the pool file.
  heldout_acc sum_i m_i 1{ConvNeXt predicts the class}.
  near-duplicates  RMS pixel distance d_ij = |x_i - x_j| / sqrt(d) (images in [-1, 1] after the uint8 round trip);
              delta_K is the 5% quantile of nearest-neighbour distances among K independent base samples
              (the first K of base_s201_shard1); reported: number of pairs i < j with d_ij <= delta_K, and
              P_near = sum_{i != j} m_i m_j 1{d_ij <= delta_K} / (1 - sum_i m_i^2).
Output: <out>/pooleval.json, one row per pool.
Matmuls run in full float32 (no TF32), which the pixel distances need.
Usage: python smcpool_pooleval.py --root <run root> --run <S1-run root> --prev <e2e root> --tiltbest <dir> --out <dir>
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from downstream import target_reference
from e2e_plan import CLASSES, REPS
from image_models import REPO
from smcpool_fit import SIZES, pool_file

POOLS = ('smc1', 'smcA', 'ctl1', 'ctlA', 'old', 'new')


def to_u8(z):
    return ((z.float().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)


def pair_dists(x, chunk=2048):
    """RMS distances [K, K] (diagonal +inf) of flattened images x [K, d] on the GPU."""
    sq = (x * x).sum(-1)
    out = torch.empty((x.shape[0], x.shape[0]), device=x.device)
    for c in range(0, x.shape[0], chunk):
        d2 = sq[c:c + chunk, None] + sq[None] - 2 * x[c:c + chunk] @ x.T
        out[c:c + chunk] = (d2.clamp_min(0) / x.shape[1]).sqrt()
    out.fill_diagonal_(float('inf'))
    return out


def main():
    sys.path.insert(0, str(REPO))
    from eval.eval_cifar import inception_features, processed_batches
    from pytorch_fid.fid_score import calculate_frechet_distance
    from pytorch_fid.inception import InceptionV3
    from transformers import ConvNextForImageClassification, ConvNextImageProcessor
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--run', required=True)
    ap.add_argument('--prev', required=True)
    ap.add_argument('--tiltbest', required=True)
    ap.add_argument('--heldout-model', default='ahsanjavid/convnext-tiny-finetuned-cifar10')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = 'cuda'
    inception = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(dev).eval()
    held_proc = ConvNextImageProcessor.from_pretrained(args.heldout_model)
    held = ConvNextForImageClassification.from_pretrained(args.heldout_model).to(dev).eval()
    ref = [f'{args.run}/l2/base_s{101 + q}_shard0.pt' for q in REPS] + [f'{args.run}/l2/base_s201_shard{q}.pt' for q in range(5)]
    indep = to_u8(torch.load(f'{args.run}/l2/base_s201_shard1.pt', map_location='cpu')['z']).flatten(1)
    delta = {}
    for n in SIZES:
        xi = indep[:n].to(dev).float() / 127.5 - 1
        delta[n] = float(torch.quantile(pair_dists(xi).min(-1).values, 0.05))
    rows = []
    for c in CLASSES:
        tgt = target_reference(ref, c, 1.0, inception, held, held_proc, processed_batches, inception_features, dev)
        print(json.dumps({'class': c, **{k: v for k, v in tgt.items() if k not in ('mu', 'cov')}}), flush=True)
        for r in REPS:
            for n in SIZES:
                for pool in POOLS:
                    d = torch.load(pool_file(args.root, args.prev, args.tiltbest, c, r, n, pool), map_location='cpu')
                    imgs = to_u8(d['z'])
                    w = (torch.softmax(d['log_w'].double(), 0) if pool.startswith('smc')
                         else torch.full((imgs.shape[0],), 1.0 / imgs.shape[0], dtype=torch.float64)).numpy()
                    s2 = float((w ** 2).sum())
                    f = inception_features(imgs, inception, dev)
                    mu = (w[:, None] * f).sum(0)
                    cov = ((f - mu) * w[:, None]).T @ (f - mu) / (1 - s2)
                    with torch.no_grad():
                        correct = torch.cat([held(pixel_values=px.to(dev)).logits.argmax(-1).cpu() == c
                                             for px in processed_batches(imgs, held_proc)]).double().numpy()
                    lr = d['logp'][:, c].double().numpy()
                    x = imgs.flatten(1).to(dev).float() / 127.5 - 1
                    near = pair_dists(x) <= delta[n]
                    wt = torch.from_numpy(w).to(dev)
                    p_near = float((wt[:, None] * wt[None] * near).sum() / (1 - s2))
                    row = {'class': c, 'rep': r, 'pool_n': n, 'pool': pool,
                           'fid_target': float(calculate_frechet_distance(tgt['mu'], tgt['cov'], mu, cov)),
                           'log_r_dev': float((w * lr).sum()) - tgt['log_r'], 'heldout_acc': float((w * correct).sum()),
                           'target_acc': tgt['acc'], 'target_log_r': tgt['log_r'], 'sum_m2': s2, 'ess': 1 / s2,
                           'delta_K': delta[n], 'near_pairs': int(near.sum().item() // 2), 'p_near': p_near}
                    rows.append(row)
                    print(json.dumps(row), flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'pooleval.json').write_text(json.dumps(rows, indent=1))


if __name__ == '__main__':
    main()
