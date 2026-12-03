"""log p(y | x0) of the e2e tilt pools (generate.py --mode lidar outputs): per class, pool size and
replicate the mean, median and quartiles of lambda r = log p(y | x0) under the guidance classifier,
for comparison with its mean under pi*_0 and under the base model. Needs no GPU.
Usage: python tilt_logr.py --prev <e2e root> --out tilt_logr.json
"""
import argparse
import json
from pathlib import Path

import torch

from e2e_kappa_plan import SIZES
from e2e_plan import CLASSES, REPS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prev', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    rows = []
    for c in CLASSES:
        for n in SIZES:
            for r in REPS:
                lr = torch.load(f'{args.prev}/tilt/lidar_c{c}_s{401 + r}_shard{n}.pt', map_location='cpu')['logp'][:, c].double()
                q = torch.quantile(lr, torch.tensor([0.25, 0.5, 0.75], dtype=torch.float64)).tolist()
                rows.append({'class': c, 'pool_n': n, 'rep': r, 'n': lr.numel(), 'mean': lr.mean().item(),
                             'q25': q[0], 'median': q[1], 'q75': q[2], 'frac_above_log_half': (lr > -0.6931).double().mean().item()})
                print(json.dumps(rows[-1]))
    Path(args.out).write_text(json.dumps(rows, indent=1))


if __name__ == '__main__':
    main()
