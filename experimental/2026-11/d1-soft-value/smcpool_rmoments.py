"""First moments of R = p(y | x_0) and 1/R over the tilt pools of the SMC-pool batch, against pi*_0 (CPU, login node).

pi*_0 is the 8 x 10^4 base samples z_j^ref weighted by R_j (downstream.target_reference), so that
  E_{pi*_0}[R] = sum_j R_j^2 / sum_j R_j,   E_{pi*_0}[1/R] = 1 / Z_ref,   Z_ref = mean_j R_j.
Per tilt pool (smc1, smcA with the endpoint masses m_i; ctl1, ctlA, old, new with m_i = 1/N), per (class, N, r):
  d_R     = log sum_i m_i R_i - log E_{pi*_0}[R]
  d_1overR = log sum_i m_i / R_i + log Z_ref
Per A-b base subset (the first N of the seeded permutation, seed 500 + r, of base_s{101+r}_shard0):
  d_Z     = log (1/N sum_i R_i) - log Z_ref
log_r_dev is recomputed as in smcpool_pooleval.py (mass-weighted mean of log R minus the pi*_0 mean of log R).
All sums are logsumexp over log R in float64, so that 1/R does not overflow.
Output: <out>/rmoments.json, {'ref': {class: {log_z_ref, log_e_pistar_r}}, 'rows': [...]}.
Usage: OMP_NUM_THREADS=1 python smcpool_rmoments.py --root <run root> --run <S1-run root> --prev <e2e root> --tiltbest <dir> --out <dir>
"""
import argparse
import json
import math
from pathlib import Path

import torch

from e2e_plan import CLASSES, REPS
from generate import subset_index
from smcpool_fit import SIZES, pool_file

POOLS = ('old', 'new', 'ctl1', 'ctlA', 'smc1', 'smcA')


def lse(x):
    return float(torch.logsumexp(x, 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--run', required=True)
    ap.add_argument('--prev', required=True)
    ap.add_argument('--tiltbest', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    torch.set_num_threads(1)
    ref = [f'{args.run}/l2/base_s{101 + q}_shard0.pt' for q in REPS] + [f'{args.run}/l2/base_s201_shard{q}.pt' for q in range(5)]
    parts = [torch.load(p, map_location='cpu')['logp'] for p in ref]
    top, rows = {}, []
    for c in CLASSES:
        lr_ref = torch.cat([p[:, c] for p in parts]).double()
        log_z_ref = lse(lr_ref) - math.log(lr_ref.numel())
        log_e_r = lse(2 * lr_ref) - lse(lr_ref)
        w = torch.softmax(lr_ref, 0)
        mean_log_r = float((w * lr_ref).sum())
        top[str(c)] = {'log_z_ref': log_z_ref, 'log_e_pistar_r': log_e_r, 'mean_log_r_pistar': mean_log_r}
        for r in REPS:
            base_all = torch.load(f'{args.run}/l2/base_s{101 + r}_shard0.pt', map_location='cpu')['logp'][:, c]
            for n in SIZES:
                lrb = base_all[subset_index(base_all.numel(), n, 500 + r)].double()
                row = {'class': c, 'pool_n': n, 'pool': 'base', 'rep': r, 'd_Z': lse(lrb) - math.log(n) - log_z_ref}
                rows.append(row)
                print(json.dumps(row), flush=True)
                for pool in POOLS:
                    d = torch.load(pool_file(args.root, args.prev, args.tiltbest, c, r, n, pool), map_location='cpu')
                    lr = d['logp'][:, c].double()
                    log_m = (torch.log_softmax(d['log_w'].double(), 0) if pool.startswith('smc')
                             else torch.full((n,), -math.log(n), dtype=torch.float64))
                    row = {'class': c, 'pool_n': n, 'pool': pool, 'rep': r,
                           'd_R': lse(log_m + lr) - log_e_r,
                           'd_1overR': lse(log_m - lr) + log_z_ref,
                           'log_r_dev': float((log_m.exp() * lr).sum()) - mean_log_r}
                    rows.append(row)
                    print(json.dumps(row), flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'rmoments.json').write_text(json.dumps({'ref': top, 'rows': rows}, indent=1))


if __name__ == '__main__':
    main()
