"""CPU checks of estimators.kappa_mix on the e2e pools: kappa = 0 against estimate_all's tilt_mirror,
kappa = 1 against pool_gradient on the base pool (bitwise), kappa = 1/2 against the average of the two.
With --eta (the power-family eta of B–c's tilt-pool source): eta = 1 equal to the default B–c (bitwise),
eta = 0 equal to pool_gradient on the tilt pool (bitwise), and kappa = 0.75 at --eta against
0.75 g_A + 0.25 g_B(eta) with g_B(eta) computed from explicitly normalised weights K R^-eta and K R^(1 - eta).
Queries are noised base-pool images x = sqrt(abar) z + sqrt(1 - abar) eps. Prints one JSON line per case.
Usage: python kappa_check.py --base <base shard> --tilt <tilt shard> --target c --pool-n N --pool-seed s [--eta e]
"""
import argparse
import json
import math

import torch

import estimators as est
from eval_offline import pool_from
from generate import subset_index


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', nargs='+', required=True)
    ap.add_argument('--tilt', nargs='+', required=True)
    ap.add_argument('--target', type=int, required=True)
    ap.add_argument('--pool-n', type=int, required=True)
    ap.add_argument('--pool-seed', type=int, required=True)
    ap.add_argument('--queries', type=int, default=64)
    ap.add_argument('--eta', type=float, default=None)
    args = ap.parse_args()
    zb, lrb = pool_from(args.base, args.target, 1.0, 'cpu')
    idx = subset_index(zb.shape[0], args.pool_n, args.pool_seed)
    zb, lrb = zb[idx], lrb[idx]
    zt, lrt = pool_from(args.tilt, args.target, 1.0, 'cpu')
    pools = est.Pools.build(zb, lrb, zt, lrt)
    g = torch.Generator().manual_seed(0)
    for abar in (0.02, 0.2, 0.7):
        j = torch.randint(0, zb.shape[0], (args.queries,), generator=g)
        x = math.sqrt(abar) * zb[j] + math.sqrt(1 - abar) * torch.randn(zb[j].shape, generator=g)
        ref = est.estimate_all(x, pools, abar)[0]
        k0 = est.kappa_mix(x, zb, lrb, zt, lrt, abar, 0.0)
        k1 = est.kappa_mix(x, zb, lrb, zt, lrt, abar, 1.0)
        kh = est.kappa_mix(x, zb, lrb, zt, lrt, abar, 0.5)
        # relative to the largest reference norm: single-particle weights give g = 0 at some queries
        rel = lambda a, b: ((a - b).norm(dim=-1).max() / b.norm(dim=-1).max().clamp_min(1e-30)).item()
        print(json.dumps({'abar': abar, 'pool_n': args.pool_n,
                          'kappa0_vs_tilt_mirror_max_rel': rel(k0, ref['tilt_mirror']),
                          'kappa1_equal_pool_gradient': torch.equal(k1, est.pool_gradient(x, zb, lrb, abar)[0]),
                          'kappa1_vs_lidar_max_rel': rel(k1, ref['lidar']),
                          'kappa_half_vs_average_max_rel': rel(kh, 0.5 * ref['lidar'] + 0.5 * ref['tilt_mirror']),
                          'norm_g_a_max': ref['lidar'].norm(dim=-1).max().item(),
                          'norm_g_b_max': ref['tilt_mirror'].norm(dim=-1).max().item()}))
        if args.eta is None:
            continue
        e = args.eta
        lk = est.kernel_logits(x, zt, abar)
        w = torch.softmax(lk - e * lrt, -1)
        w_star = torch.softmax(lk + (1 - e) * lrt, -1)
        g_b_eta = est.c_t(abar) * ((w_star - w) @ zt)
        k75 = est.kappa_mix(x, zb, lrb, zt, lrt, abar, 0.75, e)
        print(json.dumps({'abar': abar, 'pool_n': args.pool_n, 'eta': e,
                          'eta1_equal_default': torch.equal(est.kappa_mix(x, zb, lrb, zt, lrt, abar, 0.0, 1.0), k0),
                          'eta0_equal_tilt_pool_gradient': torch.equal(est.kappa_mix(x, zb, lrb, zt, lrt, abar, 0.0, 0.0),
                                                                       est.pool_gradient(x, zt, lrt, abar)[0]),
                          'kappa0_eta_vs_explicit_max_rel': rel(est.kappa_mix(x, zb, lrb, zt, lrt, abar, 0.0, e), g_b_eta),
                          'kappa075_eta_vs_linear_max_rel': rel(k75, 0.75 * ref['lidar'] + 0.25 * g_b_eta),
                          'norm_g_b_eta_max': g_b_eta.norm(dim=-1).max().item()}))


if __name__ == '__main__':
    main()
