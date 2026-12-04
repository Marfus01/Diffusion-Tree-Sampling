"""CPU checks of estimators.kappa_mix on the e2e pools: kappa = 0 against estimate_all's tilt_mirror,
kappa = 1 against pool_gradient on the base pool (bitwise), kappa = 1/2 against the average of the two.
With --eta, or --eta-fit and --eta-key (the source family --eta-family of B–c's tilt pool, power or mixture):
eta = 1 equal to the default B–c (bitwise; the mixture family with the BAR log Z_hat), eta = 0 equal to
pool_gradient on the tilt pool (bitwise) and kappa = 0.75 at eta = 0 equal to 0.75 A–b (base) + 0.25 A–b (tilt pool)
(bitwise), and kappa = 0, 0.75 at the given or fitted eta (and log Z for the mixture family) against
g_B computed from explicitly normalised weights K / d and K R / d in float64, d = R^eta (power) or
1 - eta + eta R / Z (mixture).
Queries are noised base-pool images x = sqrt(abar) z + sqrt(1 - abar) eps. Prints one JSON line per case.
Usage: python kappa_check.py --base <base shard> --tilt <tilt shard> --target c --pool-n N --pool-seed s
                             [--eta-family power|mixture] [--eta e [--log-z z] | --eta-fit eta_fit.json --eta-key k]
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
    ap.add_argument('--log-z', type=float, default=None)
    ap.add_argument('--eta-family', choices=['power', 'mixture'], default='power')
    ap.add_argument('--eta-fit', default=None)
    ap.add_argument('--eta-key', default=None)
    args = ap.parse_args()
    zb, lrb = pool_from(args.base, args.target, 1.0, 'cpu')
    idx = subset_index(zb.shape[0], args.pool_n, args.pool_seed)
    zb, lrb = zb[idx], lrb[idx]
    zt, lrt = pool_from(args.tilt, args.target, 1.0, 'cpu')
    pools = est.Pools.build(zb, lrb, zt, lrt)
    fam = args.eta_family
    e, lz = args.eta, args.log_z
    if args.eta_fit:
        fit = json.loads(open(args.eta_fit).read())[args.eta_key][{'power': 'pow', 'mixture': 'mix'}[fam]]
        e, lz = fit['eta'], fit.get('log_z')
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
        if e is None:
            continue
        lk = est.kernel_logits(x, zt, abar).double()
        lr64 = lrt.double()
        log_d = e * lr64 if fam == 'power' else torch.log((1 - e) + e * torch.exp(lr64 - lz))
        w = torch.softmax(lk - log_d, -1)
        w_star = torch.softmax(lk - log_d + lr64, -1)
        g_b_eta = (est.c_t(abar) * ((w_star - w) @ zt.double())).float()
        g_tilt = est.pool_gradient(x, zt, lrt, abar)[0]
        g_a = est.pool_gradient(x, zb, lrb, abar)[0]
        km = lambda k, eta, log_z=lz: est.kappa_mix(x, zb, lrb, zt, lrt, abar, k, eta, fam, log_z)
        print(json.dumps({'abar': abar, 'pool_n': args.pool_n, 'eta_family': fam, 'eta': e, 'log_z': lz,
                          'bar_log_z': pools.log_z,
                          'eta1_equal_default': torch.equal(km(0.0, 1.0, pools.log_z), k0),
                          'eta0_equal_tilt_pool_gradient': torch.equal(km(0.0, 0.0), g_tilt),
                          'kappa075_eta0_equal_linear': torch.equal(km(0.75, 0.0), 0.75 * g_a + 0.25 * g_tilt),
                          'kappa0_eta_vs_explicit_max_rel': rel(km(0.0, e), g_b_eta),
                          'kappa075_eta_vs_linear_max_rel': rel(km(0.75, e), 0.75 * ref['lidar'] + 0.25 * g_b_eta),
                          'norm_g_b_eta_max': g_b_eta.norm(dim=-1).max().item()}))

if __name__ == '__main__':
    main()
