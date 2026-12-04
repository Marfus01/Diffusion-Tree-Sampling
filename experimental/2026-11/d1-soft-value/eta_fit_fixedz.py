"""Mixture family of eta_fit.py with zeta = log Z fixed: one-dimensional profile likelihood in eta.

Same pools, labels and likelihood as eta_fit.py, with d = 1 - eta + eta R / Z and Z fixed beforehand. eta on
the 201-point grid of [0, 1], then bounded Brent between the grid neighbours of the grid maximum. SE from the
one-dimensional observed information -d^2 l / d eta^2 at eta_hat (the [0, 0] entry of eta_fit.mix_hessian),
95% interval {eta : 2 (l_max - l(eta)) <= 3.84}, endpoints refined by brentq between grid points.
Two choices of Z:
  a     mean R over the N base-subset samples of the pool (the data the estimator itself uses);
  b     mean R over the 8 x 10^4 base reference samples (log_z_base_set of eta_fit.json).
Joint fit (eta, zeta) is read from eta_fit.json; its 95% interval is refined the same way on the profile
zeta_hat(eta) of eta_fit.mix_zeta. For eta -> 0+ only eta e^-zeta is identified, so the joint profile stays near
its maximum down to the eta where zeta_hat(eta) meets its lower bound min lambda r (about 1e-7 at N = 50) and drops
to l(0) only there; the joint lower endpoint is then that eta, not a property of the data. l(eta = 0) =
sum log sigma(+-c) does not depend on zeta and the fixed-zeta maximum is at most the joint maximum, so the
likelihood-ratio statistic 2 (l_max - l(0)) against eta = 0 is never larger with Z fixed (loglik - loglik_eta0).
Checks per pool: the log-likelihood at the stored (eta_hat, zeta_hat) reproduces the stored maximum (same data),
and the fixed-zeta profile at zeta = zeta_hat of the joint fit returns the joint eta_hat and maximum.
n_base_r_gt_half counts base-subset samples with R > 0.5; expected_r_gt_half is N times the fraction over the
reference set.
Output: <out>/eta_fit_fixedZ.json, key c{c}_n{N}_r{r}_{old|new} as in eta_fit.json.
Usage: python eta_fit_fixedz.py --run <S1-run root> --prev <e2e root> --tiltbest <tiltbest root>
                                --fit <eta_fit.json> --out <dir>
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import brentq, minimize_scalar
from scipy.special import logsumexp

from e2e_plan import CLASSES, REPS
from eta_fit import ETA_GRID, SIZES, load_logp, loglik, mix_hessian, mix_logd, mix_zeta
from generate import subset_index

HALF_CHI2 = 1.92
LOG_HALF = math.log(0.5)


def interval(f, ll, best):
    """Endpoints of {eta in [0, 1] : f(eta) >= best - 1.92}; ll is f on ETA_GRID, the set is taken as contiguous."""
    thr = best - HALF_CHI2
    inside = np.flatnonzero(ll >= thr)
    i, j = int(inside.min()), int(inside.max())
    g = lambda e: f(e) - thr
    lo = 0.0 if i == 0 else brentq(g, ETA_GRID[i - 1], ETA_GRID[i], xtol=1e-10)
    hi = 1.0 if j == len(ETA_GRID) - 1 else brentq(g, ETA_GRID[j], ETA_GRID[j + 1], xtol=1e-10)
    return [float(lo), float(hi)], bool(j - i + 1 == len(inside))


def fit_fixed(lr, y, c, zeta):
    f = lambda e: loglik(mix_logd(lr, e, zeta) + c, y)
    ll = np.array([f(e) for e in ETA_GRID])
    i = int(ll.argmax())
    a, b = ETA_GRID[max(i - 1, 0)], ETA_GRID[min(i + 1, len(ETA_GRID) - 1)]
    res = minimize_scalar(lambda e: -f(e), bounds=(a, b), method='bounded', options={'xatol': 1e-10})
    eta, best = (float(res.x), -float(res.fun)) if -res.fun > ll[i] else (float(ETA_GRID[i]), float(ll[i]))
    info = mix_hessian(lr, y, c, eta, zeta)[0, 0]
    ci, contiguous = interval(f, ll, best)
    n_modes = int(np.sum((ll[1:-1] > ll[:-2]) & (ll[1:-1] >= ll[2:]))) + int(ll[0] > ll[1]) + int(ll[-1] > ll[-2])
    return {'eta': eta, 'log_z': float(zeta), 'se_eta': float(1 / math.sqrt(info)) if info > 0 else float('nan'),
            'loglik': best, 'ci95': ci, 'ci95_width': ci[1] - ci[0], 'ci95_contiguous': contiguous,
            'profile_local_maxima': n_modes, 'loglik_eta0': float(ll[0])}


def joint(lr, y, c, m):
    """Stored joint fit with its 95% interval refined on the zeta-profiled likelihood."""
    lo, hi = float(lr.min()), float(lr.max())
    ll = np.array(m['profile']) + m['loglik']
    ci, contiguous = interval(lambda e: mix_zeta(lr, y, c, e, lo, hi)[1], ll, m['loglik'])
    return {'eta': m['eta'], 'log_z': m['log_z'], 'se_eta': m['se_eta'], 'loglik': m['loglik'], 'ci95': ci,
            'ci95_width': ci[1] - ci[0], 'ci95_contiguous': contiguous, 'ci95_grid': m['profile_ci95'],
            'loglik_eta0': float(ll[0])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--prev', required=True)
    ap.add_argument('--tiltbest', required=True)
    ap.add_argument('--fit', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    prior = json.loads(Path(args.fit).read_text())
    tilt_dir = {'old': f'{args.prev}/tilt', 'new': f'{args.tiltbest}/tilt'}
    ref = [f'{args.run}/l2/base_s{101 + q}_shard0.pt' for q in REPS] + [f'{args.run}/l2/base_s201_shard{q}.pt' for q in range(5)]
    res = {}
    for c in CLASSES:
        big = torch.cat([load_logp(p, c) for p in ref]).double().numpy()
        log_z_big = float(logsumexp(big) - math.log(len(big)))
        frac_half = float(np.mean(big > LOG_HALF))
        for r in REPS:
            base_all = load_logp(f'{args.run}/l2/base_s{101 + r}_shard0.pt', c)
            for n in SIZES:
                lrb = base_all[subset_index(base_all.numel(), n, 500 + r)].double().numpy()
                log_z_sub = float(logsumexp(lrb) - math.log(n))
                for pool in ('old', 'new'):
                    k = f'c{c}_n{n}_r{r}_{pool}'
                    lrt = load_logp(f'{tilt_dir[pool]}/lidar_c{c}_s{401 + r}_shard{n}.pt', c).double().numpy()
                    lr = np.r_[lrb, lrt]
                    y = np.r_[np.zeros(len(lrb)), np.ones(len(lrt))]
                    cc = prior[k]['c']
                    m = prior[k]['mix']
                    ll_stored = loglik((mix_logd(lr, m['eta'], m['log_z']) if m['eta'] > 0 else 0.0) + cc, y)
                    at_joint = fit_fixed(lr, y, cc, m['log_z'])
                    out = {'joint': joint(lr, y, cc, m), 'fixed_a': fit_fixed(lr, y, cc, log_z_sub),
                           'fixed_b': fit_fixed(lr, y, cc, log_z_big),
                           'log_z_a_minus_b': log_z_sub - log_z_big,
                           'n_base_r_gt_half': int(np.sum(lrb > LOG_HALF)), 'expected_r_gt_half': n * frac_half,
                           'n_tilt_r_gt_half': int(np.sum(lrt > LOG_HALF)),
                           'checks': {'stored_loglik_diff': ll_stored - m['loglik'],
                                      'log_z_base_set_diff': log_z_big - prior[k]['log_z_base_set'],
                                      'fixed_at_joint_eta_diff': at_joint['eta'] - m['eta'],
                                      'fixed_at_joint_loglik_diff': at_joint['loglik'] - m['loglik']}}
                    res[k] = out
                    j, fa, fb = out['joint'], out['fixed_a'], out['fixed_b']
                    print(f"{k}: joint {j['eta']:.3f}±{j['se_eta']:.3f} [{j['ci95'][0]:.3f},{j['ci95'][1]:.3f}] | "
                          f"a {fa['eta']:.3f}±{fa['se_eta']:.3f} [{fa['ci95'][0]:.3f},{fa['ci95'][1]:.3f}] logZ {fa['log_z']:.2f} | "
                          f"b {fb['eta']:.3f}±{fb['se_eta']:.3f} [{fb['ci95'][0]:.3f},{fb['ci95'][1]:.3f}] logZ {fb['log_z']:.2f} | "
                          f"R>0.5 base {out['n_base_r_gt_half']} | checks {out['checks']}", flush=True)
    worst = {k: max(abs(v['checks'][k]) for v in res.values()) for k in next(iter(res.values()))['checks']}
    print(json.dumps({'worst_checks': worst}))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'eta_fit_fixedZ.json').write_text(json.dumps({'checks_worst': worst, **res}, indent=1))


if __name__ == '__main__':
    main()
