"""Source fits and SMC diagnostics of the tilt pools of the SMC-pool batch (CPU, login node).

Pools per (class, N, r): the SMC pools at s = 1 and s = s_A* (smc1, smcA), the no-SMC controls (ctl1, ctlA), and the
existing A–b pools (old: s = 1, S1-e2e; new: s = s_A*, S1-tiltbest). For each:
  pow    power-family fit q_1 ∝ p_theta,0 R^eta from the two-pool labels with every atom counted once
         (eta_fit.fit_pow), the eta of corrected kappa = 0.75 (a); key c{c}_n{N}_r{r}_{pool}.
  pow_w  the same likelihood with tilt atom i weighted by N m_i (masses of the SMC endpoints, total weight N as in
         the unweighted fit), the eta of corrected kappa = 0.75 (b); key c{c}_n{N}_r{r}_{pool}_w, SMC pools only.
  BAR    log Z_hat with equal masses (estimators.bar_log_z) and, for SMC pools, with the union masses
         1 / (2N), m_i / 2 (estimators.bar_log_z_mass); log Z_ref = log mean R over the 8 x 10^4 base samples of
         downstream.py --target-ref.
SMC diagnostics from the pool files: log Z_SMC, final ESS and sum m_i^2, resampling count and steps, per-step
ESS / log c / Var(log W~) / Var(log p/q) / sigma^2 |g_A|^2, the switch-step ESS and the spread of H, ancestor
families at t = 40, 30, 20, 10, 5, 1 (surviving families, largest family mass, N_family = 1 / sum_a A_a^2), and
the in-run checks (telescoping, terminal reward).
Output: <out>/eta_fit.json (read by downstream.py --eta-fit) and <out>/pool_diag.json.
Usage: OMP_NUM_THREADS=1 python smcpool_fit.py --root <run root> --run <S1-run root> --prev <e2e root> --out <dir>
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit, log_expit

import estimators as est
from e2e_plan import CLASSES, REPS
from eta_fit import fit_pow
from generate import subset_index

SIZES = [50, 1000, 10000]
S_A = {1: {50: 8, 1000: 4, 10000: 8}, 3: {50: 2, 1000: 2, 10000: 4}}


def pool_file(root, prev, tiltbest, c, r, n, pool):
    if pool == 'old':
        return f'{prev}/tilt/lidar_c{c}_s{401 + r}_shard{n}.pt'
    if pool == 'new':
        return f'{tiltbest}/tilt/lidar_c{c}_s{401 + r}_shard{n}.pt'
    s = 1 if pool.endswith('1') else S_A[c][n]
    return f'{root}/pools/{pool[:3]}_c{c}_r{r}_n{n}_b{s:g}.pt'


def fit_pow_weighted(lr, y, w, fix_eta=None):
    """max_{eta, b} sum_j w_j log sigma((2y_j - 1) f_j), f = eta lr - b (alpha = 1/2); Newton with step halving.
    fix_eta solves for b alone."""
    x = np.stack([lr, -np.ones_like(lr)], 1)
    th = np.array([0.0 if fix_eta is None else fix_eta, 0.0])
    free = [0, 1] if fix_eta is None else [1]
    ll = lambda t: float(np.sum(w * np.where(y == 1, log_expit(x @ t), log_expit(-(x @ t)))))
    for _ in range(500):
        s = expit(x @ th)
        grad = x.T @ (w * (y - s))
        info = (x * (w * s * (1 - s))[:, None]).T @ x
        step = np.zeros(2)
        step[free] = np.linalg.solve(info[np.ix_(free, free)], grad[free])
        base, t = ll(th), 1.0
        while ll(th + t * step) < base - 1e-12 and t > 1e-8:
            t /= 2
        th = th + t * step
        if np.max(np.abs(t * step)) < 1e-12:
            break
    s = expit(x @ th)
    return {'eta': float(th[0]), 'log_z': float(th[1]), 'loglik': ll(th), 'grad_norm': float(np.abs(x.T @ (w * (y - s)))[free].max())}


def families(anc, w):
    out = {}
    for u, a in anc.items():
        mass = np.bincount(a.numpy().astype(np.int64), weights=w, minlength=len(w))
        out[str(u)] = {'surviving': int((mass > 0).sum()), 'max_mass': float(mass.max()), 'n_family': float(1 / (mass ** 2).sum())}
    return out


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
    fits, diag = {}, {}
    for c in CLASSES:
        big = torch.cat([torch.load(p, map_location='cpu')['logp'][:, c] for p in ref]).double()
        log_z_ref = float(torch.logsumexp(big, 0) - math.log(big.numel()))
        for r in REPS:
            base_all = torch.load(f'{args.run}/l2/base_s{101 + r}_shard0.pt', map_location='cpu')['logp'][:, c].float()
            for n in SIZES:
                lrb = base_all[subset_index(base_all.numel(), n, 500 + r)]
                for pool in ('smc1', 'smcA', 'ctl1', 'ctlA', 'old', 'new'):
                    d = torch.load(pool_file(args.root, args.prev, args.tiltbest, c, r, n, pool), map_location='cpu')
                    lrt = d['logp'][:, c].float()
                    lr = torch.cat([lrb, lrt]).double().numpy()
                    y = np.r_[np.zeros(n), np.ones(n)]
                    k = f'c{c}_n{n}_r{r}_{pool}'
                    fits[k] = {'pow': fit_pow(lr, y, 0.0)}
                    e = {'class': c, 'pool_n': n, 'rep': r, 'pool': pool, 'log_z_ref': log_z_ref,
                         'bar_log_z': est.bar_log_z(lrb, lrt), 'eta_pow': fits[k]['pow']['eta'],
                         'log_r_mean': float(lrt.double().mean())}
                    if pool.startswith('smc'):
                        lm = torch.log_softmax(d['log_w'].double(), 0)
                        m = lm.exp().numpy()
                        fits[k + '_w'] = {'pow': fit_pow_weighted(lr, y, np.r_[np.ones(n), n * m])}
                        e['eta_pow_w'] = fits[k + '_w']['pow']['eta']
                        e['bar_log_z_mass'] = est.bar_log_z_mass(torch.cat([lrb, lrt]), est.union_log_mass(n, lm.float()), 0.5)
                        e['log_r_mean_w'] = float((lm.exp() * lrt.double()).sum())
                    if pool[:3] in ('smc', 'ctl'):
                        g = d['diag']
                        w = torch.softmax(d['log_w'].double(), 0).numpy()
                        e.update({'log_z_smc': g['log_z_smc'], 'ess_final': g['ess'][-1], 'sum_m2': float((w ** 2).sum()),
                                  'n_resample': g['n_resample'], 'resample_steps': [i for i, b in enumerate(g['resampled']) if b],
                                  'n_invalid': g['n_invalid'], 'ess': g['ess'], 'log_c': g['log_c'], 'var_incr': g['var_incr'],
                                  'var_pq': g['var_pq'], 'sig2_g2': g['sig2_g2'], 'switch': g.get('switch'),
                                  'families': families(g['anc'], w), 'check': g['check'], 'seconds': g['seconds']})
                    diag[k] = e
                    print(k, {kk: e[kk] for kk in ('eta_pow', 'bar_log_z', 'log_z_ref') if kk in e},
                          {kk: e.get(kk) for kk in ('eta_pow_w', 'bar_log_z_mass', 'log_z_smc', 'ess_final', 'n_resample')}, flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'eta_fit.json').write_text(json.dumps(fits, indent=1))
    (out / 'pool_diag.json').write_text(json.dumps(diag, indent=1))


if __name__ == '__main__':
    main()
