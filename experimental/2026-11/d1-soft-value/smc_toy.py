"""Consistency check of smc_pool.run_smc on a Gaussian chain where pi*_0 is exact (CPU, float64).

Data N(m0, diag s0^2) in d dimensions, the TFG 50-step DDIM (eta = 1) schedule of image_models with the exact
posterior mean E[x_0 | x_t] in place of the network and no clipping. Every transition is linear-Gaussian, so the
chain's own x_0 marginal p_theta,0 = N(m, diag v) follows by propagating mean and variance, and with the
quadratic reward lambda r(x) = -|x - c|^2 / (2 tau^2) the target pi*_0 ∝ p_theta,0 R is Gaussian with a closed-form
mean, variance and Z. The base subset of the A–b twist is N exact draws from p_theta,0; twist, proposal, window
(timestep > 200), resampling rule and weights are those of the CIFAR pools (smc_pool.run_smc).
Reported per (s, K): error of the weighted mean and variance of the x_0 particles against pi*_0 (max over
coordinates, mean and SD over replicates), log Z_SMC - log Z, ESS and resampling counts, for the SMC run, the
control with its path importance weights, and the control with equal masses (the downstream reading).
Usage: OMP_NUM_THREADS=1 python smc_toy.py --out toy.json
"""
import argparse
import json
import math
import time

import numpy as np
import torch

from image_models import tfg_timesteps
from smc_pool import run_smc


class GaussChain:
    def __init__(self, m0, s0, c, tau, K, gen, steps=50):
        self.m0, self.v0, self.c, self.tau2, self.K = m0, s0 ** 2, c, tau ** 2, K
        self.ts = tfg_timesteps(1000, steps)
        ab = np.cumprod(1 - np.linspace(1e-4, 0.02, 1000))
        self.abar = [float(ab[t]) for t in self.ts]
        self.abar_prev = self.abar[1:] + [1.0]
        self.n_steps = steps
        d = m0.shape[0]
        noisy = [i for i in range(steps) if self.sigma(i) > 0]
        self.slot = {i: k for k, i in enumerate(noisy)}
        self.x_T = torch.randn((K, d), generator=gen, dtype=torch.float64)
        self.eps = torch.randn((len(noisy), K, d), generator=gen, dtype=torch.float64)

    def sigma(self, i):
        a, ap = self.abar[i], self.abar_prev[i]
        return math.sqrt(max((1 - ap) / (1 - a) * (1 - a / ap), 0.0))

    def noise(self, i):
        return self.eps[self.slot[i]]

    def coef(self, i):
        """x0_hat = m0 + k (x - sqrt(a) m0) and mu = sqrt(ap) x0_hat + sqrt(1 - ap - sigma^2) (x - sqrt(a) x0_hat) / sqrt(1 - a)."""
        a = self.abar[i]
        return math.sqrt(a) * self.v0 / (a * self.v0 + 1 - a)

    def x0_hat(self, x, i):
        return self.m0 + self.coef(i) * (x - math.sqrt(self.abar[i]) * self.m0)

    def mean(self, x, i):
        a, ap, s = self.abar[i], self.abar_prev[i], self.sigma(i)
        x0 = self.x0_hat(x, i)
        return math.sqrt(ap) * x0 + math.sqrt(max(1 - ap - s * s, 0.0)) * (x - math.sqrt(a) * x0) / math.sqrt(1 - a)

    def reward(self, x0):
        return -((x0 - self.c) ** 2).sum(-1) / (2 * self.tau2)

    def tweedie(self, x, i, grad):
        x0 = self.x0_hat(x, i)
        lr = self.reward(x0)
        g = -(x0 - self.c) / self.tau2 * self.coef(i) if grad else None
        return self.mean(x, i), lr, g, lr[:, None]

    def marginal(self):
        """Mean and variance of the chain's x_0 (per coordinate), from x_T ~ N(0, I)."""
        m, v = torch.zeros_like(self.m0), torch.ones_like(self.m0)
        for i in range(self.n_steps):
            a, ap, s = self.abar[i], self.abar_prev[i], self.sigma(i)
            k, b = self.coef(i), math.sqrt(max(1 - ap - s * s, 0.0)) / math.sqrt(1 - a)
            A = math.sqrt(ap) * k + b * (1 - math.sqrt(a) * k)
            B = (math.sqrt(ap) - b * math.sqrt(a)) * (self.m0 - k * math.sqrt(a) * self.m0)
            m, v = A * m + B, A * A * v + s * s
        return m, v

    def target(self):
        m, v = self.marginal()
        prec = 1 / v + 1 / self.tau2
        mt, vt = (m / v + self.c / self.tau2) / prec, 1 / prec
        log_z = float((0.5 * torch.log(self.tau2 / (v + self.tau2)) - (m - self.c) ** 2 / (2 * (v + self.tau2))).sum())
        return m, v, mt, vt, log_z


def weighted_moments(x, log_w):
    w = torch.softmax(log_w, 0)[:, None]
    m = (w * x).sum(0)
    return m, (w * (x - m) ** 2).sum(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--d', type=int, default=4)
    ap.add_argument('--sizes', default='100,1000,10000')
    ap.add_argument('--reps', default='16,8,3')
    ap.add_argument('--scales', default='1,4')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    torch.set_num_threads(1)
    d = args.d
    m0, s0 = torch.zeros(d, dtype=torch.float64), torch.ones(d, dtype=torch.float64)
    c = torch.tensor([2.0, -1.5, 1.0, 0.0][:d] + [0.0] * max(0, d - 4), dtype=torch.float64)
    tau = 0.5
    probe = GaussChain(m0, s0, c, tau, 1, torch.Generator().manual_seed(0))
    m, v, mt, vt, log_z = probe.target()
    a_steps = {i for i in range(probe.n_steps) if probe.ts[i] > 200}
    res = {'setting': {'d': d, 'c': c.tolist(), 'tau': tau, 'p_theta0_mean': m.tolist(), 'p_theta0_var': v.tolist(),
                       'target_mean': mt.tolist(), 'target_var': vt.tolist(), 'log_z': log_z}, 'runs': []}
    print(json.dumps(res['setting']), flush=True)
    for s in map(float, args.scales.split(',')):
        for K, reps in zip(map(int, args.sizes.split(',')), map(int, args.reps.split(','))):
            for rep in range(reps):
                t0 = time.time()
                g = torch.Generator().manual_seed(1000 * K + rep)
                zb = m + v.sqrt() * torch.randn((K, d), generator=g, dtype=torch.float64)
                lrb = probe.reward(zb)
                row = {'s': s, 'K': K, 'rep': rep}
                for kind in ('smc', 'ctl'):
                    chain = GaussChain(m0, s0, c, tau, K, torch.Generator().manual_seed(K * 7 + rep))
                    x0, lw, rec = run_smc(chain, zb, lrb, s, a_steps, kind == 'smc', torch.Generator().manual_seed(rep))
                    variants = {'smc': lw} if kind == 'smc' else {'ctl_is': lw, 'ctl_equal': torch.zeros_like(lw)}
                    for name, w in variants.items():
                        mm, vv = weighted_moments(x0, w)
                        row[name] = {'mean_err': float((mm - mt).abs().max()), 'var_err': float((vv - vt).abs().max()),
                                     'ess': float(1 / (torch.softmax(w, 0) ** 2).sum())}
                    row[kind if kind == 'smc' else 'ctl_is'].update({
                        'log_z_err': rec['log_z_smc'] - log_z, 'n_resample': rec['n_resample'],
                        'telescoping': float((rec['path_log_w'] - rec['log_f_final'] - rec['path_log_pq']).abs().max()),
                        'terminal': float((chain.reward(x0) - rec['log_f_final']).abs().max())})
                row['seconds'] = time.time() - t0
                res['runs'].append(row)
                print(json.dumps(row), flush=True)
    summ = []
    for s in map(float, args.scales.split(',')):
        for K in map(int, args.sizes.split(',')):
            rs = [r for r in res['runs'] if r['s'] == s and r['K'] == K]
            e = {'s': s, 'K': K, 'reps': len(rs)}
            for name in ('smc', 'ctl_is', 'ctl_equal'):
                for m_ in ('mean_err', 'var_err', 'ess') + (('log_z_err',) if name != 'ctl_equal' else ()):
                    vals = np.array([r[name][m_] for r in rs])
                    e[f'{name}_{m_}'] = [float(vals.mean()), float(vals.std())]
            e['smc_n_resample'] = float(np.mean([r['smc']['n_resample'] for r in rs]))
            e['max_telescoping'] = max(max(r['smc']['telescoping'], r['ctl_is']['telescoping']) for r in rs)
            e['max_terminal'] = max(max(r['smc']['terminal'], r['ctl_is']['terminal']) for r in rs)
            summ.append(e)
            print(json.dumps(e), flush=True)
    res['summary'] = summ
    with open(args.out, 'w') as f:
        json.dump(res, f, indent=1)


if __name__ == '__main__':
    main()
