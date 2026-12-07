"""Correctness check of lavr.py on a 2-D Gaussian mixture with an exact denoiser (CPU, seconds).

Data: four components N(m_k, 0.5^2 I), m_k = (+-2, +-2), equal weights; the same 50-step chain as the CIFAR runs
(TFG's linear-beta schedule, DDIM eta = 1) with the exact posterior mean of the mixture as x0c (no clipping).
Reward: log p(c = 1 | x) = log sigmoid(2.5 (x_1 + x_2) - 6), lambda = 1, so pi*_0 puts most mass on (2, 2).
Truth: E[x_0] and E[x_0^2] under the base chain's own terminal law tilted by R, from N_TRUTH base-chain samples.
Each config: REPS independent runs of K particles; the self-normalised terminal estimate of every run; z-score of the
run mean against the truth (sd over runs / sqrt(REPS)). Also: the NFE of every set against the count implied by its
events, and defplug0 against base on the same seeds (identical draws expected).
Usage: python lavr_toy.py [--K 1024 --reps 16]
"""
import argparse
import json
import math

import numpy as np
import torch

from lavr import LASampler, parse
from wave1 import Model

M = torch.tensor([[2., 2.], [2., -2.], [-2., 2.], [-2., -2.]], dtype=torch.float64)
S2 = 0.25


def tfg_abar(train=1000, steps=50):
    stride = (train - 1) / (steps - 1)
    ts = sorted({round(i * stride) for i in range(steps)}, reverse=True)
    abar = np.cumprod(1 - np.linspace(1e-4, 0.02, train))
    return ts, [float(abar[t]) for t in ts]


class ToyDiffusion:
    def __init__(self, device='cpu'):
        self.ts, self.abar = tfg_abar()
        self.abar_prev = self.abar[1:] + [1.0]
        self.n_steps = len(self.ts)
        self.shape = (2,)
        self.device = device

    def sigma(self, i):
        a, ap = self.abar[i], self.abar_prev[i]
        return math.sqrt(max((1 - ap) / (1 - a) * (1 - a / ap), 0.0))

    def x0_post(self, x, i):
        a = self.abar[i]
        xd = x.double()
        var = a * S2 + 1 - a
        d2 = ((xd[:, None, :] - math.sqrt(a) * M[None]) ** 2).sum(-1)
        w = torch.softmax(-d2 / (2 * var), 1)
        cond = M[None] + (math.sqrt(a) * S2 / var) * (xd[:, None, :] - math.sqrt(a) * M[None])
        return (w[:, :, None] * cond).sum(1).to(x.dtype)

    def mean(self, x, i, eps=None):
        a, ap, s = self.abar[i], self.abar_prev[i], self.sigma(i)
        x0 = self.x0_post(x, i)
        eps_c = (x - math.sqrt(a) * x0) / math.sqrt(1 - a)
        return math.sqrt(ap) * x0 + math.sqrt(max(1 - ap - s * s, 0.0)) * eps_c, eps_c, x0

    def prior(self, n, generator):
        return torch.randn((n, 2), generator=generator, device=self.device)


class ToyClf:
    def logp(self, x0):
        l1 = torch.nn.functional.logsigmoid(2.5 * (x0[:, 0] + x0[:, 1]) - 6)
        l0 = torch.nn.functional.logsigmoid(-(2.5 * (x0[:, 0] + x0[:, 1]) - 6))
        return torch.stack([l0, l1], 1)


def truth(diff, clf, n):
    g = torch.Generator().manual_seed(12345)
    x = diff.prior(n, g)
    for i in range(diff.n_steps):
        mu, _, x0 = diff.mean(x, i)
        if i == diff.n_steps - 1:
            x = mu
        else:
            x = mu + diff.sigma(i) * torch.randn(x.shape, generator=g)
    lr = clf.logp(x)[:, 1].double()
    w = torch.softmax(lr, 0)
    xd = x.double()
    return (w[:, None] * xd).sum(0), (w[:, None] * xd ** 2).sum(0), float(1 / (w * w).sum())


def expected_nfe(spec, events, P, K, n):
    """n passes per slot on the main chain; a jump of L' states saves K L' main-chain passes per run and costs L' per
    pilot, plus K L' per run for the regenerated blocks."""
    tot = n * P
    if spec['kind'] != 'la':
        return tot
    for e in events:
        Lp = e['jump_to'] - e['state']
        tot += e['pilots'] * Lp - e['runs'] * K * Lp
        if spec['cont'] == 'regen':
            tot += e['runs'] * K * Lp
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--K', type=int, default=1024)
    ap.add_argument('--reps', type=int, default=16)
    ap.add_argument('--n-truth', type=int, default=400_000)
    ap.add_argument('--cfgs', default=None, help='comma-separated subset')
    args = ap.parse_args()
    diff, clf = ToyDiffusion(), ToyClf()
    m1, m2, ess_t = truth(diff, clf, args.n_truth)
    print(json.dumps({'truth_mean': m1.tolist(), 'truth_m2': m2.tolist(), 'truth_ess': round(ess_t)}), flush=True)
    cfgs = ['base', 'defplug0.0', 'defplug0.1', 'defplug0.3', 'la-reuse_L1n1', 'la-reuse_L4n4', 'la-regen_L4n4',
            'def0.1-reuse_L4n4', 'def0.3-reuse_L4n4', 'anti-reuse_L4n4', 'rms-reuse_L4n4', 'crn-regen_L4n4',
            'alloc-regen_L4n4', 'anti+rms-reuse_L10n8', 'crn+anti-regen_L1n2', 'rms+alloc+def0.3-regen_L4n8',
            'la-reuse_L10n2', 'la-regen_L10n8']
    if args.cfgs:
        cfgs = ['base', 'defplug0.0'] + [c for c in args.cfgs.split(',') if c not in ('base', 'defplug0.0')]
    beta = [1.0] * diff.n_steps
    outs = {}
    worst = 0.0
    for cfg in cfgs:
        spec = {'kind': 'defplug', 'alpha': 0.0} if cfg == 'defplug0.0' else parse(cfg)
        model = Model(diff, clf, 1, 1.0, beta, batch=1 << 20)
        smp = LASampler(model, spec, args.reps, args.K, 777, args.K)
        out = smp.run()
        w = torch.softmax(out['log_w'], 1)
        x0 = out['x0'].view(args.reps, args.K, 2).double()
        est = (w[:, :, None] * x0).sum(1)
        est2 = (w[:, :, None] * x0 ** 2).sum(1)
        z1 = ((est.mean(0) - m1) / (est.std(0) / math.sqrt(args.reps))).abs().max()
        z2 = ((est2.mean(0) - m2) / (est2.std(0) / math.sqrt(args.reps))).abs().max()
        exp_nfe = expected_nfe(spec, out['events'], args.reps * args.K, args.K, diff.n_steps)
        outs[cfg] = out
        worst = max(worst, float(z1), float(z2))
        print(json.dumps({'cfg': cfg, 'mean': [round(v, 4) for v in est.mean(0).tolist()],
                          'z_mean': round(float(z1), 2), 'z_m2': round(float(z2), 2),
                          'nfe_ratio': round(model.nfe / (diff.n_steps * args.reps * args.K), 3),
                          'nfe_matches_events': model.nfe == exp_nfe, 'events': len(out['events']),
                          'ess_final_frac': round(float(np.mean(out['ess'])) / args.K, 3),
                          'n_fam40': round(float(np.mean(out['n_fam'][40])), 1)}), flush=True)
    same = bool(torch.equal(outs['base']['draws'], outs['defplug0.0']['draws'])) and \
        bool(torch.allclose(outs['base']['x0'], outs['defplug0.0']['x0']))
    print(json.dumps({'defplug0_equals_base': same, 'max_abs_z': round(worst, 2)}), flush=True)


if __name__ == '__main__':
    main()
