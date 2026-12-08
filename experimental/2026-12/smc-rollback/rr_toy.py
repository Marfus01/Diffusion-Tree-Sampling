"""Properness check of rr.py on a linear-Gaussian chain with the exact target known (CPU, seconds).

Chain: d = 2, X[0] ~ N(0, I), X[i+1] = ALPHA X[i] + SIG eps (i < n - 1), x_0 = X[n-1]. Potential at state j:
beta_j lambda log p with log p(x0c) = -GAMMA |x0c - M|^2 / 2 and x0c = H X[j] (an imperfect plug-in), x0c = x_0 at the
last state, so the target is pi(x_0) ∝ N(x_0; 0, v I) exp(-GAMMA |x_0 - M|^2 / 2), Gaussian with known mean and second
moment. For every config, R runs of K particles give self-normalized estimates of E[x_0[0]] and E[|x_0|^2]; the
table prints their mean over runs, its standard error, and the exact value. A weighting error shows as a deviation of
many standard errors that base (same K) does not have; the finite-K self-normalization bias is common to all configs.
Usage: python rr_toy.py [--R 4000] [--K 64]
"""
import argparse
import math

import torch

from rr import RRSampler, parse
from schedule_diag import das_beta
from wave1 import Model

N = 50
D = 2
ALPHA, SIG, H, GAMMA = 0.97, 0.35, 0.8, 1.5
M = torch.tensor([1.5, -0.5])


class Diff:
    n_steps = N
    shape = (D,)
    device = 'cpu'

    def prior(self, P, gen):
        return torch.randn((P, D), generator=gen)

    def sigma(self, i):
        return SIG if i < N - 1 else 0.0

    def mean(self, x, i):
        if i == N - 1:
            return x, None, x
        return ALPHA * x, None, H * x


class Clf:
    def logp(self, x0c):
        lp = -GAMMA * ((x0c - M) ** 2).sum(1) / 2
        return torch.stack([lp, torch.zeros_like(lp)], 1)


def exact():
    v = 1.0
    for _ in range(N - 1):
        v = ALPHA ** 2 * v + SIG ** 2
    prec = 1 / v + GAMMA
    mean = GAMMA * M / prec
    return float(mean[0]), float((mean ** 2).sum() + D / prec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--R', type=int, default=4000)
    ap.add_argument('--K', type=int, default=64)
    ap.add_argument('--cfgs', default='base,rr-u_k1,rr-w_k1,rr-u_k4,rr-w_k4,rr-w+pil_k4,resc0.5,resc0.8,resc0.8cap')
    a = ap.parse_args()
    torch.set_default_dtype(torch.float32)
    beta = das_beta(N, 0.8699)
    m1, m2 = exact()
    print(f'exact: E x0[0] = {m1:.4f}, E |x0|^2 = {m2:.4f}')
    for cfg in a.cfgs.split(','):
        model = Model(Diff(), Clf(), 0, 1.0, beta)
        smp = RRSampler(model, parse(cfg), a.R, a.K, 12345, a.K)
        out = smp.run()
        w = torch.softmax(out['log_w'], 1).double()
        x0 = out['x0'].view(a.R, a.K, D).double()
        e1 = (w * x0[..., 0]).sum(1)
        e2 = (w * (x0 ** 2).sum(2)).sum(1)
        se = lambda v: float(v.std() / math.sqrt(v.numel()))  # noqa: E731
        ev = out['events']
        nlazy = sum(e.get('lazy_slots', 0) for e in ev)
        nres = sum(e.get('rescued_slots', 0) * e['runs'] for e in ev)
        print(f'{cfg:14s} E x0[0] {float(e1.mean()):.4f} ± {se(e1):.4f} ({(float(e1.mean()) - m1) / se(e1):+.1f} se)  '
              f'E|x0|^2 {float(e2.mean()):.4f} ± {se(e2):.4f} ({(float(e2.mean()) - m2) / se(e2):+.1f} se)  '
              f'nfe/base {model.nfe / (a.R * a.K * N):.2f}  events/run {sum(e["runs"] for e in ev) / a.R:.2f}  '
              f'lazy/run {nlazy / a.R:.2f}  rescued/run {nres / a.R:.2f}  ess_end {sum(out["ess"]) / a.R / a.K:.2f}')


if __name__ == '__main__':
    main()
