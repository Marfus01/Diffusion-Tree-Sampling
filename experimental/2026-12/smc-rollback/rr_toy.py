"""Properness check of rr.py on a linear-Gaussian chain with the exact target known (CPU, seconds).

Chain: d = 2, X[0] ~ N(0, I), X[i+1] = ALPHA X[i] + SIG eps (i < n - 1), x_0 = X[n-1]. Potential at state j:
beta_j lambda log p with log p(x0c) = -GAMMA |x0c - M|^2 / 2 and x0c = H X[j] (an imperfect plug-in), x0c = x_0 at the
last state, so the target is pi(x_0) ∝ N(x_0; 0, v I) exp(-GAMMA |x_0 - M|^2 / 2), Gaussian with known mean and second
moment. For every config and K, R runs of K particles give self-normalized estimates of E[x_0[0]] and E[|x_0|^2]; the
table prints their mean over runs, its standard error and the deviation from the exact value. The self-normalization
bias is O(1/K) with a config-dependent constant, so the check is the decay of the deviation with K: a weighting error
leaves a deviation that does not shrink.
Usage: python rr_toy.py [--R 2000] [--K 32,256]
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


def check(cfg, R, K, beta, m1, m2):
    model = Model(Diff(), Clf(), 0, 1.0, beta)
    out = RRSampler(model, parse(cfg), R, K, 12345, K).run()
    w = torch.softmax(out['log_w'], 1).double()
    x0 = out['x0'].view(R, K, D).double()
    e1 = (w * x0[..., 0]).sum(1)
    e2 = (w * (x0 ** 2).sum(2)).sum(1)
    ev = out['events']
    nlazy = sum(e.get('lazy_slots', 0) for e in ev)
    nres = sum(e.get('rescued_slots', 0) * e['runs'] for e in ev)
    cols = []
    for v, m in ((e1, m1), (e2, m2)):
        se = float(v.std() / math.sqrt(v.numel()))
        cols.append(f'{float(v.mean()) - m:+.4f} ± {se:.4f} ({(float(v.mean()) - m) / se:+.1f} se)')
    print(f'{cfg:12s} K={K:4d}  dev E x0[0] {cols[0]}  dev E|x0|^2 {cols[1]}  nfe/base {model.nfe / (R * K * N):.2f}  '
          f'events/run {sum(e["runs"] for e in ev) / R:.2f}  lazy/run {nlazy / R:.2f}  rescued/run {nres / R:.2f}  '
          f'ess_end {sum(out["ess"]) / R / K:.2f}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--R', type=int, default=2000)
    ap.add_argument('--K', default='32,256')
    ap.add_argument('--cfgs', default='base,rr-u_k1,rr-w_k1,rr-u_k4,rr-w_k4,rr-w+pil_k4,resc0.5,resc0.8,resc0.8cap')
    a = ap.parse_args()
    beta = das_beta(N, 0.8699)
    m1, m2 = exact()
    print(f'exact: E x0[0] = {m1:.4f}, E |x0|^2 = {m2:.4f}')
    for cfg in a.cfgs.split(','):
        for K in (int(v) for v in a.K.split(',')):
            check(cfg, a.R, K, beta, m1, m2)


if __name__ == '__main__':
    main()
