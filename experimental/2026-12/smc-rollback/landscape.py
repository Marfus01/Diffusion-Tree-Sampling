"""Soft value landscape on the CIFAR-10 base chain: the MC value M_t(x_t) = E[p(c | x_0) | x_t] (lambda = 1) at states
of independent base trajectories, and cheap estimators of it at the same states.

Chain as rollback_diag.py: states j = 0..n-1 (n = 50, j = 0 is x_T), t = n - j; step i maps X[i] to
X[i+1] ~ N(mu(X[i], i), sigma_i^2 I); the last step has sigma = 0 and x_0 = x0c(X[n-1]), so R(x_0) = psi_{n-1}.
psi_j(x) = p(c | x0c(x, j)) with x0c the clipped Tweedie mean of state j (one U-Net pass).
Per class, S base trajectories from the prior; at every selected t the state X[j] of each trajectory, with its
cached mu(X[j]) and eps(X[j]), is one unit. Estimators at a unit, each from its own generator:
  mc       B base rollouts from X[j] to x_0 (n - 1 - j passes each), all log R kept.
  tweedie  psi_j(X[j]) (no pass).
  lidar    sum_k q(X[j] | z_k) R(z_k) / sum_k q(X[j] | z_k), q the forward kernel N(sqrt(abar_j) z, (1 - abar_j) I),
           on P disjoint pools of each size of base x_0 samples (rows of a direction-1 base shard, a seeded permutation,
           disjoint across classes); also the Kish ESS of the kernel weights.
  doit     D one-step children y ~ N(mu(X[j]), sigma_j^2 I) scored at x0_hat = (y + (1 - abar_{j+1}) s) / sqrt(abar_{j+1})
           with the parent's score s = -eps(X[j]) / sqrt(1 - abar_j), clipped to [-1, 1] as x0c (no pass).
  child    C one-step children, each scored with its own pass: psi_{j+1}(y) (C passes).
  pilot_L  one base continuation of L steps, psi_{j+L} (L passes); skipped when j + L > n - 1.
Output per class: landscape_c<c>.npz with the log p(c | .) values of every estimator (shapes in the keys' order
[T, S, ...]) and LiDAR's log M_hat and ESS [T, S, P] per pool size; landscape_c<c>.json with timings and passes.
Usage: python landscape.py <L2 model args> --target c --pool <base shard> --out <dir> [--n-states 128 --branches 64]
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

import rollback_diag  # noqa: F401  (puts d1-soft-value on sys.path)
from estimators import kernel_logits
from image_models import Classifier, TFGDiffusion, use_tf32


class Base:
    def __init__(self, diff, clf, target, batch):
        self.diff, self.clf, self.target, self.batch = diff, clf, target, batch
        self.passes = 0

    @torch.no_grad()
    def mean(self, x, i):
        """(mu [P, d], eps [P, d], x0c [P, d]) at state i, microbatched; x [P, d]."""
        out = [self.diff.mean(x[c:c + self.batch].view(-1, *self.diff.shape), i) for c in range(0, x.shape[0], self.batch)]
        self.passes += x.shape[0]
        return tuple(torch.cat([o[k].flatten(1) for o in out]) for k in range(3))

    @torch.no_grad()
    def logp(self, x0):
        """log p(c | x0) [P] float64."""
        return torch.cat([self.clf.logp(x0[c:c + self.batch].view(-1, *self.diff.shape))[:, self.target].double()
                          for c in range(0, x0.shape[0], self.batch)])

    def walk(self, mu, j, ends, gen):
        """Base steps from states j with cached mu(X[j]) [P, d] down to max(ends); returns {k: (X[k], x0c(X[k]))}
        for k in ends (all > j). Passes: max(ends) - j per row."""
        y = mu + self.diff.sigma(j) * torch.randn(mu.shape, generator=gen, device=mu.device)
        out = {}
        for i in range(j + 1, max(ends) + 1):
            m, _, x0c = self.mean(y, i)
            if i in ends:
                out[i] = (y, x0c)
            if i < max(ends):
                y = m + self.diff.sigma(i) * torch.randn(m.shape, generator=gen, device=m.device)
        return out

    def advance(self, mu, j, L, gen):
        """L base steps from states j with cached mu(X[j]) [P, d]; returns log psi_{j+L} of the end states [P]."""
        return self.logp(self.walk(mu, j, [j + L], gen)[j + L][1])


def trajectories(base, S, js, gen):
    """S base trajectories from the prior; {j: (X[j], mu, eps, x0c)} for j in js, each [S, d]."""
    diff = base.diff
    x = diff.prior(S, gen).flatten(1)
    keep = {}
    for i in range(max(js) + 1):
        mu, eps, x0c = base.mean(x, i)
        if i in js:
            keep[i] = (x, mu, eps, x0c)
        x = mu + diff.sigma(i) * torch.randn(x.shape, generator=gen, device=x.device)
    return keep


def generators(seed, c, dev):
    key = seed * 100_003 + 1_000 * c
    return {k: torch.Generator(dev).manual_seed(key + o)
            for o, k in enumerate(('traj', 'mc', 'doit', 'child', 'pilot', 'pilot_long'))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='cifar10')
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--tfg', required=True)
    ap.add_argument('--steps', type=int, required=True)
    ap.add_argument('--clf-kind', required=True)
    ap.add_argument('--clf-path', default=None)
    ap.add_argument('--preprocess', default='unit')
    ap.add_argument('--target', type=int, required=True)
    ap.add_argument('--class-slot', type=int, required=True, help='index of the class among the run, for disjoint pools')
    ap.add_argument('--ts', default='49,39,29,19,9,5')
    ap.add_argument('--n-states', type=int, default=128)
    ap.add_argument('--branches', type=int, default=64)
    ap.add_argument('--doit-n', type=int, default=32)
    ap.add_argument('--children', type=int, default=8)
    ap.add_argument('--pilots', default='1,4,8')
    ap.add_argument('--pool', required=True, help='direction-1 base shard (z, logp of every class)')
    ap.add_argument('--pool-sizes', default='50,100')
    ap.add_argument('--n-pools', type=int, default=10)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--batch', type=int, default=2048)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    use_tf32()
    dev = 'cuda'
    diff = TFGDiffusion(args.model, args.ckpt, args.tfg, args.steps, dev)
    clf = Classifier(args.model, args.clf_kind, args.clf_path, args.tfg, args.preprocess, dev)
    base = Base(diff, clf, args.target, args.batch)
    n, S, c = diff.n_steps, args.n_states, args.target
    ts = [int(t) for t in args.ts.split(',')]
    js = [n - t for t in ts]
    pilots = [int(L) for L in args.pilots.split(',')]
    sizes = [int(k) for k in args.pool_sizes.split(',')]
    gens = generators(args.seed, c, dev)

    pool = torch.load(args.pool, map_location='cpu')
    perm = torch.randperm(pool['z'].shape[0], generator=torch.Generator().manual_seed(args.seed))
    need = args.n_pools * sum(sizes)
    rows = perm[args.class_slot * need:(args.class_slot + 1) * need]
    assert rows.numel() == need, 'pool shard too small for disjoint pools'
    z_pool = pool['z'][rows].flatten(1).to(dev, torch.float64)
    lr_pool = pool['logp'][rows, c].to(dev, torch.float64)

    t0 = time.time()
    keep = trajectories(base, S, js, gens['traj'])
    rec = {'mc': [], 'tweedie': [], 'doit': [], 'child': []} | {f'pilot{L}': [] for L in pilots}
    rec |= {f'lidar{k}_logm': [] for k in sizes} | {f'lidar{k}_ess': [] for k in sizes}
    info = {'args': vars(args), 'ts': ts, 'js': js, 'timestep': [diff.ts[j] for j in js],
            'abar': [diff.abar[j] for j in js], 'pool_rows': rows.tolist(), 'traj_passes': base.passes,
            'pool_mean_R': float(lr_pool.exp().mean()), 'per_t': []}
    print(json.dumps({'class': c, 'traj_s': round(time.time() - t0, 1), 'pool_mean_R': info['pool_mean_R']}), flush=True)
    for t, j in zip(ts, js):
        t1, p0 = time.time(), base.passes
        xj, mu, eps, x0c = keep[j]
        rec['tweedie'].append(base.logp(x0c))
        mc = base.advance(mu.repeat_interleave(args.branches, 0), j, n - 1 - j, gens['mc'])
        rec['mc'].append(mc.view(S, args.branches))
        ap_ = diff.abar_prev[j]
        y = mu.repeat_interleave(args.doit_n, 0)
        y = y + diff.sigma(j) * torch.randn(y.shape, generator=gens['doit'], device=dev)
        score = -eps.repeat_interleave(args.doit_n, 0) / math.sqrt(1 - diff.abar[j])
        rec['doit'].append(base.logp(((y + (1 - ap_) * score) / math.sqrt(ap_)).clamp(-1, 1)).view(S, args.doit_n))
        rec['child'].append(base.advance(mu.repeat_interleave(args.children, 0), j, 1, gens['child']).view(S, args.children))
        for L in pilots:
            v = base.advance(mu, j, L, gens['pilot']) if j + L <= n - 1 else torch.full((S,), float('nan'), device=dev,
                                                                                        dtype=torch.float64)
            rec[f'pilot{L}'].append(v)
        logits = kernel_logits(xj.double(), z_pool, diff.abar[j])
        off = 0
        for k in sizes:
            lg = logits[:, off:off + k * args.n_pools].view(S, args.n_pools, k)
            lr = lr_pool[off:off + k * args.n_pools].view(args.n_pools, k)
            w = torch.softmax(lg, -1)
            rec[f'lidar{k}_logm'].append(torch.logsumexp(lg + lr, -1) - torch.logsumexp(lg, -1))
            rec[f'lidar{k}_ess'].append(1 / (w * w).sum(-1))
            off += k * args.n_pools
        torch.cuda.synchronize()
        m_mc = mc.exp().view(S, -1).mean(1)
        row = {'t': t, 'j': j, 'seconds': round(time.time() - t1, 1), 'passes': base.passes - p0,
               'mean_M_mc': float(m_mc.mean()), 'mean_tweedie': float(rec['tweedie'][-1].exp().mean()),
               'mean_lidar100': float(rec[f'lidar{sizes[-1]}_logm'][-1].exp().mean()),
               'ess_lidar100_median': float(rec[f'lidar{sizes[-1]}_ess'][-1].median()),
               'corr_tweedie_mc': float(torch.corrcoef(torch.stack([m_mc, rec['tweedie'][-1].exp()]))[0, 1])}
        info['per_t'].append(row)
        print(json.dumps({'class': c} | row), flush=True)
    info['seconds'] = time.time() - t0
    info['passes'] = base.passes
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f'landscape_c{c}.npz', **{k: torch.stack(v).cpu().numpy() for k, v in rec.items()},
                        ts=np.array(ts), js=np.array(js), abar=np.array(info['abar']), timestep=np.array(info['timestep']))
    (out / f'landscape_c{c}.json').write_text(json.dumps(info, indent=1))
    print(json.dumps({'class': c, 'seconds': round(info['seconds'], 1), 'passes': base.passes}), flush=True)


if __name__ == '__main__':
    main()
