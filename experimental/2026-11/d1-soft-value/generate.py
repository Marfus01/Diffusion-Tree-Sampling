"""Pools and held-out trajectories for levels 2 and 3 (refine-logs/EXPERIMENT_PLAN.md 块 2–6).

Modes, each writing <out>/<mode>_s<seed>_shard<k>.pt:
  base   unguided samples of the base chain: endpoints z and log p(c | z) for every class.
  lidar  tilt pool generated with the A–b (LiDAR) estimate on a base pool as guidance,
         x_prev = mu + sigma^2 s g_hat + sigma z (s = --scale), for class --target with lambda = 1; optionally on a
         subset of --pool-n base samples (subset_index) and only at steps whose timestep exceeds
         --guide-t-min.
  traj   held-out base trajectories (实验设定 §5.1): at the steps nearest to --band-abar, the parent
         X, eps_theta(X), and S_X(Y) = J_mu(X)^T (Y - mu(X)) / sigma^2 for the successor Y the chain
         actually takes; the endpoint's log p(c | Z0) for every class.
Every shard draws from its own generator seeded by (seed, shard), so trajectories, pools and any
children drawn later use independent random numbers.
"""
import argparse
import json
import time
from pathlib import Path

import torch

import estimators as est
from image_models import Classifier, TFGDiffusion, use_tf32


def subset_index(n_total, n, seed):
    """The first n of a seeded permutation of range(n_total); a larger n with the same seed extends
    the smaller subset, so the 2N base subset of downstream.py contains the N subset."""
    return torch.randperm(n_total, generator=torch.Generator().manual_seed(seed))[:n]


def load_pool(paths, target, lam, device):
    """Concatenated base-pool shards: (z [N, d] float32, log R [N])."""
    parts = [torch.load(p, map_location='cpu') for p in paths]
    z = torch.cat([p['z'] for p in parts]).flatten(1).float().to(device)
    log_r = lam * torch.cat([p['logp'][:, target] for p in parts]).to(device)
    return z, log_r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['base', 'lidar', 'traj'], required=True)
    ap.add_argument('--model', choices=['cifar10', 'imagenet256'], required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--tfg', required=True)
    ap.add_argument('--steps', type=int, required=True)
    ap.add_argument('--clf-kind', required=True)
    ap.add_argument('--clf-path', default=None)
    ap.add_argument('--preprocess', default='unit')
    ap.add_argument('--n', type=int, required=True, help='samples in this shard')
    ap.add_argument('--batch', type=int, required=True)
    ap.add_argument('--grad-batch', type=int, default=None, help='batch of the VJP at band steps (traj)')
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--out', required=True)
    ap.add_argument('--base-pool', nargs='*', default=[], help='base shards guiding the lidar mode')
    ap.add_argument('--target', type=int, default=None)
    ap.add_argument('--lam', type=float, default=1.0)
    ap.add_argument('--band-abar', default='0.01,0.02,0.05,0.1,0.2,0.5')
    ap.add_argument('--half-traj', action='store_true', help='store eps and S of trajectories in float16')
    ap.add_argument('--pool-n', type=int, default=None, help='guide with a subset of this many base samples (lidar)')
    ap.add_argument('--pool-seed', type=int, default=0)
    ap.add_argument('--guide-t-min', type=int, default=-1, help='guide only at steps with timestep > this (lidar)')
    ap.add_argument('--scale', type=float, default=1.0, help='coefficient s on the guidance term (lidar)')
    args = ap.parse_args()
    use_tf32()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = 'cuda'
    diff = TFGDiffusion(args.model, args.ckpt, args.tfg, args.steps, dev)
    clf = Classifier(args.model, args.clf_kind, args.clf_path, args.tfg, args.preprocess, dev)
    gen = torch.Generator(dev).manual_seed(args.seed * 100_003 + args.shard)
    bands = sorted({min(range(diff.n_steps), key=lambda i: abs(diff.abar[i] - float(a)))
                    for a in args.band_abar.split(',')})
    if args.mode == 'lidar':
        zb, lrb = load_pool(args.base_pool, args.target, args.lam, dev)
        if args.pool_n is not None:
            idx = subset_index(zb.shape[0], args.pool_n, args.pool_seed).to(dev)
            zb, lrb = zb[idx], lrb[idx]

    rec = {k: [] for k in ('z', 'logp', 'X', 'eps', 'S')}
    t0 = time.time()
    for b0 in range(0, args.n, args.batch):
        nb = min(args.batch, args.n - b0)
        x = diff.prior(nb, gen)
        Xs, Es, Ss = [], [], []
        for i in range(diff.n_steps):
            if args.mode == 'traj' and i in bands:
                gb = args.grad_batch or nb
                y, eps_i, S_i = [], [], []
                for c0 in range(0, nb, gb):
                    xc = x[c0:c0 + gb].detach().requires_grad_(True)
                    mu, eps, _ = diff.mean(xc, i)
                    yc = diff.step(mu.detach(), i, gen)
                    v = (yc - mu.detach()) / diff.sigma(i) ** 2
                    S_i.append(torch.autograd.grad(mu, xc, v)[0])
                    y.append(yc), eps_i.append(eps.detach())
                lo = torch.float16 if args.half_traj else torch.float32
                Xs.append(x.detach().cpu()), Es.append(torch.cat(eps_i).to(lo).cpu()), Ss.append(torch.cat(S_i).to(lo).cpu())
                x = torch.cat(y)
                continue
            with torch.no_grad():
                mu, _, _ = diff.mean(x, i)
                shift = None
                if args.mode == 'lidar' and diff.ts[i] > args.guide_t_min:
                    shift = args.scale * est.pool_gradient(x.flatten(1), zb, lrb, diff.abar[i])[0].view_as(x)
                x = diff.step(mu, i, gen, shift)
        with torch.no_grad():
            rec['logp'].append(clf.logp(x).cpu())
        if args.mode == 'traj':
            rec['X'].append(torch.stack(Xs, 1)), rec['eps'].append(torch.stack(Es, 1)), rec['S'].append(torch.stack(Ss, 1))
        else:
            rec['z'].append(x.half().cpu())
        print(f'{b0 + nb}/{args.n} {time.time() - t0:.0f} s', flush=True)

    res = {k: torch.cat(v) for k, v in rec.items() if v}
    res['meta'] = {'args': vars(args), 'bands': bands, 'abar': [diff.abar[i] for i in bands],
                   'abar_prev': [diff.abar_prev[i] for i in bands], 'sigma': [diff.sigma(i) for i in bands],
                   'ts': [diff.ts[i] for i in bands], 'seconds': time.time() - t0}
    name = f'{args.mode}' + (f'_c{args.target}' if args.mode == 'lidar' else '') + f'_s{args.seed}_shard{args.shard}.pt'
    torch.save(res, out / name)
    print(json.dumps({'saved': str(out / name), 'seconds': time.time() - t0}))


if __name__ == '__main__':
    main()
