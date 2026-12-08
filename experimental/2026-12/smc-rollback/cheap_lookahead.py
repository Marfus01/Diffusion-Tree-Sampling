"""Two cheap stand-ins for a long lookahead, on the landscape.py states (same seed, replayed).

Chain, states and generators as landscape.py: state j (j = 0 is x_T, t = n - j), cached mu(X[j]), eps(X[j]).
  pool     shared base x_0 pool, the LiDAR form sum_k q(X[j] | z_k) R(z_k) / sum_k q(X[j] | z_k) with the forward
           kernel q = N(sqrt(abar_j) z, (1 - abar_j) I); the pool rows are the union of the given base shards (classes
           share the rows, only log p(c | z) differs), split by a seeded permutation into P disjoint pools of each size
           (P = min(n_pools, rows // size)); also the Kish ESS of the kernel weights. No U-Net pass.
  few-step DDIM from X[j] to x_0 with m denoiser evaluations at the grid states i_0 = j < i_1 < ... < i_{m-1} = n - 1,
           i_k = j + round(k (n - 1 - j) / (m - 1)); the jump i_k -> i_{k+1} is TFG's clipped DDIM update with
           a = abar[i_k], a' = abar[i_{k+1}], sigma^2 = eta^2 (1 - a') / (1 - a) (1 - a / a'), and x_0 = x0c(X[i_{m-1}])
           as at the end of the base chain. The evaluation at j is cached, so a path costs m - 1 passes.
           eta = 0: one path per state; eta = 1: F paths per state. ode_full: eta = 0 over every remaining grid state
           (n - 1 - j passes).
Replay check: log p(c | x0c(X[j])) against the stored Tweedie value of the landscape run.
Output per class: cheap_c<c>.npz ([T, ...] in the order of --ts), cheap_c<c>.json (timings, passes, replay check).
Usage: python cheap_lookahead.py <L2 model args> --target c --src <landscape run> --pools <shard,...> --out <dir>
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

import landscape
from estimators import kernel_logits
from image_models import Classifier, TFGDiffusion, use_tf32


def grid(j, n, m):
    return [j + round(k * (n - 1 - j) / (m - 1)) for k in range(m)]


@torch.no_grad()
def ddim_path(base, x, eps, idx, eta, gen):
    """x0c at the end of the clipped DDIM path over grid states idx (eps at idx[0] given); x, eps [P, d]."""
    diff = base.diff
    for a_i, b_i in zip(idx[:-1], idx[1:]):
        a, ap = diff.abar[a_i], diff.abar[b_i]
        x0c = diff.x0_hat(x, eps, a_i).clamp(-1, 1)
        eps_c = (x - math.sqrt(a) * x0c) / math.sqrt(1 - a)
        s = eta * math.sqrt(max((1 - ap) / (1 - a) * (1 - a / ap), 0.0))
        x = math.sqrt(ap) * x0c + math.sqrt(max(1 - ap - s * s, 0.0)) * eps_c
        if s > 0:
            x = x + s * torch.randn(x.shape, generator=gen, device=x.device)
        _, eps, _ = base.mean(x, b_i)
    return diff.x0_hat(x, eps, idx[-1]).clamp(-1, 1)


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
    ap.add_argument('--src', required=True, help='landscape.py run directory (replay check)')
    ap.add_argument('--ts', default='39,29,19')
    ap.add_argument('--n-states', type=int, default=128)
    ap.add_argument('--pools', required=True, help='comma-separated base shards (z, logp of every class)')
    ap.add_argument('--pool-sizes', default='100,300,1000,3000,10000,80000')
    ap.add_argument('--n-pools', type=int, default=10)
    ap.add_argument('--ms', default='2,3,5')
    ap.add_argument('--sde-paths', type=int, default=8)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--pool-seed', type=int, default=7)
    ap.add_argument('--batch', type=int, default=2048)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    use_tf32()
    dev = 'cuda'
    diff = TFGDiffusion(args.model, args.ckpt, args.tfg, args.steps, dev)
    clf = Classifier(args.model, args.clf_kind, args.clf_path, args.tfg, args.preprocess, dev)
    base = landscape.Base(diff, clf, args.target, args.batch)
    n, S, c = diff.n_steps, args.n_states, args.target
    ts = [int(t) for t in args.ts.split(',')]
    js = [n - t for t in ts]
    ms = [int(m) for m in args.ms.split(',')]
    sizes = [int(k) for k in args.pool_sizes.split(',')]
    gens = landscape.generators(args.seed, c, dev)
    few_gen = torch.Generator(dev).manual_seed(args.seed * 100_003 + 1_000 * c + 50)

    zs, lrs = [], []
    for p in args.pools.split(','):
        d = torch.load(p, map_location='cpu')
        zs.append(d['z'].flatten(1)), lrs.append(d['logp'][:, c])
    z_all, lr_all = torch.cat(zs), torch.cat(lrs).double()
    perm = torch.randperm(z_all.shape[0], generator=torch.Generator().manual_seed(args.pool_seed))
    z_all = z_all[perm].to(dev, torch.float64)
    lr_all = lr_all[perm].to(dev)
    z_sq = (z_all * z_all).sum(-1)
    n_rows = z_all.shape[0]
    n_pools = {k: min(args.n_pools, n_rows // k) for k in sizes}

    src = np.load(Path(args.src) / f'landscape_c{c}.npz')
    src_t = [int(t) for t in src['ts']]

    t0 = time.time()
    keep = landscape.trajectories(base, S, js, gens['traj'])
    rec = {'tweedie': [], 'ode_full': []} | {f'ode{m}': [] for m in ms} | {f'sde{m}': [] for m in ms}
    rec |= {f'pool{k}_logm': [] for k in sizes} | {f'pool{k}_ess': [] for k in sizes}
    info = {'args': vars(args), 'ts': ts, 'js': js, 'pool_rows': n_rows, 'n_pools': n_pools,
            'grids': {m: {t: grid(j, n, m) for t, j in zip(ts, js)} for m in ms}, 'traj_passes': base.passes,
            'per_t': []}
    for t, j in zip(ts, js):
        t1, p0 = time.time(), base.passes
        xj, mu, eps, x0c = keep[j]
        tw = base.logp(x0c)
        rec['tweedie'].append(tw)
        ref = torch.as_tensor(src['tweedie'][src_t.index(t)], device=dev, dtype=torch.float64)
        replay = float((tw - ref).abs().max())

        logits = kernel_logits(xj.double(), z_all, diff.abar[j], z_sq)
        for k in sizes:
            P = n_pools[k]
            lg = logits[:, :P * k].view(S, P, k)
            lr = lr_all[:P * k].view(P, k)
            w = torch.softmax(lg, -1)
            rec[f'pool{k}_logm'].append(torch.logsumexp(lg + lr, -1) - torch.logsumexp(lg, -1))
            rec[f'pool{k}_ess'].append(1 / (w * w).sum(-1))
        del logits

        passes = {}
        for m in ms:
            idx = grid(j, n, m)
            p1 = base.passes
            rec[f'ode{m}'].append(base.logp(ddim_path(base, xj, eps, idx, 0.0, few_gen)))
            F = args.sde_paths
            x0 = ddim_path(base, xj.repeat_interleave(F, 0), eps.repeat_interleave(F, 0), idx, 1.0, few_gen)
            rec[f'sde{m}'].append(base.logp(x0).view(S, F))
            passes[f'm{m}'] = (base.passes - p1) / S
        p1 = base.passes
        rec['ode_full'].append(base.logp(ddim_path(base, xj, eps, list(range(j, n)), 0.0, few_gen)))
        passes['ode_full'] = (base.passes - p1) / S
        torch.cuda.synchronize()
        row = {'t': t, 'j': j, 'seconds': round(time.time() - t1, 1), 'passes_per_state': passes,
               'replay_max_abs_logp': replay,
               'ess_median': {k: float(rec[f'pool{k}_ess'][-1].median()) for k in sizes}}
        info['per_t'].append(row)
        print(json.dumps({'class': c} | row), flush=True)
    info['seconds'] = time.time() - t0
    info['passes'] = base.passes
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    arrays = {k: torch.stack(v).cpu().numpy() for k, v in rec.items()}
    np.savez_compressed(out / f'cheap_c{c}.npz', **arrays, ts=np.array(ts), js=np.array(js))
    (out / f'cheap_c{c}.json').write_text(json.dumps(info, indent=1))
    print(json.dumps({'class': c, 'seconds': round(info['seconds'], 1), 'passes': base.passes}), flush=True)


if __name__ == '__main__':
    main()
