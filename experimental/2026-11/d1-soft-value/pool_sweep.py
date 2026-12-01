"""Pool-size sweep of the level-2 estimator comparison (CIFAR-10), on held-out trajectories that also
cover the first, noisiest sampling steps.

For each pool size N the base and the tilt pool are each subsampled to N particles without
replacement, K_N times independently (K_N = 1 when N is the full pool). On every subset: the five
estimators of estimators.estimate_all (A–b and B–c on N particles, the mixture, the concatenated pool
and the weighted average on 2N) and A–b on a base subset of 2N particles that contains the N-subset
(lidar_2n, the particle count of the mixture; only while 2N fits in the base pool).

Stored per band, configuration k and N, averaged over the K_N subsets (float32, [T]):
  a_{k}_N{N} = ||g_k||^2,  b_{k}_N{N} = <g_k, S_X(Y)>.
The paired loss of 实验设定 §5.1 is linear in a and b, so these averages give the loss expected over
pool draws, also for a scaled estimator c g_k (loss c^2 a - 2 c b with c shared by the subsets).
Also stored: ess_lidar_N{N}, ess_mix_N{N} (subset-mean Kish ESS of the base-kernel and mixture weights)
and subloss_{k}_N{N} = [K_N] test-split means of R (a - 2 b) per subset, for the spread over pool draws.
"""
import argparse
import time
from pathlib import Path

import torch

import estimators as est
from eval_offline import load_shards, pool_from
from image_models import use_tf32


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--traj', nargs='+', required=True)
    ap.add_argument('--base', nargs='+', required=True)
    ap.add_argument('--tilt', nargs='*', default=[])
    ap.add_argument('--tilt-sir', nargs='*', default=[], help='extra base shards resampled by R into the tilt pool')
    ap.add_argument('--n-tilt', type=int, default=None)
    ap.add_argument('--target', type=int, required=True)
    ap.add_argument('--lam', type=float, default=1.0)
    ap.add_argument('--sizes', default='10,100,1000,10000')
    ap.add_argument('--subsets', type=int, default=10)
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--seed', type=int, default=7, help='same default as eval_offline.py, so the SIR pool is identical')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    use_tf32()
    dev = args.device
    t0 = time.time()

    traj = load_shards(args.traj)
    meta = traj[0]['meta']
    X = torch.cat([p['X'] for p in traj])
    S = torch.cat([p['S'] for p in traj])
    log_R = args.lam * torch.cat([p['logp'][:, args.target] for p in traj]).double()
    del traj
    T = X.shape[0]
    R = torch.exp(log_R)
    test = torch.arange(T) % 2 == 1

    zb, lrb = pool_from(args.base, args.target, args.lam, dev)
    if args.tilt:
        zt, lrt = pool_from(args.tilt, args.target, args.lam, dev)
    else:                                                   # as in eval_offline.py
        z_ex, lr_ex = pool_from(args.tilt_sir, args.target, args.lam, dev)
        g_sir = torch.Generator(dev).manual_seed(args.seed)
        idx = torch.multinomial(torch.softmax(lr_ex, 0), args.n_tilt, replacement=True, generator=g_sir)
        zt, lrt = z_ex[idx], lr_ex[idx]
        del z_ex, lr_ex
    nb, nt = zb.shape[0], zt.shape[0]

    g = torch.Generator(dev).manual_seed(args.seed + 2)
    subsets = {}
    for n in [int(v) for v in args.sizes.split(',')]:
        k_n = 1 if n >= min(nb, nt) else args.subsets
        subsets[n] = []
        for _ in range(k_n):
            pb = torch.randperm(nb, generator=g, device=dev)
            it = torch.randperm(nt, generator=g, device=dev)[:n]
            pools = est.Pools.build(zb[pb[:n]], lrb[pb[:n]], zt[it], lrt[it])
            subsets[n].append((pools, pb[:2 * n] if 2 * n <= nb else None))

    out = {'meta': {'traj_meta': meta, 'args': vars(args), 'T': T,
                    'subsets': {n: len(v) for n, v in subsets.items()}}, 'log_R': log_R, 'bands': []}
    for j, step in enumerate(meta['bands']):
        abar = meta['abar'][j]
        rec, subloss = {}, {}
        for q0 in range(0, T, args.batch):
            x = X[q0:q0 + args.batch, j].to(dev).flatten(1)
            s = S[q0:q0 + args.batch, j].to(dev).flatten(1)
            r, tm = R[q0:q0 + args.batch], test[q0:q0 + args.batch]
            for n, lst in subsets.items():
                acc = {}
                for si, (pools, i2) in enumerate(lst):
                    gk, aux = est.estimate_all(x, pools, abar)
                    if i2 is not None:
                        gk['lidar_2n'] = est.same_pool(est.kernel_logits(x, zb[i2], abar), lrb[i2], zb[i2], abar)[0]
                    w_b = torch.softmax(est.kernel_logits(x, pools.z[pools.base], abar, pools.z_sq[pools.base]), -1)
                    for key, v in (('ess_lidar', est.ess(w_b)), ('ess_mix', aux['ess_mix'])):
                        acc[key] = acc.get(key, 0) + v.double().cpu()
                    for k, gv in gk.items():
                        a_ = (gv * gv).sum(-1).double().cpu()
                        b_ = (gv * s).sum(-1).double().cpu()
                        acc[f'a_{k}'] = acc.get(f'a_{k}', 0) + a_
                        acc[f'b_{k}'] = acc.get(f'b_{k}', 0) + b_
                        sl = subloss.setdefault(f'subloss_{k}_N{n}', torch.zeros(len(lst), dtype=torch.float64))
                        sl[si] += float((r * (a_ - 2 * b_))[tm].sum())
                for key, v in acc.items():
                    rec.setdefault(f'{key}_N{n}', []).append((v / len(lst)).float())
        n_test = int(test.sum())
        out['bands'].append({'step': step, 'abar': abar, **{k: torch.cat(v) for k, v in rec.items()},
                             **{k: v / n_test for k, v in subloss.items()}})
        print(f'band {j} (step {step}, abar {abar:.2e}) done, {time.time() - t0:.0f} s', flush=True)
    out['meta']['seconds'] = time.time() - t0
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, args.out)
    print(f'saved {args.out} in {out["meta"]["seconds"]:.0f} s')


if __name__ == '__main__':
    main()
