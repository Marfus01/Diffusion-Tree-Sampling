"""Transfer-weighted offline loss on the level-2 held-out trajectories, with the pools of the end-to-end runs.

A shift delta of x_t, followed by the base chain, moves the posterior mean of the endpoint by J_t delta to
first order, where J_t = d x0_hat / d x_t is the Jacobian of the (unclipped) Tweedie mean,
x0_hat = (x - sqrt(1 - abar) eps(x)) / sqrt(abar); under the forward-kernel posterior
J_t = sqrt(abar) / (1 - abar) Cov[x0 | x_t]. The transfer-weighted loss replaces the error g_hat - g of
实验设定 §5.1 by J_t (g_hat - g):

    L_J(g_hat) = E[M_t ||J_t (g_hat - g)||^2] + C = E[R(Z0) ||J_t g_hat(X) - J_t S_X(Y)||^2],

which holds because J_t depends on X only. Stored per band and configuration k ([T], float64):
  a_k = ||g_k||^2, b_k = <g_k, S>, aJ_k = ||J g_k||^2, bJ_k = <J g_k, J S>,
so L(c g_k) and L_J(c g_k) are quadratic in c with the same algebra as analyze.py.

Configurations, as in e2e_scale_plan.py for task (class, r): plug-in, and for each N in --sizes
A–b on the N-subset of base pool r (subset_index, seed 500 + r), the concatenated pool and the BAR
mixture on that subset plus the N tilt samples the e2e run generated from it.

J v is a central difference of eps in float32 with TF32 off, step h in units of the RMS of v:
J v = v / sqrt(a) - sqrt((1 - a) / a) [eps(x + h u) - eps(x - h u)] / (2 h) * |v| / sqrt(d), u = v sqrt(d) / |v|.
At high noise J is small while both terms are ~1 / sqrt(a), so the difference cancels; adjoint_relerr
checks it per band against the exact VJP: |<w, J v> - <J^T w, v>| / (|w| |J v|) for random w.
"""
import argparse
import math
import time
from pathlib import Path

import torch

import estimators as est
from eval_offline import load_shards, plug_in, pool_from
from generate import subset_index
from image_models import Classifier, TFGDiffusion


def jvp_fd(diff, x, vs, i, h):
    """J v for every v in vs ([K, Q, d]) at queries x ([Q, d]), [K, Q, d]."""
    a = diff.abar[i]
    k, q, d = vs.shape
    nrm = vs.norm(dim=-1, keepdim=True).clamp_min(1e-30)
    u = vs * (math.sqrt(d) / nrm)
    xs = torch.cat([(x[None] + h * u).reshape(-1, d), (x[None] - h * u).reshape(-1, d)])
    with torch.no_grad():
        e = diff.eps(xs.view(-1, *diff.shape), i).flatten(1)
    de = (e[:k * q] - e[k * q:]).view(k, q, d) / (2 * h) * (nrm / math.sqrt(d))
    return vs / math.sqrt(a) - math.sqrt((1 - a) / a) * de


def adjoint_relerr(diff, x, v, i, h, gen):
    """Relative error of the finite-difference J v against the exact VJP, on these queries."""
    a = diff.abar[i]
    w = torch.randn(v.shape, generator=gen, device=v.device)
    jv = jvp_fd(diff, x, v[None], i, h)[0]
    xr = x.detach().view(-1, *diff.shape).requires_grad_(True)
    x0 = diff.x0_hat(xr, diff.eps(xr, i), i)
    jtw = torch.autograd.grad(x0, xr, w.view_as(x0))[0].flatten(1)
    lhs, rhs = (w * jv).sum(-1), (jtw * v).sum(-1)
    keep = jv.norm(dim=-1) > 0                    # queries where the estimator is exactly zero carry no check
    if not keep.any():
        return float('nan')
    return float(((lhs - rhs).abs() / (w.norm(dim=-1) * jv.norm(dim=-1)))[keep].median())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=['cifar10'], required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--tfg', required=True)
    ap.add_argument('--steps', type=int, required=True)
    ap.add_argument('--clf-kind', required=True)
    ap.add_argument('--clf-path', default=None)
    ap.add_argument('--preprocess', default='unit')
    ap.add_argument('--traj', nargs='+', required=True)
    ap.add_argument('--base', required=True, help='base pool shard of replicate r')
    ap.add_argument('--tilt', required=True, help='e2e tilt file pattern with {n}')
    ap.add_argument('--sizes', default='50,1000,10000')
    ap.add_argument('--pool-seed', type=int, required=True)
    ap.add_argument('--target', type=int, required=True)
    ap.add_argument('--lam', type=float, default=1.0)
    ap.add_argument('--h', type=float, default=1e-2)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--max-traj', type=int, default=None)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = 'cuda'
    t0 = time.time()

    traj = load_shards(args.traj)
    meta = traj[0]['meta']
    T = sum(p['logp'].shape[0] for p in traj) if args.max_traj is None else args.max_traj
    X = torch.cat([p['X'] for p in traj])[:T]
    S = torch.cat([p['S'] for p in traj])[:T]
    log_R = args.lam * torch.cat([p['logp'][:, args.target] for p in traj])[:T].double()
    del traj

    diff = TFGDiffusion(args.model, args.ckpt, args.tfg, args.steps, dev)
    clf = Classifier(args.model, args.clf_kind, args.clf_path, args.tfg, args.preprocess, dev)
    zb_all, lrb_all = pool_from([args.base], args.target, args.lam, dev)
    pools = {}
    for n in [int(v) for v in args.sizes.split(',')]:
        idx = subset_index(zb_all.shape[0], n, args.pool_seed).to(dev)
        zt, lrt = pool_from([args.tilt.format(n=n)], args.target, args.lam, dev)
        pools[n] = est.Pools.build(zb_all[idx], lrb_all[idx], zt, lrt)
    gen = torch.Generator(dev).manual_seed(11)

    out = {'meta': {'traj_meta': meta, 'args': vars(args), 'T': T}, 'log_R': log_R, 'bands': []}
    for j, i in enumerate(meta['bands']):
        abar = diff.abar[i]
        rec = {}
        relerr = None
        for q0 in range(0, T, args.batch):
            x = X[q0:q0 + args.batch, j].to(dev).flatten(1)
            s = S[q0:q0 + args.batch, j].to(dev).flatten(1).float()
            gs = {'plug_in': plug_in(diff, clf, x, i, args.target, args.lam, diff.shape)}
            with torch.no_grad():
                for n, p in pools.items():
                    core = est.estimate_core(x, p, abar)
                    gs[f'lidar_N{n}'], gs[f'bar_mixture_N{n}'] = core['g_lidar'], core['g_mix']
                    gs[f'concatenated_N{n}'] = est.pool_gradient(x, p.z, p.log_r, abar)[0]
            if relerr is None:
                relerr = adjoint_relerr(diff, x, gs['plug_in'], i, args.h, gen)
            keys = list(gs)
            js = jvp_fd(diff, x, torch.stack([s] + [gs[k] for k in keys]), i, args.h)
            jS = js[0]
            for k, gk, jg in zip(keys, (gs[k] for k in keys), js[1:]):
                for name, v in ((f'a_{k}', (gk * gk).sum(-1)), (f'b_{k}', (gk * s).sum(-1)),
                                (f'aJ_{k}', (jg * jg).sum(-1)), (f'bJ_{k}', (jg * jS).sum(-1))):
                    rec.setdefault(name, []).append(v.double().cpu())
        out['bands'].append({'step': i, 'abar': abar, 'sigma': diff.sigma(i), 'adjoint_relerr': relerr,
                             **{k: torch.cat(v) for k, v in rec.items()}})
        print(f'band {j} (step {i}, abar {abar:.3f}) done, adjoint relerr {relerr:.2e}, {time.time() - t0:.0f} s',
              flush=True)
    out['meta']['seconds'] = time.time() - t0
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, args.out)
    print(f'saved {args.out} in {out["meta"]["seconds"]:.0f} s')


if __name__ == '__main__':
    main()
