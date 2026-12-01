"""Offline estimator comparison on held-out trajectories (EXPERIMENT_PLAN 块 2–6).

For every trajectory and band, and every configuration k, stores a_k = ||g_k(X)||^2 and
b_k = <g_k(X), S_X(Y)>. With R = R(Z0), the paired loss of 实验设定 §5.1 is
L(g_k) = E[R (a_k - 2 b_k)] + E[R ||S||^2], and D_{k,l} = R[(a_k - 2 b_k) - (a_l - 2 b_l)];
the zero configuration has a = b = 0. Further parts (--parts):
  pools    A–b, B–c, BAR mixture, inverse-variance weighted average, concatenated pool (块 2)
  beta     <g, u>, ||u||^2, <u, S> with u = c_t (zbar - x0_hat): g_beta = g + (1 - beta) u (块 4)
  boot     bootstrap beta* = sum_b <e*_b, e_b> / sum_b ||e_b||^2 over pool resamples (块 4)
  alpha    BAR mixture and concatenated pool on resampled pools with base share alpha (块 3)
  diag     source diagnostic of 大纲 §7 第 2 条 from held-out pools, against g_cat - g_mix
  plugin   lambda grad_x log p(y | x0c(x)) (外部对照)
  mc       one-step-denoising proxy MC gradient with m children (外部对照)
  bellman  one-step Bellman layer on the BAR mixture and on A–b, nested m (块 5)
Without a tilt pool only A–b (and its beta terms and ESS) is computed (level 3, first step).
Children of mc/bellman use their own generator, independent of the trajectories.
"""
import argparse
import math
import time
from pathlib import Path

import torch

import estimators as est
from image_models import Classifier, TFGDiffusion, use_tf32


def load_shards(paths):
    return [torch.load(p, map_location='cpu') for p in paths]


def pool_from(paths, target, lam, dev):
    parts = load_shards(paths)
    z = torch.cat([p['z'] for p in parts]).flatten(1).float().to(dev)
    return z, lam * torch.cat([p['logp'][:, target] for p in parts]).to(dev)


def dots(g, s):
    return (g * g).sum(-1).double().cpu(), (g * s).sum(-1).double().cpu()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=['cifar10', 'imagenet256'], required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--tfg', required=True)
    ap.add_argument('--steps', type=int, required=True)
    ap.add_argument('--clf-kind', required=True)
    ap.add_argument('--clf-path', default=None)
    ap.add_argument('--preprocess', default='unit')
    ap.add_argument('--traj', nargs='+', required=True)
    ap.add_argument('--base', nargs='+', required=True)
    ap.add_argument('--tilt', nargs='*', default=[], help='tilt-pool shards')
    ap.add_argument('--tilt-sir', nargs='*', default=[], help='extra base shards resampled by R into the tilt pool')
    ap.add_argument('--n-tilt', type=int, default=None, help='size of the resampled tilt pool')
    ap.add_argument('--heldout-base', nargs='*', default=[])
    ap.add_argument('--heldout-tilt', nargs='*', default=[])
    ap.add_argument('--target', type=int, required=True)
    ap.add_argument('--lam', type=float, default=1.0)
    ap.add_argument('--parts', default='pools,beta,boot,alpha,diag,plugin,mc,bellman')
    ap.add_argument('--mc-m', type=int, default=8)
    ap.add_argument('--bellman-m', default='4,8,16')
    ap.add_argument('--alphas', default='0.1,0.3,0.5,0.7,0.9')
    ap.add_argument('--n-boot', type=int, default=32)
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--grad-batch', type=int, default=64)
    ap.add_argument('--max-traj', type=int, default=None)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    use_tf32()
    dev = 'cuda'
    parts = set(args.parts.split(','))
    t_start = time.time()

    traj = load_shards(args.traj)
    meta = traj[0]['meta']
    T = sum(p['logp'].shape[0] for p in traj) if args.max_traj is None else args.max_traj
    X = torch.cat([p['X'] for p in traj])[:T]
    EPS = torch.cat([p['eps'] for p in traj])[:T]
    S = torch.cat([p['S'] for p in traj])[:T]
    log_R = args.lam * torch.cat([p['logp'][:, args.target] for p in traj])[:T].double()
    del traj

    zb, lrb = pool_from(args.base, args.target, args.lam, dev)
    pools = None
    if args.tilt or args.tilt_sir:
        if args.tilt:
            zt, lrt = pool_from(args.tilt, args.target, args.lam, dev)
        else:
            z_ex, lr_ex = pool_from(args.tilt_sir, args.target, args.lam, dev)
            g_sir = torch.Generator(dev).manual_seed(args.seed)
            idx = torch.multinomial(torch.softmax(lr_ex, 0), args.n_tilt, replacement=True, generator=g_sir)
            zt, lrt = z_ex[idx], lr_ex[idx]
            del z_ex, lr_ex
        pools = est.Pools.build(zb, lrb, zt, lrt)
    held_out = None
    if 'diag' in parts and pools is not None and args.heldout_base:
        hb, hlb = pool_from(args.heldout_base, args.target, args.lam, dev)
        ht, hlt = pool_from(args.heldout_tilt, args.target, args.lam, dev)
        held_out = est.Pools.build(hb, hlb, ht, hlt, solve_bar=False)

    need_model = parts & {'plugin', 'mc', 'bellman'}
    diff = TFGDiffusion(args.model, args.ckpt, args.tfg, args.steps, dev)
    clf = Classifier(args.model, args.clf_kind, args.clf_path, args.tfg, args.preprocess, dev) if need_model else None
    shape = diff.shape

    alpha_pools = {}
    if 'alpha' in parts and pools is not None:
        g_a = torch.Generator(dev).manual_seed(args.seed + 1)
        n_tot = pools.n_base
        for a in [float(v) for v in args.alphas.split(',')]:
            nb_, nt_ = round(a * n_tot), n_tot - round(a * n_tot)
            ib = torch.randperm(pools.n_base, generator=g_a, device=dev)[:nb_]
            it = pools.n_base + torch.randperm(pools.z.shape[0] - pools.n_base, generator=g_a, device=dev)[:nt_]
            alpha_pools[a] = est.Pools.build(pools.z[ib], pools.log_r[ib], pools.z[it], pools.log_r[it])

    bell_m = [int(v) for v in args.bellman_m.split(',')]
    m_child = max([args.mc_m] + (bell_m if 'bellman' in parts and pools is not None else []))
    out = {'meta': {'traj_meta': meta, 'args': vars(args), 'T': T}, 'log_R': log_R, 'bands': []}
    if pools is not None:
        out['meta']['log_z_bar'] = pools.log_z
        out['meta']['alpha_pool'] = {a: {'log_z': p.log_z,
                                         'rho_quantiles': torch.quantile(torch.sigmoid(
                                             math.log1p(-a) + p.log_r - p.log_z - math.log(a)).float().cpu(),
                                             torch.tensor([0.1, 0.25, 0.5, 0.75, 0.9])).tolist()}
                                     for a, p in alpha_pools.items()}

    for j, i in enumerate(meta['bands']):
        abar, abar_next, sig = diff.abar[i], diff.abar[i + 1], diff.sigma(i)
        ct = est.c_t(abar)
        rec = {}

        def put(key, val):
            rec.setdefault(key, []).append(val.double().cpu() if torch.is_tensor(val) else val)
        gen_child = torch.Generator(dev).manual_seed(args.seed * 1000 + j)
        timing = {}
        t_last = [time.time()]

        def tick(name):
            torch.cuda.synchronize()
            timing[name] = timing.get(name, 0.0) + time.time() - t_last[0]
            t_last[0] = time.time()
        for q0 in range(0, T, args.batch):
            t_last[0] = time.time()
            x = X[q0:q0 + args.batch, j].to(dev).flatten(1)
            s = S[q0:q0 + args.batch, j].to(dev).flatten(1)
            x0 = diff.x0_hat(x, EPS[q0:q0 + args.batch, j].to(dev).flatten(1), i)
            gs = {}
            w_b = torch.softmax(est.kernel_logits(x, zb, abar), -1)
            put('ess_lidar', est.ess(w_b))
            put('ess_lidar_star', est.ess(torch.softmax(est.kernel_logits(x, zb, abar) + lrb, -1)))
            if pools is None:
                g_l, w, w_star = est.pool_gradient(x, zb, lrb, abar)
                gs['lidar'] = g_l
                cv = {'lidar': (g_l, w @ zb)}
            else:
                g, aux = est.estimate_all(x, pools, abar)
                gs.update(g)
                put('ab_lidar_tilt', (g['lidar'] * g['tilt_mirror']).sum(-1))
                put('ess_mix', aux['ess_mix']), put('ess_mix_star', aux['ess_mix_star']), put('kappa', aux['kappa'])
                cv = {'bar_mixture': (g['bar_mixture'], aux['w'] @ pools.z)}
            if 'beta' in parts:
                for k, (gk, zbar) in cv.items():
                    u = ct * (zbar - x0)
                    put(f'beta_gu_{k}', (gk * u).sum(-1)), put(f'beta_uu_{k}', (u * u).sum(-1))
                    put(f'beta_us_{k}', (u * s).sum(-1))
            if 'boot' in parts:
                k, (gk, _) = next(iter(cv.items()))
                put(f'beta_star_{k}', bootstrap_beta(x, abar, pools, zb, lrb, args.n_boot, args.seed + q0, dev))
            if alpha_pools:
                for a, p in alpha_pools.items():
                    core = est.estimate_core(x, p, abar)
                    g_cat = est.pool_gradient(x, p.z, p.log_r, abar)[0]
                    gs[f'bar_a{a:g}'], gs[f'cat_a{a:g}'] = core['g_mix'], g_cat
                    put(f'catmix_sq_a{a:g}', ((g_cat - core['g_mix']) ** 2).sum(-1))
            if held_out is not None:
                dg = est.bar_source_diagnostic(x, abar, pools, held_out)
                cm = gs['concatenated'] - gs['bar_mixture']
                put('diag_sq', (dg * dg).sum(-1)), put('catmix_sq', (cm * cm).sum(-1))
                put('diag_dot_catmix', (dg * cm).sum(-1)), put('diag_dot_mix', (dg * gs['bar_mixture']).sum(-1))
            tick('pools')
            if 'plugin' in parts:
                gs['plug_in'] = torch.cat([plug_in(diff, clf, x[c:c + args.grad_batch], i, args.target, args.lam, shape)
                                           for c in range(0, x.shape[0], args.grad_batch)])
            tick('plugin')
            if parts & {'mc', 'bellman'}:
                vj = {}
                for c in range(0, x.shape[0], args.grad_batch):
                    for k, v in child_vjps(diff, clf, pools if 'bellman' in parts else None, x[c:c + args.grad_batch],
                                           i, abar_next, sig, args, 'mc' in parts, bell_m, m_child, gen_child,
                                           shape).items():
                        vj.setdefault(k, []).append(v)
                gs.update({k: torch.cat(v) for k, v in vj.items()})
            tick('mc_bellman')
            for k, gk in gs.items():
                a_, b_ = dots(gk, s)
                put(f'a_{k}', a_), put(f'b_{k}', b_)
        out['bands'].append({'step': i, 'abar': abar, 'seconds': timing,
                             'peak_gb': torch.cuda.max_memory_allocated() / 1e9,
                             **{k: torch.cat(v) for k, v in rec.items()}})
        print(f'band {j} (abar {abar:.3f}) done, {time.time() - t_start:.0f} s', flush=True)
    out['meta']['seconds'] = time.time() - t_start
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, args.out)
    print(f'saved {args.out} in {out["meta"]["seconds"]:.0f} s')


def plug_in(diff, clf, x, i, target, lam, shape):
    """lambda grad_x log p(y | x0c(x)), x0c the clipped Tweedie mean used by the sampler."""
    xr = x.detach().view(-1, *shape).requires_grad_(True)
    _, _, x0c = diff.mean(xr, i)
    lp = lam * clf.logp(x0c)[:, target]
    return torch.autograd.grad(lp.sum(), xr)[0].flatten(1)


def child_vjps(diff, clf, pools, x, i, abar_next, sig, args, do_mc, bell_m, m, gen, shape):
    """MC proxy and Bellman gradients at parents x, all as J_mu^T v.

    Children Y_i = mu(x) + sigma eps_i. MC: v = sum_i a_i (Y_i - mu) / sigma^2 with
    a ∝ R(x0c_{next}(Y_i)) over the first mc_m children. Bellman (大纲 §6): v = sum_i a_i h(Y_i) with
    a ∝ M_hat_{next}(Y_i), h = g_hat_{next}(Y_i), for the BAR mixture and A–b, nested m.
    The K vectors share one backward pass through K stacked copies of the parents: TFG's
    checkpointed attention frees its inputs after a backward pass, so one graph cannot be reused."""
    x_img = x.detach().view(-1, *shape)
    with torch.no_grad():
        mu_f = diff.mean(x_img, i)[0].flatten(1)
    n, d = mu_f.shape
    Y = mu_f[:, None] + sig * torch.randn((n, m, d), generator=gen, device=mu_f.device)
    vs = {}
    if do_mc:
        with torch.no_grad():
            Yc = Y[:, :args.mc_m].reshape(-1, *shape)
            lp = torch.cat([clf.logp(diff.mean(Yc[c:c + args.grad_batch], i + 1)[2])[:, args.target]
                            for c in range(0, Yc.shape[0], args.grad_batch)])
            a = torch.softmax(args.lam * lp.view(n, args.mc_m), -1)
        vs['mc_proxy'] = (a[..., None] * (Y[:, :args.mc_m] - mu_f[:, None])).sum(1) / sig ** 2
    if pools is not None:
        with torch.no_grad():
            core = est.estimate_core(Y.reshape(n * m, d), pools, abar_next)
        for name, key in (('bar', 'mix'), ('lidar', 'lidar')):
            logF = core[f'log_m_{key}'].view(n, m)
            h = core[f'g_{key}'].view(n, m, d)
            for mm in bell_m:
                a = torch.softmax(logF[:, :mm], -1)
                vs[f'{name}_bellman_m{mm}'] = (a[..., None] * h[:, :mm]).sum(1)
    keys = list(vs)
    xr = x_img.repeat(len(keys), 1, 1, 1).requires_grad_(True)
    mu, _, _ = diff.mean(xr, i)
    G = torch.autograd.grad(mu, xr, torch.cat([vs[k].view_as(x_img) for k in keys]))[0].flatten(1)
    return dict(zip(keys, G.split(n)))


def bootstrap_beta(x, abar, pools, zb, lrb, n_boot, seed, dev):
    """beta* = tr Cov(e*, e) / tr Var(e) per query, e*, e the finite-pool errors of zbar*, zbar of the
    BAR mixture (A–b without a tilt pool), by resampling each pool with replacement (推导文档 02「搭配的选择」).
    Resamples enter as multiplicity weights on one kernel-logit matrix; Z_hat is re-solved per resample."""
    g = torch.Generator(dev).manual_seed(seed)
    if pools is None:
        z, log_r, n0, n = zb, lrb, zb.shape[0], zb.shape[0]
        logits = est.kernel_logits(x, z, abar)
    else:
        z, log_r, n0, n = pools.z, pools.log_r, pools.n_base, pools.z.shape[0]
        logits = est.kernel_logits(x, z, abar, pools.z_sq)
    zs, zz = [], []
    for _ in range(n_boot):
        cnt = torch.bincount(torch.randint(0, n0, (n0,), generator=g, device=dev), minlength=n0)
        if n > n0:
            cnt = torch.cat([cnt, torch.bincount(torch.randint(0, n - n0, (n - n0,), generator=g, device=dev),
                                                 minlength=n - n0)])
        lc = torch.log(cnt.to(logits.dtype))
        if pools is None:
            lp = lc
        else:
            rep = torch.repeat_interleave(log_r, cnt)
            log_z = est.bar_log_z(rep[:int(cnt[:n0].sum())], rep[int(cnt[:n0].sum()):])
            lp = lc + est.balance_log_prior(log_r, n0 / n, log_z)
        lg = logits + lp
        zz.append(torch.softmax(lg, -1) @ z)
        zs.append(torch.softmax(lg + log_r, -1) @ z)
    zs, zz = torch.stack(zs), torch.stack(zz)
    es, e = zs - zs.mean(0), zz - zz.mean(0)
    return (es * e).sum((0, 2)) / (e * e).sum((0, 2))


if __name__ == '__main__':
    main()
