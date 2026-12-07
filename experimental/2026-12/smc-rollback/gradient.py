"""Guidance gradient g(x_t) = grad_x log M_t(x_t), M_t(x_t) = E[p(c | x_0) | x_t] (lambda = 1), at the base-chain
states of a landscape.py run, scored by the held-out paired loss of 方向1 实验设定 §5.1.

Chain and states as landscape.py: the S trajectories are replayed from its generator 'traj', so the states at the
t of the landscape run are the same units (checked on their clipped Tweedie log psi), and further t lie on the same
trajectories. Step j maps X[j] (t = n - j) to Y ~ N(mu(X[j]), sigma_j^2 I) and
  S_x(y) = grad_x log p(y | x) = J_mu(x)^T (y - mu(x)) / sigma_j^2,
mu the base mean with the clipped x0 (image_models.TFGDiffusion.mean), J_mu its Jacobian in x.

Held-out pairs: B successors Y_b of each state from generator 'heldout' (no estimator draws from it), continued by the
base chain to x_0, R_b = p(c | x_0). For the halves h = a (b < B/2) and b,
  G_h = J_mu^T sum_{b in h} R_b (Y_b - mu) / sigma^2 = sum_{b in h} R_b S_X(Y_b),   R_h = sum_{b in h} R_b.
L(g) - L(0) at a state is (R_a + R_b) |g|^2 / B - 2 <g, G_a + G_b> / B; only gg = |g|^2, ga = <g, G_a>, gb = <g, G_b>
are stored per estimator. <G_a, G_b> / (B/2)^2 is unbiased for |grad M|^2; with an independent MC value M_mc
(the landscape run's 64 rollouts where it has the t, else 64 rollouts from generator 'mc') it gives
D = |grad M|^2 / M, the gap between L(0) and L(grad log M).

Estimators at X = X[j] (psi_k(y) = p(c | x0c(y, k)), x0c the clipped Tweedie mean):
  tweedie   grad_x log p(c | x0_hat(x)), x0_hat the unclipped Tweedie mean, through the U-Net and the classifier.
  sf<N>     children Y_m = mu + sigma eps_m (generator 'child'), w = softmax_m log psi_{j+1}(Y_m) (one pass each),
            g = J_mu^T sum_m w_m (Y_m - mu) / sigma^2; sfc<N> uses w_m - 1/N. N in --sf-n, nested on the first N
            of the same children.
  pw<N>     sum_m w_m grad_x log p(c | x0_hat(mu(x) + sigma eps_m, j + 1)) on the first N children of sf, the same
            w_m (clipped psi), unclipped x0_hat inside the gradient, through the parent's and the child's U-Net.
  doit<n>   n children (generator 'doit') scored at x0c of the parent's score as landscape.py,
            g = J_mu^T [mean_m Mh_m (Y_m - mu) / sigma^2] / max(mean_m Mh_m, eta), Mh_m = p(c | x0c_m).
  lidar<n>  c_t (zbar_{KR} - zbar_K) on the 10 disjoint base pools of landscape.py (same rows), K the forward kernel
            at abar_j; per pool (_p), the pool mean of the gradients (_avg), and grad log of the pool mean of M_hat
            (_mbar = sum_p M_p g_p / sum_p M_p).
  bc<n>     direction 1's B–c: the same form on a tilt pool with prior weight 1 / R, 10 disjoint pools per size of
            the tilt shard (seeded permutation), variants as lidar.
Zero test: sfc, lidar and bc with log R = 0 (R = 1) through the same code; stored as max |g|.
Output: gradient_c<c>.npz (per estimator [T, S, 3] of (gg, ga, gb), pooled ones [T, S, P, 3]; Ra, Rb, GaGb, m_mc,
doit_eta_active [T, S]) and gradient_c<c>.json (replay check, zero tests, timings, passes).
Usage: python gradient.py <L2 model args> --target c --class-slot k --src <landscape run> --pool <base shard>
       --tilt <tilt shard> --out <dir>
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

import rollback_diag  # noqa: F401  (puts d1-soft-value on sys.path)
from estimators import kernel_logits, same_pool
from image_models import Classifier, TFGDiffusion, use_tf32
from landscape import Base, generators, trajectories


def rollout(base, y, k, gen):
    """log R of base continuations of states y [P, d] at step k down to x_0 = x0c(X[n-1]); n - k passes per row."""
    n = base.diff.n_steps
    for i in range(k, n):
        m, _, x0c = base.mean(y, i)
        if i < n - 1:
            y = m + base.diff.sigma(i) * torch.randn(m.shape, generator=gen, device=m.device)
    return base.logp(x0c)


def vjp(diff, x, j, V, gb):
    """J_mu(x)^T V[:, k] for states x [s, d] and rows V [s, K, d] -> [s, K, d]; one forward and backward per row."""
    s, K, d = V.shape
    xs = x[:, None].expand(s, K, d).reshape(-1, d)
    vs = V.reshape(-1, d)
    out = torch.empty_like(vs)
    for c in range(0, s * K, gb):
        xr = xs[c:c + gb].detach().view(-1, *diff.shape).requires_grad_(True)
        mu = diff.mean(xr, j)[0]
        out[c:c + gb] = torch.autograd.grad(mu, xr, vs[c:c + gb].view_as(mu))[0].flatten(1)
    return out.view(s, K, d)


def tweedie_grad(diff, clf, x, j, c, gb):
    out = []
    for k in range(0, x.shape[0], gb):
        xr = x[k:k + gb].detach().view(-1, *diff.shape).requires_grad_(True)
        lp = clf.logp(diff.x0_hat(xr, diff.eps(xr, j), j))[:, c]
        out.append(torch.autograd.grad(lp.sum(), xr)[0].flatten(1))
    return torch.cat(out)


def pathwise_grads(diff, clf, x, j, eps, c, gb):
    """grad_x log p(c | x0_hat(mu(x) + sigma_j eps_m, j + 1)) per child, x [s, d], eps [s, N, d] -> [s, N, d].
    Every child has its own copy of the parent, so one backward gives the per-child gradients."""
    s, N, d = eps.shape
    sig = diff.sigma(j)
    xs = x[:, None].expand(s, N, d).reshape(-1, d)
    es = eps.reshape(-1, d)
    out = torch.empty_like(es)
    rows = max(gb // 2, 1)
    for k in range(0, s * N, rows):
        xr = xs[k:k + rows].detach().view(-1, *diff.shape).requires_grad_(True)
        y = diff.mean(xr, j)[0] + sig * es[k:k + rows].view(-1, *diff.shape)
        lp = clf.logp(diff.x0_hat(y, diff.eps(y, j + 1), j + 1))[:, c]
        out[k:k + rows] = torch.autograd.grad(lp.sum(), xr)[0].flatten(1)
    return out.view(s, N, d)


def pool_family(x, z, lr, abar, sizes, P, prior):
    """Per size: per-pool gradients [S, P, d], their mean, and grad log of the pool-mean M_hat; with prior, the
    per-particle log prior -log R (B–c). Also max |g| with log R = 0."""
    logits = kernel_logits(x, z, abar)
    res, zero, off = {}, 0.0, 0
    for k in sizes:
        g, logm = [], []
        for p in range(P):
            sl = slice(off + p * k, off + (p + 1) * k)
            lg, r = logits[:, sl], lr[sl]
            if prior:
                lg = lg - r
            g.append(same_pool(lg, r, z[sl], abar)[0])
            logm.append(torch.logsumexp(lg + r, -1) - torch.logsumexp(lg, -1))
            zero = max(zero, float(same_pool(logits[:, sl], torch.zeros_like(r), z[sl], abar)[0].norm(dim=-1).max()))
        g, logm = torch.stack(g, 1), torch.stack(logm, 1)
        res[k] = (g, g.mean(1), (torch.softmax(logm, 1)[..., None] * g).sum(1))
        off += k * P
    return res, zero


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
    ap.add_argument('--class-slot', type=int, required=True, help='index of the class in the landscape run')
    ap.add_argument('--src', required=True, help='landscape.py run directory')
    ap.add_argument('--ts', default='39,34,29,24,19,14,9,5')
    ap.add_argument('--n-eval', type=int, default=None, help='evaluate the first n of the replayed states')
    ap.add_argument('--heldout', type=int, default=64)
    ap.add_argument('--sf-n', default='4,8,32')
    ap.add_argument('--pw-n', default='4,8')
    ap.add_argument('--doit-n', type=int, default=32)
    ap.add_argument('--eta', type=float, default=1e-6, help="DOIT's floor on the children mean")
    ap.add_argument('--mc-branches', type=int, default=64, help='MC rollouts at t absent from the landscape run')
    ap.add_argument('--pool', required=True, help='direction-1 base shard of the landscape run')
    ap.add_argument('--tilt', required=True, help='direction-1 tilt shard of the target class')
    ap.add_argument('--pool-sizes', default='50,100')
    ap.add_argument('--n-pools', type=int, default=10)
    ap.add_argument('--batch', type=int, default=2048)
    ap.add_argument('--grad-batch', type=int, default=256)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    use_tf32()
    dev, c = 'cuda', args.target
    src_info = json.loads((Path(args.src) / f'landscape_c{c}.json').read_text())
    src = src_info['args']
    old = np.load(Path(args.src) / f'landscape_c{c}.npz')
    assert src['class_slot'] == args.class_slot and Path(src['pool']).name == Path(args.pool).name
    diff = TFGDiffusion(args.model, args.ckpt, args.tfg, args.steps, dev)
    clf = Classifier(args.model, args.clf_kind, args.clf_path, args.tfg, args.preprocess, dev)
    base = Base(diff, clf, c, args.batch)
    n, S, seed = diff.n_steps, src['n_states'], src['seed']
    E = args.n_eval or S
    ts = [int(t) for t in args.ts.split(',')]
    src_ts = [int(t) for t in src['ts'].split(',')]
    sf_n, pw_n, sizes, P = [int(v) for v in args.sf_n.split(',')], [int(v) for v in args.pw_n.split(',')], \
        [int(v) for v in args.pool_sizes.split(',')], args.n_pools
    Bh, half = args.heldout, args.heldout // 2
    key = seed * 100_003 + 1_000 * c
    gen = {k: torch.Generator(dev).manual_seed(key + 50 + o) for o, k in enumerate(('heldout', 'child', 'doit', 'mc'))}

    pool = torch.load(args.pool, map_location='cpu')
    perm = torch.randperm(pool['z'].shape[0], generator=torch.Generator().manual_seed(seed))
    need = P * sum(sizes)
    rows = perm[args.class_slot * need:(args.class_slot + 1) * need]
    z_base = pool['z'][rows].flatten(1).to(dev, torch.float64)
    lr_base = pool['logp'][rows, c].to(dev, torch.float64)
    tilt = torch.load(args.tilt, map_location='cpu')
    assert tilt['meta']['args']['target'] == c
    t_rows = torch.randperm(tilt['z'].shape[0], generator=torch.Generator().manual_seed(seed + 1))[:need]
    z_tilt = tilt['z'][t_rows].flatten(1).to(dev, torch.float64)
    lr_tilt = tilt['logp'][t_rows, c].to(dev, torch.float64)
    del pool, tilt

    t0 = time.time()
    keep = trajectories(base, S, [n - t for t in ts], generators(seed, c, dev)['traj'])
    info = {'args': vars(args), 'ts': ts, 'js': [n - t for t in ts], 'abar': [diff.abar[n - t] for t in ts],
            'sigma': [diff.sigma(n - t) for t in ts], 'timestep': [diff.ts[n - t] for t in ts], 'n_eval': E,
            'pool_rows': rows.tolist(), 'tilt_rows': t_rows.tolist(), 'tilt_mean_R': float(lr_tilt.exp().mean()),
            'traj_passes': base.passes, 'replay': {}, 'zero_test': {}, 'per_t': []}
    rec = {}

    def put(k, v):
        rec.setdefault(k, []).append(v.cpu().numpy() if torch.is_tensor(v) else v)

    def stats(g, Ga, Gb):
        g = g.double()
        return torch.stack([(g * g).sum(-1), (g * Ga).sum(-1), (g * Gb).sum(-1)], -1)

    for t in ts:
        j = n - t
        sig = diff.sigma(j)
        xj, mu, eps, x0c = keep[j]
        tw = base.logp(x0c)
        if t in src_ts:
            info['replay'][t] = float((tw.cpu() - torch.from_numpy(old['tweedie'][src_ts.index(t)])).abs().max())
        x, mu, eps = xj[:E], mu[:E], eps[:E]
        timing, p0, clock = {}, base.passes, [time.time()]

        def tick(name):
            torch.cuda.synchronize()
            timing[name] = round(time.time() - clock[0], 2)
            clock[0] = time.time()

        with torch.no_grad():
            Y = mu[:, None] + sig * torch.randn((E, Bh, mu.shape[1]), generator=gen['heldout'], device=dev)
            R = rollout(base, Y.view(-1, mu.shape[1]), j + 1, gen['heldout']).exp().view(E, Bh)
            U = R[..., None].float() * (Y - mu[:, None]) / sig ** 2
            if t in src_ts:
                m_mc = torch.from_numpy(old['mc'][src_ts.index(t)][:E]).exp().mean(-1)
            else:
                m_mc = rollout(base, (mu.repeat_interleave(args.mc_branches, 0)
                                      + sig * torch.randn((E * args.mc_branches, mu.shape[1]), generator=gen['mc'],
                                                          device=dev)), j + 1, gen['mc']).exp().view(E, -1).mean(-1)
            del Y
        tick('heldout_rollouts')

        with torch.no_grad():
            Nc = max(sf_n + pw_n)
            eps_c = torch.randn((E, Nc, mu.shape[1]), generator=gen['child'], device=dev)
            Yc = mu[:, None] + sig * eps_c
            lpc = base.logp(base.mean(Yc.view(-1, mu.shape[1]), j + 1)[2]).view(E, Nc)
            vecs = {'Ga': U[:, :half].sum(1), 'Gb': U[:, half:].sum(1)}
            dY = (Yc - mu[:, None]) / sig ** 2
            for N in sf_n:
                w = torch.softmax(lpc[:, :N], -1).float()
                vecs[f'sf{N}'] = (w[..., None] * dY[:, :N]).sum(1)
                vecs[f'sfc{N}'] = ((w - 1 / N)[..., None] * dY[:, :N]).sum(1)
                w0 = torch.softmax(torch.zeros_like(lpc[:, :N]), -1).float()
                vecs[f'zero_sfc{N}'] = ((w0 - 1 / N)[..., None] * dY[:, :N]).sum(1)
        tick('children_forward')

        with torch.no_grad():
            ap_ = diff.abar_prev[j]
            Yd = mu[:, None] + sig * torch.randn((E, args.doit_n, mu.shape[1]), generator=gen['doit'], device=dev)
            score = -eps[:, None] / math.sqrt(1 - diff.abar[j])
            mh = base.logp(((Yd + (1 - ap_) * score) / math.sqrt(ap_)).clamp(-1, 1).view(-1, mu.shape[1])).exp()
            mh = mh.view(E, args.doit_n)
            den = mh.mean(-1).clamp_min(args.eta)
            vecs[f'doit{args.doit_n}'] = ((mh[..., None].float() * (Yd - mu[:, None])).mean(1) / sig ** 2
                                          / den[:, None].float())
            put('doit_eta_active', mh.mean(-1) < args.eta)
            del Yd, score
        tick('doit_forward')

        names = list(vecs)
        G = vjp(diff, x, j, torch.stack([vecs[k] for k in names], 1), args.grad_batch)
        g = dict(zip(names, G.unbind(1)))
        del G, vecs
        Ga, Gb = g.pop('Ga').double(), g.pop('Gb').double()
        put('Ra', R[:, :half].sum(1)), put('Rb', R[:, half:].sum(1)), put('GaGb', (Ga * Gb).sum(-1))
        put('m_mc', m_mc)
        for N in sf_n:
            info['zero_test'][f't{t}_sfc{N}'] = float(g.pop(f'zero_sfc{N}').norm(dim=-1).max())
        tick('vjp')

        g['tweedie'] = tweedie_grad(diff, clf, x, j, c, args.grad_batch)
        tick('tweedie_grad')

        gp = pathwise_grads(diff, clf, x, j, eps_c[:, :max(pw_n)], c, args.grad_batch)
        for N in pw_n:
            w = torch.softmax(lpc[:, :N], -1).float()
            g[f'pw{N}'] = (w[..., None] * gp[:, :N]).sum(1)
        del gp, eps_c, Yc, dY
        tick('pathwise_grad')

        for k, v in g.items():
            put(k, stats(v, Ga, Gb))
        xd = x.double()
        for fam, z, lr, prior in (('lidar', z_base, lr_base, False), ('bc', z_tilt, lr_tilt, True)):
            res, zero = pool_family(xd, z, lr, diff.abar[j], sizes, P, prior)
            info['zero_test'][f't{t}_{fam}'] = zero
            for k, (gpool, gavg, gmbar) in res.items():
                put(f'{fam}{k}_p', torch.stack([stats(gpool[:, p], Ga, Gb) for p in range(P)], 1))
                put(f'{fam}{k}_avg', stats(gavg, Ga, Gb)), put(f'{fam}{k}_mbar', stats(gmbar, Ga, Gb))
        tick('pools')
        dl0 = {k: float((((rec['Ra'][-1] + rec['Rb'][-1]) * rec[k][-1][:, 0] - 2 * rec[k][-1][:, 1:].sum(-1)) / Bh).mean())
               for k in ('tweedie', f'sfc{sf_n[-1]}', f'pw{pw_n[-1]}', f'lidar{sizes[-1]}_avg')}
        row = {'t': t, 'j': j, 'sigma': sig, 'abar': diff.abar[j], 'passes': base.passes - p0, 'seconds': timing,
               'peak_gb': round(torch.cuda.max_memory_allocated() / 1e9, 1), 'mean_R': float(R.mean()),
               'replay': info['replay'].get(t), 'dL0': dl0}
        info['per_t'].append(row)
        print(json.dumps({'class': c} | row), flush=True)

    info['seconds'] = time.time() - t0
    info['passes'] = base.passes
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f'gradient_c{c}.npz', **{k: np.stack(v) for k, v in rec.items()}, ts=np.array(ts),
                        abar=np.array(info['abar']), sigma=np.array(info['sigma']), heldout=np.array(Bh))
    (out / f'gradient_c{c}.json').write_text(json.dumps(info, indent=1))
    print(json.dumps({'class': c, 'seconds': round(info['seconds'], 1), 'passes': base.passes,
                      'replay': info['replay'], 'zero_test_max': max(info['zero_test'].values())}), flush=True)


if __name__ == '__main__':
    main()
