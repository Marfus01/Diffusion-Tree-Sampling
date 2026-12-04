"""Tilt pools built by FK-SMC with target pi*_0 ∝ p_theta,0 exp(lambda r), and the no-SMC control.

Steps are indexed by code step i = 0..n-1 (state x at step i has noise level abar[i]; t = n - i remaining steps).
Steps in a_steps (timestep > 200, the first 40 of 50) use A–b, the rest Tweedie:

    twist   log f(x, i) = 0 (i = 0),  log M^A(x; abar[i]) (i in a_steps, i >= 1),  lambda r(x0c(x, i)) (otherwise),
    shift   h(x, i)     = s grad log M^A(x; abar[i]) (i in a_steps),  grad_x lambda r(x0c(x, i)) (otherwise),

M^A the kernel-weighted mean of R over the frozen base subset (estimate_core's log_m_lidar, exact ratio, no
dropped constant). The proposal is q_i = N(mu_theta + sigma_i^2 h, sigma_i^2 I) and the incremental weight

    log W~ = log f(x', i + 1) - log f(x, i) + log p_theta(x' | x) - log q_i(x' | x),
    log p/q = -<x' - mu, D> / sigma^2 + |D|^2 / (2 sigma^2),  D = sigma^2 h.

The last step has sigma = 0 and mean x0c(x, n - 1), so x_0 = x0c(x_1), p/q = 1 and f(x_0) = R(x_0) equals the
twist at x_1: the terminal potential is 1 and the products of W~ along a path telescope to R(x_0) prod p/q.
Resampling (systematic, from its own generator) when the ESS of the accumulated weights drops below
ess_frac K, at states 1..n-2: never at x_1, so the x_0 weights are kept as atom masses. log Z_SMC sums
log sum_i wbar_i W~_i over steps, wbar the normalised weights before the increment.
The no-SMC control is the same run with resampling off and equal masses downstream; the weights it accumulates
are the plain path importance weights, kept as a diagnostic.
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch

import estimators as est

LABEL_T = (40, 30, 20, 10, 5, 1)


def systematic_resample(w, generator):
    """Ancestor indices [K] from normalised weights w [K] (float64), one uniform from generator (CPU)."""
    k = w.shape[0]
    cdf = torch.cumsum(w, 0)
    cdf = cdf / cdf[-1]
    u0 = torch.rand((), generator=generator, dtype=torch.float64).to(w.device)
    u = (torch.arange(k, dtype=torch.float64, device=w.device) + u0) / k
    return torch.searchsorted(cdf, u).clamp(max=k - 1)


def ab_value_grad(x, zb, lrb, abar, chunk=2048):
    """(log M^A [Q], grad log M^A [Q, d]) at queries x [Q, d] from one kernel-logit matrix per chunk."""
    z_sq = (zb * zb).sum(-1)
    lm, g = [], []
    for c in range(0, x.shape[0], chunk):
        logits = est.kernel_logits(x[c:c + chunk], zb, abar, z_sq)
        g.append(est.same_pool(logits, lrb, zb, abar)[0])
        lm.append(torch.logsumexp(logits + lrb, -1) - torch.logsumexp(logits, -1))
    return torch.cat(lm), torch.cat(g)


def ess(log_w):
    w = torch.softmax(log_w, 0)
    return float(1.0 / (w * w).sum())


def wvar(log_w, v):
    """Variance of v [K] under the normalised weights exp(log_w), over finite entries."""
    ok = torch.isfinite(v) & torch.isfinite(log_w)
    w = torch.softmax(log_w[ok], 0)
    m = (w * v[ok]).sum()
    return float((w * (v[ok] - m) ** 2).sum())


def run_smc(chain, zb, lrb, s, a_steps, resample, rgen, ess_frac=0.5, tail=True, keep_traj=False):
    """One population of chain.K particles; returns (x_0 [K, d], final log-weights [K] float64, record).

    chain provides n_steps, abar, sigma(i), x_T [K, d], noise(i) [K, d] for every step with sigma > 0 (pre-drawn,
    shared with the control), mean(x, i) -> mu, and tweedie(x, i, grad) -> (mu, lambda r(x0c), grad or None,
    log p(. | x0c) for all classes). tail = False drops the Tweedie shift (h = 0 after a_steps)."""
    n, K, dev = chain.n_steps, chain.K, chain.x_T.device
    f64 = dict(dtype=torch.float64, device=dev)
    x = chain.x_T.clone()
    log_w, path_w, path_pq = torch.zeros(K, **f64), torch.zeros(K, **f64), torch.zeros(K, **f64)
    log_f = torch.zeros(K, **f64)
    rec = {k: [] for k in ('ess', 'log_c', 'var_incr', 'var_pq', 'sig2_g2', 'resampled')}
    anc, log_z, traj = {}, 0.0, [x.cpu()] if keep_traj else None
    last_a = max(a_steps)

    def twist(xx, j):
        if j in a_steps:
            lm, g = ab_value_grad(xx, zb, lrb, chain.abar[j])
            return lm.double(), ('ab', g)
        mu, lr, g, lp = chain.tweedie(xx, j, grad=tail and chain.sigma(j) > 0)
        return lr.double(), ('tw', mu, g, lp)

    cache = ('ab', ab_value_grad(x, zb, lrb, chain.abar[0])[1]) if 0 in a_steps else twist(x, 0)[1]
    lp_final = None
    for i in range(n):
        sig = chain.sigma(i)
        if cache[0] == 'ab':
            mu, h = chain.mean(x, i), s * cache[1]
            rec['sig2_g2'].append(float((torch.softmax(log_w, 0) * sig ** 2 * (cache[1].double() ** 2).sum(-1)).sum()))
        else:
            mu, h = cache[1], cache[2]
            rec['sig2_g2'].append(None)
        if sig > 0:
            delta = sig ** 2 * h if h is not None else torch.zeros_like(mu)
            x_new = mu + delta + sig * chain.noise(i)
            lpq = (-((x_new - mu).double() * delta.double()).sum(-1) / sig ** 2
                   + (delta.double() ** 2).sum(-1) / (2 * sig ** 2))
        else:
            x_new, lpq = mu, torch.zeros(K, **f64)
        j = i + 1
        if j < n:
            log_f_new, cache_new = twist(x_new, j)
        else:
            log_f_new, cache_new = log_f, None
            lp_final = cache[3]
        incr = log_f_new - log_f + lpq
        incr = torch.where(torch.isfinite(incr), incr, torch.full_like(incr, -math.inf))
        lw_norm = torch.log_softmax(log_w, 0)
        if i == last_a:
            lm_cf = ab_value_grad(x_new, zb, lrb, chain.abar[j])[0].double()
            lw_cf = log_w + lm_cf - log_f + lpq
            hh = log_f_new - lm_cf
            wcf = torch.softmax(lw_cf, 0)
            o = torch.argsort(hh)
            cdf = torch.cumsum(wcf[o], 0)
            q = {str(p): float(hh[o][torch.searchsorted(cdf, torch.tensor(p, **f64)).clamp(max=K - 1)]) for p in (0.05, 0.5, 0.95)}
            rec['switch'] = {'ess_x11': ess(log_w), 'ess_counterfactual': ess(lw_cf), 'ess_actual': ess(log_w + incr),
                             'h_wstd': math.sqrt(wvar(lw_cf, hh)), 'h_wquantiles': q}
        rec['log_c'].append(float(torch.logsumexp(lw_norm + incr, 0)))
        rec['var_incr'].append(wvar(lw_norm, incr))
        rec['var_pq'].append(wvar(lw_norm, lpq))
        log_z += rec['log_c'][-1]
        log_w, path_w, path_pq = log_w + incr, path_w + incr, path_pq + lpq
        rec['ess'].append(ess(log_w))
        did = resample and 1 <= j <= n - 2 and rec['ess'][-1] < ess_frac * K
        rec['resampled'].append(bool(did))
        if did:
            idx = systematic_resample(torch.softmax(log_w, 0), rgen)
            x_new, log_f_new, path_w, path_pq = x_new[idx], log_f_new[idx], path_w[idx], path_pq[idx]
            cache_new = tuple(c[idx] if torch.is_tensor(c) else c for c in cache_new)
            anc = {u: a[idx] for u, a in anc.items()}
            log_w = torch.zeros(K, **f64)
        if (n - j) in LABEL_T:
            anc[n - j] = torch.arange(K, device=dev)
        x, log_f, cache = x_new, log_f_new, cache_new
        if keep_traj:
            traj.append(x.cpu())
    rec.update({'log_z_smc': log_z, 'n_resample': int(sum(rec['resampled'])), 'n_invalid': int((~torch.isfinite(log_w)).sum()),
                'path_log_w': path_w.cpu(), 'path_log_pq': path_pq.cpu(), 'log_f_final': log_f.cpu(),
                'anc': {u: a.cpu().int() for u, a in anc.items()}, 'log_p_final': lp_final.cpu()})
    if keep_traj:
        rec['traj'] = torch.stack(traj, 1)
    return x, log_w, rec


class CifarChain:
    """The base chain of image_models.TFGDiffusion on [K, d] tensors, U-Net passes split into microbatches.

    Noise is drawn as generate.py draws it for a pool of the same size and generator: blocks of noise_batch
    particles, each block its prior and then one draw per step with sigma > 0. A run with h = 0 after a_steps and
    resampling off therefore follows generate.py --mode lidar with the same seed, shard and guidance."""

    def __init__(self, diff, clf, target, lam, K, gen, noise_batch=1000, batch=1280, grad_batch=256):
        self.diff, self.clf, self.target, self.lam, self.K = diff, clf, target, lam, K
        self.n_steps, self.abar, self.sigma = diff.n_steps, diff.abar, diff.sigma
        self.batch, self.grad_batch, self.shape = batch, grad_batch, diff.shape
        noisy = [i for i in range(diff.n_steps) if diff.sigma(i) > 0]
        self.slot = {i: k for k, i in enumerate(noisy)}
        xs, eps = [], []
        for b0 in range(0, K, noise_batch):
            nb = min(noise_batch, K - b0)
            xs.append(diff.prior(nb, gen).flatten(1))
            eps.append(torch.stack([torch.randn((nb, *self.shape), generator=gen, device=diff.device).flatten(1)
                                    for _ in noisy]))
        self.x_T, self.eps = torch.cat(xs), torch.cat(eps, 1)

    def noise(self, i):
        return self.eps[self.slot[i]]

    @torch.no_grad()
    def mean(self, x, i):
        return torch.cat([self.diff.mean(x[c:c + self.batch].view(-1, *self.shape), i)[0].flatten(1)
                          for c in range(0, x.shape[0], self.batch)])

    def tweedie(self, x, i, grad):
        mus, lrs, gs, lps = [], [], [], []
        b = self.grad_batch if grad else self.batch
        for c in range(0, x.shape[0], b):
            with torch.set_grad_enabled(grad):
                xr = x[c:c + b].detach().view(-1, *self.shape).requires_grad_(grad)
                mu, _, x0c = self.diff.mean(xr, i)
                lp = self.clf.logp(x0c)
                lr = self.lam * lp[:, self.target]
                if grad:
                    gs.append(torch.autograd.grad(lr.sum(), xr)[0].flatten(1))
            mus.append(mu.detach().flatten(1)), lrs.append(lr.detach()), lps.append(lp.detach())
        return torch.cat(mus), torch.cat(lrs), (torch.cat(gs) if grad else None), torch.cat(lps)


def main():
    from generate import load_pool, subset_index
    from image_models import Classifier, TFGDiffusion, use_tf32
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='cifar10')
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--tfg', required=True)
    ap.add_argument('--steps', type=int, required=True)
    ap.add_argument('--clf-kind', required=True)
    ap.add_argument('--clf-path', default=None)
    ap.add_argument('--preprocess', default='unit')
    ap.add_argument('--target', type=int, required=True)
    ap.add_argument('--lam', type=float, default=1.0)
    ap.add_argument('--base-pool', nargs='+', required=True)
    ap.add_argument('--sizes', required=True, help='comma-separated N; K = N particles on the N-subset')
    ap.add_argument('--pool-seed', type=int, required=True)
    ap.add_argument('--seed', type=int, required=True, help='noise seed; shard = N as in generate.py')
    ap.add_argument('--scales', required=True, help='coefficient s on the A–b shift, one per size or one for all')
    ap.add_argument('--kind', choices=['smc', 'ctl'], required=True)
    ap.add_argument('--guide-t-min', type=int, default=200)
    ap.add_argument('--no-tail', action='store_true', help='h = 0 after the A–b steps (check against generate.py)')
    ap.add_argument('--keep-traj', action='store_true')
    ap.add_argument('--grad-batch', type=int, default=256)
    ap.add_argument('--tag', default='')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    use_tf32()
    dev = 'cuda'
    diff = TFGDiffusion(args.model, args.ckpt, args.tfg, args.steps, dev)
    clf = Classifier(args.model, args.clf_kind, args.clf_path, args.tfg, args.preprocess, dev)
    a_steps = {i for i in range(diff.n_steps) if diff.ts[i] > args.guide_t_min}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    z_all, lr_all = load_pool(args.base_pool, args.target, args.lam, dev)
    sizes = list(map(int, args.sizes.split(',')))
    scales = list(map(float, args.scales.split(',')))
    scales = scales * len(sizes) if len(scales) == 1 else scales
    for n, scale in zip(sizes, scales):
        t0 = time.time()
        idx = subset_index(z_all.shape[0], n, args.pool_seed).to(dev)
        zb, lrb = z_all[idx], lr_all[idx]
        gen = torch.Generator(dev).manual_seed(args.seed * 100_003 + n)
        rgen = torch.Generator().manual_seed(args.seed * 100_003 + n + 7_919)
        chain = CifarChain(diff, clf, args.target, args.lam, n, gen, noise_batch=min(n, 1000), grad_batch=args.grad_batch)
        x0, log_w, rec = run_smc(chain, zb, lrb, scale, a_steps, args.kind == 'smc', rgen,
                                 tail=not args.no_tail, keep_traj=args.keep_traj)
        with torch.no_grad():
            lr0 = torch.cat([args.lam * clf.logp(x0[c:c + 1280].view(-1, *diff.shape))[:, args.target]
                             for c in range(0, n, 1280)]).double().cpu()
        tele = (rec['path_log_w'] - (rec['log_f_final'] + rec['path_log_pq'])).abs().max().item()
        rec['check'] = {'telescoping_max_abs': tele, 'terminal_reward_recomputed_max_abs': (lr0 - rec['log_f_final']).abs().max().item()}
        rec['seconds'] = time.time() - t0
        name = f'{args.kind}_c{args.target}_r{args.seed - 401}_n{n}_b{scale:g}{args.tag}.pt'
        torch.save({'z': x0.view(-1, *diff.shape).half().cpu(), 'logp': rec.pop('log_p_final'), 'log_w': log_w.cpu(),
                    'diag': rec, 'meta': {'args': vars(args), 'pool_n': n, 'scale': scale, 'ts': diff.ts,
                                          'a_steps': sorted(a_steps)}},
                   out / name)
        summ = {k: rec[k] for k in ('log_z_smc', 'n_resample', 'n_invalid', 'check', 'seconds')}
        summ.update({'saved': str(out / name), 'ess_final': rec['ess'][-1], 'switch': rec.get('switch')})
        print(json.dumps(summ), flush=True)


if __name__ == '__main__':
    main()
