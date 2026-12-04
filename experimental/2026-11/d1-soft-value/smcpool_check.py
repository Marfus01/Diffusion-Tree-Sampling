"""Checks of the SMC tilt pools (smc_pool.py) and of the atom masses in the downstream estimators.

path  (GPU) On a control pool saved with --keep-traj (no resampling): recompute from the stored states, step by
      step, mu_theta, the shift h (A–b by estimators.pool_gradient, Tweedie by eval_offline.plug_in), the twist
      values and log p/q with full Gaussian densities (src/core/smc_weights.gaussian_step_log_ratio), and compare
      sum_i [log f_{i+1} - log f_i + log p/q] and lambda r(x_0) + sum_i log p/q with the stored final log-weights.
      With --old-pool, a run with --no-tail is compared with the existing tilt pool of generate.py (same noise,
      seed and A–b shift): max pixel difference of the endpoints.
mass  (CPU) For a tilt pool with masses forced to 1 / N, against the equal-mass code paths at noised base queries:
      B–c (kappa_mix kappa = 0), kappa = 0.75, BAR (union masses, bar_log_z_mass and its weights); splitting one atom
      into two copies with half the mass each leaves the weighted B–c and BAR gradients unchanged; with the stored
      SMC masses, the weighted power-family fit at eta = 1 gives log Z equal to the weighted BAR log Z_hat.
Prints one JSON line per case.
"""
import argparse
import json
import math
import sys

import torch

import estimators as est
from eval_offline import plug_in, pool_from
from generate import subset_index


def path_check(args):
    from image_models import REPO, Classifier, TFGDiffusion, use_tf32
    sys.path.insert(0, str(REPO))
    from src.core.smc_weights import gaussian_step_log_ratio
    use_tf32()
    dev = 'cuda'
    d = torch.load(args.pool, map_location='cpu')
    a = d['meta']['args']
    diff = TFGDiffusion(a['model'], a['ckpt'], a['tfg'], a['steps'], dev)
    clf = Classifier(a['model'], a['clf_kind'], a['clf_path'], a['tfg'], a['preprocess'], dev)
    zb, lrb = pool_from(a['base_pool'], a['target'], a['lam'], dev)
    idx = subset_index(zb.shape[0], d['meta']['pool_n'], a['pool_seed']).to(dev)
    zb, lrb = zb[idx], lrb[idx]
    traj = d['diag']['traj'].to(dev)
    a_steps, n, s = set(d['meta']['a_steps']), diff.n_steps, d['meta']['scale']

    def log_f(x, j):
        if j == 0:
            return torch.zeros(x.shape[0], dtype=torch.float64, device=dev)
        if j in a_steps:
            lg = est.kernel_logits(x, zb, diff.abar[j])
            return (torch.logsumexp(lg + lrb, -1) - torch.logsumexp(lg, -1)).double()
        with torch.no_grad():
            return (a['lam'] * clf.logp(diff.mean(x.view(-1, *diff.shape), j)[2])[:, a['target']]).double()

    tot_pq = torch.zeros(traj.shape[0], dtype=torch.float64, device=dev)
    tot_f = torch.zeros_like(tot_pq)
    for i in range(n):
        x, xn = traj[:, i], traj[:, i + 1]
        with torch.no_grad():
            mu = diff.mean(x.view(-1, *diff.shape), i)[0].flatten(1)
        sig = diff.sigma(i)
        if i in a_steps:
            h = s * est.pool_gradient(x, zb, lrb, diff.abar[i])[0]
        elif sig > 0 and not a['no_tail']:
            h = plug_in(diff, clf, x, i, a['target'], a['lam'], diff.shape)
        else:
            h = torch.zeros_like(x)
        lpq = gaussian_step_log_ratio(xn.double(), mu.double(), (sig ** 2 * h).double(),
                                      torch.tensor(sig ** 2, dtype=torch.float64, device=dev))
        tot_pq += lpq
        f_next = log_f(xn, i + 1) if i + 1 < n else log_f(x, i)
        tot_f += f_next - log_f(x, i)
    with torch.no_grad():
        lr0 = (a['lam'] * clf.logp(traj[:, n].view(-1, *diff.shape))[:, a['target']]).double()
    lw = d['log_w'].to(dev)
    out = {'pool': args.pool, 'K': traj.shape[0], 'stored_vs_recomputed_sum_max_abs': float((lw - (tot_f + tot_pq)).abs().max()),
           'stored_vs_R_times_path_ratio_max_abs': float((lw - (lr0 + tot_pq)).abs().max()),
           'log_w_range': [float(lw.min()), float(lw.max())]}
    if args.old_pool:
        old = torch.load(args.old_pool, map_location='cpu')['z'].float()
        out['no_tail_vs_old_pool_max_abs_pixel'] = float((old - d['z'].float()).abs().max())
        out['no_tail_vs_old_pool_bitwise'] = bool(torch.equal(old.half(), d['z']))
    print(json.dumps(out), flush=True)


def mass_check(args):
    torch.set_num_threads(1)
    zb, lrb = pool_from(args.base, args.target, 1.0, 'cpu')
    idx = subset_index(zb.shape[0], args.pool_n, args.pool_seed)
    zb, lrb = zb[idx], lrb[idx]
    zt, lrt = pool_from([args.pool], args.target, 1.0, 'cpu')
    n_t = zt.shape[0]
    pools = est.Pools.build(zb, lrb, zt, lrt)
    uni = torch.full((n_t,), -math.log(n_t))
    log_mu = est.union_log_mass(zb.shape[0], uni)
    lz_m = est.bar_log_z_mass(pools.log_r, log_mu, pools.alpha)
    lm = torch.log_softmax(torch.load(args.pool, map_location='cpu')['log_w'].double(), 0).float()
    g = torch.Generator().manual_seed(0)
    rel = lambda a, b: ((a - b).norm(dim=-1).max() / b.norm(dim=-1).max().clamp_min(1e-30)).item()
    j0 = int(torch.argmax(lm))
    split = lambda z, v: torch.cat([z, z[j0:j0 + 1]])
    lm_split = torch.cat([lm, lm[j0:j0 + 1]])
    lm_split[j0] = lm_split[-1] = lm[j0] - math.log(2)
    for abar in (0.02, 0.2, 0.7):
        j = torch.randint(0, zb.shape[0], (args.queries,), generator=g)
        x = math.sqrt(abar) * zb[j] + math.sqrt(1 - abar) * torch.randn(zb[j].shape, generator=g)
        bc_ref = est.kappa_mix(x, zb, lrb, zt, lrt, abar, 0.0)
        bc = est.kappa_mix(x, zb, lrb, zt, lrt, abar, 0.0, log_mass_tilt=uni)
        k_ref = est.kappa_mix(x, zb, lrb, zt, lrt, abar, 0.75)
        k = est.kappa_mix(x, zb, lrb, zt, lrt, abar, 0.75, log_mass_tilt=uni)
        bar_ref = est.estimate_core(x, pools, abar)['g_mix']
        bar = est.pool_gradient(x, pools.z, pools.log_r, abar,
                                log_prior=log_mu + est.balance_log_prior(pools.log_r, pools.alpha, lz_m))[0]
        # weighted pools: split atom j0 into two half-mass copies
        bc_w = est.kappa_mix(x, zb, lrb, zt, lrt, abar, 0.0, log_mass_tilt=lm)
        bc_ws = est.kappa_mix(x, zb, lrb, split(zt, 0), split(lrt, 0), abar, 0.0, log_mass_tilt=lm_split)
        mu_w = est.union_log_mass(zb.shape[0], lm)
        mu_ws = est.union_log_mass(zb.shape[0], lm_split)
        zu, lru = pools.z, pools.log_r
        zus, lrus = torch.cat([zu, zt[j0:j0 + 1]]), torch.cat([lru, lrt[j0:j0 + 1]])
        lzw = est.bar_log_z_mass(lru, mu_w, 0.5)
        lzws = est.bar_log_z_mass(lrus, mu_ws, 0.5)
        bar_w = est.pool_gradient(x, zu, lru, abar, log_prior=mu_w + est.balance_log_prior(lru, 0.5, lzw))[0]
        bar_ws = est.pool_gradient(x, zus, lrus, abar, log_prior=mu_ws + est.balance_log_prior(lrus, 0.5, lzws))[0]
        print(json.dumps({'abar': abar, 'pool': args.pool, 'pool_n': args.pool_n,
                          'bar_log_z_mass_uniform_minus_bar_log_z': lz_m - pools.log_z,
                          'bc_uniform_mass_vs_equal_max_rel': rel(bc, bc_ref),
                          'kappa075_uniform_mass_vs_equal_max_rel': rel(k, k_ref),
                          'bar_uniform_mass_vs_equal_max_rel': rel(bar, bar_ref),
                          'bc_split_atom_max_rel': rel(bc_ws, bc_w), 'bar_split_atom_max_rel': rel(bar_ws, bar_w),
                          'bar_split_log_z_diff': lzws - lzw}), flush=True)
    from smcpool_fit import fit_pow_weighted
    y = torch.cat([torch.zeros(zb.shape[0]), torch.ones(n_t)]).double().numpy()
    wts = torch.cat([torch.ones(zb.shape[0]), n_t * lm.double().exp()]).numpy()
    lr = torch.cat([lrb, lrt]).double().numpy()
    f1 = fit_pow_weighted(lr, y, wts, fix_eta=1.0)
    lzw = est.bar_log_z_mass(pools.log_r, est.union_log_mass(zb.shape[0], lm), 0.5)
    print(json.dumps({'weighted_pow_eta1_log_z_minus_weighted_bar_log_z': f1['log_z'] - lzw}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['path', 'mass'])
    ap.add_argument('--pool', required=True)
    ap.add_argument('--old-pool', default=None)
    ap.add_argument('--base', nargs='*', default=[])
    ap.add_argument('--target', type=int)
    ap.add_argument('--pool-n', type=int)
    ap.add_argument('--pool-seed', type=int)
    ap.add_argument('--queries', type=int, default=64)
    args = ap.parse_args()
    path_check(args) if args.mode == 'path' else mass_check(args)


if __name__ == '__main__':
    main()
