"""Maximum-likelihood fit of the tilt-pool source q_1 from the two pools of each end-to-end configuration.

The union of N_0 base samples (y = 0) and N_1 tilt samples (y = 1), alpha = N_0 / N, is a labelled sample. With
q_1 = p_theta,0 d,

    logit P(y = 1 | z) = log d(z) + log((1 - alpha) / alpha),

so p_theta,0 cancels and the likelihood needs only lambda r(z) of each sample. Two families, two parameters each:

  mix  q_1 = (1 - eta) p_theta,0 + eta pi*_0, log d = logaddexp(log(1 - eta), log eta + lambda r - zeta),
       zeta = log Z, eta in [0, 1]. Profile likelihood: on 201 grid points of eta, zeta_hat(eta) by bounded Brent
       (bracketed by a coarse zeta scan; zeta is confined to the range of lambda r over the union, where a mean
       of R lies), then Brent on the profile between the grid neighbours of the grid maximum. The likelihood
       is not concave in (eta, zeta), so the profile curve is kept. At eta = 1 the zeta equation is the BAR
       fixed point; eta -> 0 is the concatenated pool.
  pow  q_1 ∝ p_theta,0 R^eta, logit = eta lambda r - log Z_eta + log((1 - alpha) / alpha): logistic regression
       with feature lambda r, concave, solved by Newton's method. eta = 0 is the concatenated pool, eta = 1 BAR.

SE: square root of the diagonal of the inverse observed information (negative Hessian of the log-likelihood)
at the MLE; for mix at a boundary of [0, 1] it is the interior formula evaluated there.

Pools: per class, N and replicate r, the N-subset of base pool r used by downstream.py (subset seed 500 + r)
and the N tilt samples, either the e2e tilt pool (A–b at s = 1, 'old') or the tilt-best pool (A–b at its best
s, 'new'). Descriptive diagnostics, no thresholds:
  cdf      sup distance between the empirical CDF F_1 of lambda r over the tilt pool and each family's
           prediction, built from the 8 x 10^4 unguided base samples that represent pi*_0 in eval (--target-ref):
           mix (1 - eta) F_0 + eta F_pi* (F_pi* with self-normalised weights R), pow with weights R^eta.
  logodds  equal-frequency bins of lambda r over the union (BINS[N]), empirical log-odds
           log(#{y=1} / #{y=0}) (0.5 added to both counts when one is 0) against each family's fitted log-odds
           of the bin, log(sum sigma_j / sum (1 - sigma_j)); bin-count-weighted mean squared deviation.
           Under pow the logit is linear in lambda r.
log_z_base_set is log of the mean of R over those 8 x 10^4 samples, the reference for zeta_hat and the BAR log Z_hat.
Regression checks (all pools): mix at fixed eta = 1 gives zeta_hat = BAR log Z_hat; the normalised pool
weights u and u* of both families at their endpoints equal those of BAR and of the concatenated pool.
Output: <out>/eta_fit.json ({key: {'mix': {...}, 'pow': {...}, ...}}, key c{c}_n{N}_r{r}_{old|new}, read by
downstream.py --eta-fit), and figures in <figs>: profile curves and the log-odds plots at N = 10^4, r = 0.
Usage: python eta_fit.py --run <S1-run root> --prev <e2e root> --tiltbest <tiltbest root> --out <dir> --figs <dir>
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.special import expit, log_expit

import estimators as est
from e2e_plan import CLASSES, REPS
from generate import subset_index

SIZES = [50, 1000, 10000]
BINS = {50: 5, 1000: 10, 10000: 20}
ETA_GRID = np.linspace(0.0, 1.0, 201)


def loglik(f, y):
    """sum_j [y_j f_j - softplus(f_j)] for logits f."""
    return float(np.sum(np.where(y == 1, log_expit(f), log_expit(-f))))


def mix_logd(lr, eta, zeta):
    a = math.log1p(-eta) if eta < 1 else -math.inf
    b = math.log(eta) if eta > 0 else -math.inf
    return np.logaddexp(a, b + lr - zeta)


def mix_zeta(lr, y, c, eta, lo, hi):
    """zeta_hat(eta) and the profile log-likelihood at eta."""
    if eta == 0:
        return float('nan'), loglik(np.full_like(lr, c), y)
    obj = lambda z: -loglik(mix_logd(lr, eta, z) + c, y)
    grid = np.linspace(lo, hi, 65)
    v = np.array([obj(z) for z in grid])
    i = int(v.argmin())
    a, b = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    res = minimize_scalar(obj, bounds=(a, b), method='bounded', options={'xatol': 1e-10})
    z, val = (res.x, res.fun) if res.fun <= v[i] else (grid[i], v[i])
    return float(z), -float(val)


def mix_hessian(lr, y, c, eta, zeta):
    """Observed information of (eta, zeta) for the mix family, [2, 2]."""
    ld = mix_logd(lr, eta, zeta)
    w_d = np.exp(lr - zeta - ld)                  # w / d, w = R / Z
    inv_d = np.exp(-ld)
    d_eta, d_zeta = w_d - inv_d, -eta * w_d       # gradients of log d
    h_ee, h_zz, h_ez = -d_eta ** 2, -eta * w_d * (1 - eta) * inv_d, -w_d * inv_d
    s = expit(ld + c)
    q, e = s * (1 - s), y - s
    return np.array([[np.sum(q * d_eta ** 2 - e * h_ee), np.sum(q * d_eta * d_zeta - e * h_ez)],
                     [np.sum(q * d_eta * d_zeta - e * h_ez), np.sum(q * d_zeta ** 2 - e * h_zz)]])


def fit_mix(lr, y, c):
    lo, hi = float(lr.min()), float(lr.max())
    prof = [mix_zeta(lr, y, c, e, lo, hi) for e in ETA_GRID]
    ll = np.array([p[1] for p in prof])
    i = int(ll.argmax())
    a, b = ETA_GRID[max(i - 1, 0)], ETA_GRID[min(i + 1, len(ETA_GRID) - 1)]
    res = minimize_scalar(lambda e: -mix_zeta(lr, y, c, e, lo, hi)[1], bounds=(a, b), method='bounded',
                          options={'xatol': 1e-8})
    eta, best = (float(res.x), -float(res.fun)) if -res.fun > ll[i] else (float(ETA_GRID[i]), float(ll[i]))
    # zeta is not identified at eta = 0 and does not enter the weights there
    zeta = mix_zeta(lr, y, c, eta, lo, hi)[0] if eta > 0 else 0.0
    se_eta = se_zeta = float('nan')
    if eta > 0:
        cov = np.linalg.inv(mix_hessian(lr, y, c, eta, zeta))
        se_eta, se_zeta = (math.sqrt(cov[0, 0]) if cov[0, 0] > 0 else float('nan'),
                           math.sqrt(cov[1, 1]) if cov[1, 1] > 0 else float('nan'))
    inside = np.flatnonzero(ll >= best - 1.92)         # profile-likelihood 95% set on the grid
    n_modes = int(np.sum((ll[1:-1] > ll[:-2]) & (ll[1:-1] >= ll[2:]))) + int(ll[0] > ll[1]) + int(ll[-1] > ll[-2])
    return {'eta': eta, 'log_z': zeta, 'se_eta': se_eta, 'se_log_z': se_zeta, 'loglik': best,
            'zeta_at_bound': bool(zeta <= lo + 1e-6 or zeta >= hi - 1e-6),
            'profile_ci95': [float(ETA_GRID[inside.min()]), float(ETA_GRID[inside.max()])],
            'profile_ci95_contiguous': bool(inside.max() - inside.min() + 1 == len(inside)),
            'profile_local_maxima': n_modes, 'profile': (ll - best).tolist(),
            'profile_zeta': [p[0] for p in prof]}


def fit_pow(lr, y, c):
    """Newton's method for logit = eta lr - b + c; returns eta, log Z_eta = b."""
    x = np.stack([lr, -np.ones_like(lr)], 1)
    th = np.zeros(2)
    for _ in range(200):
        f = x @ th + c
        s = expit(f)
        grad = x.T @ (y - s)
        info = (x * (s * (1 - s))[:, None]).T @ x
        step = np.linalg.solve(info, grad)
        base = loglik(f, y)
        t = 1.0
        while loglik(x @ (th + t * step) + c, y) < base - 1e-12 and t > 1e-8:
            t /= 2
        th = th + t * step
        if np.max(np.abs(t * step)) < 1e-12:
            break
    f = x @ th + c
    s = expit(f)
    cov = np.linalg.inv((x * (s * (1 - s))[:, None]).T @ x)
    return {'eta': float(th[0]), 'log_z': float(th[1]), 'se_eta': math.sqrt(cov[0, 0]), 'se_log_z': math.sqrt(cov[1, 1]),
            'loglik': loglik(f, y), 'grad_norm': float(np.abs(x.T @ (y - s)).max())}


def logits(fam, p, lr, c):
    if fam == 'mix':
        return (mix_logd(lr, p['eta'], p['log_z']) if p['eta'] > 0 else np.zeros_like(lr)) + c
    return p['eta'] * lr - p['log_z'] + c


def cdf_sup(tilt, big, w_big):
    """sup_t |F_tilt(t) - F_w(t)| for the empirical CDF of tilt and the w-weighted CDF of big (both step)."""
    o = np.argsort(big)
    xb, cw = big[o], np.concatenate([[0.0], np.cumsum(w_big[o]) / w_big.sum()])
    ts = np.sort(tilt)
    pts = np.concatenate([ts, xb])
    out = 0.0
    for side in ('left', 'right'):
        f1 = np.searchsorted(ts, pts, side=side) / len(ts)
        f2 = cw[np.searchsorted(xb, pts, side=side)]
        out = max(out, float(np.abs(f1 - f2).max()))
    return out


def logodds_bins(lr, y, c, fits, n_bins):
    o = np.argsort(lr)
    rows = []
    for idx in np.array_split(o, n_bins):
        n1, n0 = int(y[idx].sum()), int(len(idx) - y[idx].sum())
        sm = 0.5 if min(n1, n0) == 0 else 0.0
        row = {'lr_mean': float(lr[idx].mean()), 'lr_lo': float(lr[idx].min()), 'lr_hi': float(lr[idx].max()),
               'n': len(idx), 'n1': n1, 'emp': math.log((n1 + sm) / (n0 + sm))}
        for fam, p in fits.items():
            s = expit(logits(fam, p, lr[idx], c))
            row[fam] = float(math.log(s.sum() / (1 - s).sum()))
        rows.append(row)
    n = np.array([r['n'] for r in rows], dtype=float)
    msd = {fam: float(np.sum(n * np.array([(r['emp'] - r[fam]) ** 2 for r in rows])) / n.sum()) for fam in fits}
    return rows, msd


def endpoint_checks(lrb, lrt, fits):
    """Max deviations of the regression checks on one pool (float32 log R as in downstream.py)."""
    pools = est.Pools.build(lrb[:, None], lrb, lrt[:, None], lrt)
    lr, a = pools.log_r.double(), pools.alpha
    y = np.r_[np.zeros(len(lrb)), np.ones(len(lrt))]
    c = math.log((1 - a) / a)
    l64 = lr.numpy()
    z1, _ = mix_zeta(l64, y, c, 1.0, float(l64.min()), float(l64.max()))
    norm = lambda lp: (torch.softmax(lp, 0), torch.softmax(lp + lr, 0))
    dev = lambda p, q: max(float((p[0] - q[0]).abs().max() / q[0].max()), float((p[1] - q[1]).abs().max() / q[1].max()))
    bar, cat = norm(est.balance_log_prior(lr, a, pools.log_z)), norm(torch.zeros_like(lr))
    lz_m, lz_p = fits['mix']['log_z'], fits['pow']['log_z']
    return {'mix_eta1_logz_minus_bar': z1 - pools.log_z,
            'mix_eta1_vs_bar': dev(norm(est.mixture_log_prior(lr, a, 1.0, pools.log_z)), bar),
            'mix_eta1_bitwise_bar': bool(torch.equal(est.mixture_log_prior(pools.log_r, a, 1.0, pools.log_z),
                                                     est.balance_log_prior(pools.log_r, a, pools.log_z))),
            'mix_eta0_vs_cat': dev(norm(est.mixture_log_prior(lr, a, 0.0, lz_m)), cat),
            'pow_eta1_vs_bar': dev(norm(est.power_log_prior(lr, a, 1.0, pools.log_z)), bar),
            'pow_eta0_vs_cat': dev(norm(est.power_log_prior(lr, a, 0.0, lz_p)), cat),
            'pow_eta0_exact_zero': bool((est.power_log_prior(pools.log_r, a, 0.0, lz_p) == 0).all())}


def load_logp(path, c):
    return torch.load(path, map_location='cpu')['logp'][:, c].float()


def figures(res, big, figs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figs.mkdir(parents=True, exist_ok=True)
    fig, axs = plt.subplots(2, 2, figsize=(9, 6.5), sharex=True)
    for i, c in enumerate(CLASSES):
        for j, pool in enumerate(('old', 'new')):
            ax = axs[i, j]
            for n, col in zip(SIZES, ('C0', 'C1', 'C2')):
                for r in REPS:
                    p = np.array(res[f'c{c}_n{n}_r{r}_{pool}']['mix']['profile'])
                    ax.plot(ETA_GRID, np.maximum(p, -30), color=col, lw=1, label=f'N={n}' if r == 0 else None)
            ax.axhline(-1.92, color='k', lw=0.6, ls=':')
            ax.set_title(f'class {c}, {pool} tilt pool', fontsize=10)
            ax.set_ylim(-30, 1)
            if i == 1:
                ax.set_xlabel(r'$\eta$')
            if j == 0:
                ax.set_ylabel('profile log-lik. − max')
    axs[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figs / 'mix_profile.png', dpi=150)
    plt.close(fig)
    for c in CLASSES:
        for pool in ('old', 'new'):
            k = f'c{c}_n10000_r0_{pool}'
            q = res[k]
            rows = q['logodds_bins']
            fig, ax = plt.subplots(figsize=(5, 3.6))
            xs = np.linspace(min(r['lr_lo'] for r in rows), max(r['lr_hi'] for r in rows), 400)
            ax.plot([r['lr_mean'] for r in rows], [r['emp'] for r in rows], 'ko', ms=4, label='empirical (bins)')
            ax.plot(xs, logits('pow', q['pow'], xs, q['c']), 'C0', label=f"power, η={q['pow']['eta']:.2f}")
            ax.plot(xs, logits('mix', q['mix'], xs, q['c']), 'C3', label=f"mixture, η={q['mix']['eta']:.2f}")
            ax.set_xlabel(r'$\lambda r$')
            ax.set_ylabel('log-odds (tilt : base)')
            ax.set_title(f'class {c}, {pool} tilt pool, N = $10^4$, r = 0', fontsize=10)
            ax.legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(figs / f'logodds_c{c}_{pool}_n10000_r0.png', dpi=150)
            plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--prev', required=True)
    ap.add_argument('--tiltbest', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--figs', required=True)
    args = ap.parse_args()
    tilt_dir = {'old': f'{args.prev}/tilt', 'new': f'{args.tiltbest}/tilt'}
    ref = [f'{args.run}/l2/base_s{101 + q}_shard0.pt' for q in REPS] + [f'{args.run}/l2/base_s201_shard{q}.pt' for q in range(5)]
    res, big = {}, {}
    for c in CLASSES:
        big[c] = torch.cat([load_logp(p, c) for p in ref]).double().numpy()
        w0, wpi = np.ones_like(big[c]), np.exp(big[c] - big[c].max())
        log_z_big = float(np.log(wpi.mean()) + big[c].max())
        for r in REPS:
            base_all = load_logp(f'{args.run}/l2/base_s{101 + r}_shard0.pt', c)
            for n in SIZES:
                lrb = base_all[subset_index(base_all.numel(), n, 500 + r)]
                for pool in ('old', 'new'):
                    lrt = load_logp(f'{tilt_dir[pool]}/lidar_c{c}_s{401 + r}_shard{n}.pt', c)
                    lr = torch.cat([lrb, lrt]).double().numpy()
                    y = np.r_[np.zeros(len(lrb)), np.ones(len(lrt))]
                    alpha = len(lrb) / len(lr)
                    cc = math.log((1 - alpha) / alpha)
                    fits = {'mix': fit_mix(lr, y, cc), 'pow': fit_pow(lr, y, cc)}
                    tl = lrt.double().numpy()
                    fits['mix']['cdf_sup'] = cdf_sup(tl, big[c], (1 - fits['mix']['eta']) * w0 / w0.sum() + fits['mix']['eta'] * wpi / wpi.sum())
                    fits['pow']['cdf_sup'] = cdf_sup(tl, big[c], np.exp(fits['pow']['eta'] * (big[c] - big[c].max())))
                    bins, msd = logodds_bins(lr, y, cc, {f: fits[f] for f in ('mix', 'pow')}, BINS[n])
                    for f in ('mix', 'pow'):
                        fits[f]['logodds_msd'] = msd[f]
                    k = f'c{c}_n{n}_r{r}_{pool}'
                    res[k] = {**fits, 'class': c, 'pool_n': n, 'rep': r, 'pool': pool, 'alpha': alpha, 'c': cc,
                              'bar_log_z': est.bar_log_z(lrb, lrt), 'log_z_base_set': log_z_big, 'logodds_bins': bins,
                              'checks': endpoint_checks(lrb, lrt, fits),
                              'cdf_sup_base': cdf_sup(tl, big[c], w0), 'cdf_sup_target': cdf_sup(tl, big[c], wpi)}
                    m, p = fits['mix'], fits['pow']
                    print(f"{k}: mix eta {m['eta']:.3f}±{m['se_eta']:.3f} zeta {m['log_z']:.2f} (BAR {res[k]['bar_log_z']:.2f}) "
                          f"ll {m['loglik']:.2f} | pow eta {p['eta']:.3f}±{p['se_eta']:.3f} logZ {p['log_z']:.2f} ll {p['loglik']:.2f} | "
                          f"cdf {m['cdf_sup']:.3f}/{p['cdf_sup']:.3f} lo {m['logodds_msd']:.3f}/{p['logodds_msd']:.3f} | "
                          f"checks {res[k]['checks']}", flush=True)
    worst = {k: max(abs(v['checks'][k]) for v in res.values()) for k in res[next(iter(res))]['checks'] if not k.endswith(('bitwise_bar', 'exact_zero'))}
    flags = {k: all(v['checks'][k] for v in res.values()) for k in ('mix_eta1_bitwise_bar', 'pow_eta0_exact_zero')}
    print(json.dumps({'worst_checks': worst, **flags}))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'eta_fit.json').write_text(json.dumps({'checks_worst': {**worst, **flags}, **res}, indent=1))
    figures(res, big, Path(args.figs))


if __name__ == '__main__':
    main()
