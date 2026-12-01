"""方向1 阶段 1 块 1: implementation acceptance and calibration of the first-order source-bias
prediction on 1-D and 2-D Gaussian mixtures (refine-logs/EXPERIMENT_PLAN.md「块 1」).

Sections (each timed separately in metadata.json):
  zero      R ≡ 1: every same-pool estimator returns exactly 0.
  rate      MSE to the closed-form grad log M_t for n in {1e2, 1e3, 1e4} particles per pool, against
            the linearised variance of 推导文档 02 computed by quadrature.
  reference the 1-D standard-Gaussian numbers quoted in 推导文档 02.
  mismatch  q_hist = pi*_0 exp(-eps h) / c: true bias of BAR / B–c / concatenated pools (quadrature),
            the first-order prediction of 大纲 §7 第 2 条, the BAR identity, and its pool estimate.
  loss      the paired loss identity of 实验设定 §5.1 against the closed-form M_t and grad log M_t.

Usage: python block1.py --out <dir> [--reps-scale 0.05] [--sections zero,rate,...]
"""
import os

for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import argparse
import json
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import scipy
import torch

import estimators as est
from gmm_toy import GMM, Grid, ddpm_alpha_bar, make_problems

torch.set_num_threads(1)
HERE = Path(__file__).resolve().parent

CONFIG = {
    'abar_targets': [0.1, 0.5, 0.9, 0.99],
    'loss_step': 20,                       # s = t - 20 on the T = 1000 linear schedule (a 50-step sampler)
    'zero': {'n': 1000, 'n_queries': 128},
    'rate': {'problems': ['1d-gmm-b1', '1d-gmm-b2.5', '2d-gmm-b1', '2d-gmm-b2'],
             'n': [100, 1000, 10000], 'reps': 400, 'n_queries': 64},
    'reference': {'reps': 4000, 'n_per_pool': 200},
    'mismatch': {'problems': ['1d-gmm-b2.5', '2d-gmm-b1'], 'abar_targets': [0.1, 0.5, 0.9],
                 'kl_targets': [1e-4, 1e-3, 0.01, 0.05, 0.2, 1.0], 'mc_min_kl': 0.01,
                 'n': 10000, 'reps': 50, 'n_queries': 32},
    'loss': {'problems': ['1d-gmm-b2.5', '2d-gmm-b1'], 'abar_targets': [0.1, 0.5, 0.9],
             'n_pool': 1000, 'n_traj': 20000},
    'grid_per_dim': {1: 4001, 2: 241},
    'gates': {
        'zero_max_abs': 0.0,
        # n * MSE at the largest n against the linearised variance: |ratio - 1| <= 3 SE(ratio) + slack
        'rate_abar': [0.1, 0.5], 'rate_ratio_se': 3.0, 'rate_ratio_slack': 0.05,
        'mismatch_rel_err': 0.2, 'mismatch_rel_err_smallest': 0.1, 'mismatch_convergence_ratio': [2.0, 5.0],
        'loss_abs_z': 3.0,
    },
    'seed': 20261130,
}
POOL_ESTIMATORS = ['lidar', 'tilt_mirror', 'bar_mixture', 'weighted_average', 'concatenated']


def T(a):
    return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float64))


def abar_levels(targets):
    abar = ddpm_alpha_bar()
    out = []
    for a in targets:
        t = int(np.argmin(np.abs(abar - a)))          # 0-based index, t + 1 is the DDPM step
        out.append({'target': a, 't': t + 1, 'abar': float(abar[t]),
                    'abar_s': float(abar[t - CONFIG['loss_step']])})
    return out


def draw_pools(prob, n, rng, tilt=None, solve_bar=True):
    """Base pool from p_0 and tilt pool from pi*_0 (or `tilt`), n particles each."""
    zb = prob.prior.sample(n, rng)
    zt = (prob.target if tilt is None else tilt).sample(n, rng)
    return est.Pools.build(T(zb), T(prob.reward.log_r(zb)), T(zt), T(prob.reward.log_r(zt)), solve_bar)


# --------------------------------------------------------------------------- quadrature

class Quad:
    """Grid quadrature for one problem: normalised grid measures and the linearised variances."""

    def __init__(self, prob, extra_gmms=()):
        g = Grid.covering([prob.prior, prob.target, *extra_gmms], CONFIG['grid_per_dim'][prob.d])
        self.prob = prob
        self.z = T(g.points)
        self.log_r = T(prob.reward.log_r(g.points))
        self.lp0 = self.log_density(prob.prior)

    def log_density(self, gmm: GMM):
        lp = T(gmm.logpdf(self.z.numpy()))
        return lp - torch.logsumexp(lp, 0)

    def surrogate_gradient(self, x, abar, log_prior):
        """c_t (E_{prior K R}[Z] - E_{prior K}[Z]) for a grid prior density."""
        return est.pool_gradient(x, self.z, self.log_r, abar, log_prior=log_prior)[0]

    def influence(self, x, abar):
        """H(z) on the grid, [Q, G, d], with all normalisers taken under p_0 (推导文档 02「线性化与影响函数」)."""
        lk = est.kernel_logits(x, self.z, abar)
        logits = lk + self.lp0
        log_ek = torch.logsumexp(logits, -1, keepdim=True)
        log_ekr = torch.logsumexp(logits + self.log_r, -1, keepdim=True)
        m = torch.softmax(logits, -1) @ self.z
        m_star = torch.softmax(logits + self.log_r, -1) @ self.z
        a1 = torch.exp(lk + self.log_r - log_ekr)[..., None]
        a2 = torch.exp(lk - log_ek)[..., None]
        zz = self.z[None]
        return est.c_t(abar) * (a1 * (zz - m_star[:, None]) - a2 * (zz - m[:, None]))

    def predicted_variance(self, x, abar, n_per_pool, chunk=16):
        """Leading-order tr Var per query for n particles in each pool (alpha = 1/2), [Q] each."""
        rz = torch.exp(self.log_r - self.prob.log_z)              # R / Z
        D = 0.5 + 0.5 * rz
        rho = 0.5 * rz / D
        p0 = torch.exp(self.lp0)
        overlap = (p0 * D * rho * (1 - rho)).sum()
        out = {k: [] for k in ('lidar', 'tilt_mirror', 'bar_mixture', 'weighted_average')}
        for i in range(0, x.shape[0], chunk):
            H = self.influence(x[i:i + chunk], abar)
            h2 = (H * H).sum(-1)
            va = (p0 * h2).sum(-1) / n_per_pool
            vb = (p0 * h2 / rz).sum(-1) / n_per_pool
            e_rho_h = ((p0 * rho)[None, :, None] * H).sum(1)
            vm = ((p0 * h2 / D).sum(-1) + (e_rho_h * e_rho_h).sum(-1) / overlap) / (2 * n_per_pool)
            out['lidar'].append(va)
            out['tilt_mirror'].append(vb)
            out['bar_mixture'].append(vm)
            out['weighted_average'].append(va * vb / (va + vb))
        return {k: torch.cat(v) for k, v in out.items()}


def population_bar_log_z(log_qmix, log_r, alpha, tol=1e-13):
    """Large-sample limit of Z_hat: the BAR fixed point with sample means replaced by E_{q_mix}."""
    log_z = torch.tensor(0.0, dtype=torch.float64)
    for _ in range(100_000):
        new = torch.logsumexp(log_qmix + est.balance_log_prior(log_r, alpha, log_z) + log_r, 0)
        if abs(new - log_z) < tol:
            return new
        log_z = new
    raise RuntimeError('population BAR did not converge')


# --------------------------------------------------------------------------- sections

def section_zero(problems, levels, rng):
    cfg = CONFIG['zero']
    rows = []
    for name, prob in problems.items():
        x = T(prob.target_t(0.5).sample(cfg['n_queries'], rng))
        for lv in levels:
            zero = torch.zeros(cfg['n'], dtype=torch.float64)
            pools = est.Pools.build(T(prob.prior.sample(cfg['n'], rng)), zero,
                                    T(prob.target.sample(cfg['n'], rng)), zero)
            g, aux = est.estimate_all(x, pools, lv['abar'])
            row = {'problem': name, 'abar': lv['abar']}
            row.update({k: float(v.abs().max()) for k, v in g.items()})
            # the model-score variant is not a same-pool estimator and is not zero under R ≡ 1
            x0 = T(prob.tweedie_mean(x.numpy(), lv['abar']))
            row['model_score_beta0'] = float(est.model_score_blend(
                x0, aux['w'], aux['w_star'], pools.z, lv['abar'], 0.0).abs().max())
            rows.append(row)
    worst = max(max(r[k] for k in POOL_ESTIMATORS) for r in rows)
    return {'rows': rows, 'max_abs_pool_estimators': worst,
            'pass': worst <= CONFIG['gates']['zero_max_abs']}


def section_rate(problems, levels, rng, reps):
    cfg, gates = CONFIG['rate'], CONFIG['gates']
    rows = []
    for name in cfg['problems']:
        prob = problems[name]
        quad = Quad(prob)
        for lv in levels:
            abar = lv['abar']
            x = T(prob.target_t(abar).sample(cfg['n_queries'], rng))
            g_true = T(prob.grad_log_m(x.numpy(), abar))
            g_norm2 = float((g_true * g_true).sum(-1).mean())
            pred_unit = quad.predicted_variance(x, abar, 1)
            for n in cfg['n']:
                pred = {k: v / n for k, v in pred_unit.items()}
                sq = {k: [] for k in POOL_ESTIMATORS}
                ess_mix = []
                for _ in range(reps):
                    g_hat, diag = est.estimate_all(x, draw_pools(prob, n, rng), abar)
                    for k, v in g_hat.items():
                        sq[k].append(((v - g_true) ** 2).sum(-1).mean().item())
                    ess_mix.append(diag['ess_mix'].median().item())
                row = {'problem': name, 'abar': abar, 't': lv['t'], 'n': n, 'reps': reps,
                       'mean_sq_grad': g_norm2, 'ess_mix_median': float(np.median(ess_mix))}
                for k in POOL_ESTIMATORS:
                    a = np.asarray(sq[k])
                    row[f'mse_{k}'] = float(a.mean())
                    row[f'mse_se_{k}'] = float(a.std(ddof=1) / np.sqrt(len(a)))
                    if k in pred:
                        row[f'pred_{k}'] = float(pred[k].mean())
                rows.append(row)
    # Gate: n * MSE at the largest n matches the linearised variance within its Monte Carlo error.
    # Slopes are reported, not gated: at small n the plug-in weights are outside the linear regime.
    summary, ok = [], True
    for name in cfg['problems']:
        for lv in levels:
            sub = [r for r in rows if r['problem'] == name and r['abar'] == lv['abar']]
            ns = np.log([r['n'] for r in sub])
            for k in ('lidar', 'tilt_mirror', 'bar_mixture', 'weighted_average'):
                mse = np.log([r[f'mse_{k}'] for r in sub])
                ratio = sub[-1][f'mse_{k}'] / sub[-1][f'pred_{k}']
                rel_se = sub[-1][f'mse_se_{k}'] / sub[-1][f'mse_{k}']
                gated = lv['target'] in gates['rate_abar']
                passed = abs(ratio - 1) <= gates['rate_ratio_se'] * rel_se * ratio + gates['rate_ratio_slack']
                if gated:
                    ok &= passed
                summary.append({'problem': name, 'abar': lv['abar'], 'estimator': k,
                                'slope_all': float(np.polyfit(ns, mse, 1)[0]),
                                'slope_last': float((mse[-1] - mse[-2]) / (ns[-1] - ns[-2])),
                                'ratio_at_max_n': ratio, 'rel_se_at_max_n': rel_se,
                                'gated': gated, 'pass': passed})
            summary.append({'problem': name, 'abar': lv['abar'], 'estimator': 'concatenated',
                            'mse_at_max_n': sub[-1]['mse_concatenated'], 'gated': False})
    return {'rows': rows, 'summary': summary, 'pass': ok}


def section_reference(problems, rng, reps):
    """推导文档 02 的一维核算：p_0 = N(0, 1), r = beta z, x = 0, two pools of 200 (pure base: 400)."""
    cfg = CONFIG['reference']
    n = cfg['n_per_pool']
    quoted = [  # (beta, abar, estimator, value quoted in 推导文档 02)
        (3.0, 0.1, 'lidar', 0.053), (3.0, 0.1, 'tilt_mirror', 0.081), (3.0, 0.1, 'bar_mixture', 0.0010),
        (3.0, 0.1, 'wavg_posthoc', 0.049), (3.0, 0.1, 'bar_mixture_true_z', 0.0009),
        (1.0, 0.99, 'lidar', 0.028), (1.0, 0.99, 'tilt_mirror', 0.049), (1.0, 0.99, 'bar_mixture', 0.017),
        (3.0, 0.999, 'lidar', 1.06), (3.0, 0.999, 'tilt_mirror', 200.0), (3.0, 0.999, 'bar_mixture', 1.05),
        (3.0, 0.5, 'bar_mixture_true_z', 0.0083), (3.0, 0.5, 'bar_mixture', 0.0114),
        (3.0, 0.1, 'lidar_400', 0.038), (3.0, 0.1, 'bar_mixture', 0.00093),
        (0.5, 0.5, 'lidar_400', 0.000356), (0.5, 0.5, 'bar_mixture', 0.000363),
        (3.0, 0.5, 'lidar_400', 0.018), (3.0, 0.5, 'bar_mixture', 0.012),
    ]
    cache = {}
    for beta, abar in sorted({(b, a) for b, a, _, _ in quoted}):
        prob = problems[f'1d-gauss-b{beta:g}']
        x = torch.zeros(1, 1, dtype=torch.float64)
        g_true = T(prob.grad_log_m(x.numpy(), abar))
        err = {k: [] for k in ('lidar', 'tilt_mirror', 'bar_mixture', 'bar_mixture_true_z', 'lidar_400')}
        e_a, e_b = [], []
        for _ in range(reps):
            pools = draw_pools(prob, n, rng)
            g, _ = est.estimate_all(x, pools, abar)
            g_z, _ = est.estimate_all(x, pools, abar, log_z=prob.log_z)
            e_a.append((g['lidar'] - g_true).item()), e_b.append((g['tilt_mirror'] - g_true).item())
            for k in ('lidar', 'tilt_mirror', 'bar_mixture'):
                err[k].append(((g[k] - g_true) ** 2).item())
            err['bar_mixture_true_z'].append(((g_z['bar_mixture'] - g_true) ** 2).item())
            zb2 = T(prob.prior.sample(2 * n, rng))
            err['lidar_400'].append(((est.pool_gradient(x, zb2, T(prob.reward.log_r(zb2.numpy())), abar)[0]
                                      - g_true) ** 2).item())
        e_a, e_b = np.asarray(e_a), np.asarray(e_b)
        kappa = float(np.mean(e_b * (e_b - e_a)) / np.mean((e_a - e_b) ** 2))   # post-hoc optimal constant
        res = {k: float(np.mean(v)) for k, v in err.items()}
        res['wavg_posthoc'] = float(np.mean((kappa * e_a + (1 - kappa) * e_b) ** 2))
        res['wavg_posthoc_kappa'] = kappa
        res['se'] = {k: float(np.std(v, ddof=1) / np.sqrt(reps)) for k, v in err.items()}
        cache[(beta, abar)] = res
    rows = [{'beta': b, 'abar': a, 'estimator': k, 'quoted': q, 'measured': cache[(b, a)][k],
             'se': cache[(b, a)]['se'].get(k)} for b, a, k, q in quoted]
    return {'rows': rows, 'reps': reps}


def mismatch_family(prob, kind):
    """h(z) and the q_hist family pi*_0 exp(-eps h) / c for one mismatch type."""
    tgt = prob.target
    d = prob.d
    if kind == 'temper':        # history tilted by R^{1 - eps}: h = r
        return (lambda z: prob.reward.log_r(z)), (lambda eps: tgt.tilt(-eps * prob.reward.b, -eps * prob.reward.A)[0])
    if kind == 'concentrate':   # history concentrated around the target mean: h = |z - m*|^2 / 2
        m = tgt.mean()
        return ((lambda z: 0.5 * ((z - m) ** 2).sum(-1)),
                (lambda eps: tgt.tilt(eps * m, eps * np.eye(d))[0]))
    if kind == 'orthogonal':    # history pushed along a direction the reward ignores: h = <b_perp, z>
        b = prob.reward.b
        b_perp = np.array([-b[1], b[0]])
        return (lambda z: z @ b_perp), (lambda eps: tgt.tilt(-eps * b_perp)[0])
    raise ValueError(kind)


def kl_on_grid(quad, q: GMM):
    lq = quad.log_density(q)
    lt = quad.log_density(quad.prob.target)
    return float((torch.exp(lq) * (lq - lt)).sum())


def eps_for_kl(quad, family, kl_target):
    lo, hi = -12.0, 8.0                                   # bisection on log eps; KL is increasing in eps
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if kl_on_grid(quad, family(np.exp(mid))) < kl_target:
            lo = mid
        else:
            hi = mid
    return float(np.exp(0.5 * (lo + hi)))


def section_mismatch(problems, rng, reps):
    cfg = CONFIG['mismatch']
    levels = abar_levels(cfg['abar_targets'])
    rows = []
    for name in cfg['problems']:
        prob = problems[name]
        kinds = ['temper', 'concentrate'] + (['orthogonal'] if prob.d == 2 else [])
        # one query set per noise level, shared by every mismatch type and level
        queries = {lv['abar']: T(prob.target_t(lv['abar']).sample(cfg['n_queries'], rng)) for lv in levels}
        for kind in kinds:
            h_fn, family = mismatch_family(prob, kind)
            probe = Quad(prob, extra_gmms=[family(e) for e in (0.0, 1.0, 3.0)])
            for kl in cfg['kl_targets']:
                eps = eps_for_kl(probe, family, kl)
                q_hist = family(eps)
                quad = Quad(prob, extra_gmms=[q_hist])
                lq = quad.log_density(q_hist)
                lp0, log_r = quad.lp0, quad.log_r
                alpha = 0.5
                log_qmix = torch.logaddexp(lp0 + np.log(alpha), lq + np.log(1 - alpha))
                log_z_inf = population_bar_log_z(log_qmix, log_r, alpha)
                lp_eff_mix = log_qmix + est.balance_log_prior(log_r, alpha, log_z_inf)
                lp_eff_b = lq - log_r
                # first-order ingredients under p_0 with the true Z
                rz = torch.exp(log_r - prob.log_z)
                rho = (1 - alpha) * rz / (alpha + (1 - alpha) * rz)
                h = T(h_fn(quad.z.numpy()))
                p0 = torch.exp(lp0)
                f = rho * (h - (p0 * rho * h).sum() / (p0 * rho).sum())
                for lv in levels:
                    abar, ct = lv['abar'], est.c_t(lv['abar'])
                    x = queries[abar]
                    g_true = T(prob.grad_log_m(x.numpy(), abar))
                    g_quad = quad.surrogate_gradient(x, abar, lp0)
                    bias_mix = quad.surrogate_gradient(x, abar, lp_eff_mix) - g_quad
                    bias_b = quad.surrogate_gradient(x, abar, lp_eff_b) - g_quad
                    bias_cat = quad.surrogate_gradient(x, abar, log_qmix) - g_quad
                    logits = est.kernel_logits(x, quad.z, abar) + lp0
                    wP, wQ = torch.softmax(logits, -1), torch.softmax(logits + log_r, -1)

                    def cov_term(fv):
                        def cov(w):
                            return w @ (quad.z * fv[:, None]) - (w @ quad.z) * (w @ fv)[:, None]
                        return -eps * ct * (cov(wQ) - cov(wP))
                    pred_mix, pred_b = cov_term(f), cov_term(h)
                    # the linear functional int H d(p_eff - p_0) with the exact H (left side of the BAR identity)
                    p_eff = torch.exp(lp_eff_mix - torch.logsumexp(lp_eff_mix, 0))
                    ident = torch.zeros_like(x)
                    for i in range(0, x.shape[0], 16):
                        H = quad.influence(x[i:i + 16], abar)
                        ident[i:i + 16] = ((p_eff - p0)[None, :, None] * H).sum(1)
                    def rel(a, b):
                        """Aggregate relative error over the queries, ||a - b||_Q / ||b||_Q."""
                        return ((a - b).norm() / b.norm()).item()
                    nb = bias_mix.norm(dim=-1)
                    row = {
                        'problem': name, 'kind': kind, 'kl': kl, 'eps': eps, 'abar': abar,
                        'quad_grad_max_abs_err': (g_quad - g_true).abs().max().item(),
                        'bias_mix_over_grad': (bias_mix.norm() / g_true.norm()).item(),
                        'rms_bias_mix': (nb.pow(2).mean().sqrt()).item(),
                        'rms_bias_tilt_mirror': bias_b.pow(2).sum(-1).mean().sqrt().item(),
                        'rms_bias_concatenated': bias_cat.pow(2).sum(-1).mean().sqrt().item(),
                        'rms_concat_minus_mix': (bias_cat - bias_mix).pow(2).sum(-1).mean().sqrt().item(),
                        'rel_err_first_order_mix': rel(pred_mix, bias_mix),
                        'rel_err_first_order_tilt_mirror': rel(pred_b, bias_b),
                        'rel_err_linear_functional_mix': rel(ident, bias_mix),
                    }
                    if kl >= cfg['mc_min_kl']:
                        # Monte Carlo: the estimator's own bias and the pool-based diagnostic
                        mc_bias, mc_diag = [], []
                        for _ in range(reps):
                            pools = draw_pools(prob, cfg['n'], rng, tilt=q_hist)
                            mc_bias.append(est.estimate_all(x, pools, abar)[0]['bar_mixture'] - g_true)
                            mc_diag.append(est.bar_source_diagnostic(
                                x, abar, pools, draw_pools(prob, cfg['n'], rng, tilt=q_hist, solve_bar=False)))
                        mc_bias, mc_diag = torch.stack(mc_bias), torch.stack(mc_diag)
                        se_mean = (mc_bias.var(0).sum() / reps).sqrt()
                        row.update({
                            # ~1 when the estimator's mean differs from the quadrature bias only by MC noise
                            'mc_bias_deviation_over_se': ((mc_bias.mean(0) - bias_mix).norm() / se_mean).item(),
                            'mc_bias_se_over_bias': (se_mean / bias_mix.norm()).item(),
                            'rel_err_pool_diagnostic_mean': rel(mc_diag.mean(0), bias_mix),
                            'rel_err_pool_diagnostic_vs_linear_functional': rel(mc_diag.mean(0), ident),
                            'pool_diagnostic_sd_over_bias': ((mc_diag.var(0).sum()).sqrt() / bias_mix.norm()).item(),
                        })
                    rows.append(row)
    # The first-order term is the derivative at eps = 0 iff its relative error vanishes like eps,
    # i.e. like sqrt(KL): the two smallest KL levels (ratio 10) should differ by about sqrt(10).
    gates = CONFIG['gates']
    groups = []
    k1, k2 = sorted(cfg['kl_targets'])[:2]
    for key in sorted({(r['problem'], r['kind'], r['abar']) for r in rows}):
        sub = {r['kl']: r for r in rows if (r['problem'], r['kind'], r['abar']) == key}
        e1, e2 = sub[k1]['rel_err_first_order_mix'], sub[k2]['rel_err_first_order_mix']
        valid = [kl for kl in sorted(sub) if sub[kl]['rel_err_first_order_mix'] <= gates['mismatch_rel_err']]
        groups.append({'problem': key[0], 'kind': key[1], 'abar': key[2], 'rel_err_smallest_kl': e1,
                       'convergence_ratio': e2 / e1,
                       'valid_up_to_kl': max(valid) if valid else None,
                       'pass': e1 <= gates['mismatch_rel_err_smallest']
                       and gates['mismatch_convergence_ratio'][0] <= e2 / e1 <= gates['mismatch_convergence_ratio'][1]})
    return {'rows': rows, 'groups': groups, 'pass': all(g['pass'] for g in groups)}


def section_loss(problems, rng):
    cfg = CONFIG['loss']
    rows = []
    for name in cfg['problems']:
        prob = problems[name]
        for lv in abar_levels(cfg['abar_targets']):
            abar, abar_s = lv['abar'], lv['abar_s']
            pools = draw_pools(prob, cfg['n_pool'], rng)
            X = prob.p_t(abar).sample(cfg['n_traj'], rng)
            Y = prob.reverse_step(X, abar, abar_s, rng)
            Z0 = prob.endpoint(Y, abar_s, rng)
            R = np.exp(prob.reward.log_r(Z0))
            S = T(prob.transition_score(X, Y, abar, abar_s))
            M = np.exp(prob.log_m(X, abar))
            g = T(prob.grad_log_m(X, abar))
            Xt = T(X)
            g_mix, g_a = [], []
            for i in range(0, len(X), 2000):
                g_hat, _ = est.estimate_all(Xt[i:i + 2000], pools, abar)
                g_mix.append(g_hat['bar_mixture'])
                g_a.append(g_hat['lidar'])
            g_mix, g_a = torch.cat(g_mix), torch.cat(g_a)
            Rt, Mt = T(R), T(M)

            def paired(ga, gb):
                d_obs = Rt * ((ga * ga).sum(-1) - (gb * gb).sum(-1) - 2 * ((ga - gb) * S).sum(-1))
                d_orc = Mt * (((ga - g) ** 2).sum(-1) - ((gb - g) ** 2).sum(-1))
                diff = (d_obs - d_orc).numpy()
                se = diff.std(ddof=1) / np.sqrt(len(diff))
                return {'D': d_obs.mean().item(), 'D_se': d_obs.std().item() / np.sqrt(len(diff)),
                        'oracle': d_orc.mean().item(), 'z': float(diff.mean() / se)}
            A = (Rt * (g_mix * g_mix).sum(-1)).mean().item()
            B = (Rt * (g_mix * S).sum(-1)).mean().item()
            A_o = (Mt * (g_mix * g_mix).sum(-1)).mean().item()
            B_o = (Mt * (g_mix * g).sum(-1)).mean().item()
            rows.append({'problem': name, 'abar': abar, 'abar_s': abar_s,
                         'mix_vs_lidar': paired(g_mix, g_a),
                         'mix_vs_zero': paired(g_mix, torch.zeros_like(g_mix)),
                         'c_star_mix': B / A, 'c_star_mix_oracle': B_o / A_o})
    worst = max(abs(r[k]['z']) for r in rows for k in ('mix_vs_lidar', 'mix_vs_zero'))
    return {'rows': rows, 'max_abs_z': worst, 'pass': worst < CONFIG['gates']['loss_abs_z']}


# --------------------------------------------------------------------------- run bookkeeping

def git_info(out_dir):
    def run(*cmd):
        return subprocess.run(cmd, cwd=HERE, capture_output=True, text=True).stdout
    commit = run('git', 'rev-parse', 'HEAD').strip()
    diff = run('git', 'diff', 'HEAD', '--', '.')
    for f in run('git', 'ls-files', '--others', '--exclude-standard', '--', '.').split():
        diff += run('git', 'diff', '--no-index', '--', '/dev/null', f)
    if diff:
        (out_dir / 'uncommitted.patch').write_text(diff)
    return {'commit': commit, 'dirty': bool(diff)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True, help='results/<run_id> directory')
    ap.add_argument('--reps-scale', type=float, default=1.0, help='scales every Monte Carlo repetition count')
    ap.add_argument('--sections', default='zero,rate,reference,mismatch,loss')
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sections = args.sections.split(',')
    rng = np.random.default_rng(CONFIG['seed'])
    problems = make_problems()
    levels = abar_levels(CONFIG['abar_targets'])

    def scaled(r):
        return max(2, int(round(r * args.reps_scale)))

    meta = {'argv': sys.argv, 'config': CONFIG, 'reps_scale': args.reps_scale, 'git': git_info(out),
            'host': platform.node(), 'python': sys.version, 'numpy': np.__version__,
            'scipy': scipy.__version__, 'torch': torch.__version__, 'torch_threads': torch.get_num_threads(),
            'start': time.strftime('%Y-%m-%d %H:%M:%S'), 'abar_levels': levels,
            'problems': {k: {'d': p.d, 'log_z': p.log_z, 'chi2_plus_1': p.chi2_plus_1()} for k, p in problems.items()},
            'seconds': {}}
    results = {}
    runners = {
        'zero': lambda: section_zero(problems, levels, rng),
        'rate': lambda: section_rate(problems, levels, rng, scaled(CONFIG['rate']['reps'])),
        'reference': lambda: section_reference(problems, rng, scaled(CONFIG['reference']['reps'])),
        'mismatch': lambda: section_mismatch(problems, rng, scaled(CONFIG['mismatch']['reps'])),
        'loss': lambda: section_loss(problems, rng),
    }
    for s in sections:
        t0 = time.time()
        results[s] = runners[s]()
        meta['seconds'][s] = time.time() - t0
        print(f'{s}: {meta["seconds"][s]:.1f} s', flush=True)
        (out / 'block1.json').write_text(json.dumps(results, indent=1))
    meta['end'] = time.strftime('%Y-%m-%d %H:%M:%S')
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    meta['peak_rss_mb'] = rss / 1024 ** 2 if sys.platform == 'darwin' else rss / 1024
    (out / 'metadata.json').write_text(json.dumps(meta, indent=1))
    print(json.dumps({s: results[s].get('pass') for s in results}))


if __name__ == '__main__':
    main()
