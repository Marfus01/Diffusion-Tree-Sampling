"""Paired-loss analysis of eval_offline.py outputs (EXPERIMENT_PLAN「统计设计」).

Trajectories with even index form the calibration split, odd the test split. Per band b and
configuration k the per-trajectory loss term is l_k = R (a_k - 2 b_k) (zero configuration: 0).
  - Main bands: the bands whose median ESS of the base-pool kernel weights (class-independent) on
    the calibration split is at least ESS_MIN; the pool estimators carry no signal where it is ~1.
  - delta_b = 0.05 |L(0) - L(A–b)| on the calibration split; delta = mean over the main bands.
  - Main endpoint D_{k,l}: per trajectory the equal-weight average of l_k - l_l over the main bands,
    mean and 95% interval on the test split (the trajectory is the cluster). pass: upper < -delta;
    insufficient: interval contains -delta; fail: lower > -delta. Gates are judged at c = 1.
  - c* = E[R b] / E[R a] and min_c L - L(c=1) on the calibration split, reported only.
Usage: python analyze.py --eval <eval .pt> ... [--base <base shards> for 1 + chi^2] --out <dir>
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

GATES = [('bar_mixture', 'lidar'), ('bar_mixture', 'concatenated'), ('bar_mixture', 'weighted_average')]
Z95 = 1.959964
ESS_MIN = 5.0


def interval(v):
    m, se = float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v)))
    return {'mean': m, 'lo': m - Z95 * se, 'hi': m + Z95 * se, 'n': int(len(v))}


def verdict(ci, delta):
    if ci['hi'] < -delta:
        return 'pass'
    if ci['lo'] > -delta:
        return 'fail'
    return 'insufficient'


def analyze(ev):
    R = torch.exp(ev['log_R']).numpy()
    T = len(R)
    cal, test = np.arange(T) % 2 == 0, np.arange(T) % 2 == 1
    bands = ev['bands']
    configs = sorted({k[2:] for b in bands for k in b if k.startswith('a_')})

    def loss(b, k):
        if k == 'zero':
            return np.zeros(T)
        return R * (b[f'a_{k}'].numpy() - 2 * b[f'b_{k}'].numpy())

    res = {'T': T, 'configs': configs, 'bands': []}
    deltas = []
    for b in bands:
        rb = {'abar': b['abar'], 'step': b['step']}
        delta_b = 0.05 * abs(loss(b, 'lidar')[cal].mean())
        rb['main'] = bool(np.median(b['ess_lidar'].numpy()[cal]) >= ESS_MIN)
        if rb['main']:
            deltas.append(delta_b)
        rb['delta'] = float(delta_b)
        rb['loss_test'] = {k: interval(loss(b, k)[test]) for k in ['zero'] + configs}
        A = {k: float((R * b[f'a_{k}'].numpy())[cal].mean()) for k in configs}
        B = {k: float((R * b[f'b_{k}'].numpy())[cal].mean()) for k in configs}
        rb['c_star'] = {k: B[k] / A[k] for k in configs if A[k] > 0}
        rb['min_c_gain'] = {k: -(A[k] - B[k]) ** 2 / A[k] for k in configs if A[k] > 0}   # min_c L - L(c=1)
        for key in [k for k in b if k.startswith('ess') or k == 'kappa']:
            rb[f'{key}_median'] = float(b[key].median())
        for k in [k[len('beta_gu_'):] for k in b if k.startswith('beta_gu_')]:
            gu, uu, us = (b[f'beta_{t}_{k}'].numpy() for t in ('gu', 'uu', 'us'))
            ga, gb_ = b[f'a_{k}'].numpy(), b[f'b_{k}'].numpy()
            # l(beta) = R [a + 2 (1-beta) gu + (1-beta)^2 uu - 2 (b + (1-beta) us)], quadratic in (1 - beta)
            one_m = float((R * (us - gu))[cal].mean() / (R * uu)[cal].mean())
            beta_opt = 1 - one_m
            l_beta = R * (ga + 2 * one_m * gu + one_m ** 2 * uu - 2 * (gb_ + one_m * us))
            l_zero = R * (ga + 2 * gu + uu - 2 * (gb_ + us))
            rb[f'beta_{k}'] = {'beta_opt_cal': beta_opt,
                               'D_beta_opt_vs_beta1_test': interval((l_beta - loss(b, k))[test]),
                               'D_beta0_vs_beta1_test': interval((l_zero - loss(b, k))[test])}
            if f'beta_star_{k}' in b:
                bs = b[f'beta_star_{k}'].numpy()
                rb[f'beta_{k}']['bootstrap_beta_star_quantiles'] = np.quantile(bs, [0.1, 0.25, 0.5, 0.75, 0.9]).tolist()
        for a in sorted({k[len('a_bar_a'):] for k in b if k.startswith('a_bar_a')}):
            rb.setdefault('alpha', {})[a] = {
                'D_bar_vs_cat_test': interval((loss(b, f'bar_a{a}') - loss(b, f'cat_a{a}'))[test]),
                'rms_catmix': float(np.sqrt(b[f'catmix_sq_a{a}'].numpy().mean()))}
        if 'diag_sq' in b:
            ds, cs, dc = (b[k].numpy() for k in ('diag_sq', 'catmix_sq', 'diag_dot_catmix'))
            rb['diag'] = {'rms_diag': float(np.sqrt(ds.mean())), 'rms_catmix': float(np.sqrt(cs.mean())),
                          'cos_diag_catmix_median': float(np.median(dc / np.sqrt(ds * cs + 1e-300)))}
        rb['bellman'] = {k: interval((loss(b, k) - loss(b, k.split('_bellman')[0].replace('bar', 'bar_mixture')))[test])
                         for k in configs if '_bellman_m' in k}
        res['bands'].append(rb)
    main = [b for b, rb in zip(bands, res['bands']) if rb['main']]
    res['main_bands'] = [b['abar'] for b in main]
    if not main:                                   # report every band; the gates are then not defined
        res['gates'] = {}
        res['delta'] = None
        return res
    delta = float(np.mean(deltas))
    res['delta'] = delta

    def band_avg_diff(k, l):
        return np.mean([loss(b, k) - loss(b, l) for b in main], 0)
    res['gates'] = {}
    for k, l in GATES + [('bar_mixture', 'zero'), ('lidar', 'zero'), ('bar_mixture', 'plug_in'),
                         ('bar_mixture', 'mc_proxy'), ('bar_mixture', 'tilt_mirror')]:
        if all(c == 'zero' or c in configs for c in (k, l)):
            ci = interval(band_avg_diff(k, l)[test])
            res['gates'][f'{k} - {l}'] = {**ci, 'verdict': verdict(ci, delta), 'gated': (k, l) in GATES}
    return res


def chi2_per_class(base_paths, lam):
    lp = torch.cat([torch.load(p, map_location='cpu')['logp'] for p in base_paths]).double() * lam
    r = torch.exp(lp)
    return ((r * r).mean(0) / r.mean(0) ** 2).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--eval', nargs='+', required=True)
    ap.add_argument('--base', nargs='*', default=[])
    ap.add_argument('--lam', type=float, default=1.0)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {}
    for p in args.eval:
        res[Path(p).stem] = analyze(torch.load(p, map_location='cpu'))
    if args.base:
        res['chi2_plus_1_per_class'] = chi2_per_class(args.base, args.lam)
    (out / 'analysis.json').write_text(json.dumps(res, indent=1))
    lines = []
    for name, r in res.items():
        if not isinstance(r, dict):
            continue
        lines += [f'## {name}（T={r["T"]}，主终点噪声档 ᾱ={r["main_bands"]}，δ={r["delta"]}）', '',
                  '| 比较 | 均值 | 95% 区间 | 判定 |', '|---|---|---|---|']
        lines += [f'| {k}{"" if g["gated"] else "（不设门槛）"} | {g["mean"]:.4g} | [{g["lo"]:.4g}, {g["hi"]:.4g}] | {g["verdict"]} |'
                  for k, g in r['gates'].items()]
        lines += ['', '| ᾱ | δ_b | ESS 中位数（A–b / 混池） | c*（A–b / 混池） |', '|---|---|---|---|']
        for b in r['bands']:
            lines.append(f'| {b["abar"]:.3f} | {b["delta"]:.3g} | {b.get("ess_lidar_median", float("nan")):.3g} / '
                         f'{b.get("ess_mix_median", float("nan")):.3g} | {b["c_star"].get("lidar", float("nan")):.3g} / '
                         f'{b["c_star"].get("bar_mixture", float("nan")):.3g} |')
        lines.append('')
    if 'chi2_plus_1_per_class' in res:
        lines.append('1+χ² per class: ' + ', '.join(f'{c}: {v:.3g}' for c, v in enumerate(res['chi2_plus_1_per_class'])))
    (out / 'summary.md').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
