"""Tables of the constant-kappa runs (e2e_kappa_plan.py eval outputs) with kappa = 1 (A–b), the
concatenated pool and the BAR mixture taken from the coefficient sweep (e2e_scale_plan.py eval outputs).

Per class: FID to pi*_0, held-out accuracy and log p deviation for each (kappa, N, s), averaged over
replicates; each (kappa, N) at the s minimising its mean FID to pi*_0, next to the concatenated pool and
BAR at theirs; per replicate, the FID-to-pi*_0 difference of each kappa < 1 against A–b and of each kappa
against BAR, each at its own best s. kappa = 1 and the two sweep configurations choose s on the sweep's grid {1, 2, 4, 8, 12.5, 20},
kappa < 1 on this run's grid. With --tilt-logr (tilt_logr.py), the tilt pools' log p(y | x0) against its
mean under pi*_0 and under the base model.
Usage: python e2e_kappa_analyze.py --eval eval_c*_r*.json --scale-eval <sweep>/eval_c*_r*.json
                                   [--tilt-logr tilt_logr.json] --out <dir>
"""
import argparse
import json
from pathlib import Path

import numpy as np

SWEEP = {'concatenated': '拼接池', 'bar_mixture': 'BAR'}


def key(r):
    k = 1.0 if r['config'] == 'lidar' else r.get('kappa')
    return r['class'], r['config'] if r['config'] in ('zero', *SWEEP) else 'kappa', r.get('pool_n'), \
        float(r.get('scale') or 1.0), None if k is None else float(k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--eval', nargs='+', required=True)
    ap.add_argument('--scale-eval', nargs='+', required=True)
    ap.add_argument('--tilt-logr')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    rows = {}
    for p in args.scale_eval + args.eval:
        for r in json.loads(Path(p).read_text()):
            if r['config'] in ('zero', 'lidar', 'kappa_mix', *SWEEP) and r.get('guide_t_min') in (200, -1):
                rows[r['file']] = r
    g = {}
    for r in rows.values():
        g.setdefault(key(r), {})[r['rep']] = r
    mean = lambda rs, k: float(np.mean([x[k] for x in rs.values()]))
    cell = lambda rs, m: '—' if rs is None else (f'{100 * mean(rs, m):.1f}' if m == 'heldout_acc' else
                                                 f'{mean(rs, m):.2f}' if m == 'log_r_dev' else f'{mean(rs, m):.1f}')

    def best(c, cfg, n, k):
        cand = [(mean(v, 'fid_target'), s) for (c_, f, n_, s, k_), v in g.items()
                if (c_, f, n_, k_) == (c, cfg, n, k) and len(v) == 3]
        return min(cand) if cand else (None, None)

    L = ['# 两个单池估计量的常数系数加权平均（前 80% 时间引导）', '',
         'ĝ = κ ĝ_A + (1 − κ) ĝ_B 再乘 s；ĝ_A 为 base 子集上的 A–b，ĝ_B 为 tilt 池上的 B–c。κ = 1 即 A–b，'
         '与拼接池、BAR 一起取自系数扫描（S1-scale）。FID→π*、准确率（%）与 log p 偏差均为 3 次建池的均值；'
         '最优 s 按各配置自身的 FID→π* 均值选取，κ = 1 与 S1-scale 配置在 {1, 2, 4, 8, 12.5, 20} 上选，κ < 1 在本批网格上选。', '']
    zero = {c: g[k] for k in g if k[1] == 'zero' for c in [k[0]]}
    if args.tilt_logr:
        t = json.loads(Path(args.tilt_logr).read_text())
        L += ['## tilt 池的 log p(y|x0)', '', '各格为 3 次建池的均值（括号内为三次的范围）；目标与不引导取自 eval。', '',
              '| 类 | N | 均值 | 中位数 | 下四分位 | 上四分位 | log p > log 0.5 的比例 | 目标分布下均值 | 不引导均值 |',
              '|---|---|---|---|---|---|---|---|---|']
        for c in sorted({x['class'] for x in t}):
            for n in sorted({x['pool_n'] for x in t if x['class'] == c}):
                xs = [x for x in t if (x['class'], x['pool_n']) == (c, n)]
                f = lambda k: f'{np.mean([x[k] for x in xs]):.2f}（{min(x[k] for x in xs):.2f}, {max(x[k] for x in xs):.2f}）'
                L.append(f'| {c} | {n} | {f("mean")} | {f("median")} | {f("q25")} | {f("q75")} | {f("frac_above_log_half")} | '
                         f'{mean(zero[c], "target_log_r"):.2f} | {mean(zero[c], "log_r_mean"):.2f} |')
        L.append('')
    for c in sorted(zero):
        z = zero[c]
        L += [f'## 类 {c}', '', f'目标分布：准确率 {100 * mean(z, "target_acc"):.1f}%，E[log p] {mean(z, "target_log_r"):.2f}。'
              f'不引导：FID→π* {mean(z, "fid_target"):.1f}，准确率 {100 * mean(z, "heldout_acc"):.1f}%，log p 偏差 {mean(z, "log_r_dev"):.2f}。', '']
        kappas = sorted({k[4] for k in g if k[0] == c and k[1] == 'kappa'})
        sizes = sorted({k[2] for k in g if k[0] == c and k[1] == 'kappa'})
        scales = sorted({k[3] for k in g if k[0] == c and k[1] == 'kappa'})
        for m, title in (('fid_target', 'FID→π*'), ('heldout_acc', '准确率（%）'), ('log_r_dev', 'log p 偏差')):
            L += [f'### 类 {c}：{title}', '', '| N | κ | ' + ' | '.join(f's={s:g}' for s in scales) + ' |', '|---|---|' + '---|' * len(scales)]
            for n in sizes:
                for k in kappas:
                    L.append(f'| {n} | {k:g} | ' + ' | '.join(cell(g.get((c, 'kappa', n, s, k)), m) for s in scales) + ' |')
            L.append('')
        L += [f'### 类 {c}：各配置在自身最优 s 处', '', '| N | 配置 | 最优 s | FID→π* | 准确率（%） | log p 偏差 | FID（真实类图像） |',
              '|---|---|---|---|---|---|---|']
        for n in sizes:
            for cfg, k, name in [('kappa', k, f'κ={k:g}' + ('（A–b）' if k == 1 else '')) for k in kappas] + \
                                [(cfg, None, nm) for cfg, nm in SWEEP.items()]:
                _, s = best(c, cfg, n, k)
                if s is None:
                    continue
                rs = g[(c, cfg, n, s, k)]
                L.append(f'| {n} | {name} | {s:g} | {cell(rs, "fid_target")} | {cell(rs, "heldout_acc")} | '
                         f'{cell(rs, "log_r_dev")} | {cell(rs, "fid")} |')
        L.append('')
        L += [f'### 类 {c}：对 A–b 的 FID→π* 差（各自最优 s，逐次建池）', '',
              '负值表示比 A–b 更接近 π*_0。每行最后一列为三次的均值。', '',
              '| N | κ | 最优 s | A–b 最优 s | r=0 | r=1 | r=2 | 均值 |', '|---|---|---|---|---|---|---|---|']
        for n in sizes:
            _, sa = best(c, 'kappa', n, 1.0)
            a = g[(c, 'kappa', n, sa, 1.0)]
            for k in [k for k in kappas if k < 1]:
                fk, s = best(c, 'kappa', n, k)
                d = [g[(c, 'kappa', n, s, k)][r]['fid_target'] - a[r]['fid_target'] for r in (0, 1, 2)]
                L.append(f'| {n} | {k:g} | {s:g} | {sa:g} | ' + ' | '.join(f'{x:+.1f}' for x in d) + f' | {np.mean(d):+.1f} |')
        L.append('')
        L += [f'### 类 {c}：对 BAR 的 FID→π* 差（各自最优 s，逐次建池）', '',
              '负值表示比 BAR 更接近 π*_0。每行最后一列为三次的均值。', '',
              '| N | κ | 最优 s | BAR 最优 s | r=0 | r=1 | r=2 | 均值 |', '|---|---|---|---|---|---|---|---|']
        for n in sizes:
            _, sb = best(c, 'bar_mixture', n, None)
            b = g[(c, 'bar_mixture', n, sb, None)]
            for k in kappas:
                _, s = best(c, 'kappa', n, k)
                d = [g[(c, 'kappa', n, s, k)][r]['fid_target'] - b[r]['fid_target'] for r in (0, 1, 2)]
                L.append(f'| {n} | {k:g} | {s:g} | {sb:g} | ' + ' | '.join(f'{x:+.1f}' for x in d) + f' | {np.mean(d):+.1f} |')
        L.append('')
        L += [f'### 类 {c}：最优 s 落在网格端点的 (κ, N)', '']
        edge = []
        for n in sizes:
            for k in [k for k in kappas if k < 1]:
                _, s = best(c, 'kappa', n, k)
                own = sorted(s_ for (c_, f, n_, s_, k_) in g if (c_, f, n_, k_) == (c, 'kappa', n, k))
                if s in (own[0], own[-1]):
                    edge.append(f'κ={k:g}, N={n}, s={s:g}')
        L += ['- ' + ('；'.join(edge) if edge else '无'), '']
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'summary.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
