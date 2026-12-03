"""Tables of the runs on tilt pools generated at A–b's best s (e2e_tiltbest_plan.py eval outputs), next to
A–b and to the concatenated pool and BAR on the e2e tilt pools (s = 1), all from the coefficient sweep
(e2e_scale_plan.py eval outputs).

Per class: FID to pi*_0, held-out accuracy and log p deviation for each (configuration, N, s) on the new
tilt pools, averaged over replicates; each configuration at the s minimising its mean FID to pi*_0
(sweep configurations on the sweep's grid {1, 2, 4, 8, 12.5, 20}, new-pool runs on this run's grid); per
replicate, the FID-to-pi*_0 difference of new against old tilt pool for the concatenated pool and BAR,
and of BAR against the concatenated pool on the same tilt pool, each at its own best s. With --tilt-logr-old/--tilt-logr-new (tilt_logr.py), the log p(y | x0) of
both tilt pools against its mean under pi*_0 and under the base model.
Usage: python e2e_tiltbest_analyze.py --eval eval_c*_r*.json --scale-eval <sweep>/eval_c*_r*.json
                                      [--tilt-logr-old a.json --tilt-logr-new b.json] --out <dir>
"""
import argparse
import json
from pathlib import Path

import numpy as np

from e2e_tiltbest_plan import TILT_S

NAMES = {'lidar': 'A–b', 'concatenated': '拼接池', 'bar_mixture': 'BAR'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--eval', nargs='+', required=True)
    ap.add_argument('--scale-eval', nargs='+', required=True)
    ap.add_argument('--tilt-logr-old')
    ap.add_argument('--tilt-logr-new')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    rows = {}
    for p in args.scale_eval + args.eval:
        for r in json.loads(Path(p).read_text()):
            if r['config'] in ('zero', *NAMES) and r.get('guide_t_min') in (200, -1):
                rows[r['file']] = r
    g = {}
    for r in rows.values():
        pool = 'new' if (r.get('tag') or '').endswith('_tb') else 'old'
        g.setdefault((r['class'], r['config'], pool, r.get('pool_n'), float(r.get('scale') or 1.0)), {})[r['rep']] = r
    mean = lambda rs, k: float(np.mean([x[k] for x in rs.values()]))
    cell = lambda rs, m: '—' if rs is None else (f'{100 * mean(rs, m):.1f}' if m == 'heldout_acc' else
                                                 f'{mean(rs, m):.2f}' if m == 'log_r_dev' else f'{mean(rs, m):.1f}')

    def best(c, cfg, pool, n):
        cand = [(mean(v, 'fid_target'), k[4]) for k, v in g.items() if k[:4] == (c, cfg, pool, n) and len(v) == 3]
        return min(cand)[1] if cand else None

    L = ['# tilt 池按 A–b 最优 s 生成（前 80% 时间引导）', '',
         '新 tilt 池由 A–b 在同一 base 子集上、以该 (类, N) 下 A–b 的最优 s 引导生成，噪声与旧 tilt 池（s = 1）相同。'
         'A–b 与旧 tilt 池上的拼接池、BAR 取自系数扫描（S1-scale）。FID→π*、准确率（%）与 log p 偏差均为 3 次建池的均值；'
         '最优 s 按各配置自身的 FID→π* 均值选取，S1-scale 配置在 {1, 2, 4, 8, 12.5, 20} 上选，新 tilt 池在本批网格上选。', '']
    zero = {k[0]: v for k, v in g.items() if k[1] == 'zero'}
    if args.tilt_logr_old and args.tilt_logr_new:
        t = {p: json.loads(Path(f).read_text()) for p, f in (('old', args.tilt_logr_old), ('new', args.tilt_logr_new))}
        L += ['## tilt 池的 log p(y|x0)', '', '各格为 3 次建池的均值（括号内为三次的范围）；目标与不引导取自 eval。', '',
              '| 类 | N | 新池的 s | 旧池均值 | 新池均值 | 旧池中位数 | 新池中位数 | 新池 log p > log 0.5 的比例 | 目标分布下均值 | 不引导均值 |',
              '|---|---|---|---|---|---|---|---|---|---|']
        for c in sorted(TILT_S):
            for n in sorted(TILT_S[c]):
                xs = {p: [x for x in t[p] if (x['class'], x['pool_n']) == (c, n)] for p in t}
                f = lambda p, k: f'{np.mean([x[k] for x in xs[p]]):.2f}（{min(x[k] for x in xs[p]):.2f}, {max(x[k] for x in xs[p]):.2f}）'
                L.append(f'| {c} | {n} | {TILT_S[c][n]:g} | {f("old", "mean")} | {f("new", "mean")} | {f("old", "median")} | '
                         f'{f("new", "median")} | {f("new", "frac_above_log_half")} | {mean(zero[c], "target_log_r"):.2f} | '
                         f'{mean(zero[c], "log_r_mean"):.2f} |')
        L.append('')
    for c in sorted(zero):
        z = zero[c]
        L += [f'## 类 {c}', '', f'目标分布：准确率 {100 * mean(z, "target_acc"):.1f}%，E[log p] {mean(z, "target_log_r"):.2f}。'
              f'不引导：FID→π* {mean(z, "fid_target"):.1f}，准确率 {100 * mean(z, "heldout_acc"):.1f}%，log p 偏差 {mean(z, "log_r_dev"):.2f}。', '']
        sizes = sorted({k[3] for k in g if k[0] == c and k[2] == 'new'})
        scales = sorted({k[4] for k in g if k[0] == c and k[2] == 'new'})
        for m, title in (('fid_target', 'FID→π*'), ('heldout_acc', '准确率（%）'), ('log_r_dev', 'log p 偏差')):
            L += [f'### 类 {c}：新 tilt 池上的{title}', '', '| N | 配置 | ' + ' | '.join(f's={s:g}' for s in scales) + ' |',
                  '|---|---|' + '---|' * len(scales)]
            for n in sizes:
                for cfg in ('concatenated', 'bar_mixture'):
                    L.append(f'| {n} | {NAMES[cfg]} | ' + ' | '.join(cell(g.get((c, cfg, 'new', n, s)), m) for s in scales) + ' |')
            L.append('')
        L += [f'### 类 {c}：各配置在自身最优 s 处', '', '| N | 配置 | tilt 池 | 最优 s | FID→π* | 准确率（%） | log p 偏差 | FID（真实类图像） | LPIPS |',
              '|---|---|---|---|---|---|---|---|---|']
        edge = []
        for n in sizes:
            for cfg, pool in (('lidar', 'old'), ('concatenated', 'old'), ('bar_mixture', 'old'), ('concatenated', 'new'), ('bar_mixture', 'new')):
                s = best(c, cfg, pool, n)
                if s is None:
                    continue
                rs = g[(c, cfg, pool, n, s)]
                lab = '—' if cfg == 'lidar' else ('s=1' if pool == 'old' else f's={TILT_S[c][n]:g}')
                L.append(f'| {n} | {NAMES[cfg]} | {lab} | {s:g} | {cell(rs, "fid_target")} | {cell(rs, "heldout_acc")} | '
                         f'{cell(rs, "log_r_dev")} | {cell(rs, "fid")} | {mean(rs, "lpips_div"):.3f} |')
                if pool == 'new':
                    own = sorted(k[4] for k in g if k[:4] == (c, cfg, pool, n))
                    if s in (own[0], own[-1]):
                        edge.append(f'{NAMES[cfg]}, N={n}, s={s:g}')
        L += ['', f'新 tilt 池上最优 s 落在网格端点：' + ('；'.join(edge) if edge else '无') + '。', '']
        L += [f'### 类 {c}：新减旧 tilt 池的 FID→π*（各自最优 s，逐次建池）', '', '负值表示新 tilt 池更接近 π*_0。', '',
              '| N | 配置 | 旧池最优 s | 新池最优 s | r=0 | r=1 | r=2 | 均值 |', '|---|---|---|---|---|---|---|---|']
        for n in sizes:
            for cfg in ('bar_mixture', 'concatenated'):
                so, sn = best(c, cfg, 'old', n), best(c, cfg, 'new', n)
                d = [g[(c, cfg, 'new', n, sn)][r]['fid_target'] - g[(c, cfg, 'old', n, so)][r]['fid_target'] for r in (0, 1, 2)]
                L.append(f'| {n} | {NAMES[cfg]} | {so:g} | {sn:g} | ' + ' | '.join(f'{x:+.1f}' for x in d) + f' | {np.mean(d):+.1f} |')
        L.append('')
        L += [f'### 类 {c}：BAR 减拼接池的 FID→π*（同一 tilt 池，各自最优 s，逐次建池）', '', '负值表示 BAR 更接近 π*_0。', '',
              '| N | tilt 池 | 拼接池最优 s | BAR 最优 s | r=0 | r=1 | r=2 | 均值 |', '|---|---|---|---|---|---|---|---|']
        for n in sizes:
            for pool in ('old', 'new'):
                sc, sb = best(c, 'concatenated', pool, n), best(c, 'bar_mixture', pool, n)
                d = [g[(c, 'bar_mixture', pool, n, sb)][r]['fid_target'] - g[(c, 'concatenated', pool, n, sc)][r]['fid_target']
                     for r in (0, 1, 2)]
                lab = 's=1' if pool == 'old' else f's={TILT_S[c][n]:g}'
                L.append(f'| {n} | {lab} | {sc:g} | {sb:g} | ' + ' | '.join(f'{x:+.1f}' for x in d) + f' | {np.mean(d):+.1f} |')
        L.append('')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'summary.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
