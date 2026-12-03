"""Tables of the constant-kappa runs on the tilt pools generated at A–b's best s (e2e_kappatb_plan.py eval
outputs), next to A–b and the concatenated pool and BAR on the e2e tilt pools (coefficient sweep,
e2e_scale_plan.py), the constant-kappa runs on the e2e tilt pools (e2e_kappa_plan.py) and the concatenated
pool and BAR on the new tilt pools (e2e_tiltbest_plan.py).

Files whose tag ends in _tb are on the new tilt pools, the others on the e2e tilt pools (s = 1); A–b uses
no tilt pool. Per class: FID to pi*_0, held-out accuracy and log p deviation for each (kappa, N, s) on the
new tilt pools, averaged over replicates; every configuration at the s minimising its mean FID to pi*_0
on its own grid; per replicate, at each configuration's own best s, the FID-to-pi*_0 difference of each
kappa on the new pools against BAR on the new pools and against A–b, and of new against old pool at the
same kappa.
Usage: python e2e_kappatb_analyze.py --eval eval_c*_r*.json --scale-eval <sweep>/eval_c*_r*.json
                                     --kappa-eval <kappa run>/eval_c*_r*.json --tiltbest-eval <tiltbest>/eval_c*_r*.json --out <dir>
"""
import argparse
import json
from pathlib import Path

import numpy as np

from e2e_tiltbest_plan import TILT_S

POOL_NAME = {'new': '新', 'old': '旧', '-': '—'}


def key(r):
    pool = 'new' if (r.get('tag') or '').endswith('_tb') else 'old'
    if r['config'] == 'zero':
        return r['class'], 'zero', '-', None, 1.0, None
    if r['config'] == 'lidar':
        return r['class'], 'kappa', '-', r['pool_n'], float(r.get('scale') or 1.0), 1.0
    cfg, k = ('kappa', float(r['kappa'])) if r['config'] == 'kappa_mix' else (r['config'], None)
    return r['class'], cfg, pool, r['pool_n'], float(r.get('scale') or 1.0), k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--eval', nargs='+', required=True)
    ap.add_argument('--scale-eval', nargs='+', required=True)
    ap.add_argument('--kappa-eval', nargs='+', required=True)
    ap.add_argument('--tiltbest-eval', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    rows = {}
    for p in args.scale_eval + args.kappa_eval + args.tiltbest_eval + args.eval:
        for r in json.loads(Path(p).read_text()):
            if r['config'] in ('zero', 'lidar', 'kappa_mix', 'concatenated', 'bar_mixture') and r.get('guide_t_min') in (200, -1):
                rows[r['file']] = r
    g = {}
    for r in rows.values():
        g.setdefault(key(r), {})[r['rep']] = r
    mean = lambda rs, m: float(np.mean([x[m] for x in rs.values()]))
    cell = lambda rs, m: '—' if rs is None else (f'{100 * mean(rs, m):.1f}' if m == 'heldout_acc' else
                                                 f'{mean(rs, m):.2f}' if m == 'log_r_dev' else f'{mean(rs, m):.1f}')

    def best(c, cfg, pool, n, k):
        cand = [(mean(v, 'fid_target'), kk[4]) for kk, v in g.items()
                if (kk[0], kk[1], kk[2], kk[3], kk[5]) == (c, cfg, pool, n, k) and len(v) == 3]
        return min(cand) if cand else (None, None)

    def at_best(c, cfg, pool, n, k):
        _, s = best(c, cfg, pool, n, k)
        return s, (None if s is None else g[(c, cfg, pool, n, s, k)])

    def diff_row(a, b):
        d = [a[r]['fid_target'] - b[r]['fid_target'] for r in (0, 1, 2)]
        return ' | '.join(f'{x:+.1f}' for x in d) + f' | {np.mean(d):+.1f}'

    L = ['# 新 tilt 池上的常数 κ 加权平均（前 80% 时间引导）', '',
         'ĝ = κ ĝ_A + (1 − κ) ĝ_B 再乘 s；ĝ_A 为 base 子集上的 A–b，ĝ_B 为 tilt 池上的 B–c。新 tilt 池由 A–b 以该 (类, N) '
         '下的最优 s 生成（S1-tiltbest），旧 tilt 池由 A–b 以 s = 1 生成（S1-e2e）。κ = 1 即 A–b，与旧池上的拼接池、BAR 取自 '
         'S1-scale；旧池上的 κ < 1 取自 S1-kappa；新池上的拼接池、BAR 取自 S1-tiltbest。FID→π*、准确率（%）与 log p 偏差均为 '
         '3 次建池的均值；最优 s 按各配置自身的 FID→π* 均值在各自批次的网格上选取。', '']
    zero = {kk[0]: v for kk, v in g.items() if kk[1] == 'zero'}
    for c in sorted(zero):
        z = zero[c]
        L += [f'## 类 {c}', '', f'目标分布：准确率 {100 * mean(z, "target_acc"):.1f}%，E[log p] {mean(z, "target_log_r"):.2f}。'
              f'不引导：FID→π* {mean(z, "fid_target"):.1f}，准确率 {100 * mean(z, "heldout_acc"):.1f}%，log p 偏差 {mean(z, "log_r_dev"):.2f}。'
              f'新 tilt 池所用 s：' + '、'.join(f'N={n}: {s:g}' for n, s in sorted(TILT_S[c].items())) + '。', '']
        new = [kk for kk in g if kk[0] == c and kk[1] == 'kappa' and kk[2] == 'new']
        kappas = sorted({kk[5] for kk in new})
        sizes = sorted({kk[3] for kk in new})
        scales = sorted({kk[4] for kk in new})
        for m, title in (('fid_target', 'FID→π*'), ('heldout_acc', '准确率（%）'), ('log_r_dev', 'log p 偏差')):
            L += [f'### 类 {c}：新 tilt 池上的{title}', '', '| N | κ | ' + ' | '.join(f's={s:g}' for s in scales) + ' |',
                  '|---|---|' + '---|' * len(scales)]
            for n in sizes:
                for k in kappas:
                    L.append(f'| {n} | {k:g} | ' + ' | '.join(cell(g.get((c, 'kappa', 'new', n, s, k)), m) for s in scales) + ' |')
            L.append('')
        configs = ([('kappa', 'new', k, f'κ={k:g}') for k in kappas] + [('kappa', '-', 1.0, 'A–b（κ=1）')] +
                   [('kappa', 'old', k, f'κ={k:g}') for k in kappas] +
                   [(cfg, pool, None, nm) for pool in ('new', 'old') for cfg, nm in (('concatenated', '拼接池'), ('bar_mixture', 'BAR'))])
        L += [f'### 类 {c}：各配置在自身最优 s 处', '',
              '| N | 配置 | tilt 池 | 最优 s | FID→π* | 准确率（%） | log p 偏差 | FID（真实类图像） | LPIPS |',
              '|---|---|---|---|---|---|---|---|---|']
        best_k = {}
        for n in sizes:
            best_k[n] = min((best(c, 'kappa', 'new', n, k)[0], k) for k in kappas)[1]
            for cfg, pool, k, name in configs:
                s, rs = at_best(c, cfg, pool, n, k)
                if s is None:
                    continue
                L.append(f'| {n} | {name} | {POOL_NAME[pool]} | {s:g} | {cell(rs, "fid_target")} | {cell(rs, "heldout_acc")} | '
                         f'{cell(rs, "log_r_dev")} | {cell(rs, "fid")} | {mean(rs, "lpips_div"):.3f} |')
        L.append('')
        L += [f'新 tilt 池上 FID→π* 最小的 κ：' + '；'.join(f'N={n}: κ={best_k[n]:g}' for n in sizes) + '。', '']
        edge = []
        for n in sizes:
            for k in kappas:
                _, s = best(c, 'kappa', 'new', n, k)
                own = sorted(kk[4] for kk in g if (kk[0], kk[1], kk[2], kk[3], kk[5]) == (c, 'kappa', 'new', n, k))
                if s in (own[0], own[-1]):
                    edge.append(f'κ={k:g}, N={n}, s={s:g}')
        L += ['新 tilt 池上最优 s 落在网格端点：' + ('；'.join(edge) if edge else '无') + '。', '']
        for ref, ref_pool, ref_k, ref_name, ref_in in (('bar_mixture', 'new', None, '新池 BAR', '新池 BAR '), ('kappa', '-', 1.0, 'A–b', ' A–b ')):
            L += [f'### 类 {c}：新池各 κ 减{ref_in}的 FID→π*（各自最优 s，逐次建池）', '',
                  f'负值表示比{ref_in}更接近 π*_0；* 标出新池上 FID→π* 最小的 κ。', '',
                  f'| N | κ | 最优 s | {ref_name} 最优 s | r=0 | r=1 | r=2 | 均值 |', '|---|---|---|---|---|---|---|---|']
            for n in sizes:
                sb, b = at_best(c, ref, ref_pool, n, ref_k)
                for k in kappas:
                    s, a = at_best(c, 'kappa', 'new', n, k)
                    L.append(f'| {n} | {k:g}{"*" if k == best_k[n] else ""} | {s:g} | {sb:g} | {diff_row(a, b)} |')
            L.append('')
        L += [f'### 类 {c}：同一 κ 新池减旧池的 FID→π*（各自最优 s，逐次建池）', '', '负值表示新 tilt 池更接近 π*_0。', '',
              '| N | κ | 旧池最优 s | 新池最优 s | r=0 | r=1 | r=2 | 均值 |', '|---|---|---|---|---|---|---|---|']
        for n in sizes:
            for k in kappas:
                so, o = at_best(c, 'kappa', 'old', n, k)
                sn, a = at_best(c, 'kappa', 'new', n, k)
                L.append(f'| {n} | {k:g} | {so:g} | {sn:g} | {diff_row(a, o)} |')
        L.append('')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'summary.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
