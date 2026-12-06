"""Tables of metrics_eval.py output: per (class, scheme) mean ± sd over seeds, floors, rankings, and the rank
correlation of each metric with the terminal ESS.

A difference between two schemes counts as resolved when |mean_a - mean_b| > 2 sqrt((sd_a^2 + sd_b^2) / n_seeds).
Usage: python metrics_summary.py <metrics.json> [--out <summary.md>]
"""
import argparse
import json
from pathlib import Path

import numpy as np

SCHEME = {('', 0.0): '(a) adaptive', ('40,30,20,10', 0.0): '(b) 每 10 步', ('45,40,35,30,25,20,15,10,5', 0.0): '(c) 每 5 步',
          ('', 0.8699): '(d) DAS+adaptive', ('40,30,20,10', 0.8699): '(e) DAS+每 10 步',
          ('45,40,35,30,25,20,15,10,5', 0.8699): '(f) DAS+每 5 步'}
COLS = [('fid_orig', 'FID→π*（原口径）', 1, 1), ('fid_r1_w', 'FID_R1 加权', 1, 1), ('fid_r1_s', 'FID_R1 抽样', 1, 1),
        ('kid_w', 'KID 加权 ×10³', 1, 2), ('kid_s', 'KID 抽样 ×10³', 1, 2), ('cmmd_w', 'CMMD 加权 ×10³', 1, 3),
        ('cmmd_s', 'CMMD 抽样 ×10³', 1, 3), ('log_r_dev', 'reward 偏差', 1, 3), ('guide_acc', '引导 clf 准确率 %', 100, 1),
        ('held_acc', '留出 clf 准确率 %', 100, 1), ('ess_final', '终点 ESS', 1, 0), ('distinct_draws', '抽 1000 后不重复数', 1, 0),
        ('nf40', '$N_{\\rm fam}(40)$', 1, 1), ('nf5', '$N_{\\rm fam}(5)$', 1, 0), ('clip_div_s', 'CLIP 多样性', 1, 3),
        ('n_resample', 'resampling 次数', 1, 1)]
LOWER_BETTER = {'fid_orig', 'fid_r1_w', 'fid_r1_s', 'kid_w', 'kid_s', 'cmmd_w', 'cmmd_s'}


def ranks(v):
    r = np.empty(len(v))
    r[np.argsort(v)] = np.arange(len(v))
    return r


def spearman(a, b):
    return float(np.corrcoef(ranks(np.asarray(a)), ranks(np.asarray(b)))[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('metrics')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    d = json.loads(Path(args.metrics).read_text())
    runs = d['runs']
    for r in runs:
        r['scheme'] = SCHEME[(r['times'], round(r['das_rho'], 4))]
        r['nf40'], r['nf5'] = r['n_fam'].get('40', np.nan), r['n_fam'].get('5', np.nan)
    L = ['## π*_0 参照', '', '| 类 | ESS（全部 8 万） | ESS（R1） | ESS（R2） | $\\mathbb E[\\lambda\\log p]$ | 引导 clf 准确率 % | 留出 clf 准确率 % | FID(R1, 全部) |',
         '|' + ' --- |' * 8]
    for c, ref in sorted(d['reference'].items()):
        L.append(f"| {c} | {ref['ess_all']:.0f} | {ref['ess_r1']:.0f} | {ref['ess_r2']:.0f} | {ref['log_r']:.3f} "
                 f"| {100 * ref['guide_acc']:.1f} | {100 * ref['held_acc']:.1f} | {ref['fid_r1_vs_all']:.2f} |")
    L += ['', '## 噪声底（从 R2 按权重抽 n 个，5 次重复，均值 ± 标准差）', '',
          '| 类 | n | 不重复数 | FID_R1 | KID ×10³ | CMMD ×10³ |', '|' + ' --- |' * 6]
    floors = {}
    for c in sorted({f['class'] for f in d['floors']}):
        for n in sorted({f['n'] for f in d['floors']}):
            fs = [f for f in d['floors'] if f['class'] == c and f['n'] == n]
            g = lambda k: np.array([f[k] for f in fs], float)
            floors[(c, n)] = {k: g(k).mean() for k in ('fid_r1', 'kid', 'cmmd')}
            L.append(f"| {c} | {n} | {g('distinct').mean():.0f} | {g('fid_r1').mean():.2f} ± {g('fid_r1').std(ddof=1):.2f} "
                     f"| {g('kid').mean():.3f} ± {g('kid').std(ddof=1):.3f} | {g('cmmd').mean():.3f} ± {g('cmmd').std(ddof=1):.3f} |")
    stats = {}
    for c in (1, 3):
        L += ['', f'## 类 {c}：各方案（seed 0–2 的均值 ± 标准差）', '',
              '| 指标 | ' + ' | '.join(SCHEME.values()) + ' |', '|' + ' --- |' * (len(SCHEME) + 1)]
        for key, name, mul, dig in COLS:
            cells = []
            for s in SCHEME.values():
                v = np.array([mul * r[key] for r in runs if r['class'] == c and r['scheme'] == s], float)
                stats[(c, s, key)] = (v.mean(), v.std(ddof=1) if len(v) > 1 else np.nan, len(v))
                cells.append(f"{v.mean():.{dig}f} ± {v.std(ddof=1):.{dig}f}" if len(v) > 1 else f"{v.mean():.{dig}f}")
            L.append(f'| {name} | ' + ' | '.join(cells) + ' |')
    L += ['', '## 排序（按均值，好者在前；「>」为差异超过 seed 间波动，「≈」为未分开）', '']
    for c in (1, 3):
        for key, name, mul, dig in COLS[:10]:
            ss = list(SCHEME.values())
            m = {s: stats[(c, s, key)] for s in ss}
            if key in ('log_r_dev',):
                order = sorted(ss, key=lambda s: abs(m[s][0]))
                val = lambda s: abs(m[s][0])
            elif key in LOWER_BETTER:
                order = sorted(ss, key=lambda s: m[s][0])
                val = lambda s: m[s][0]
            else:
                ref = 100 * d['reference'][str(c)]['guide_acc' if key == 'guide_acc' else 'held_acc']
                order = sorted(ss, key=lambda s: abs(m[s][0] - ref))
                val = lambda s: abs(m[s][0] - ref)
            parts = [order[0].split(' ')[0]]
            for a, b in zip(order, order[1:]):
                se = 2 * np.sqrt((m[a][1] ** 2 + m[b][1] ** 2) / min(m[a][2], m[b][2]))
                parts.append(('>' if val(b) - val(a) > se else '≈') + b.split(' ')[0])
            L.append(f"- 类 {c} {name}：{' '.join(parts)}")
    L += ['', '## 与终点 ESS 的 Spearman 秩相关（每类 18 个运行）', '', '| 类 | ' + ' | '.join(n for k, n, _, _ in COLS[:10]) + ' |',
          '|' + ' --- |' * 11]
    for c in (1, 3):
        rs = [r for r in runs if r['class'] == c]
        ess = [r['ess_final'] for r in rs]
        L.append(f'| {c} | ' + ' | '.join(f"{spearman([r[k] for r in rs], ess):+.2f}" for k, _, _, _ in COLS[:10]) + ' |')
    text = '\n'.join(L)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + '\n')
    print(text)


if __name__ == '__main__':
    main()
