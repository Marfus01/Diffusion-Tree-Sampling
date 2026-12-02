"""Tables of the end-to-end runs (e2e_plan.py, downstream.py eval outputs).

Per class, window and pool size: each configuration's held-out accuracy, guidance-classifier log p(y | x0),
FID and LPIPS diversity as the mean over replicates (and their range), the nearest-pool-image RMS
distance against that of the unguided samples, and paired accuracy differences. Runs of one replicate
share the noise seed, so sample i of two configurations starts from the same noise; a paired
difference is the mean over replicates and samples of correct_a - correct_b, with a 95% interval from
the per-sample differences pooled over replicates.
Usage: python e2e_analyze.py --eval eval_c1.json eval_c3.json --out <dir>
"""
import argparse
import json
from pathlib import Path

import numpy as np

NAMES = {'zero': '不引导', 'plug_in': 'plug-in', 'lidar': 'A–b', 'lidar_2n': 'A–b（2N）',
         'concatenated': '拼接池', 'bar_mixture': 'BAR'}
ORDER = ['lidar', 'lidar_2n', 'concatenated', 'bar_mixture']
WINDOWS = {200: '前 80% 时间（t>200）', 600: '前 40% 时间（t>600）'}


def paired(rows_a, rows_b):
    d = np.concatenate([np.asarray(a['heldout_correct'], float) - np.asarray(b['heldout_correct'], float)
                        for a, b in zip(rows_a, rows_b)])
    m, se = d.mean(), d.std(ddof=1) / np.sqrt(len(d))
    return m, m - 1.96 * se, m + 1.96 * se


def fmt_pair(t):
    m, lo, hi = t
    mark = ' ↓' if hi < 0 else (' ↑' if lo > 0 else '')
    return f'{100 * m:+.1f}{mark}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--eval', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    rows = list({r['file']: r for p in args.eval for r in json.loads(Path(p).read_text())}.values())  # unguided files recur across windows
    key = lambda r: (r['class'], r['config'], r.get('guide_t_min'), r.get('pool_n'))
    groups = {}
    for r in rows:
        groups.setdefault(key(r), []).append(r)
    for g in groups.values():
        g.sort(key=lambda r: r['rep'])
    L = ['# 端到端引导采样（CIFAR-10）', '',
         '准确率为留出 ConvNeXt 判为目标类的比例（%），log r 为引导分类器的 $\\log p(y\\mid x_0)$ 均值；各为 3 次建池的均值，'
         '括号内为范围。最近邻比 = 生成样本到所用池的最近邻 RMS 距离中位数 ÷ 不引导样本到同一池的该值，'
         '小于 1 表示样本向池中图像靠近。配对差（百分点）以同一噪声的样本逐个相减，↓/↑ 表示 95% 区间整体低于/高于 0。', '']
    for c in sorted({r['class'] for r in rows}):
        zero = groups.get((c, 'zero', -1, None)) or groups.get((c, 'zero', None, None))
        z_acc = np.mean([r['heldout_acc'] for r in zero])
        L += [f'## 类 {c}', '', f'不引导：准确率 {100 * z_acc:.1f}，log r {np.mean([r["log_r_mean"] for r in zero]):.3f}，'
              f'FID {np.mean([r["fid"] for r in zero]):.1f}，LPIPS {np.mean([r["lpips_div"] for r in zero]):.3f}。', '']
        for tmin, wname in WINDOWS.items():
            pi = groups.get((c, 'plug_in', tmin, None))
            L += [f'### 类 {c}，引导作用于{wname}', '']
            if pi:
                L.append(f'plug-in：准确率 {100 * np.mean([r["heldout_acc"] for r in pi]):.1f}，log r '
                         f'{np.mean([r["log_r_mean"] for r in pi]):.3f}，FID {np.mean([r["fid"] for r in pi]):.1f}，'
                         f'LPIPS {np.mean([r["lpips_div"] for r in pi]):.3f}；相对不引导的配对差 {fmt_pair(paired(pi, zero))}。')
                L.append('')
            L += ['| N | 配置 | 准确率 | log r | FID | LPIPS | 最近邻比 | − 不引导 | BAR − 此项 |', '|---|---|---|---|---|---|---|---|---|']
            for n in sorted({r['pool_n'] for r in rows if r['class'] == c and r['pool_n'] is not None}):
                bar = groups.get((c, 'bar_mixture', tmin, n))
                for cfg in ORDER:
                    g = groups.get((c, cfg, tmin, n))
                    if not g:
                        continue
                    acc = [100 * r['heldout_acc'] for r in g]
                    nn = [r['nn_rms_median'] / r['nn_rms_median_unguided'] for r in g if r.get('nn_rms_median_unguided')]
                    L.append(f'| {n} | {NAMES[cfg]} | {np.mean(acc):.1f}（{min(acc):.1f}–{max(acc):.1f}） | '
                             f'{np.mean([r["log_r_mean"] for r in g]):.3f} | {np.mean([r["fid"] for r in g]):.1f} | '
                             f'{np.mean([r["lpips_div"] for r in g]):.3f} | {np.mean(nn):.3f} | {fmt_pair(paired(g, zero))} | '
                             f'{"—" if cfg == "bar_mixture" or not bar else fmt_pair(paired(bar, g))} |')
            L.append('')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'summary.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
