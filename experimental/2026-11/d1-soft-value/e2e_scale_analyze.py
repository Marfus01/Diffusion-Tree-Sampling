"""Tables of the guidance-coefficient sweep (e2e_scale_plan.py eval outputs).

Per class, pool size and configuration: FID to pi*_0 (FID-2048 against the weighted unguided base
samples), held-out accuracy and log p deviation from pi*_0 for each s, averaged over replicates; and each
configuration at the s minimising its mean FID to pi*_0. The s is chosen on the same samples, so the
best-s values are an optimistic comparison at each method's own best strength.
Usage: python e2e_scale_analyze.py --eval eval_c*_r*.json --out <dir>
"""
import argparse
import json
from pathlib import Path

import numpy as np

NAMES = {'plug_in': 'plug-in', 'lidar': 'A–b', 'concatenated': '拼接池', 'bar_mixture': 'BAR'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--eval', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    rows = list({r['file']: r for p in args.eval for r in json.loads(Path(p).read_text())}.values())
    g = {}
    for r in rows:
        g.setdefault((r['class'], r['config'], r.get('pool_n'), float(r.get('scale') or 1.0)), []).append(r)
    mean = lambda rs, k: float(np.mean([x[k] for x in rs]))
    L = ['# 引导系数 s 的扫描（前 80% 时间引导）', '',
         'FID→π* 为相对目标分布的 FID（以 exp(λr) 加权的不引导样本表示 π*_0），log p 偏差为 E[log p(y|x0)] − E_π*[log p]，'
         '准确率为留出 ConvNeXt 判为目标类的比例（%）；均为 3 次建池的均值。最优 s 按各配置自身的 FID→π* 均值选取。', '']
    for c in sorted({r['class'] for r in rows}):
        z = g[(c, 'zero', None, 1.0)]
        L += [f'## 类 {c}', '', f'目标分布：留出准确率 {100 * mean(z, "target_acc"):.1f}%，E[log p] {mean(z, "target_log_r"):.3f}，'
              f'加权 ESS {mean(z, "target_ess"):.0f}。不引导：FID→π* {mean(z, "fid_target"):.1f}，准确率 {100 * mean(z, "heldout_acc"):.1f}%，'
              f'log p 偏差 {mean(z, "log_r_dev"):.2f}。', '']
        scales = sorted({k[3] for k in g if k[0] == c and k[1] != 'zero'})
        keys = [('plug_in', None)] + [(cfg, n) for n in sorted({k[2] for k in g if k[0] == c and k[2]}) for cfg in ('lidar', 'concatenated', 'bar_mixture')]
        for metric, title, fmt in (('fid_target', 'FID→π*', '{:.1f}'), ('heldout_acc', '准确率（%）', None), ('log_r_dev', 'log p 偏差', '{:.2f}')):
            L += [f'### 类 {c}：{title}', '', '| 配置 | N | ' + ' | '.join(f's={s:g}' for s in scales) + ' |', '|---|---|' + '---|' * len(scales)]
            for cfg, n in keys:
                cells = []
                for s in scales:
                    rs = g.get((c, cfg, n, s))
                    v = mean(rs, metric) if rs else None
                    cells.append('—' if v is None else (f'{100 * v:.1f}' if metric == 'heldout_acc' else fmt.format(v)))
                L.append(f'| {NAMES[cfg]} | {n or "—"} | ' + ' | '.join(cells) + ' |')
            L.append('')
        L += [f'### 类 {c}：各配置在自身最优 s 处', '', '| 配置 | N | 最优 s | FID→π* | 准确率（%） | log p 偏差 | FID（真实类图像） | LPIPS |', '|---|---|---|---|---|---|---|---|']
        for cfg, n in keys:
            cand = [(mean(g[(c, cfg, n, s)], 'fid_target'), s) for s in scales if (c, cfg, n, s) in g]
            if not cand:
                continue
            _, s = min(cand)
            rs = g[(c, cfg, n, s)]
            L.append(f'| {NAMES[cfg]} | {n or "—"} | {s:g} | {mean(rs, "fid_target"):.1f} | {100 * mean(rs, "heldout_acc"):.1f} | '
                     f'{mean(rs, "log_r_dev"):.2f} | {mean(rs, "fid"):.1f} | {mean(rs, "lpips_div"):.3f} |')
        L.append('')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'summary.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
