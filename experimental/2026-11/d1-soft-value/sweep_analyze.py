"""Tables of the pool-size sweep (pool_sweep.py outputs).

Per file, pool size N, band and configuration k, with l_k = R (c_k^2 a_k - 2 c_k b_k) per trajectory:
  - c = 1, and c = c*_k = E[R b_k] / E[R a_k] fitted on the calibration split (even trajectories),
    per band, N and configuration ("shrunk");
  - loss relative to the zero gradient, and paired differences D = l_bar - l_X, as mean and 95%
    interval on the test split (odd trajectories, the trajectory is the cluster);
  - median over queries of the subset-mean ESS; sd over pool subsets of the test-split D at c = 1.
No gates: the sweep is read per band.
Usage: python sweep_analyze.py --eval sweep_*.pt --out <dir>
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from analyze import interval

CONFIGS = ['lidar', 'lidar_2n', 'tilt_mirror', 'concatenated', 'weighted_average', 'bar_mixture']
COMPARE = ['lidar', 'lidar_2n', 'concatenated', 'weighted_average', 'zero']
NAMES = {'lidar': 'A–b', 'lidar_2n': 'A–b（2N）', 'tilt_mirror': 'B–c', 'concatenated': '拼接池',
         'weighted_average': '加权平均', 'bar_mixture': 'BAR', 'zero': '零梯度'}


def analyze(ev):
    R = torch.exp(ev['log_R']).numpy()
    T = len(R)
    cal, test = np.arange(T) % 2 == 0, np.arange(T) % 2 == 1
    sizes = sorted(ev['meta']['subsets'])
    res = {'sizes': sizes, 'subsets': ev['meta']['subsets'], 'bands': []}
    for b in ev['bands']:
        rb = {'step': b['step'], 'abar': b['abar'], 'N': {}}
        for n in sizes:
            have = [k for k in CONFIGS if f'a_{k}_N{n}' in b]
            a = {k: b[f'a_{k}_N{n}'].double().numpy() for k in have}
            bb = {k: b[f'b_{k}_N{n}'].double().numpy() for k in have}
            cs = {k: float((R * bb[k])[cal].mean() / (R * a[k])[cal].mean()) for k in have}
            loss = {'c1': {k: R * (a[k] - 2 * bb[k]) for k in have},
                    'shrunk': {k: R * (cs[k] ** 2 * a[k] - 2 * cs[k] * bb[k]) for k in have}}
            for m in loss:
                loss[m]['zero'] = np.zeros(T)
            rn = {'ess_lidar_median': float(np.median(b[f'ess_lidar_N{n}'].numpy())),
                  'ess_mix_median': float(np.median(b[f'ess_mix_N{n}'].numpy())), 'c_star': cs}
            for m, lm in loss.items():
                rn[f'loss_{m}'] = {k: interval(lm[k][test]) for k in have}
                rn[f'D_{m}'] = {x: interval((lm['bar_mixture'] - lm[x])[test]) for x in COMPARE if x in lm}
            sub = {k: b[f'subloss_{k}_N{n}'].numpy() for k in have}
            if len(sub['bar_mixture']) > 1:
                rn['D_c1_subset_sd'] = {x: float(np.std(sub['bar_mixture'] - sub[x], ddof=1))
                                        for x in COMPARE if x in sub}
            rb['N'][n] = rn
        res['bands'].append(rb)
    return res


def cell(cis):
    """Mean over files of the D means, with the count of files whose interval lies below / above 0."""
    m = np.mean([c['mean'] for c in cis])
    lo, hi = sum(c['hi'] < 0 for c in cis), sum(c['lo'] > 0 for c in cis)
    return f'{m:+.3g}' + (f' ↓{lo}' if lo else '') + (f' ↑{hi}' if hi else '')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--eval', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {Path(p).stem: analyze(torch.load(p, map_location='cpu', weights_only=False)) for p in args.eval}
    (out / 'analysis.json').write_text(json.dumps(res, indent=1))

    any_r = next(iter(res.values()))
    sizes, bands = any_r['sizes'], any_r['bands']
    head = '| N | ' + ' | '.join(f'步 {b["step"]}（ᾱ={b["abar"]:.1e}）' for b in bands) + ' |'
    sep = '|---' * (len(bands) + 1) + '|'
    L = ['# 池规模扫描', '',
         'D = l_BAR − l_X 在测试集上的均值；单元格为各文件均值的平均，↓k / ↑k 为区间整体低于 / 高于 0 的文件数'
         '（↓ 表示 BAR 更好）。「收缩」为每个估计量在各档、各 N 下乘以标定集上自己的 c*。', '',
         '## base 核权重的 ESS 中位数（BAR 混池的 ESS 在括号内）', '', head, sep]
    for n in sizes:
        L.append(f'| {n} | ' + ' | '.join(f'{b["N"][n]["ess_lidar_median"]:.3g}（{b["N"][n]["ess_mix_median"]:.3g}）'
                                          for b in bands) + ' |')
    groups = {}
    for name, r in res.items():
        c = name.split('_')[1]
        groups.setdefault((c, 'sir' if name.endswith('sir') else 'lidar'), []).append(r)
    for (c, kind), rs in sorted(groups.items()):
        title = f'类 {c[1:]}，' + ('无失配池' if kind == 'sir' else f'{len(rs)} 次建池')
        for m, mname in (('c1', 'c = 1'), ('shrunk', '收缩')):
            L += ['', f'## {title}，{mname}：BAR 相对零梯度的损失', '', head, sep]
            for n in sizes:
                L.append(f'| {n} | ' + ' | '.join(cell([r['bands'][j]['N'][n][f'loss_{m}']['bar_mixture'] for r in rs])
                                                  for j in range(len(bands))) + ' |')
            for x in COMPARE[:-1]:
                L += ['', f'### {title}，{mname}：BAR − {NAMES[x]}', '', head, sep]
                for n in sizes:
                    cells = []
                    for j in range(len(bands)):
                        cis = [r['bands'][j]['N'][n][f'D_{m}'].get(x) for r in rs]
                        cells.append(cell(cis) if all(cis) else '—')
                    L.append(f'| {n} | ' + ' | '.join(cells) + ' |')
        L += ['', f'## {title}：BAR 的 c*', '', head, sep]
        for n in sizes:
            L.append(f'| {n} | ' + ' | '.join(f'{np.mean([r["bands"][j]["N"][n]["c_star"]["bar_mixture"] for r in rs]):.2f}'
                                              for j in range(len(bands))) + ' |')
    (out / 'summary.md').write_text('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
