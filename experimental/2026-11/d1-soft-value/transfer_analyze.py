"""Summary of transfer_check.py outputs: c* of the plain loss and of the transfer-weighted loss.

Splits as in analyze.py (even trajectories calibrate, odd test). Per band b and configuration k, with
R = R(Z0): A = E[R a_k], B = E[R b_k], A_J = E[R aJ_k], B_J = E[R bJ_k] on the calibration split, so
c* = B / A and c*_J = B_J / A_J. Shrunk gains L(0) - L(c g_k) = 2 c B - c^2 A on the test split with
c from the calibration split (likewise for L_J). The transfer ratio A_J / A is the mean squared
first-order displacement of the endpoint's posterior mean per unit squared shift.
Pooled over bands with weight sigma_b^4: the shift of step b is sigma_b^2 g, so sigma_b^4 L_J is the
loss of the displacement it causes; the pooled c is the single coefficient minimising the sum over
the sampled bands, interactions between steps left out.
Usage: python transfer_analyze.py --eval <transfer_c*_r*.pt> ... --out <dir>
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch


def per_file(path):
    d = torch.load(path, map_location='cpu')
    R = torch.exp(d['log_R']).numpy()
    T = R.shape[0]
    cal, test = np.arange(T) % 2 == 0, np.arange(T) % 2 == 1
    keys = sorted({k[2:] for k in d['bands'][0] if k.startswith('a_')})
    bands, pooled = [], {k: dict(A=0., B=0., AJ=0., BJ=0., At=0., Bt=0., AJt=0., BJt=0.) for k in keys}
    for b in d['bands']:
        w = b['sigma'] ** 4
        rb = {'step': b['step'], 'abar': b['abar'], 'adjoint_relerr': b['adjoint_relerr'], 'configs': {}}
        for k in keys:
            m = {n: float((R * b[f'{n}_{k}'].numpy())[cal].mean()) for n in ('a', 'b', 'aJ', 'bJ')}
            t = {n: float((R * b[f'{n}_{k}'].numpy())[test].mean()) for n in ('a', 'b', 'aJ', 'bJ')}
            c, cj = m['b'] / m['a'], m['bJ'] / m['aJ']
            rb['configs'][k] = {'c_star': c, 'c_star_J': cj, 'transfer': m['aJ'] / m['a'],
                                'gain_shrunk': 2 * c * t['b'] - c * c * t['a'],
                                'gain_J_shrunk': 2 * cj * t['bJ'] - cj * cj * t['aJ'],
                                'loss_c1': t['a'] - 2 * t['b'], 'loss_J_c1': t['aJ'] - 2 * t['bJ']}
            p = pooled[k]
            for n, v in (('A', m['a']), ('B', m['b']), ('AJ', m['aJ']), ('BJ', m['bJ']),
                         ('At', t['a']), ('Bt', t['b']), ('AJt', t['aJ']), ('BJt', t['bJ'])):
                p[n] += w * v
        bands.append(rb)
    pool = {}
    for k, p in pooled.items():
        c, cj = p['B'] / p['A'], p['BJ'] / p['AJ']
        pool[k] = {'c_star': c, 'c_star_J': cj, 'gain_shrunk': 2 * c * p['Bt'] - c * c * p['At'],
                   'gain_J_shrunk': 2 * cj * p['BJt'] - cj * cj * p['AJt']}
    return {'bands': bands, 'pooled': pool, 'T': T}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--eval', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {}
    for f in args.eval:
        c, r = re.search(r'transfer_c(\d+)_r(\d+)', f).groups()
        res.setdefault(int(c), {})[int(r)] = per_file(f)
    (out / 'analysis.json').write_text(json.dumps(res, indent=1))

    fmt = lambda v: f'{v:.2f}' if abs(v) < 100 else f'{v:.0f}'
    rng = lambda vs: fmt(np.mean(vs)) + f' ({fmt(min(vs))}–{fmt(max(vs))})'
    lines = ['# 按传递加权的离线损失', '', '均值（三次建池的最小值–最大值）。合并各档时权重为 sigma^4。', '']
    for c, reps in sorted(res.items()):
        r0 = next(iter(reps.values()))
        keys = list(r0['pooled'])
        lines += [f'## 类 {c}', '', '### 合并各档', '',
                  '| 配置 | c* | c*_J | 收缩后收益 ×1e3 | 传递加权的收缩后收益 ×1e3 |', '| --- | --- | --- | --- | --- |']
        for k in keys:
            v = lambda n: [reps[r]['pooled'][k][n] for r in reps]
            lines.append(f'| {k} | {rng(v("c_star"))} | {rng(v("c_star_J"))} | {rng([1e3 * x for x in v("gain_shrunk")])} '
                         f'| {rng([1e3 * x for x in v("gain_J_shrunk")])} |')
        steps = [b['step'] for b in r0['bands']]
        for name, key in (('c*_J', 'c_star_J'), ('c*', 'c_star'), ('传递比 A_J/A', 'transfer')):
            lines += ['', f'### 逐档 {name}', '', '| 配置 | ' + ' | '.join(f'第 {s} 步' for s in steps) + ' |',
                      '| --- |' + ' --- |' * len(steps)]
            for k in keys:
                cells = [rng([reps[r]['bands'][j]['configs'][k][key] for r in reps]) for j in range(len(steps))]
                lines.append(f'| {k} | ' + ' | '.join(cells) + ' |')
        lines += ['', '有限差分对 VJP 的相对误差（中位数）：' + '，'.join(
            f'第 {b["step"]} 步 {max(reps[r]["bands"][j]["adjoint_relerr"] for r in reps):.1e}'
            for j, b in enumerate(r0['bands'])), '']
    (out / 'summary.md').write_text('\n'.join(lines))
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
