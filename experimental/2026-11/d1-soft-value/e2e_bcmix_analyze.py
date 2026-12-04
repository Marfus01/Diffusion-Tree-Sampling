"""Tables of the constant-kappa runs with B–c reweighted by the fitted mixture family (e2e_bcmix_plan.py eval
outputs), next to the same runs with the power family (e2e_bceta_plan.py), the unreweighted B–c and kappa = 0.75,
A–b, the concatenated pool, BAR and the union pools with the same fits (bar_mix_eta, bar_pow_eta) on the same tilt pool.

Old tilt pool (A–b at s = 1): A–b, concatenated pool and BAR from the coefficient sweep (e2e_scale_plan.py),
B–c and kappa = 0.75 from the constant-kappa run (e2e_kappa_plan.py). New tilt pool (A–b at its best s):
concatenated pool and BAR from e2e_tiltbest_plan.py, B–c and kappa = 0.75 from e2e_kappatb_plan.py. bar_mix_eta and
bar_pow_eta on both pools from e2e_etafit_plan.py. Files whose tag ends in _tb are on the new pool; kappa_mix rows
with an eta are the reweighted ones, their family from eta_family (absent in the power-family run). Each
configuration's best s minimises its mean FID to pi*_0 on its own batch's grid.
Sections: the fitted mixture (eta, log Z) per (class, N, pool), FID to pi*_0 / accuracy / log p deviation per
(kappa, pool, N, s) of this run, every configuration at its best s, and per-replicate differences at the best s.
Usage: python e2e_bcmix_analyze.py --eval eval_c*_r*.json --fit eta_fit.json --scale-eval ... --kappa-eval ...
                                   --tiltbest-eval ... --kappatb-eval ... --etafit-eval ... --bceta-eval ... --out <dir>
"""
import argparse
import json
from pathlib import Path

import numpy as np

POOL_NAME = {'new': '新', 'old': '旧', '-': '—'}
SIZES = [50, 1000, 10000]
MB, MK, PB, PK = '修正 B–c（混合族）', '修正 κ=0.75（混合族）', '修正 B–c（幂族）', '修正 κ=0.75（幂族）'
ORDER = ['A–b', 'B–c', MB, PB, 'κ=0.75', MK, PK, '拼接池', 'BAR', '混合族', '幂族']
OWN = (MB, MK)
DIFFS = [(MB, 'B–c'), (MK, 'κ=0.75'), (MK, '混合族'), (MK, PK), (MB, PB), (MK, 'BAR'), (MK, '拼接池'), (MB, 'A–b')]


def label(r):
    cfg = r['config']
    if cfg == 'lidar':
        return 'A–b'
    if cfg == 'kappa_mix':
        base = {0: 'B–c', 0.75: 'κ=0.75'}.get(r.get('kappa'))
        if base is None or r.get('eta') is None:
            return base
        return f'修正 {base}（{"混合族" if r.get("eta_family") == "mixture" else "幂族"}）'
    return {'concatenated': '拼接池', 'bar_mixture': 'BAR', 'bar_mix_eta': '混合族', 'bar_pow_eta': '幂族',
            'zero': 'zero'}.get(cfg)


def key(r):
    name = label(r)
    if name is None or r.get('guide_t_min') not in (200, -1):
        return None
    pool = '-' if name in ('zero', 'A–b') else ('new' if (r.get('tag') or '').endswith('_tb') else 'old')
    return r['class'], name, pool, r.get('pool_n'), float(r.get('scale') or 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--eval', nargs='+', required=True)
    ap.add_argument('--fit', required=True)
    for a in ('--scale-eval', '--kappa-eval', '--tiltbest-eval', '--kappatb-eval', '--etafit-eval', '--bceta-eval'):
        ap.add_argument(a, nargs='+', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    g = {}
    for p in (args.scale_eval + args.kappa_eval + args.tiltbest_eval + args.kappatb_eval + args.etafit_eval
              + args.bceta_eval + args.eval):
        for r in json.loads(Path(p).read_text()):
            k = key(r)
            if k is not None:
                g.setdefault(k, {})[r['rep']] = r
    fit = json.loads(Path(args.fit).read_text())
    mean = lambda rs, m: float(np.mean([x[m] for x in rs.values()]))
    cell = lambda rs, m: '—' if rs is None else (f'{100 * mean(rs, m):.1f}' if m == 'heldout_acc' else
                                                 f'{mean(rs, m):.2f}' if m == 'log_r_dev' else f'{mean(rs, m):.1f}')

    def at_best(c, name, pool, n):
        cand = [(mean(v, 'fid_target'), kk[4]) for kk, v in g.items() if kk[:4] == (c, name, pool, n) and len(v) == 3]
        if not cand:
            return None, None
        s = min(cand)[1]
        return s, g[(c, name, pool, n, s)]

    pool_of = lambda name, pool: '-' if name == 'A–b' else pool
    fmt = lambda d: ' | '.join(f'{x:+.1f}' for x in d) + f' | {np.mean(d):+.1f}'

    L = ['# 按估出的混合族 (η̂, Ẑ) 修正 B–c 后的常数 κ 加权平均（前 80% 时间引导）', '',
         'ĝ = κ ĝ_A + (1 − κ) ĝ_B(η̂, Ẑ) 再乘 s；ĝ_A 为 base 子集上的 A–b，ĝ_B 为 tilt 池上的同池估计量，'
         '两套权重 w ∝ K/d、w* ∝ K R/d，d = 1 − η̂ + η̂ R/Ẑ，(η̂, log Ẑ) 为 S1-etafit 对该 (类, N, r, 池) 的混合族联合 MLE。'
         '「修正 B–c」为 κ = 0，「修正 κ=0.75」为 κ = 0.75，括号内为修正所用的族；幂族修正取自 S1-bceta。'
         '旧 tilt 池由 A–b 以 s = 1 生成（S1-e2e），新 tilt 池由 A–b 以该 (类, N) 下的最优 s 生成（S1-tiltbest）。'
         'A–b 与旧池上的拼接池、BAR 取自 S1-scale，旧池 B–c 与 κ = 0.75 取自 S1-kappa；新池上的拼接池、BAR 取自 S1-tiltbest，'
         '新池 B–c 与 κ = 0.75 取自 S1-kappatb；混合族与幂族（合并池，bar_mix_eta、bar_pow_eta）取自 S1-etafit。'
         'FID→π*、准确率（%）与 log p 偏差均为 3 次建池的均值；最优 s 按各配置自身的 FID→π* 均值在各自批次的网格上选取。', '',
         '## 所用的混合族参数', '', '| 类 | N | 池 | η̂ r=0 | r=1 | r=2 | 均值 | log Ẑ r=0 | r=1 | r=2 | BAR log Ẑ 均值 |',
         '|---|---|---|---|---|---|---|---|---|---|---|']
    for c in (1, 3):
        for n in SIZES:
            for pool in ('old', 'new'):
                f = [fit[f'c{c}_n{n}_r{r}_{pool}'] for r in (0, 1, 2)]
                e = [x['mix']['eta'] for x in f]
                L.append(f'| {c} | {n} | {POOL_NAME[pool]} | ' + ' | '.join(f'{x:.3f}' for x in e) + f' | {np.mean(e):.3f} | '
                         + ' | '.join(f'{x["mix"]["log_z"]:.2f}' for x in f) + f' | {np.mean([x["bar_log_z"] for x in f]):.2f} |')
    L.append('')

    edge_all = []
    for c in (1, 3):
        z = next(v for kk, v in g.items() if kk[0] == c and kk[1] == 'zero')
        L += [f'## 类 {c}', '', f'目标分布：准确率 {100 * mean(z, "target_acc"):.1f}%，E[log p] {mean(z, "target_log_r"):.2f}。'
              f'不引导：FID→π* {mean(z, "fid_target"):.1f}，准确率 {100 * mean(z, "heldout_acc"):.1f}%，log p 偏差 {mean(z, "log_r_dev"):.2f}。', '']
        scales = sorted({kk[4] for kk in g if kk[0] == c and kk[1] in OWN})
        for m, title in (('fid_target', 'FID→π*'), ('heldout_acc', '准确率（%）'), ('log_r_dev', 'log p 偏差')):
            L += [f'### 类 {c}：本批的{title}', '', '| N | 配置 | tilt 池 | ' + ' | '.join(f's={s:g}' for s in scales) + ' |',
                  '|---|---|---|' + '---|' * len(scales)]
            for n in SIZES:
                for name in OWN:
                    for pool in ('old', 'new'):
                        L.append(f'| {n} | {name} | {POOL_NAME[pool]} | ' +
                                 ' | '.join(cell(g.get((c, name, pool, n, s)), m) for s in scales) + ' |')
            L.append('')
        L += [f'### 类 {c}：各配置在自身最优 s 处', '',
              '| N | tilt 池 | 配置 | 最优 s | FID→π* | 准确率（%） | log p 偏差 | FID（真实类图像） | LPIPS |',
              '|---|---|---|---|---|---|---|---|---|']
        for n in SIZES:
            for pool in ('old', 'new'):
                for name in ORDER:
                    s, rs = at_best(c, name, pool_of(name, pool), n)
                    if s is None:
                        continue
                    L.append(f'| {n} | {POOL_NAME[pool]} | {name} | {s:g} | {cell(rs, "fid_target")} | {cell(rs, "heldout_acc")} | '
                             f'{cell(rs, "log_r_dev")} | {cell(rs, "fid")} | {mean(rs, "lpips_div"):.3f} |')
                    if name in OWN:
                        own = sorted(kk[4] for kk in g if kk[:4] == (c, name, pool, n))
                        if s in (own[0], own[-1]):
                            edge_all.append(f'{c}:{0 if name == MB else 0.75:g}:{pool}:{n}:{s:g}')
        L += ['', f'本批最优 s 落在网格端点（类:κ:池:N:s）：' +
              ('，'.join(e for e in edge_all if e.startswith(f'{c}:')) or '无') + '。', '']
        L += [f'### 类 {c}：FID→π* 的逐次建池差（同一 tilt 池，各自最优 s）', '', '负值表示前者更接近 π*_0。', '',
              '| N | tilt 池 | 比较 | 前者最优 s | 后者最优 s | r=0 | r=1 | r=2 | 均值 |', '|---|---|---|---|---|---|---|---|---|']
        for a_name, b_name in DIFFS:
            for n in SIZES:
                for pool in ('old', 'new'):
                    sa, a = at_best(c, a_name, pool, n)
                    sb, b = at_best(c, b_name, pool_of(b_name, pool), n)
                    if a is None or b is None:
                        continue
                    d = [a[r]['fid_target'] - b[r]['fid_target'] for r in (0, 1, 2)]
                    L.append(f'| {n} | {POOL_NAME[pool]} | {a_name} − {b_name} | {sa:g} | {sb:g} | {fmt(d)} |')
        L.append('')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'summary.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))
    print('ENDPOINTS', ','.join(edge_all))


if __name__ == '__main__':
    main()
