"""Tables of the union-pool runs with the fitted tilt-pool source family (e2e_etafit_plan.py eval outputs and
eta_fit.py), next to A–b, the concatenated pool, BAR and the constant kappa = 0.75 average on the same tilt pool.

Old tilt pool (A–b at s = 1): concatenated pool, BAR and A–b from the coefficient sweep (e2e_scale_plan.py),
kappa = 0.75 from the constant-kappa run (e2e_kappa_plan.py). New tilt pool (A–b at its best s): concatenated
pool and BAR from e2e_tiltbest_plan.py, kappa = 0.75 from e2e_kappatb_plan.py. Files whose tag ends in _tb
are on the new pool. Each configuration's best s minimises its mean FID to pi*_0 on its own batch's grid.
Sections: the offline fit per (class, N, pool) (eta_hat ± SE, log-likelihood of power minus mixture, CDF sup
distance, binned log-odds deviation), FID to pi*_0 / accuracy / log p deviation per (family, pool, N, s),
every configuration at its best s, per-replicate differences of each family against BAR, the concatenated
pool and kappa = 0.75, and the better-fitting family against the family with the lower FID to pi*_0.
Usage: python e2e_etafit_analyze.py --eval eval_c*_r*.json --fit fit/eta_fit.json --scale-eval ... --kappa-eval ...
                                    --tiltbest-eval ... --kappatb-eval ... --out <dir>
"""
import argparse
import json
from pathlib import Path

import numpy as np

FAM = {'bar_mix_eta': '混合族', 'bar_pow_eta': '幂族'}
FIT_FAM = {'bar_mix_eta': 'mix', 'bar_pow_eta': 'pow'}
POOL_NAME = {'new': '新', 'old': '旧', '-': '—'}
REF = [('lidar', None, 'A–b'), ('concatenated', None, '拼接池'), ('bar_mixture', None, 'BAR'), ('kappa_mix', 0.75, 'κ=0.75')]
SIZES = [50, 1000, 10000]


def key(r):
    pool = 'new' if (r.get('tag') or '').endswith('_tb') else 'old'
    if r['config'] in ('zero', 'lidar'):
        pool = '-'
    return r['class'], r['config'], pool, r.get('pool_n'), float(r.get('scale') or 1.0), r.get('kappa')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--eval', nargs='+', required=True)
    ap.add_argument('--fit', required=True)
    ap.add_argument('--scale-eval', nargs='+', required=True)
    ap.add_argument('--kappa-eval', nargs='+', required=True)
    ap.add_argument('--tiltbest-eval', nargs='+', required=True)
    ap.add_argument('--kappatb-eval', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    rows = {}
    for p in args.scale_eval + args.kappa_eval + args.tiltbest_eval + args.kappatb_eval + args.eval:
        for r in json.loads(Path(p).read_text()):
            if r['config'] in ('zero', 'lidar', 'concatenated', 'bar_mixture', 'kappa_mix', *FAM) and r.get('guide_t_min') in (200, -1):
                if r['config'] == 'kappa_mix' and r.get('kappa') != 0.75:
                    continue
                rows[r['file']] = r
    g = {}
    for r in rows.values():
        g.setdefault(key(r), {})[r['rep']] = r
    fit = {k: v for k, v in json.loads(Path(args.fit).read_text()).items() if k != 'checks_worst'}
    mean = lambda rs, m: float(np.mean([x[m] for x in rs.values()]))
    cell = lambda rs, m: '—' if rs is None else (f'{100 * mean(rs, m):.1f}' if m == 'heldout_acc' else
                                                 f'{mean(rs, m):.2f}' if m == 'log_r_dev' else f'{mean(rs, m):.1f}')

    def best(c, cfg, pool, n, k=None):
        cand = [(mean(v, 'fid_target'), kk[4]) for kk, v in g.items()
                if (kk[0], kk[1], kk[2], kk[3], kk[5]) == (c, cfg, pool, n, k) and len(v) == 3]
        return min(cand) if cand else (None, None)

    def at_best(c, cfg, pool, n, k=None):
        _, s = best(c, cfg, pool, n, k)
        return s, (None if s is None else g[(c, cfg, pool, n, s, k)])

    def ref_pool(cfg, pool):
        return '-' if cfg == 'lidar' else pool

    def diffs(a, b):
        return [a[r]['fid_target'] - b[r]['fid_target'] for r in (0, 1, 2)]

    def fmt(d):
        return ' | '.join(f'{x:+.1f}' for x in d) + f' | {np.mean(d):+.1f}'

    L = ['# 由两池数据估计 tilt 池来源的参数族（前 80% 时间引导）', '',
         '混合族 q_1 = (1−η) p_θ,0 + η π*_0，幂族 q_1 ∝ p_θ,0 R^η，参数由合并池上的 logistic 似然估计（eta_fit.py），每池拟合一次。'
         '旧 tilt 池由 A–b 以 s = 1 生成（S1-e2e），新 tilt 池由 A–b 以该 (类, N) 下的最优 s 生成（S1-tiltbest）。'
         'A–b 与旧池上的拼接池、BAR 取自 S1-scale，旧池 κ = 0.75 取自 S1-kappa；新池上的拼接池、BAR 取自 S1-tiltbest，'
         '新池 κ = 0.75 取自 S1-kappatb。FID→π*、准确率（%）与 log p 偏差均为 3 次建池的均值；最优 s 按各配置自身的 FID→π* '
         '均值在各自批次的网格上选取。', '']

    # offline fit
    L += ['## 离线拟合', '',
          '各格为 3 次建池的均值，括号内为 r = 0, 1, 2 的值。Δℓ = ℓ_幂 − ℓ_混（正值表示幂族似然更高，两族都是两个参数）。'
          'CDF sup：tilt 池 λr 的经验 CDF 与拟合族预测 CDF 的 sup 距离（预测 CDF 由 8×10⁴ 个 base 样本加权得到）；'
          'log-odds MSD：合并池按 λr 等频分箱（N = 50、10³、10⁴ 时 5、10、20 箱）后，经验 log-odds 与拟合族的箱内 log-odds '
          '之差的按箱样本数加权均方。ζ̂ 与 BAR log Ẑ 的参照为 8×10⁴ 个 base 样本上 R 均值的对数：' +
          '，'.join(f'类 {c} 为 {fit[f"c{c}_n50_r0_old"]["log_z_base_set"]:.2f}' for c in (1, 3)) + '。轮廓 95% 区间为 profile 对数似然不低于最大值 − 1.92 的 η 网格点范围。', '',
          '| 类 | N | 池 | 混合族 η̂ ± SE | 轮廓 95% 区间 | 混合族 ζ̂ | BAR log Ẑ | 幂族 η̂ ± SE | 幂族 log Ẑ_η | Δℓ | CDF sup 混 / 幂 | log-odds MSD 混 / 幂 |',
          '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for c in (1, 3):
        for n in SIZES:
            for pool in ('old', 'new'):
                fs = [fit[f'c{c}_n{n}_r{r}_{pool}'] for r in (0, 1, 2)]
                v = lambda f: (np.mean([f(x) for x in fs]), [f(x) for x in fs])
                per = lambda vals, d=2: '（' + ', '.join(f'{x:.{d}f}' for x in vals) + '）'
                me, me_r = v(lambda x: x['mix']['eta'])
                mse = np.mean([x['mix']['se_eta'] for x in fs])
                pe, pe_r = v(lambda x: x['pow']['eta'])
                pse = np.mean([x['pow']['se_eta'] for x in fs])
                mz, mz_r = v(lambda x: x['mix']['log_z'])
                bz, bz_r = v(lambda x: x['bar_log_z'])
                plz, plz_r = v(lambda x: x['pow']['log_z'])
                dl, dl_r = v(lambda x: x['pow']['loglik'] - x['mix']['loglik'])
                cm, cm_r = v(lambda x: x['mix']['cdf_sup'])
                cp, cp_r = v(lambda x: x['pow']['cdf_sup'])
                lm, lm_r = v(lambda x: x['mix']['logodds_msd'])
                lp, lp_r = v(lambda x: x['pow']['logodds_msd'])
                ci = '；'.join(f"[{x['mix']['profile_ci95'][0]:.3f}, {x['mix']['profile_ci95'][1]:.3f}]" for x in fs)
                L.append(f'| {c} | {n} | {POOL_NAME[pool]} | {me:.3f} ± {mse:.3f}{per(me_r, 3)} | {ci} | {mz:.2f}{per(mz_r)} | {bz:.2f}{per(bz_r)} | '
                         f'{pe:.3f} ± {pse:.3f}{per(pe_r, 3)} | {plz:.2f}{per(plz_r)} | {dl:+.1f}{per(dl_r, 1)} | '
                         f'{cm:.3f} / {cp:.3f}（{", ".join(f"{a:.2f}/{b:.2f}" for a, b in zip(cm_r, cp_r))}） | '
                         f'{lm:.3f} / {lp:.3f}（{", ".join(f"{a:.2f}/{b:.2f}" for a, b in zip(lm_r, lp_r))}） |')
    L.append('')
    odd = [f"{k}: 局部极大 {v['mix']['profile_local_maxima']}，区间连续 {v['mix']['profile_ci95_contiguous']}，ζ 在边界 {v['mix']['zeta_at_bound']}"
           for k, v in fit.items() if v['mix']['profile_local_maxima'] > 1 or not v['mix']['profile_ci95_contiguous'] or v['mix']['zeta_at_bound']]
    L += ['混合族 profile 曲线多峰、95% 集合不连续或 ζ̂ 落在边界的池：' + ('；'.join(odd) if odd else '无') + '。', '']
    L += ['参照：tilt 池经验 CDF 对 F_0（base）与 F_π* 的 sup 距离（3 次建池的均值）：' +
          '；'.join(f'类 {c} N={n} {POOL_NAME[p]}池 {np.mean([fit[f"c{c}_n{n}_r{r}_{p}"]["cdf_sup_base"] for r in (0, 1, 2)]):.2f} / '
                   f'{np.mean([fit[f"c{c}_n{n}_r{r}_{p}"]["cdf_sup_target"] for r in (0, 1, 2)]):.2f}'
                   for c in (1, 3) for n in SIZES for p in ('old', 'new')) + '。', '']

    zero = {kk[0]: v for kk, v in g.items() if kk[1] == 'zero'}
    winners = []
    for c in sorted(zero):
        z = zero[c]
        L += [f'## 类 {c}', '', f'目标分布：准确率 {100 * mean(z, "target_acc"):.1f}%，E[log p] {mean(z, "target_log_r"):.2f}。'
              f'不引导：FID→π* {mean(z, "fid_target"):.1f}，准确率 {100 * mean(z, "heldout_acc"):.1f}%，log p 偏差 {mean(z, "log_r_dev"):.2f}。', '']
        for m, title in (('fid_target', 'FID→π*'), ('heldout_acc', '准确率（%）'), ('log_r_dev', 'log p 偏差')):
            scales = sorted({kk[4] for kk in g if kk[0] == c and kk[1] in FAM})
            L += [f'### 类 {c}：两族的{title}', '', '| N | 族 | tilt 池 | ' + ' | '.join(f's={s:g}' for s in scales) + ' |',
                  '|---|---|---|' + '---|' * len(scales)]
            for n in SIZES:
                for cfg in FAM:
                    for pool in ('old', 'new'):
                        L.append(f'| {n} | {FAM[cfg]} | {POOL_NAME[pool]} | ' +
                                 ' | '.join(cell(g.get((c, cfg, pool, n, s, None)), m) for s in scales) + ' |')
            L.append('')
        L += [f'### 类 {c}：各配置在自身最优 s 处', '',
              '| N | tilt 池 | 配置 | 最优 s | FID→π* | 准确率（%） | log p 偏差 | FID（真实类图像） | LPIPS |', '|---|---|---|---|---|---|---|---|---|']
        edge = []
        for n in SIZES:
            for pool in ('old', 'new'):
                for cfg, k, name in REF + [(cfg, None, nm) for cfg, nm in FAM.items()]:
                    s, rs = at_best(c, cfg, ref_pool(cfg, pool), n, k)
                    if s is None:
                        continue
                    L.append(f'| {n} | {POOL_NAME[pool]} | {name} | {s:g} | {cell(rs, "fid_target")} | {cell(rs, "heldout_acc")} | '
                             f'{cell(rs, "log_r_dev")} | {cell(rs, "fid")} | {mean(rs, "lpips_div"):.3f} |')
                    if cfg in FAM:
                        own = sorted(kk[4] for kk in g if (kk[0], kk[1], kk[2], kk[3]) == (c, cfg, pool, n))
                        if s in (own[0], own[-1]):
                            edge.append(f'{FAM[cfg]}, {POOL_NAME[pool]}池, N={n}, s={s:g}')
        L += ['', '两族最优 s 落在网格端点：' + ('；'.join(edge) if edge else '无') + '。', '']
        L += [f'### 类 {c}：两族对参照配置的 FID→π* 差（同一 tilt 池，各自最优 s，逐次建池）', '', '负值表示该族更接近 π*_0。', '',
              '| N | tilt 池 | 族 | 对照 | 族最优 s | 对照最优 s | r=0 | r=1 | r=2 | 均值 |', '|---|---|---|---|---|---|---|---|---|---|']
        for n in SIZES:
            for pool in ('old', 'new'):
                for cfg in FAM:
                    s, a = at_best(c, cfg, pool, n)
                    for rc, rk, rname in REF[1:]:
                        sb, b = at_best(c, rc, pool, n, rk)
                        L.append(f'| {n} | {POOL_NAME[pool]} | {FAM[cfg]} | {rname} | {s:g} | {sb:g} | {fmt(diffs(a, b))} |')
        L.append('')
        for n in SIZES:
            for pool in ('old', 'new'):
                fs = [fit[f'c{c}_n{n}_r{r}_{pool}'] for r in (0, 1, 2)]
                dl = [x['pow']['loglik'] - x['mix']['loglik'] for x in fs]
                _, a = at_best(c, 'bar_pow_eta', pool, n)
                _, b = at_best(c, 'bar_mix_eta', pool, n)
                winners.append((c, n, pool, dl, diffs(a, b)))
    L += ['## 拟合更好的族与端到端更好的族', '',
          'Δℓ = ℓ_幂 − ℓ_混（正值表示幂族拟合更好）；ΔFID = 幂族 − 混合族的 FID→π*（各自最优 s，负值表示幂族端到端更好）。'
          '「一致」指 Δℓ 均值与 ΔFID 均值指向同一族。', '',
          '| 类 | N | tilt 池 | Δℓ（r=0, 1, 2） | Δℓ 均值 | 拟合更好 | ΔFID（r=0, 1, 2） | ΔFID 均值 | 端到端更好 | 一致 | 逐次建池一致数 |',
          '|---|---|---|---|---|---|---|---|---|---|---|']
    for c, n, pool, dl, df in winners:
        fb, eb = ('幂族' if np.mean(dl) > 0 else '混合族'), ('幂族' if np.mean(df) < 0 else '混合族')
        agree = sum((a > 0) == (b < 0) for a, b in zip(dl, df))
        L.append(f'| {c} | {n} | {POOL_NAME[pool]} | {", ".join(f"{x:+.1f}" for x in dl)} | {np.mean(dl):+.1f} | {fb} | '
                 f'{", ".join(f"{x:+.1f}" for x in df)} | {np.mean(df):+.1f} | {eb} | {"是" if fb == eb else "否"} | {agree}/3 |')
    L.append('')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'summary.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
