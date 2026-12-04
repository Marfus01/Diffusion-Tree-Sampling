"""Tables of the SMC-pool batch (e2e_smcpool_plan.py): pool-level readings and end-to-end runs on the SMC pools and
the no-SMC controls, next to the same configurations on the existing A–b pools.

Readings reused: A–b and the concatenated pool / BAR on the old pools (coefficient sweep), B–c and kappa = 0.75 on the
old pools (constant-kappa run), the concatenated pool / BAR on the new pools (tilt-best run), B–c and kappa = 0.75 on
the new pools (kappatb run), corrected kappa = 0.75 with the power-family eta on both (bceta run). Pools: old (A–b at
s = 1), new (A–b at s_A*), smc1 / smcA (SMC at s = 1 / s_A*), ctl1 / ctlA (the controls). Each configuration's best s
minimises its mean FID to pi*_0 over its own grid. A paired difference d_r (r = 0, 1, 2) counts as direction evidence
when the three d_r share a sign and |mean| > SD (marked *).
Usage: python e2e_smcpool_analyze.py --eval eval_t*.json eval_extra_t*.json --diag fit/pool_diag.json
       --pooleval pooleval/pooleval.json --toy toy/toy.json --scale-eval ... --kappa-eval ... --tiltbest-eval ...
       --kappatb-eval ... --bceta-eval ... --out <dir>
"""
import argparse
import json
from pathlib import Path

import numpy as np

SIZES = [50, 1000, 10000]
POOL_NAME = {'-': '—', 'old': '旧池', 'new': '新池', 'smc1': 'SMC（s=1）', 'smcA': 'SMC（s=s_A*）',
             'ctl1': '对照（s=1）', 'ctlA': '对照（s=s_A*）'}
CFG_NAME = {'bc': 'B–c', 'k75': 'κ=0.75', 'cat': '拼接池', 'bar': 'BAR', 'k75pa': '修正 κ=0.75 (a)', 'k75pb': '修正 κ=0.75 (b)'}
CFGS = list(CFG_NAME)
NEW_POOLS = ('smc1', 'smcA', 'ctl1', 'ctlA')


def key(r):
    """(class, cfg, pool, N, s) or None."""
    if r.get('guide_t_min') not in (200, -1):
        return None
    c, s, cfg, tag = r['class'], float(r.get('scale') or 1.0), r['config'], r.get('tag') or ''
    parts = tag.split('_')
    if parts[-1] in NEW_POOLS and parts[-2] in CFG_NAME:
        return c, parts[-2], parts[-1], r['pool_n'], s
    if cfg == 'zero':
        return c, 'zero', '-', None, 1.0
    if cfg == 'lidar':
        return c, 'A–b', '-', r['pool_n'], s
    pool = 'new' if tag.endswith('_tb') else 'old'
    if cfg == 'kappa_mix':
        if r.get('eta') is None:
            return {0: (c, 'bc', pool, r['pool_n'], s), 0.75: (c, 'k75', pool, r['pool_n'], s)}.get(r.get('kappa'))
        if '_pe_' in tag and r.get('kappa') == 0.75:
            return c, 'k75pa', pool, r['pool_n'], s
        return None
    return {'concatenated': (c, 'cat', pool, r['pool_n'], s), 'bar_mixture': (c, 'bar', pool, r['pool_n'], s)}.get(cfg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--eval', nargs='+', required=True)
    ap.add_argument('--diag', required=True)
    ap.add_argument('--pooleval', default=None, help='without it the pool-level tables are skipped')
    ap.add_argument('--toy', default=None)
    for a in ('--scale-eval', '--kappa-eval', '--tiltbest-eval', '--kappatb-eval', '--bceta-eval'):
        ap.add_argument(a, nargs='+', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    g = {}
    for p in args.scale_eval + args.kappa_eval + args.tiltbest_eval + args.kappatb_eval + args.bceta_eval + args.eval:
        for r in json.loads(Path(p).read_text()):
            k = key(r)
            if k is not None:
                g.setdefault(k, {})[r['rep']] = r
    diag = json.loads(Path(args.diag).read_text())
    pe = {(r['class'], r['pool_n'], r['rep'], r['pool']): r for r in json.loads(Path(args.pooleval).read_text())} if args.pooleval else None
    mean = lambda rs, m: float(np.mean([x[m] for x in rs.values()]))
    cell = lambda rs, m: '—' if rs is None else (f'{100 * mean(rs, m):.1f}' if m == 'heldout_acc' else
                                                 f'{mean(rs, m):.2f}' if m == 'log_r_dev' else f'{mean(rs, m):.1f}')

    def best(c, cfg, pool, n):
        cand = [(mean(v, 'fid_target'), kk[4]) for kk, v in g.items() if kk[:4] == (c, cfg, pool, n) and len(v) == 3]
        if not cand:
            return None, None
        s = min(cand)[1]
        return s, g[(c, cfg, pool, n, s)]

    def fmt(d):
        d = np.asarray(d)
        ev = (np.all(d > 0) or np.all(d < 0)) and abs(d.mean()) > d.std(ddof=1)
        return ' | '.join(f'{x:+.1f}' for x in d) + f' | {d.mean():+.1f}{"*" if ev else ""}'

    pools_all = ('old', 'new', 'smc1', 'smcA', 'ctl1', 'ctlA')
    dm = lambda c, n, pool, m: [diag[f'c{c}_n{n}_r{r}_{pool}'].get(m) for r in (0, 1, 2)]
    pm = lambda c, n, pool, m: [pe[(c, n, r, pool)][m] for r in (0, 1, 2)]
    L = ['# 用 FK-SMC 构造 tilt 池（前 80% 时间引导）', '',
         '池：旧池 = A–b 以 s=1 生成（S1-e2e），新池 = A–b 以 s_A* 生成（S1-tiltbest），SMC = 本批 FK-SMC 池（终点权重作原子质量），'
         '对照 = 同 proposal、同噪声、不重加权的池（等权）。下游配置：B–c、κ=0.75、BAR 在 SMC 池上用 SMC 质量；拼接池在所有池上等权；'
         '修正 κ=0.75 (a) 不用质量，η̂ 为不加权幂族拟合；(b) 只在 SMC 池上，用质量与加权拟合的 η̂。各项为 3 次建池的均值；'
         '逐次建池差中 * 表示三次同号且 |均值| > SD。', '']
    if args.toy:
        toy = json.loads(Path(args.toy).read_text())
        st = toy['setting']
        L += ['## 玩具检验（Gaussian 链，π*_0 精确）', '',
              f"d={st['d']}，c={st['c']}，τ={st['tau']}；p_θ,0 方差 {st['p_theta0_var'][0]:.3f}，π*_0 均值 "
              f"{[round(v, 3) for v in st['target_mean']]}，方差 {st['target_var'][0]:.3f}，log Z = {st['log_z']:.3f}。"
              '误差为各坐标绝对误差的最大值，均值 ± SD（重复次数见表）。', '',
              '| s | K | 重复 | SMC 均值误差 | SMC 方差误差 | SMC log Ẑ 误差 | SMC 重采样次数 | 对照（路径权重）均值误差 | 对照（路径权重）log Ẑ 误差 | 对照（等权）均值误差 | 对照（等权）方差误差 | telescoping | 终点 |',
              '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
        pm_ = lambda e, k: f'{e[k][0]:.3f} ± {e[k][1]:.3f}'
        for e in toy['summary']:
            L.append(f"| {e['s']:g} | {e['K']} | {e['reps']} | {pm_(e, 'smc_mean_err')} | {pm_(e, 'smc_var_err')} | "
                     f"{pm_(e, 'smc_log_z_err')} | {e['smc_n_resample']:.1f} | {pm_(e, 'ctl_is_mean_err')} | {pm_(e, 'ctl_is_log_z_err')} | "
                     f"{pm_(e, 'ctl_equal_mean_err')} | {pm_(e, 'ctl_equal_var_err')} | {e['max_telescoping']:.1e} | {e['max_terminal']:.1e} |")
        L.append('')

    if pe is not None:
        L += ['## 池级读数', '',
              'FID→π\\*、log p 偏差、准确率按原子质量加权（SMC 池为终点权重，其余等权）；η̂(a) 为不加权幂族拟合，η̂(b) 为带质量的拟合（只 SMC 池）；'
              'BAR 偏差 = log Ẑ_BAR − log Z_ref（SMC 池给出带质量的不动点，括号内为等权）；SMC 偏差 = log Ẑ_SMC − log Z_ref；'
              'ESS = 1/Σm²；N_fam(u) 为在第 u 步编号的祖先家族的有效数；近重复为 d ≤ δ_K 的对数与 P_near。', '']
        for c in (1, 3):
            L += [f'### 类 {c}', '',
                  '| N | 池 | FID→π* | log p 偏差 | 准确率（%） | η̂(a) | η̂(b) | BAR 偏差 | SMC 偏差 | ESS | 重采样次数 | N_fam(40) | N_fam(10) | N_fam(5) | 近重复对数 | P_near |',
                  '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
            for n in SIZES:
                for pool in pools_all:
                    ref = np.mean(dm(c, n, pool, 'log_z_ref'))
                    bar_eq = np.mean(dm(c, n, pool, 'bar_log_z')) - ref
                    is_smc, is_new = pool.startswith('smc'), pool[:3] in ('smc', 'ctl')
                    bar = (f'{np.mean(dm(c, n, pool, "bar_log_z_mass")) - ref:+.2f}（{bar_eq:+.2f}）' if is_smc else f'{bar_eq:+.2f}')
                    fam = lambda u: f'{np.mean([diag[f"c{c}_n{n}_r{r}_{pool}"]["families"][str(u)]["n_family"] for r in (0, 1, 2)]):.1f}' if is_smc else '—'
                    eta_b = f'{np.mean(dm(c, n, pool, "eta_pow_w")):.3f}' if is_smc else '—'
                    smc_dev = f'{np.mean(dm(c, n, pool, "log_z_smc")) - ref:+.2f}' if is_smc else '—'
                    n_res = f'{np.mean(dm(c, n, pool, "n_resample")):.1f}' if is_smc else '—'
                    L.append(f'| {n} | {POOL_NAME[pool]} | {np.mean(pm(c, n, pool, "fid_target")):.1f} | '
                             f'{np.mean(pm(c, n, pool, "log_r_dev")):.2f} | {100 * np.mean(pm(c, n, pool, "heldout_acc")):.1f} | '
                             f'{np.mean(dm(c, n, pool, "eta_pow")):.3f} | {eta_b} | {bar} | {smc_dev} | {np.mean(pm(c, n, pool, "ess")):.0f} | '
                             f'{n_res} | {fam(40)} | {fam(10)} | {fam(5)} | {np.mean(pm(c, n, pool, "near_pairs")):.0f} | '
                             f'{np.mean(pm(c, n, pool, "p_near")):.3f} |')
            L.append('')
            L += [f'### 类 {c}：池级的逐次建池差', '', '负值表示前者的 FID→π\\* 更低、|log p 偏差| 更小。', '',
                  '| N | 比较 | 指标 | r=0 | r=1 | r=2 | 均值 |', '|---|---|---|---|---|---|---|']
            for n in SIZES:
                for a_, b_ in (('smc1', 'old'), ('smcA', 'new'), ('smcA', 'old'), ('smc1', 'new'), ('smc1', 'ctl1'), ('smcA', 'ctlA')):
                    L.append(f'| {n} | {POOL_NAME[a_]} − {POOL_NAME[b_]} | FID→π* | ' +
                             fmt(np.array(pm(c, n, a_, 'fid_target')) - np.array(pm(c, n, b_, 'fid_target'))) + ' |')
                    L.append(f'| {n} | {POOL_NAME[a_]} − {POOL_NAME[b_]} | \\|log p 偏差\\| | ' +
                             fmt(np.abs(pm(c, n, a_, 'log_r_dev')) - np.abs(pm(c, n, b_, 'log_r_dev'))) + ' |')
            L.append('')
            L += [f'### 类 {c}：SMC 的逐步诊断', '',
                  'Var(log W̃) 与 Var(log p/q) 为前 40 步（A–b 段）上的加权方差之和；(s−1)²Σσ²|ĝ|² 为一阶预测的额外方差；切换步 ESS 为 x_11 上、'
                  '继续用 A–b twist 的反事实与实际的 ESS；H 为切换项 λℓ^Tw_10 − log M̂^A_10 的加权标准差；对照的各项按其路径权重计算（下游不用这些权重）。3 次建池的均值。', '',
                  '| N | 池 | ΣVar(log W̃) A 段 | ΣVar(log p/q) A 段 | (s−1)²Σσ²\\|ĝ\\|² | ΣVar(log W̃) Tweedie 段 | 重采样所在步 | 切换 ESS（x_11 / 反事实 / 实际） | H 的 SD | 终点 ESS |',
                  '|---|---|---|---|---|---|---|---|---|---|']
            for n in SIZES:
                for pool in NEW_POOLS:
                    es = [diag[f'c{c}_n{n}_r{r}_{pool}'] for r in (0, 1, 2)]
                    sc = 1.0 if pool.endswith('1') else {1: {50: 8, 1000: 4, 10000: 8}, 3: {50: 2, 1000: 2, 10000: 4}}[c][n]
                    va = np.mean([sum(e['var_incr'][:40]) for e in es])
                    vp = np.mean([sum(e['var_pq'][:40]) for e in es])
                    pr = np.mean([(sc - 1) ** 2 * sum(v for v in e['sig2_g2'][:40] if v is not None) for e in es])
                    vt = np.mean([sum(e['var_incr'][40:]) for e in es])
                    steps = '；'.join(','.join(map(str, e['resample_steps'])) or '无' for e in es)
                    sw = [e['switch'] for e in es]
                    L.append(f'| {n} | {POOL_NAME[pool]} | {va:.1f} | {vp:.1f} | {pr:.1f} | {vt:.1f} | {steps} | '
                             f'{np.mean([s["ess_x11"] for s in sw]):.1f} / {np.mean([s["ess_counterfactual"] for s in sw]):.1f} / '
                             f'{np.mean([s["ess_actual"] for s in sw]):.1f} | {np.mean([s["h_wstd"] for s in sw]):.2f} | '
                             f'{np.mean([e["ess_final"] for e in es]):.1f} |')
            L.append('')

    edges = []
    for c in (1, 3):
        z = next(v for kk, v in g.items() if kk[0] == c and kk[1] == 'zero')
        L += [f'## 类 {c} 的下游', '', f'目标分布：准确率 {100 * mean(z, "target_acc"):.1f}%，E[log p] {mean(z, "target_log_r"):.2f}。'
              f'不引导：FID→π* {mean(z, "fid_target"):.1f}。', '']
        for m, title in (('fid_target', 'FID→π*'), ('heldout_acc', '准确率（%）'), ('log_r_dev', 'log p 偏差')):
            scales = sorted({kk[4] for kk in g if kk[0] == c and kk[2] in NEW_POOLS})
            L += [f'### 类 {c}：本批的{title}', '', '| N | 池 | 配置 | ' + ' | '.join(f's={s:g}' for s in scales) + ' |',
                  '|---|---|---|' + '---|' * len(scales)]
            for n in SIZES:
                for pool in NEW_POOLS:
                    for cfg in CFGS:
                        if cfg == 'k75pb' and not pool.startswith('smc'):
                            continue
                        L.append(f'| {n} | {POOL_NAME[pool]} | {CFG_NAME[cfg]} | ' +
                                 ' | '.join(cell(g.get((c, cfg, pool, n, s)), m) for s in scales) + ' |')
            L.append('')
        L += [f'### 类 {c}：各配置在自身最优 s 处', '',
              '| N | 池 | 配置 | 最优 s | FID→π* | 准确率（%） | log p 偏差 | LPIPS |', '|---|---|---|---|---|---|---|---|']
        for n in SIZES:
            s, rs = best(c, 'A–b', '-', n)
            L.append(f'| {n} | — | A–b | {s:g} | {cell(rs, "fid_target")} | {cell(rs, "heldout_acc")} | {cell(rs, "log_r_dev")} | {mean(rs, "lpips_div"):.3f} |')
            for pool in pools_all:
                for cfg in CFGS:
                    s, rs = best(c, cfg, pool, n)
                    if s is None:
                        continue
                    L.append(f'| {n} | {POOL_NAME[pool]} | {CFG_NAME[cfg]} | {s:g} | {cell(rs, "fid_target")} | {cell(rs, "heldout_acc")} | '
                             f'{cell(rs, "log_r_dev")} | {mean(rs, "lpips_div"):.3f} |')
                    if pool in NEW_POOLS:
                        own = sorted(kk[4] for kk in g if kk[:4] == (c, cfg, pool, n))
                        if s in (own[0], own[-1]):
                            edges.append(f'{c}:{cfg}:{pool}:{n}:{s:g}')
        L += ['', '本批最优 s 落在网格端点（类:配置:池:N:s）：' + ('，'.join(e for e in edges if e.startswith(f'{c}:')) or '无') + '。', '']
        L += [f'### 类 {c}：FID→π\\* 的逐次建池差（各自最优 s）', '', '负值表示前者更接近 π*_0；* 表示三次同号且 |均值| > SD。', '',
              '| N | 比较 | 前者最优 s | 后者最优 s | r=0 | r=1 | r=2 | 均值 |', '|---|---|---|---|---|---|---|---|']
        comps = []
        for cfg in ('bc', 'k75', 'cat', 'bar', 'k75pa'):
            for sp in ('smc1', 'smcA'):
                comps += [((cfg, sp), (cfg, 'old')), ((cfg, sp), (cfg, 'new'))]
        for sp in ('smc1', 'smcA'):
            comps += [(('k75pb', sp), ('k75pa', 'old')), (('k75pb', sp), ('k75pa', 'new'))]
        for cfg in CFGS:
            comps += [((cfg, 'smc1'), ('k75pa' if cfg == 'k75pb' else cfg, 'ctl1')),
                      ((cfg, 'smcA'), ('k75pa' if cfg == 'k75pb' else cfg, 'ctlA'))]
        for pool in pools_all:
            comps += [(('bar', pool), ('cat', pool)), (('bc', pool), ('A–b', '-')), (('k75pa', pool), ('k75', pool))]
        for sp in ('smc1', 'smcA'):
            comps += [(('k75pb', sp), ('k75', sp)), (('k75pb', sp), ('k75pa', sp)), (('bar', sp), ('k75', sp))]
        for (ca, pa), (cb, pb) in comps:
            for n in SIZES:
                sa, a = best(c, ca, pa, n)
                sb, b = best(c, cb, pb, n)
                if a is None or b is None:
                    continue
                nm = lambda cf, po: ('A–b' if cf == 'A–b' else f'{CFG_NAME[cf]}（{POOL_NAME[po]}）')
                d = [a[r]['fid_target'] - b[r]['fid_target'] for r in (0, 1, 2)]
                L.append(f'| {n} | {nm(ca, pa)} − {nm(cb, pb)} | {sa:g} | {sb:g} | {fmt(d)} |')
        L.append('')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'summary.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))
    print('ENDPOINTS', ','.join(edges))


if __name__ == '__main__':
    main()
