"""Markdown tables from the diag_source.py outputs (ess.json and residual JSON files); means over the 3 replicates.

The residual pass flag is recomputed with the ESS gate over the measures that enter Delta (the variant and its
substitute, both halves, K and K R rows); the reference P alone enters only the total residual. The JSON flag
also includes P.
Usage: python diag_summary.py --ess ess.json --residual residual_*.json > tables.md
"""
import argparse
import json
import statistics as st

STEP_ORDER = ['fwd9', 'traj16', 'traj19', 'fwd19', 'traj22', 'traj26', 'traj30', 'traj36', 'fwd39']
POOL = {'old': '旧', 'new': '新'}


def f(v, nd=1):
    return f'{v:.{nd}f}'


def ess_tables(res):
    rows = [v for k, v in res.items() if k != 'meta']
    groups = {}
    for v in rows:
        groups.setdefault((v['class'], v['pool'], v['pool_n']), []).append(v)
    out = ['### (a) tilt 池上的来源权重 ESS', '',
           '| 类 | 池 | $N$ | $\\widehat\\eta$ | ESS$(R^{-\\widehat\\eta})$ | /N | ESS$(R^{1-\\widehat\\eta})$ |',
           '| --- | --- | --- | --- | --- | --- | --- |']
    for (c, p, n), vs in sorted(groups.items()):
        e = [v['tilt_ess_src'] for v in vs]
        out.append(f"| {c} | {POOL[p]} | {n} | {f(st.mean(v['eta'] for v in vs), 3)} | {f(st.mean(e), 0)} "
                   f"({f(min(e), 0)}–{f(max(e), 0)}) | {f(st.mean(e) / n, 3)} | {f(st.mean(v['tilt_ess_src_star'] for v in vs), 0)} |")
    out += ['', '### (a) 各噪声档的查询权重（ESS 为 512 个查询上的中位数，再对 3 次建池取均值）', '',
            '`traj` 为留出轨迹的测试半（奇数下标）前 512 条，`fwd` 为 base_s201_shard4 的 512 个终点前向加噪。'
            'tilt 池列：K、$KR^{-\\hat\\eta}$、$KR^{1-\\hat\\eta}$ 的 ESS，两套权重最大权重同一原子的比例，'
            '及同一原子且两者最大权重都 ≥0.9 的比例；A–b 列：同一 $N$ 的 base 子集上 K、KR 的 ESS 与同一原子比例。', '',
            '| 类 | 池 | $N$ | 档 | $\\bar\\alpha_t$ | K | $KR^{-\\hat\\eta}$ | $KR^{1-\\hat\\eta}$ | 同原子 | 同原子且≥0.9 | A–b K | A–b KR | A–b 同原子 |',
            '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for (c, p, n), vs in sorted(groups.items()):
        for s in STEP_ORDER:
            m = lambda get: st.mean(get(v) for v in vs)
            out.append(f"| {c} | {POOL[p]} | {n} | {s} | {f(vs[0]['steps'][s]['abar'], 3)} | "
                       f"{f(m(lambda v: v['steps'][s]['k']['ess0_med']))} | {f(m(lambda v: v['steps'][s]['src']['ess0_med']))} | "
                       f"{f(m(lambda v: v['steps'][s]['src']['ess1_med']))} | {f(m(lambda v: v['steps'][s]['src']['same_atom']), 2)} | "
                       f"{f(m(lambda v: v['steps'][s]['src']['same_atom_09']), 2)} | {f(m(lambda v: v['base_steps'][s]['ess0_med']))} | "
                       f"{f(m(lambda v: v['base_steps'][s]['ess1_med']))} | {f(m(lambda v: v['base_steps'][s]['same_atom']), 2)} |")
    return out


ESS_MIN, SIGNAL_MIN, BINS = 10.0, 0.1, (8, 16)


def delta_ess(step, var, nb):
    return min(min(step['ess_med'][f'{j}_{k}']) for j in 'AB' for k in (var, f'{var}R{nb}'))


def passes(step, var, nb):
    b = step[var][f'bins{nb}']
    return delta_ess(step, var, nb) >= ESS_MIN and b['S'] >= 2 * b['N_split'] and b['signal_over_unit'] >= SIGNAL_MIN


def residual_tables(res):
    out = ['### (b) 给定 reward 后的残差（$N=10^4$）', '',
           '每格为 8 箱 / 16 箱。S/N 为 $S/N_{\\rm split}$，信号为 $\\sqrt{(S^2-N_{\\rm split}^2)_+}$ 除以同一查询上幂族梯度的 RMS，'
           'ESS 为进入 $\\Delta$ 的测度（该变体与其替代池，两半）K 行与 KR 行 ESS 中位数的最小值，cos 为 $\\Delta_A$ 与 $\\Delta_B$ 的查询平均内积除以各自均方根之积。'
           'null 为 base 池按 $R^{\\hat\\eta}$ 加权的对照（给定 $R$ 后恰为幂族）。', '',
           '| 类 | 池 | 建池 | 步 | 变体 | $\\hat\\eta$（冻结/全池） | S/N | 信号/单位 | cos | ESS | 通过 | null S/N | null 信号/单位 | 总残差/单位 |',
           '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    groups = {}
    for k, v in sorted(res.items()):
        if k in ('verdict', 'meta'):
            continue
        groups.setdefault((v['class'], v['pool']), []).append(v)
        for step in ('19', '16'):
            for var in ('mix', 'B'):
                sd = v['tilt']['steps'][step]
                t, n = sd[var], v['null']['steps'][step][var]
                b = lambda d, key, nd=2: '/'.join(f(d[f'bins{nb}'][key], nd) for nb in BINS)
                out.append(f"| {v['class']} | {POOL[v['pool']]} | {v['rep']} | {step} | {var} | "
                           f"{f(v['eta_frozen'], 3)}/{f(v['eta_full'], 3)} | {b(t, 'S_over_N')} | {b(t, 'signal_over_unit', 3)} | "
                           f"{b(t, 'cos_AB')} | {'/'.join(f(delta_ess(sd, var, nb), 1) for nb in BINS)} | "
                           f"{'/'.join('是' if passes(sd, var, nb) else '否' for nb in BINS)} | "
                           f"{b(n, 'S_over_N')} | {b(n, 'signal_over_unit', 3)} | {'/'.join(f(x, 2) for x in t['total_vs_P'])} |")
    verdict = {}
    for (c, pool), vs in sorted(groups.items()):
        for var in ('mix', 'B'):
            for step in ('19', '16'):
                pr = [all(passes(v['tilt']['steps'][step], var, nb) for nb in BINS) for v in vs]
                pn = [all(passes(v['null']['steps'][step], var, nb) for nb in BINS) for v in vs]
                verdict[f'类 {c} {POOL[pool]}池 {var} 第 {step} 步'] = {'per_rep': pr, 'continue': sum(pr) >= 2, 'null_per_rep': pn}
    out += ['', '继续条件（三次建池中至少两次在 8 箱与 16 箱都通过）：', '',
            '| 组 | 各次建池 | 继续 | null 各次建池 |', '| --- | --- | --- | --- |']
    for k, v in sorted(verdict.items()):
        out.append(f"| {k} | {v['per_rep']} | {v['continue']} | {v['null_per_rep']} |")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ess', required=True)
    ap.add_argument('--residual', nargs='+', required=True)
    args = ap.parse_args()
    lines = ess_tables(json.load(open(args.ess))) + ['']
    res = {}
    for p in args.residual:
        d = json.load(open(p))
        res.update({k: v for k, v in d.items() if k not in ('meta', 'verdict')})
        res.setdefault('verdict', {}).update(d['verdict'])
    lines += residual_tables(res)
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
