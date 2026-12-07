"""Tables and figures of the ranking upper bound (lavr_run.py --plan lavr_oracle units), with base, defplug0.3, the
particle-count curve (base, kp2, kp4, kp8, kp12) and la-reuse_L10n4 of smc-lookahead-vr at seeds 0-2.

Paired ratios: per (group, K), log ratio of the pi*_0 KID (or CMMD) of a config to its reference at the same class
and seed, mean over classes and seeds, exponentiated; 'better' counts the pairs with a ratio below 1; t is the paired
t statistic of the log ratios. Verdict against a reference (实验计划 §4 rule on seed means): per class, better or worse
when the means differ by more than 2 sqrt((sd_a^2 + sd_b^2) / n); effective when, on KID or on CMMD, one class is
better and the other not worse; worse in the mirror case; otherwise tie.
Event diagnostics of the oracle units, run-weighted per t bin: Spearman of H with psi_s, split-half Spearman of H,
total variation between the selection probabilities and the weights, and the share of events.
A unit present in both run dirs (the reproduction unit) is compared metric by metric and taken from the earlier one.
Usage: python oracle_summary.py --vr-root <smc-lookahead-vr run dir> --root <run dir> --out <dir>
"""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

GROUP = {'fk': 'FK-SMC', 'das': 'FK + DAS'}
REPRO = 's1_fk_c1_K16_base_s0'
ORC = 'la-stay_L49n16'
ORCD = 'def0.3-stay_L49n16'
LABEL = {'base': 'baseline', 'defplug0.3': 'defplug0.3', ORC: 'oracle', ORCD: 'oracle + def0.3',
         'la-reuse_L10n4': 'LA-reuse (10,4)', 'kp12': 'kp12'}
CURVE = (('base', 1), ('kp2', 2), ('kp4', 4), ('kp8', 8), ('kp12', 12))
COMPARE = (('defplug0.3', 'base'), (ORC, 'base'), (ORCD, 'base'), (ORC, 'defplug0.3'), (ORCD, 'defplug0.3'),
           (ORCD, ORC), ('la-reuse_L10n4', 'base'))
T_BINS = ((49, 40), (39, 30), (29, 20), (19, 10), (9, 2))
KEYS = ('kid_pi', 'cmmd_pi')


def stats(v):
    v = [x for x in v if x is not None]
    if not v:
        return None
    m = sum(v) / len(v)
    sd = math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1)) if len(v) > 1 else 0.0
    return m, sd, len(v)


def load(root, stages):
    out = {}
    for p in (Path(root) / 'units').glob('*.json'):
        r = json.loads(p.read_text())
        if r['unit']['stage'] in stages:
            out[r['unit']['name']] = r
    return out


def side(a, b):
    thr = 2 * math.sqrt((a[1] ** 2 + b[1] ** 2) / min(a[2], b[2]))
    return -1 if a[0] < b[0] - thr else (1 if a[0] > b[0] + thr else 0)


def verdict(sides):
    eff = any(any(v == -1 for v in d.values()) and all(v <= 0 for v in d.values()) for d in sides.values())
    worse = any(any(v == 1 for v in d.values()) and all(v >= 0 for v in d.values()) for d in sides.values())
    return '有效' if eff else ('更差' if worse else '持平')


def paired(cell, g, K, a, b, key):
    lr = []
    for c in (1, 3):
        A, B = cell.get((g, K, c, a), {}), cell.get((g, K, c, b), {})
        for s in sorted(set(A) & set(B)):
            x, y = A[s]['metrics'][key], B[s]['metrics'][key]
            if x > 0 and y > 0:
                lr.append(math.log(x / y))
    if not lr:
        return None
    m = sum(lr) / len(lr)
    sd = math.sqrt(sum((x - m) ** 2 for x in lr) / (len(lr) - 1)) if len(lr) > 1 else 0.0
    t = m / (sd / math.sqrt(len(lr))) if sd > 0 else float('nan')
    return math.exp(m), sum(x < 0 for x in lr), len(lr), t


def cell_stats(cell, g, K, c, cfg, key, seeds=None):
    rs = cell.get((g, K, c, cfg), {})
    return stats([r['metrics'][key] for s, r in rs.items() if seeds is None or s in seeds])


def nfe(cell, g, K, c, cfg, seeds=None):
    rs = [r for s, r in cell.get((g, K, c, cfg), {}).items() if seeds is None or s in seeds]
    return sum(r['nfe_per_run_ratio_base'] for r in rs) / len(rs) if rs else None


def fmt_p(p):
    return '—' if p is None else f'{p[0]:.2f}（{p[1]}/{p[2]}，$t={p[3]:.1f}$）'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--vr-root', required=True)
    ap.add_argument('--root', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    out = Path(args.out)
    (out / 'figs').mkdir(parents=True, exist_ok=True)
    vr = load(args.vr_root, (1, 2))
    new = load(args.root, (1,))
    lines = ['# 排序上界的端到端检验：结果汇总', '']
    repro = []
    for name in sorted(set(vr) & set(new)):
        a, b = vr[name], new[name]
        checks = {k: a[k] == b[k] for k in ('metrics', 'metrics_rr', 'nfe_total', 'n_resample_mean', 'ess_final_runs',
                                            'n_fam_runs')}
        repro.append(f'{name}：' + '，'.join(f'{k} {"一致" if v else "不一致"}' for k, v in checks.items()))
    if REPRO not in new:
        repro.append(f'{REPRO} 不在本批结果中')
    keep = {**{k: v for k, v in new.items()}, **{k: v for k, v in vr.items()
                                                 if v['unit']['cfg'] in ('base', 'defplug0.3', 'kp2', 'kp4', 'kp8',
                                                                         'kp12', 'la-reuse_L10n4')}}
    cell = defaultdict(dict)
    for r in keep.values():
        u = r['unit']
        cell[(u['group'], u['K'], u['cls'], u['cfg'])][u['seed']] = r
    commits = sorted({r['commit'][:7] for r in new.values()})
    gpu_s = sum(r['seconds_sample'] + r['seconds_eval'] for r in new.values())
    lines += [f'本批单元 {len(new)}（commit {", ".join(commits)}），采样 + 评测 {gpu_s / 3600:.2f} 卡时（不含载入与等待）；'
              f'引用 smc-lookahead-vr 的单元 {len(keep) - len(new)}。', '']
    lines += ['复现检查：' + ('；'.join(repro) if repro else '无重叠单元'), '']
    csv = ['group,K,cls,cfg,seed,source,nfe_ratio,kid_pi,cmmd_pi,fid_real_rr,distinct,nfam40,ess_frac,n_res,'
           'rho_h_psi,rho_halves,tv_sel,seconds_sample']
    for (g, K, c, cfg), rs in sorted(cell.items()):
        for s, r in sorted(rs.items()):
            mv = r['moves']
            csv.append(','.join(str(v) for v in (
                g, K, c, cfg, s, 'new' if r['unit']['name'] in new and r is new.get(r['unit']['name']) else 'vr',
                round(r['nfe_per_run_ratio_base'], 4), r['metrics']['kid_pi'], r['metrics']['cmmd_pi'],
                r['metrics_rr']['fid_real'], r['metrics']['distinct'], r['n_fam_mean'].get('40'),
                r['ess_final_frac_mean'], r['n_resample_mean'], mv.get('rho_h_psi'), mv.get('rho_halves'),
                mv.get('tv_sel'), round(r['seconds_sample'], 1))))
    (out / 'units.csv').write_text('\n'.join(csv) + '\n')

    lines += ['## 配对比值（两类 × seed，几何平均；括号内为更好的对数 / 对数与配对 $t$）', '',
              '| 组 | $K$ | 比较 | KID 比值 | CMMD 比值 |', '|---|---|---|---|---|']
    for g in GROUP:
        for K in (16, 64):
            for a, b in COMPARE:
                pk, pc = paired(cell, g, K, a, b, 'kid_pi'), paired(cell, g, K, a, b, 'cmmd_pi')
                if pk is None:
                    continue
                lines.append(f'| {GROUP[g]} | {K} | {LABEL[a]} / {LABEL[b]} | {fmt_p(pk)} | {fmt_p(pc)} |')
    lines += ['', '## 判定（seed 均值，排序规则）', '',
              '| 组 | $K$ | 比较 | KID 两类 | CMMD 两类 | 判定 |', '|---|---|---|---|---|---|']
    sym = {-1: '优', 0: '平', 1: '劣'}
    for g in GROUP:
        for K in (16, 64):
            for a, b in COMPARE[:6]:
                sides = {}
                for key in KEYS:
                    for c in (1, 3):
                        common = set(cell.get((g, K, c, a), {})) & set(cell.get((g, K, c, b), {}))
                        sa = cell_stats(cell, g, K, c, a, key, seeds=common)
                        sb = cell_stats(cell, g, K, c, b, key, seeds=common)
                        if sa and sb:
                            sides.setdefault(key, {})[c] = side(sa, sb)
                if not sides:
                    continue
                lines.append(f"| {GROUP[g]} | {K} | {LABEL[a]} / {LABEL[b]} | "
                             f"{'/'.join(sym[sides.get('kid_pi', {}).get(c, 0)] for c in (1, 3))} | "
                             f"{'/'.join(sym[sides.get('cmmd_pi', {}).get(c, 0)] for c in (1, 3))} | {verdict(sides)} |")
    ctx = sorted({s for (g, K, c, cfg), rs in cell.items() if cfg == ORC for s in rs}) or [0, 1, 2]
    lines += ['', f'## 相对加粒子曲线（seed {", ".join(map(str, ctx))} 的均值；kp12 为曲线的最大点）', '',
              '| 组 | $K$ | 类 | 配置 | NFE 倍数 | KID | KID / kp12 | CMMD | CMMD / kp12 |', '|---|---|---|---|---|---|---|---|---|']
    for g in GROUP:
        for K in (16, 64):
            for c in (1, 3):
                for cfg in ('base', 'kp2', 'kp4', 'kp8', 'kp12', 'defplug0.3', 'la-reuse_L10n4', ORC, ORCD):
                    sk = cell_stats(cell, g, K, c, cfg, 'kid_pi', seeds=ctx)
                    if sk is None:
                        continue
                    sc = cell_stats(cell, g, K, c, cfg, 'cmmd_pi', seeds=ctx)
                    k12 = cell_stats(cell, g, K, c, 'kp12', 'kid_pi', seeds=ctx)
                    c12 = cell_stats(cell, g, K, c, 'kp12', 'cmmd_pi', seeds=ctx)
                    lines.append(f'| {GROUP[g]} | {K} | {c} | {LABEL.get(cfg, cfg)} | {nfe(cell, g, K, c, cfg, ctx):.2f} | '
                                 f'{sk[0]:.2f} ± {sk[1]:.2f} | {sk[0] / k12[0]:.2f} | {sc[0]:.4f} ± {sc[1]:.4f} | '
                                 f'{sc[0] / c12[0]:.2f} |')
    lines += ['', '## 次要指标（全部 seed，均值 ± seed 间标准差）', '',
              '| 组 | $K$ | 类 | 配置 | seed 数 | NFE 倍数 | KID | CMMD | FID（再 resampling） | 不重复样本 | $N_{\\rm fam}(40)$ | 终点 ESS/$K$ | 事件数/运行 |',
              '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for g in GROUP:
        for K in (16, 64):
            for c in (1, 3):
                for cfg in ('base', 'defplug0.3', ORC, ORCD):
                    rs = list(cell.get((g, K, c, cfg), {}).values())
                    if not rs:
                        continue

                    def f(v, dg):
                        s = stats(v)
                        return f'{s[0]:.{dg}f} ± {s[1]:.{dg}f}'
                    lines.append(
                        f"| {GROUP[g]} | {K} | {c} | {LABEL[cfg]} | {len(rs)} | {nfe(cell, g, K, c, cfg):.1f} | "
                        f"{f([r['metrics']['kid_pi'] for r in rs], 2)} | {f([r['metrics']['cmmd_pi'] for r in rs], 4)} | "
                        f"{f([r['metrics_rr']['fid_real'] for r in rs], 1)} | {f([r['metrics']['distinct'] for r in rs], 0)} | "
                        f"{f([r['n_fam_mean'].get('40') for r in rs], 1)} | {f([r['ess_final_frac_mean'] for r in rs], 2)} | "
                        f"{f([r['n_resample_mean'] for r in rs], 1)} |")
    # event diagnostics by t bin
    lines += ['', '## 事件上的排序诊断（run 加权；份额为该段事件占全部事件的比例）', '',
              '| 组 | 配置 | 类 | $t$ 段 | 事件份额 | Spearman($\\widehat H,\\psi_s$) | 两半 Spearman | TV(选择, $W$) |',
              '|---|---|---|---|---|---|---|---|']
    diag = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
    for r in new.values():
        u = r['unit']
        if u['cfg'] not in (ORC, ORCD):
            continue
        n_st = 50
        for e in r['events']:
            t = n_st - e['state']
            b = next((i for i, (hi, lo) in enumerate(T_BINS) if lo <= t <= hi), None)
            if b is None:
                continue
            d = diag[(u['group'], u['cfg'], u['cls'])][b]
            d['runs'] += e['runs']
            for k in ('rho_h_psi', 'rho_halves', 'tv_sel'):
                if k in e:
                    w = e.get(k + '_runs', e['runs'])
                    d[k] += e[k] * w
                    d[k + '_w'] += w
    for (g, cfg, c), bins in sorted(diag.items()):
        tot = sum(d['runs'] for d in bins.values())
        for b, (hi, lo) in enumerate(T_BINS):
            d = bins.get(b)
            if not d or d['runs'] == 0:
                continue
            vals = [(f"{d[k] / d[k + '_w']:.2f}" if d[k + '_w'] else '—') for k in ('rho_h_psi', 'rho_halves', 'tv_sel')]
            lines.append(f"| {GROUP[g]} | {LABEL[cfg]} | {c} | {hi}–{lo} | {d['runs'] / tot:.2f} | " + ' | '.join(vals) + ' |')
    # figures
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, g in zip(axs, GROUP):
        for (gg, cfg, c), bins in sorted(diag.items()):
            if gg != g or cfg != ORC:
                continue
            for k, ls in (('rho_h_psi', '-'), ('rho_halves', '--')):
                xs = [(T_BINS[b][0] + T_BINS[b][1]) / 2 for b in sorted(bins) if bins[b][k + '_w']]
                ys = [bins[b][k] / bins[b][k + '_w'] for b in sorted(bins) if bins[b][k + '_w']]
                ax.plot(xs, ys, ls, marker='o', label=f'class {c}: ' + ('rho(H, psi)' if k == 'rho_h_psi' else 'rho(H halves)'))
        ax.set_xlabel('t at the event')
        ax.invert_xaxis()
        ax.set_title(GROUP[g])
        ax.axhline(0, color='gray', lw=0.5)
    axs[0].set_ylabel('Spearman')
    axs[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / 'figs' / 'rank_diag.png', dpi=110)
    plt.close(fig)
    fig, axs = plt.subplots(2, 4, figsize=(16, 7))
    for col, (g, K) in enumerate([(g, K) for g in GROUP for K in (16, 64)]):
        for row, c in enumerate((1, 3)):
            ax = axs[row, col]
            pts = [(nfe(cell, g, K, c, cfg, ctx), cell_stats(cell, g, K, c, cfg, 'kid_pi', seeds=ctx)[0]) for cfg, _ in CURVE
                   if cell.get((g, K, c, cfg))]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], 'o-', color='k', label='particles x m')
            for cfg, mk in (('defplug0.3', 's'), ('la-reuse_L10n4', '^'), (ORC, 'D'), (ORCD, 'P')):
                if cell.get((g, K, c, cfg)):
                    ax.plot([nfe(cell, g, K, c, cfg, ctx)], [cell_stats(cell, g, K, c, cfg, 'kid_pi', seeds=ctx)[0]], mk,
                            label=LABEL[cfg])
            ax.set_xscale('log')
            ax.set_yscale('log')
            ax.set_title(f'{GROUP[g]} K={K} class {c}', fontsize=9)
            ax.set_xlabel('NFE / baseline')
            ax.set_ylabel(f'KID to pi* x1e3 (seeds {ctx[0]}-{ctx[-1]})')
    axs[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / 'figs' / 'kid_vs_nfe.png', dpi=110)
    plt.close(fig)
    (out / 'summary.md').write_text('\n'.join(lines) + '\n')
    print(f'wrote {out / "summary.md"} ({len(new)} new units, {len(keep)} kept)')


if __name__ == '__main__':
    main()
