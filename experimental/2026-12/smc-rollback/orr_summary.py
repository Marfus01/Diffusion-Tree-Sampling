"""Tables and figure of ODE 终点加噪救回的端到端检验 (lavr_run.py --plan orr_plan units), FK + DAS, K = 64, with base and
the particle-count curve (smc-lookahead-vr seeds 0-2, smc-reuse-rescue seeds 3-5) and resc0.5 (smc-reuse-rescue).

Paired ratios, verdicts and the curve interpolation as rr_summary.py. The reproduction unit (orr_plan.REPRO) is compared
field by field with the smc-reuse-rescue unit of the same name, which is the one kept.
Per event-time segment (t in [21, 29], [13, 20], [7, 12], other): run-events per run, the extra NFE per run-event / K
(score passes for score events, pilot passes for rescue events, 0 for plain and skip events; the regenerated blocks of
the rescue replace main-chain steps and are not counted as extra) and the post-selection ESS / K.
Usage: python orr_summary.py --vr-root <smc-lookahead-vr run> --rr-root <smc-reuse-rescue run> --root <run> --out <dir>
"""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

from rr_summary import (CLASSES, CURVE, KEYS, cstats, curve_at, fmt_p, load, nfe, paired, sides_str,  # noqa: E402
                        sides_vs, stats, verdict)

REPRO = 's1_das_c1_K64_resc0.5_s0'
NEW = ('ode-k_m8o8n16', 'ode-k_m4f13n16', 'ode-k_m8o8n16+r0.5', 'ode-a_m8o8n16', 'skip0.5', 'ch-k_N23', 'ch-a_N23')
METHODS = NEW + ('resc0.5',)
LABEL = {'ode-k_m8o8n16': '1 ODE 加噪，被删，(8, t−8, 16)', 'ode-k_m4f13n16': '2 ODE 加噪，被删，(4, 13, 16)',
         'ode-k_m8o8n16+r0.5': '3 配置 1 + 0.5 档 pilot', 'ode-a_m8o8n16': '4 ODE 加噪，全部，(8, t−8, 16)',
         'skip0.5': '5 只跳过 ESS 检查', 'ch-k_N23': '6 一步 children，被删，N=23', 'ch-a_N23': '7 一步 children，全部，N=23',
         'resc0.5': '救回 0.5 档（沿用）', 'base': 'FK + DAS', 'kp2': '2 倍粒子', 'kp4': '4 倍粒子', 'kp8': '8 倍粒子',
         'kp12': '12 倍粒子'}
SHORT = {'ode-k_m8o8n16': '1', 'ode-k_m4f13n16': '2', 'ode-k_m8o8n16+r0.5': '3', 'ode-a_m8o8n16': '4',
         'skip0.5': '5', 'ch-k_N23': '6', 'ch-a_N23': '7', 'resc0.5': '0.5 档', 'base': 'FK + DAS', 'kp2': 'kp2'}
PAIRS = (('ode-k_m8o8n16', 'ch-k_N23'), ('ode-a_m8o8n16', 'ch-a_N23'), ('ode-a_m8o8n16', 'ode-k_m8o8n16'),
         ('ch-a_N23', 'ch-k_N23'), ('ode-k_m4f13n16', 'ode-k_m8o8n16'), ('ode-k_m8o8n16+r0.5', 'ode-k_m8o8n16'),
         ('ode-k_m8o8n16+r0.5', 'resc0.5'), ('resc0.5', 'skip0.5'), ('skip0.5', 'base'))
SEGS = (('[21,29]', 21, 29), ('[13,20]', 13, 20), ('[7,12]', 7, 12), ('其他', None, None))
FIELDS = ('metrics', 'metrics_rr', 'nfe_total', 'n_resample_mean', 'ess_final_runs', 'n_fam_runs', 'events')


def seg_of(t):
    for name, lo, hi in SEGS[:-1]:
        if lo <= t <= hi:
            return name
    return '其他'


def extra_nfe(e):
    if e.get('score'):
        return e['nfe_score']
    return e.get('nfe_pilots', 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--vr-root', required=True)
    ap.add_argument('--rr-root', required=True)
    ap.add_argument('--root', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    out = Path(args.out)
    (out / 'figs').mkdir(parents=True, exist_ok=True)
    vr = load(args.vr_root, lambda u: u['group'] == 'das' and u['K'] == 64 and u['cfg'] in CURVE)
    rr = load(args.rr_root, lambda u: u['cfg'] in CURVE + ('resc0.5',))
    new = load(args.root, lambda u: True)
    repro = []
    if REPRO in new and REPRO in rr:
        a, b = rr[REPRO], new[REPRO]
        diff = [k for k in FIELDS if a[k] != b[k]]
        repro.append(f'{REPRO}：' + ('全部字段逐位一致（' + '、'.join(FIELDS) + '）' if not diff
                                     else '不一致的字段：' + '、'.join(diff)))
    else:
        repro.append(f'{REPRO} 缺失')
    keep = {**new, **rr, **vr}
    cell = defaultdict(dict)
    for r in keep.values():
        u = r['unit']
        cell[(u['cls'], u['cfg'])][u['seed']] = r
    commits = sorted({r['commit'][:7] for r in new.values()})
    gpu_s = sum(r['seconds_sample'] + r['seconds_eval'] for r in new.values())
    lines = ['# ODE 终点加噪救回的端到端检验：结果汇总', '',
             f'本批单元 {len(new)}（commit {", ".join(commits)}），采样 + 评测 {gpu_s / 3600:.2f} 卡时（不含载入与等待）。', '',
             '复现检查：' + '；'.join(repro), '']
    allc = CURVE + METHODS
    seeds = {cfg: sorted({s for c in CLASSES for s in cell.get((c, cfg), {})}) for cfg in allc}
    lines += ['seed：' + '，'.join(f'{cfg} {seeds[cfg]}' for cfg in allc if seeds[cfg]), '']

    csv = ['cls,cfg,seed,nfe_ratio,kid_pi,cmmd_pi,fid_real,fid_real_rr,distinct,distinct_rr,nfam40,nfam5,ess_frac,'
           'n_res,seconds_sample,commit']
    for (c, cfg), rs in sorted(cell.items()):
        for s, r in sorted(rs.items()):
            csv.append(','.join(str(v) for v in (
                c, cfg, s, round(r['nfe_per_run_ratio_base'], 4), r['metrics']['kid_pi'], r['metrics']['cmmd_pi'],
                r['metrics']['fid_real'], r['metrics_rr']['fid_real'], r['metrics']['distinct'],
                r['metrics_rr']['distinct'], r['n_fam_mean'].get('40'), r['n_fam_mean'].get('5'),
                r['ess_final_frac_mean'], r['n_resample_mean'], round(r['seconds_sample'], 1), r['commit'][:7])))
    (out / 'units.csv').write_text('\n'.join(csv) + '\n')

    lines += ['## 主表：对 FK + DAS 的配对比值与判定', '',
              '配对比值为两类 × seed 的几何平均，括号内为更好的对数 / 对数与配对 $t$。判定列为 KID 两类 | CMMD 两类（类 1/类 3）。'
              '最后两列为与成本匹配的另一估值的配对比值（1 对 6、4 对 7）。', '',
              '| 配置 | NFE 倍数（类 1 / 类 3） | KID 比值 | CMMD 比值 | 对 FK + DAS：KID | CMMD | 判定 | '
              '对同 NFE 加粒子：KID | CMMD | 判定 | 配对：KID | 配对：CMMD |', '|---|---|---|---|---|---|---|---|---|---|---|---|']
    mate = {'ode-k_m8o8n16': 'ch-k_N23', 'ode-a_m8o8n16': 'ch-a_N23'}
    for cfg in METHODS + ('kp2',):
        if not any(cell.get((c, cfg)) for c in CLASSES):
            continue
        pk, pc = paired(cell, cfg, 'base', 'kid_pi'), paired(cell, cfg, 'base', 'cmmd_pi')
        sb, sc = sides_vs(cell, cfg, 'base'), (sides_vs(cell, cfg) if cfg in METHODS else {})
        nf = ' / '.join(f'{nfe(cell, c, cfg):.2f}' for c in CLASSES if cell.get((c, cfg)))
        mk = mc = '—'
        if cfg in mate:
            mk = f'{SHORT[cfg]} / {SHORT[mate[cfg]]}：' + fmt_p(paired(cell, cfg, mate[cfg], 'kid_pi'), True)
            mc = fmt_p(paired(cell, cfg, mate[cfg], 'cmmd_pi'), True)
        lines.append(f'| {LABEL[cfg]} | {nf} | {fmt_p(pk, True)} | {fmt_p(pc, True)} | {sides_str(sb)} | {verdict(sb)} | '
                     + (f'{sides_str(sc)} | {verdict(sc)} |' if sc else '— | — | — |') + f' {mk} | {mc} |')
    lines += ['', '## 分类的配对比值（对 FK + DAS）', '', '| 配置 | 类 | KID 比值 | CMMD 比值 |', '|---|---|---|---|']
    for cfg in METHODS:
        for c in CLASSES:
            pk, pc = paired(cell, cfg, 'base', 'kid_pi', (c,)), paired(cell, cfg, 'base', 'cmmd_pi', (c,))
            if pk:
                lines.append(f'| {LABEL[cfg]} | {c} | {fmt_p(pk)} | {fmt_p(pc)} |')
    lines += ['', '## 方法之间', '', '| 比较 | KID 比值 | CMMD 比值 | KID 两类 | CMMD 两类 | 判定 |', '|---|---|---|---|---|---|']
    for a, b in PAIRS:
        pk, pc = paired(cell, a, b, 'kid_pi'), paired(cell, a, b, 'cmmd_pi')
        if pk is None:
            continue
        sd = sides_vs(cell, a, b)
        lines.append(f'| {SHORT[a]} / {SHORT[b]} | {fmt_p(pk, True)} | {fmt_p(pc, True)} | {sides_str(sd)} | {verdict(sd)} |')
        for c in CLASSES:
            pkc, pcc = paired(cell, a, b, 'kid_pi', (c,)), paired(cell, a, b, 'cmmd_pi', (c,))
            lines.append(f'| 　类 {c} | {fmt_p(pkc)} | {fmt_p(pcc)} | | | |')

    lines += ['', '## 均值与相对曲线的位置（均值 ± seed 间标准差；曲线值为同 NFE 的插值）', '',
              '| 类 | 配置 | seed 数 | NFE 倍数 | KID | 曲线 KID | CMMD | 曲线 CMMD |', '|---|---|---|---|---|---|---|---|']
    for c in CLASSES:
        for cfg in CURVE + METHODS:
            sk = cstats(cell, c, cfg, 'kid_pi')
            if sk is None:
                continue
            sc = cstats(cell, c, cfg, 'cmmd_pi')
            x = nfe(cell, c, cfg)
            ck, cc = curve_at(cell, c, 'kid_pi', x), curve_at(cell, c, 'cmmd_pi', x)
            lines.append(f'| {c} | {LABEL[cfg]} | {sk[2]} | {x:.2f} | {sk[0]:.2f} ± {sk[1]:.2f} | {ck[0]:.2f} | '
                         f'{sc[0]:.4f} ± {sc[1]:.4f} | {cc[0]:.4f} |')

    lines += ['', '## 次要指标（均值 ± seed 间标准差）', '',
              '| 类 | 配置 | FID | FID（再 resampling） | 不重复样本 | 不重复（再 resampling） | $N_{\\rm fam}(40)$ | $N_{\\rm fam}(5)$ | 终点 ESS/$K$ | 事件数/运行 |',
              '|---|---|---|---|---|---|---|---|---|---|']

    def f(v, dg):
        s = stats(v)
        return '—' if s is None else f'{s[0]:.{dg}f} ± {s[1]:.{dg}f}'
    for c in CLASSES:
        for cfg in CURVE + METHODS:
            rs = list(cell.get((c, cfg), {}).values())
            if not rs:
                continue
            lines.append(
                f"| {c} | {LABEL[cfg]} | {f([r['metrics']['fid_real'] for r in rs], 1)} | "
                f"{f([r['metrics_rr']['fid_real'] for r in rs], 1)} | {f([r['metrics']['distinct'] for r in rs], 0)} | "
                f"{f([r['metrics_rr']['distinct'] for r in rs], 0)} | {f([r['n_fam_mean'].get('40') for r in rs], 1)} | "
                f"{f([r['n_fam_mean'].get('5') for r in rs], 1)} | {f([r['ess_final_frac_mean'] for r in rs], 2)} | "
                f"{f([r['n_resample_mean'] for r in rs], 2)} |")

    lines += ['', '## 按事件时段的成本与 ESS', '',
              '每格为全部（seed，运行）的均值：事件数 / 运行、每个事件的额外 NFE / $K$、选择后 ESS/$K$。'
              '额外 NFE：score 事件为估值的 U-Net 次数，救回事件为 pilot 次数，普通与跳过事件为 0。', '',
              '| 类 | 配置 | ' + ' | '.join(f'{s[0]}：事件/运行 | NFE/$K$ | ESS/$K$' for s in SEGS) + ' |',
              '|---|---|' + '---|' * (3 * len(SEGS))]
    seg_rows = []
    for c in CLASSES:
        for cfg in ('base',) + METHODS:
            rs = list(cell.get((c, cfg), {}).values())
            if not rs:
                continue
            n_runs = sum(r['unit']['R'] for r in rs)
            acc = {s[0]: [0, 0.0, 0.0] for s in SEGS}
            for r in rs:
                for e in r['events']:
                    a = acc[seg_of(50 - e['state'])]
                    a[0] += e['runs']
                    a[1] += extra_nfe(e) / r['unit']['K']
                    a[2] += e['ess_after_frac'] * e['runs']
            cells = []
            for s in SEGS:
                a = acc[s[0]]
                cells += [f'{a[0] / n_runs:.2f}', f'{a[1] / a[0]:.1f}' if a[0] else '—',
                          f'{a[2] / a[0]:.2f}' if a[0] else '—']
                seg_rows.append((c, cfg, s[0], a[0] / n_runs, a[1] / a[0] if a[0] else None,
                                 a[2] / a[0] if a[0] else None))
            lines.append(f'| {c} | {SHORT.get(cfg, cfg)} | ' + ' | '.join(cells) + ' |')
    (out / 'segments.json').write_text(json.dumps(seg_rows, ensure_ascii=False, indent=0))

    lines += ['', '## score 事件的诊断（全部 seed 的事件合并，按运行事件数加权）', '',
              '| 类 | 配置 | 被删比例 | 打分节点比例 | 选中打分节点的槽位 | 选中 $KW<1$ 节点的槽位 | 被截断 | $\\log\\widehat H-\\log\\psi$ | '
              'Spearman($\\widehat H$, $\\psi$) | TV(选择) | 父节点数 | 选择后 ESS/$K$ |', '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for c in CLASSES:
        for cfg in NEW:
            rs = list(cell.get((c, cfg), {}).values())
            evs = [e for r in rs for e in r['events'] if e.get('score')]
            if not evs:
                continue

            def g(key, dg=2):
                v = [(e[key], e.get(key + '_runs', e['runs'])) for e in evs if key in e]
                return '—' if not v else f'{sum(a * b for a, b in v) / sum(b for _, b in v):.{dg}f}'
            lines.append(f"| {c} | {SHORT[cfg]} | {g('dead_frac')} | {g('scored_frac')} | {g('scored_slots', 1)} | "
                         f"{g('low_slots', 1)} | {g('capped', 1)} | {g('log_h_minus_psi')} | {g('rho_h_psi')} | "
                         f"{g('tv_sel')} | {g('n_parents', 1)} | {g('ess_after_frac')} |")

    fig, axs = plt.subplots(2, 2, figsize=(12, 8))
    marks = dict(zip(METHODS, ('o', 's', '^', 'v', 'P', 'D', 'X', '*')))
    names = {cfg: SHORT[cfg] for cfg in METHODS}
    for col, key in enumerate(KEYS):
        for row, c in enumerate(CLASSES):
            ax = axs[row, col]
            pts = [(nfe(cell, c, cfg), cstats(cell, c, cfg, key)[0]) for cfg in CURVE if cell.get((c, cfg))]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], 'o-', color='k', label='particles x m')
            for cfg in METHODS:
                if cell.get((c, cfg)):
                    s = cstats(cell, c, cfg, key)
                    ax.errorbar([nfe(cell, c, cfg)], [s[0]], yerr=[[s[1] / math.sqrt(s[2])], [s[1] / math.sqrt(s[2])]],
                                fmt=marks[cfg], label=f'config {names[cfg]}' if cfg != 'resc0.5' else 'rescue 0.5',
                                capsize=2)
            ax.set_xscale('log')
            ax.set_yscale('log')
            ax.set_title(f'FK + DAS K=64 class {c}', fontsize=9)
            ax.set_xlabel('NFE / baseline')
            ax.set_ylabel(f"{'KID' if key == 'kid_pi' else 'CMMD'} to pi* x1e3 (mean over seeds, bars 1 se)")
    axs[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / 'figs' / 'metric_vs_nfe.png', dpi=110)
    plt.close(fig)
    (out / 'summary.md').write_text('\n'.join(lines) + '\n')
    print(f'wrote {out / "summary.md"} ({len(new)} new units, {len(keep)} kept)')


if __name__ == '__main__':
    main()
