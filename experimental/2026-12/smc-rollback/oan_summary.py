"""Tables and figure of ODE 终点加噪全节点打分的修正与 bridge 变体 (lavr_run.py --plan oan_plan units), FK + DAS, K = 64.

Paired ratios, verdicts and the curve interpolation as rr_summary.py. The particle-count curve: base and kp2 of this
batch, kp4, kp8 and kp12 of smc-lookahead-vr (seeds 0-2) and smc-reuse-rescue (seeds 3-5); the curve is interpolated
in seed means, so the earlier stream scheme of its points does not enter.
Per event-time segment (t in [21, 29], [13, 20], [7, 12], other), pooled over seeds and runs: run-events per run, extra
NFE per run-event / K (score passes; pilot passes for rescue events; 0 for plain events), post-selection ESS / K, and
for score events the TV of the selection from W, the nodes lowered by the cap and the mean log H - log psi_t^beta_t.
Usage: python oan_summary.py --vr-root <smc-lookahead-vr run> --rr-root <smc-reuse-rescue run> --root <run> --out <dir>
"""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

from rr_summary import CLASSES, KEYS, cstats, curve_at, fmt_p, load, nfe, paired, sides_str, sides_vs, stats, verdict  # noqa: E402,E501

NUM = {'base': '1', 'kp2': '2', 'resc0.5': '3', 'all-fwd': '4', 'all-bridge': '5', 'all-ch23': '6',
       'all-fwd-oldtemp': '7', 'all-fwd-m1': '8', 'all-bridge-m1': '9', 'all-bridge-m1-half-n23': '10',
       'all-mj2n12': '11', 'all-pb1n11': '12'}
LABEL = {'base': 'FK + DAS', 'kp2': '2 倍粒子', 'resc0.5': '救回 0.5 档', 'all-fwd': 'ODE 前向加噪 m=8',
         'all-bridge': 'ODE bridge m=8', 'all-ch23': '一步 children N=23', 'all-fwd-oldtemp': 'ODE 前向加噪 m=8，旧调温',
         'all-fwd-m1': '前向加噪 m=1', 'all-bridge-m1': 'bridge m=1', 'all-bridge-m1-half-n23': 'bridge m=1，s=t/2，n=23',
         'all-mj2n12': '两跳 bridge 到 t/2，n=12', 'all-pb1n11': '1 步 pilot + bridge 到 t/2，n=11',
         'kp4': '4 倍粒子', 'kp8': '8 倍粒子', 'kp12': '12 倍粒子'}
METHODS = ('kp2', 'resc0.5', 'all-fwd', 'all-bridge', 'all-ch23', 'all-fwd-oldtemp', 'all-fwd-m1', 'all-bridge-m1',
           'all-bridge-m1-half-n23', 'all-mj2n12', 'all-pb1n11')
SCORE = METHODS[2:]
ODE = ('all-fwd', 'all-bridge', 'all-fwd-m1', 'all-bridge-m1', 'all-bridge-m1-half-n23', 'all-mj2n12', 'all-pb1n11')
CURVE = ('base', 'kp2', 'kp4', 'kp8', 'kp12')
PAIRS = (('all-bridge', 'all-fwd'), ('all-fwd', 'all-ch23'), ('all-bridge', 'all-ch23'), ('all-fwd', 'all-fwd-oldtemp'),
         ('all-fwd-m1', 'all-fwd'), ('all-bridge-m1', 'all-bridge'), ('all-bridge-m1', 'all-fwd-m1'),
         ('all-fwd-m1', 'all-ch23'), ('all-bridge-m1', 'all-ch23'), ('all-bridge-m1-half-n23', 'all-ch23'),
         ('all-bridge-m1-half-n23', 'all-bridge-m1'), ('all-mj2n12', 'all-bridge-m1-half-n23'), ('all-mj2n12', 'all-ch23'),
         ('all-pb1n11', 'all-bridge-m1-half-n23'), ('all-pb1n11', 'all-mj2n12'), ('all-pb1n11', 'all-ch23'),
         ('resc0.5', 'kp2'))
SEGS = (('[21,29]', 21, 29), ('[13,20]', 13, 20), ('[7,12]', 7, 12), ('其他', None, None))


def lab(cfg):
    return f'{NUM[cfg]} {LABEL[cfg]}' if cfg in NUM else LABEL[cfg]


def seg_of(t):
    for name, lo, hi in SEGS[:-1]:
        if lo <= t <= hi:
            return name
    return '其他'


def main():
    ap = argparse.ArgumentParser()
    for k in ('vr-root', 'rr-root', 'root', 'out'):
        ap.add_argument(f'--{k}', required=True)
    a = ap.parse_args()
    out = Path(a.out)
    (out / 'figs').mkdir(parents=True, exist_ok=True)
    old = ('kp4', 'kp8', 'kp12')
    vr = load(a.vr_root, lambda u: u['group'] == 'das' and u['K'] == 64 and u['cfg'] in old)
    rr = load(a.rr_root, lambda u: u['cfg'] in old)
    new = load(a.root, lambda u: True)
    cell = defaultdict(dict)
    for r in list(vr.values()) + list(rr.values()) + list(new.values()):
        u = r['unit']
        cell[(u['cls'], u['cfg'])][u['seed']] = r
    commits = sorted({r['commit'][:7] for r in new.values()})
    gpu_s = sum(r['seconds_sample'] + r['seconds_eval'] for r in new.values())
    lines = ['# ODE 终点加噪全节点打分的修正与 bridge 变体：结果汇总', '',
             f'本批单元 {len(new)}（commit {", ".join(commits)}），采样 + 评测 {gpu_s / 3600:.2f} 卡时（不含载入与等待）。', '']
    allc = CURVE + METHODS[1:]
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
              '配对比值为两类 × seed 的几何平均，括号内为更好的对数与配对 $t$。判定的两列为 KID 两类 | CMMD 两类（类 1/类 3）。', '',
              '| 配置 | NFE 倍数（类 1 / 类 3） | KID 比值 | CMMD 比值 | 对 FK + DAS：KID | CMMD | 判定 | '
              '对同 NFE 加粒子：KID | CMMD | 判定 |', '|---|---|---|---|---|---|---|---|---|---|']
    ratios = {}
    for cfg in METHODS:
        if not any(cell.get((c, cfg)) for c in CLASSES):
            continue
        pk, pc = paired(cell, cfg, 'base', 'kid_pi'), paired(cell, cfg, 'base', 'cmmd_pi')
        ratios[cfg] = pk
        sb, sc = sides_vs(cell, cfg, 'base'), (sides_vs(cell, cfg) if cfg != 'kp2' else {})
        nf = ' / '.join(f'{nfe(cell, c, cfg):.2f}' for c in CLASSES if cell.get((c, cfg)))
        lines.append(f'| {lab(cfg)} | {nf} | {fmt_p(pk, True)} | {fmt_p(pc, True)} | {sides_str(sb)} | {verdict(sb)} | '
                     + (f'{sides_str(sc)} | {verdict(sc)} |' if sc else '— | — | — |'))
    lines += ['', '## 分类的配对比值（对 FK + DAS）', '', '| 配置 | 类 | KID 比值 | CMMD 比值 |', '|---|---|---|---|']
    for cfg in METHODS:
        for c in CLASSES:
            pk, pc = paired(cell, cfg, 'base', 'kid_pi', (c,)), paired(cell, cfg, 'base', 'cmmd_pi', (c,))
            if pk:
                lines.append(f'| {lab(cfg)} | {c} | {fmt_p(pk)} | {fmt_p(pc)} |')
    odes = [c for c in ODE if ratios.get(c)]
    best = min(odes, key=lambda c: ratios[c][0]) if odes else None
    pairs = PAIRS + (((best, 'resc0.5'),) if best else ())
    lines += ['', '## 方法之间', '', f'最好的 ODE 配置（KID 配对比值最小）：{lab(best) if best else "—"}', '',
              '| 比较 | KID 比值 | CMMD 比值 | KID 两类 | CMMD 两类 | 判定 |', '|---|---|---|---|---|---|']
    for x, y in pairs:
        pk, pc = paired(cell, x, y, 'kid_pi'), paired(cell, x, y, 'cmmd_pi')
        if pk is None:
            continue
        sd = sides_vs(cell, x, y)
        lines.append(f'| {NUM[x]} / {NUM[y]} | {fmt_p(pk, True)} | {fmt_p(pc, True)} | {sides_str(sd)} | {verdict(sd)} |')
        for c in CLASSES:
            lines.append(f"| 　类 {c} | {fmt_p(paired(cell, x, y, 'kid_pi', (c,)))} | "
                         f"{fmt_p(paired(cell, x, y, 'cmmd_pi', (c,)))} | | | |")

    lines += ['', '## 均值与相对曲线的位置（均值 ± seed 间标准差；曲线值为同 NFE 的插值）', '',
              '| 类 | 配置 | seed 数 | NFE 倍数 | KID | 曲线 KID | CMMD | 曲线 CMMD |', '|---|---|---|---|---|---|---|---|']
    for c in CLASSES:
        for cfg in CURVE + METHODS[1:]:
            sk = cstats(cell, c, cfg, 'kid_pi')
            if sk is None:
                continue
            sc = cstats(cell, c, cfg, 'cmmd_pi')
            x = nfe(cell, c, cfg)
            ck, cc = curve_at(cell, c, 'kid_pi', x), curve_at(cell, c, 'cmmd_pi', x)
            lines.append(f'| {c} | {lab(cfg)} | {sk[2]} | {x:.2f} | {sk[0]:.2f} ± {sk[1]:.2f} | {ck[0]:.2f} | '
                         f'{sc[0]:.4f} ± {sc[1]:.4f} | {cc[0]:.4f} |')

    lines += ['', '## 次要指标（均值 ± seed 间标准差）', '',
              '| 类 | 配置 | FID | FID（再 resampling） | 不重复样本 | 不重复（再 resampling） | $N_{\\rm fam}(40)$ | $N_{\\rm fam}(5)$ | 终点 ESS/$K$ | 事件数/运行 |',
              '|---|---|---|---|---|---|---|---|---|---|']

    def f(v, dg):
        s = stats(v)
        return '—' if s is None else f'{s[0]:.{dg}f} ± {s[1]:.{dg}f}'
    for c in CLASSES:
        for cfg in ('base',) + METHODS:
            rs = list(cell.get((c, cfg), {}).values())
            if not rs:
                continue
            lines.append(
                f"| {c} | {lab(cfg)} | {f([r['metrics']['fid_real'] for r in rs], 1)} | "
                f"{f([r['metrics_rr']['fid_real'] for r in rs], 1)} | {f([r['metrics']['distinct'] for r in rs], 0)} | "
                f"{f([r['metrics_rr']['distinct'] for r in rs], 0)} | {f([r['n_fam_mean'].get('40') for r in rs], 1)} | "
                f"{f([r['n_fam_mean'].get('5') for r in rs], 1)} | {f([r['ess_final_frac_mean'] for r in rs], 2)} | "
                f"{f([r['n_resample_mean'] for r in rs], 2)} |")

    lines += ['', '## 按事件时段的成本、ESS 与选择', '',
              '每格为全部（seed，运行）的合并：事件数 / 运行、每个事件的额外 NFE / $K$、选择后 ESS/$K$、选择相对 $W$ 的 TV、'
              '每个事件被份额上限降低的节点数、$\\log\\widehat H-\\log\\psi_t^{\\beta_t}$ 的均值（后三项只对打分事件）。', '',
              '| 类 | 配置 | 时段 | 事件/运行 | NFE/$K$ | ESS/$K$ | TV | 截断 | $\\log\\widehat H-\\log$ plug-in |',
              '|---|---|---|---|---|---|---|---|---|']
    seg_rows = []
    for c in CLASSES:
        for cfg in ('base',) + METHODS:
            rs = list(cell.get((c, cfg), {}).values())
            if not rs:
                continue
            n_runs = sum(r['unit']['R'] for r in rs)
            acc = {s[0]: defaultdict(float) for s in SEGS}
            for r in rs:
                for e in r['events']:
                    d = acc[seg_of(50 - e['state'])]
                    q = e['runs']
                    d['ev'] += q
                    d['nfe'] += e.get('nfe_score', e.get('nfe_pilots', 0)) / r['unit']['K']
                    d['ess'] += e['ess_after_frac'] * q
                    if e.get('score') or 'nfe_pilots' in e:
                        d['sev'] += q
                        d['tv'] += e['tv_sel'] * q
                        d['cap'] += e.get('capped', 0.0) * q
                    if e.get('score'):
                        d['lh'] += e['log_h_minus_psi'] * q
            for s in SEGS:
                d = acc[s[0]]
                if not d['ev']:
                    continue
                row = {'cls': c, 'cfg': cfg, 'seg': s[0], 'ev_per_run': d['ev'] / n_runs, 'nfe_per_ev_K': d['nfe'] / d['ev'],
                       'ess_after': d['ess'] / d['ev'], 'tv': d['tv'] / d['sev'] if d['sev'] else None,
                       'capped': d['cap'] / d['sev'] if d['sev'] else None,
                       'log_h_minus_psi': d['lh'] / d['sev'] if d['sev'] and cfg in SCORE else None}
                seg_rows.append(row)
                g = (lambda v, dg=2: '—' if v is None else f'{v:.{dg}f}')
                lines.append(f"| {c} | {NUM.get(cfg, cfg)} | {s[0]} | {row['ev_per_run']:.2f} | {g(row['nfe_per_ev_K'], 1)} | "
                             f"{g(row['ess_after'])} | {g(row['tv'])} | {g(row['capped'], 1)} | {g(row['log_h_minus_psi'])} |")
    (out / 'segments.json').write_text(json.dumps(seg_rows, ensure_ascii=False, indent=0))

    lines += ['', '## 打分事件的排序诊断（全部 seed 的事件合并，按运行事件数加权）', '',
              '| 类 | 配置 | Spearman($\\widehat H$, $\\psi_t$) | 选中 $KW<1$ 节点的槽位 | 父节点数 |', '|---|---|---|---|---|']
    for c in CLASSES:
        for cfg in SCORE:
            evs = [e for r in cell.get((c, cfg), {}).values() for e in r['events'] if e.get('score')]
            if not evs:
                continue

            def gm(key, dg=2):
                v = [(e[key], e.get(key + '_runs', e['runs'])) for e in evs if key in e]
                return '—' if not v else f'{sum(x * y for x, y in v) / sum(y for _, y in v):.{dg}f}'
            lines.append(f"| {c} | {NUM[cfg]} | {gm('rho_h_psi')} | {gm('low_slots', 1)} | {gm('n_parents', 1)} |")

    fig, axs = plt.subplots(2, 2, figsize=(12, 8))
    marks = dict(zip(METHODS[1:], ('*', 'o', 's', 'D', 'X', 'v', '^', 'P', 'h', '<')))
    for col, key in enumerate(KEYS):
        for row, c in enumerate(CLASSES):
            ax = axs[row, col]
            pts = [(nfe(cell, c, cfg), cstats(cell, c, cfg, key)[0]) for cfg in CURVE if cell.get((c, cfg))]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], 'o-', color='k', label='particles x m')
            for cfg in METHODS[1:]:
                if cell.get((c, cfg)):
                    s = cstats(cell, c, cfg, key)
                    ax.errorbar([nfe(cell, c, cfg)], [s[0]], yerr=[[s[1] / math.sqrt(s[2])], [s[1] / math.sqrt(s[2])]],
                                fmt=marks[cfg], label=f'{NUM[cfg]} {cfg}', capsize=2)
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
    print(f'wrote {out / "summary.md"} ({len(new)} new units)')


if __name__ == '__main__':
    main()
