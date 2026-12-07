"""Tables and figures of lookahead 降方差 (lavr_run.py units) and stage 0 (lavr_offline.py).

Per stage, group, K and class: mean ± sd over seeds of the pi*_0 KID and CMMD (x10^3), the real-image FID (stored
draws and re-resampled), distinct samples, N_fam(40), terminal ESS/K and the NFE ratio to baseline.
Against the particle-count curve (base, kp2, kp4, kp8, kp12 of the same stage cells; stage 3: base and kpA):
log metric linear in log NFE between neighbouring points, end segments extended; the curve sd at a point is the larger
sd of its two neighbours. Verdict (实验计划 §4): effective when, on KID or on CMMD, one class is below the curve by more
than 2 sqrt((sd_a^2 + sd_b^2) / n) and the other class is not above it by that margin; worse when the mirror holds.
Technique gains: per seed log ratio of the metric to its reference lookahead (same group, class, K, seed; reuse arms
to la-reuse, crn/alloc to la-regen, defplug to base), geometric mean over cells and seeds, and the cells where the
seed means differ by the ordering rule.
Usage: python lavr_summary.py --root <run dir> [--offline <stage-0 dir>] --out <dir>
"""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

GROUP = {'fk': 'FK-SMC', 'das': 'FK + DAS'}
CURVE = ('base', 'kp2', 'kp4', 'kp8', 'kp12', 'kpA')
MULT = {'base': 1, 'kp2': 2, 'kp4': 4, 'kp8': 8, 'kp12': 12}


def stats(v):
    v = [x for x in v if x is not None]
    if not v:
        return None
    m = sum(v) / len(v)
    sd = math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1)) if len(v) > 1 else 0.0
    return m, sd, len(v)


def ref_of(cfg):
    if cfg.startswith('defplug'):
        return 'base'
    if '-' not in cfg or cfg.startswith('la-'):
        return None
    head, ln = cfg.split('_L')
    cont = head.rsplit('-', 1)[1]
    return f'la-{cont}_L{ln}'


def load(root):
    res = {}
    for p in (Path(root) / 'units').glob('*.json'):
        r = json.loads(p.read_text())
        res[r['unit']['name']] = r
    return res


def cells(res):
    out = defaultdict(lambda: defaultdict(list))
    for r in res.values():
        u = r['unit']
        out[(u['stage'], u['group'], u['K'], u['cls'])][u['cfg']].append(r)
    return out


def agg(rs, key, rr=False):
    return stats([(r['metrics_rr'] if rr else r['metrics'])[key] for r in rs])


def nfe(rs):
    return sum(r['nfe_per_run_ratio_base'] for r in rs) / len(rs)


def curve_pts(cfgs, key):
    pts = []
    for c in CURVE:
        if c in cfgs:
            s = agg(cfgs[c], key)
            pts.append((math.log(nfe(cfgs[c])), math.log(max(s[0], 1e-6)), s[1], s[2]))
    return sorted(pts)


def interp(pts, x):
    if len(pts) < 2:
        return None
    seg = len(pts) - 2
    for i in range(len(pts) - 1):
        if x <= pts[i + 1][0]:
            seg = i
            break
    (x0, y0, s0, _), (x1, y1, s1, _) = pts[seg], pts[seg + 1]
    f = (x - x0) / (x1 - x0)
    return math.exp(y0 + f * (y1 - y0)), max(s0, s1), max(pts[seg][3], pts[seg + 1][3])


def side(a, ref):
    """-1 better, +1 worse, 0 tie by the ordering rule."""
    m, sd, n = a
    mr, sdr, nr = ref
    thr = 2 * math.sqrt((sd ** 2 + sdr ** 2) / min(n, nr))
    return -1 if m < mr - thr else (1 if m > mr + thr else 0)


def verdict(sides):
    """sides {key: {cls: side}}: effective / worse / tie."""
    eff = any(any(v == -1 for v in d.values()) and all(v <= 0 for v in d.values()) for d in sides.values())
    worse = any(any(v == 1 for v in d.values()) and all(v >= 0 for v in d.values()) for d in sides.values())
    return '有效' if eff else ('更差' if worse else '持平')


def fmt(s, scale=1, dg=2):
    return '—' if s is None else f'{s[0] * scale:.{dg}f} ± {s[1] * scale:.{dg}f}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--offline', default=None)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    out = Path(args.out)
    (out / 'figs').mkdir(parents=True, exist_ok=True)
    res = load(args.root)
    cl = cells(res)
    lines = ['# lookahead 降方差：结果汇总', '']
    commits = sorted({r['commit'] for r in res.values()})
    lines.append(f'单元数 {len(res)}；commit {", ".join(c[:7] for c in commits)}；卡时（采样 + 评测，不含载入与等待）'
                 f' {sum(r["seconds_sample"] + r["seconds_eval"] for r in res.values()) / 3600:.2f}')
    for f in ('center.json', 'stage2.json', 'stage3.json'):
        p = Path(args.root) / f
        if p.exists():
            lines += ['', f'`{f}`：', '```', p.read_text().strip()[:3000], '```']
    csv = ['stage,group,K,cls,cfg,seed,K_run,nfe_ratio,kid_pi,cmmd_pi,fid_real,fid_real_rr,kid_pi_rr,cmmd_pi_rr,distinct,'
           'nfam40,nfam5,ess_frac,n_res,n_events']
    for r in sorted(res.values(), key=lambda r: r['unit']['name']):
        u, m, mr = r['unit'], r['metrics'], r['metrics_rr']
        csv.append(','.join(str(v) for v in (u['stage'], u['group'], u['K'], u['cls'], u['cfg'], u['seed'], r['K_run'],
                                              round(r['nfe_per_run_ratio_base'], 4), m['kid_pi'], m['cmmd_pi'],
                                              m['fid_real'], mr['fid_real'], mr['kid_pi'], mr['cmmd_pi'], m['distinct'],
                                              r['n_fam_mean'].get('40'), r['n_fam_mean'].get('5'),
                                              r['ess_final_frac_mean'], r['n_resample_mean'],
                                              r['moves'].get('run_events'))))
    (out / 'units.csv').write_text('\n'.join(csv) + '\n')
    verdicts = {}
    gains = defaultdict(list)
    for stage in (1, 2, 3):
        keys = sorted(k for k in cl if k[0] == stage)
        if not keys:
            continue
        lines += ['', f'## 阶段 {stage}']
        for (st, g, K, c) in keys:
            cfgs = cl[(st, g, K, c)]
            # stage-2 cells share the stage-1 curve points and lookahead references
            pool = dict(cl.get((1, g, K, c), {}))
            pool.update(cfgs)
            pk = {key: curve_pts(pool, key) for key in ('kid_pi', 'cmmd_pi')}
            lines += ['', f'### {GROUP[g]}，$K={K}$，类 {c}', '',
                      '| 配置 | NFE 倍数 | KID→π\\* ×10³ | 曲线插值 | CMMD→π\\* ×10³ | 曲线插值 | FID（再 resampling） | 不重复样本 | N_fam(40) | 终点 ESS/K | 事件数 |',
                      '|---|---|---|---|---|---|---|---|---|---|---|']
            for cfg in sorted(cfgs, key=lambda x: (x not in CURVE, CURVE.index(x) if x in CURVE else 0, x)):
                rs = cfgs[cfg]
                x = math.log(nfe(rs))
                row = [cfg, f'{nfe(rs):.2f}']
                for key in ('kid_pi', 'cmmd_pi'):
                    a = agg(rs, key)
                    ip = interp(pk[key], x) if cfg not in CURVE else None
                    row += [fmt(a), '—' if ip is None else f'{ip[0]:.2f}']
                    if ip is not None:
                        verdicts.setdefault((st, g, K, cfg), {}).setdefault(key, {})[c] = side(a, (ip[0], ip[1], ip[2]))
                row += [fmt(agg(rs, 'fid_real', rr=True), dg=1), fmt(stats([r['metrics']['distinct'] for r in rs]), dg=0),
                        fmt(stats([r['n_fam_mean'].get('40') for r in rs]), dg=1),
                        fmt(stats([r['ess_final_frac_mean'] for r in rs]), dg=2),
                        f"{stats([r['moves'].get('run_events', 0) / r['unit']['R'] for r in rs])[0]:.1f}"]
                lines.append('| ' + ' | '.join(row) + ' |')
                ref = ref_of(cfg)
                if ref and ref in pool:
                    for r in rs:
                        rr_ = [q for q in pool[ref] if q['unit']['seed'] == r['unit']['seed']]
                        if rr_:
                            for key in ('kid_pi', 'cmmd_pi'):
                                a, b = r['metrics'][key], rr_[0]['metrics'][key]
                                if a > 0 and b > 0:
                                    gains[(g, cfg.split('_L')[0] if st < 3 else cfg, key)].append(math.log(a / b))
        # figures: metric vs NFE per group, K, class
        if stage == 2:
            for (st, g, K, c) in keys:
                pool = dict(cl.get((1, g, K, c), {}))
                pool.update(cl[(st, g, K, c)])
                fig, axs = plt.subplots(1, 2, figsize=(10, 4))
                for ax, key, lab in zip(axs, ('kid_pi', 'cmmd_pi'), ('KID→π* ×10³', 'CMMD→π* ×10³')):
                    series = defaultdict(list)
                    for cfg, rs in pool.items():
                        if cfg in CURVE:
                            series['particles x m'].append((nfe(rs), agg(rs, key)[0], cfg))
                        elif '_L' in cfg:
                            series[cfg.split('_L')[0]].append((nfe(rs), agg(rs, key)[0], cfg.split('_')[-1]))
                    for name, pts in sorted(series.items()):
                        if name != 'particles x m' and len(pts) < 3:
                            continue
                        pts.sort()
                        ax.plot([p[0] for p in pts], [p[1] for p in pts], 'o-' if name == 'particles x m' else 'x', label=name)
                    ax.set_xscale('log')
                    ax.set_yscale('log')
                    ax.set_xlabel('NFE / baseline')
                    ax.set_ylabel(lab)
                ax.legend(fontsize=7)
                fig.suptitle(f'{GROUP[g]}  K={K}  class {c}')
                fig.tight_layout()
                fig.savefig(out / 'figs' / f'nfe_{g}_K{K}_c{c}.png', dpi=110)
                plt.close(fig)
    lines += ['', '## 相对加粒子曲线的判定', '', '| 阶段 | 组 | $K$ | 配置 | KID 两类 | CMMD 两类 | 判定 |', '|---|---|---|---|---|---|---|']
    sym = {-1: '优', 0: '平', 1: '劣'}
    for (st, g, K, cfg), d in sorted(verdicts.items()):
        lines.append(f"| {st} | {GROUP[g]} | {K} | {cfg} | "
                     f"{'/'.join(sym[d.get('kid_pi', {}).get(c, 0)] for c in (1, 3))} | "
                     f"{'/'.join(sym[d.get('cmmd_pi', {}).get(c, 0)] for c in (1, 3))} | {verdict(d)} |")
    lines += ['', '## 技术相对参照 lookahead 的配对比值（几何平均，按 seed 配对）', '',
              '| 组 | 配置 | KID 比值 | CMMD 比值 | 对数 |', '|---|---|---|---|---|']
    tab = defaultdict(dict)
    for (g, cfg, key), v in gains.items():
        tab[(g, cfg)][key] = (math.exp(sum(v) / len(v)), len(v))
    for (g, cfg), d in sorted(tab.items()):
        k, cm = d.get('kid_pi'), d.get('cmmd_pi')
        lines.append(f"| {GROUP[g]} | {cfg} | {'—' if not k else f'{k[0]:.3f}'} | {'—' if not cm else f'{cm[0]:.3f}'} | "
                     f"{k[1] if k else 0} |")
    if args.offline:
        rows = json.loads((Path(args.offline) / 'offline_rows.json').read_text())
        lines += ['', '## 阶段 0：已存状态上的离线筛选', '',
                  '| 类 | $t$ | $L$ | 噪声 | $n$ | 估值 | Spearman | 条件方差比 | 选择损失 − Tweedie | 二阶矩 | pilot 相关 |',
                  '|---|---|---|---|---|---|---|---|---|---|---|']
        for r in sorted(rows, key=lambda r: (r['cls'], -r['t'], r['L'], r['noise'], r['n'], r['est'])):
            cv = '—' if r['cvar'] is None else f"{r['cvar']:.3f}"
            pc = '—' if r['pilot_corr'] is None else f"{r['pilot_corr']:.3f}"
            lines.append(f"| {r['cls']} | {r['t']} | {r['L']} | {r['noise']} | {r['n']} | {r['est']} | "
                         f"{r['spearman']:.3f} | {cv} | {r['sel_loss_minus_tweedie']:.3f} | {r['nsm']:.3f} | {pc} |")
    (out / 'summary.md').write_text('\n'.join(lines) + '\n')
    print(f'wrote {out / "summary.md"} ({len(res)} units)')


if __name__ == '__main__':
    main()
