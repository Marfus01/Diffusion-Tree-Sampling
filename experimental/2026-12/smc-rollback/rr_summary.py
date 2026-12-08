"""Tables and figures of 时间复用与被删节点救回的端到端检验 (lavr_run.py --plan rr_plan units), FK + DAS, K = 64, with
base and the particle-count curve (base, kp2, kp4, kp8, kp12) of smc-lookahead-vr at seeds 0-2.

Paired ratio of a config to a reference: log ratio of the pi*_0 KID (or CMMD) at the same class and seed, mean over
the pairs, exponentiated; 'better' counts the pairs below 1, t is the paired t statistic. Per class and pooled.
Verdict (lookahead 降方差_实验计划 §4): per class and metric, better / worse when the seed means differ by more than
2 sqrt((sd_a^2 + sd_b^2) / n); effective when, on KID or on CMMD, one class is better and the other not worse; worse
in the mirror case; otherwise tie. Against the particle-count curve: log metric linear in log NFE ratio between
neighbouring curve points (end segments extended), the sd at the point the larger sd of the two neighbours.
Real-image FID and distinct samples: the re-resampled values (metrics_rr) next to the stored ones.
A unit present in both run dirs (the reproduction unit) is compared field by field and taken from the earlier one.
Usage: python rr_summary.py --vr-root <smc-lookahead-vr run dir> --root <run dir> --out <dir>
"""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

CURVE = ('base', 'kp2', 'kp4', 'kp8', 'kp12')
METHODS = ('rr-w_k1', 'rr-u_k1', 'rr-w_k4', 'rr-u_k4', 'rr-w+pil_k4', 'resc0.5', 'resc0.8', 'resc0.8cap')
LABEL = {'rr-w_k1': 'scheme 2, k=1', 'rr-u_k1': 'deferred, k=1', 'rr-w_k4': 'scheme 2, k=4',
         'rr-u_k4': 'deferred, k=4', 'rr-w+pil_k4': 'scheme 2 + pilots, k=4', 'resc0.5': 'rescue 0.5',
         'resc0.8': 'rescue 0.8', 'resc0.8cap': 'rescue 0.8 + cap', 'base': 'FK + DAS', 'kp2': 'kp2', 'kp4': 'kp4',
         'kp8': 'kp8', 'kp12': 'kp12'}
PAIRS = (('rr-w_k1', 'rr-u_k1'), ('rr-w_k4', 'rr-u_k4'), ('rr-w_k4', 'rr-w_k1'), ('rr-u_k4', 'rr-u_k1'),
         ('rr-w+pil_k4', 'rr-w_k4'), ('resc0.8cap', 'resc0.8'), ('resc0.8', 'resc0.5'))
KEYS = ('kid_pi', 'cmmd_pi')
CLASSES = (1, 3)
REPRO = 's1_das_c1_K64_base_s0'


def stats(v):
    v = [x for x in v if x is not None]
    if not v:
        return None
    m = sum(v) / len(v)
    sd = math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1)) if len(v) > 1 else 0.0
    return m, sd, len(v)


def load(root, pred):
    out = {}
    for p in (Path(root) / 'units').glob('*.json'):
        r = json.loads(p.read_text())
        if pred(r['unit']):
            out[r['unit']['name']] = r
    return out


def side(a, b):
    thr = 2 * math.sqrt((a[1] ** 2 + b[1] ** 2) / min(a[2], b[2]))
    return -1 if a[0] < b[0] - thr else (1 if a[0] > b[0] + thr else 0)


def verdict(sides):
    eff = any(any(v == -1 for v in d.values()) and all(v <= 0 for v in d.values()) for d in sides.values())
    worse = any(any(v == 1 for v in d.values()) and all(v >= 0 for v in d.values()) for d in sides.values())
    return '有效' if eff else ('更差' if worse else '持平')


SYM = {-1: '优', 0: '平', 1: '劣'}


def paired(cell, a, b, key, classes=CLASSES):
    lr = []
    for c in classes:
        A, B = cell.get((c, a), {}), cell.get((c, b), {})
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


def fmt_p(p, t=False):
    if p is None:
        return '—'
    return f'{p[0]:.2f}（{p[1]}/{p[2]}' + (f'，$t={p[3]:.1f}$）' if t else '）')


def cstats(cell, c, cfg, key, rr=False, seeds=None):
    rs = cell.get((c, cfg), {})
    return stats([(r['metrics_rr'] if rr else r['metrics'])[key] for s, r in rs.items() if seeds is None or s in seeds])


def nfe(cell, c, cfg):
    rs = list(cell.get((c, cfg), {}).values())
    return sum(r['nfe_per_run_ratio_base'] for r in rs) / len(rs) if rs else None


def curve_at(cell, c, key, x):
    pts = []
    for cfg in CURVE:
        s = cstats(cell, c, cfg, key)
        if s:
            pts.append((math.log(nfe(cell, c, cfg)), math.log(s[0]), s[1], s[2]))
    pts.sort()
    seg = len(pts) - 2
    for i in range(len(pts) - 1):
        if math.log(x) <= pts[i + 1][0]:
            seg = i
            break
    (x0, y0, s0, n0), (x1, y1, s1, n1) = pts[seg], pts[seg + 1]
    f = (math.log(x) - x0) / (x1 - x0)
    return math.exp(y0 + f * (y1 - y0)), max(s0, s1), min(n0, n1)


def sides_vs(cell, a, b=None):
    """sides {key: {cls: side}} of config a against config b (common seeds) or against the curve (b None)."""
    out = {}
    for key in KEYS:
        for c in CLASSES:
            if b is None:
                sa = cstats(cell, c, a, key)
                if sa is None:
                    continue
                sb = curve_at(cell, c, key, nfe(cell, c, a))
            else:
                common = set(cell.get((c, a), {})) & set(cell.get((c, b), {}))
                sa, sb = cstats(cell, c, a, key, seeds=common), cstats(cell, c, b, key, seeds=common)
                if not sa or not sb:
                    continue
            out.setdefault(key, {})[c] = side(sa, sb)
    return out


def sides_str(sd):
    return ' | '.join('/'.join(SYM[sd.get(k, {}).get(c, 0)] for c in CLASSES) for k in KEYS)


def mv_mean(rs, key):
    v = [r['moves'][key] for r in rs if key in r['moves']]
    return sum(v) / len(v) if v else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--vr-root', required=True)
    ap.add_argument('--root', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    out = Path(args.out)
    (out / 'figs').mkdir(parents=True, exist_ok=True)
    vr = load(args.vr_root, lambda u: u['group'] == 'das' and u['K'] == 64 and u['cfg'] in CURVE)
    new = load(args.root, lambda u: True)
    repro = []
    for name in sorted(set(vr) & set(new)):
        a, b = vr[name], new[name]
        checks = {k: a[k] == b[k] for k in ('metrics', 'metrics_rr', 'nfe_total', 'n_resample_mean', 'ess_final_runs',
                                            'n_fam_runs', 'events')}
        repro.append(f'{name}：' + '，'.join(f'{k} {"一致" if v else "不一致"}' for k, v in checks.items()))
    if REPRO not in new:
        repro.append(f'{REPRO} 不在本批结果中')
    keep = {**new, **vr}
    cell = defaultdict(dict)
    for r in keep.values():
        u = r['unit']
        cell[(u['cls'], u['cfg'])][u['seed']] = r
    commits = sorted({r['commit'][:7] for r in new.values()})
    gpu_s = sum(r['seconds_sample'] + r['seconds_eval'] for r in new.values())
    lines = ['# 时间复用与被删节点救回的端到端检验：结果汇总', '',
             f'本批单元 {len(new)}（commit {", ".join(commits)}），采样 + 评测 {gpu_s / 3600:.2f} 卡时（不含载入与等待）；'
             f'引用 smc-lookahead-vr 的单元 {len(keep) - len(new)}。', '',
             '复现检查：' + ('；'.join(repro) if repro else '无重叠单元'), '']
    seeds = {cfg: sorted({s for c in CLASSES for s in cell.get((c, cfg), {})}) for cfg in CURVE + METHODS}
    lines += ['seed：' + '，'.join(f'{cfg} {seeds[cfg]}' for cfg in CURVE + METHODS if seeds[cfg]), '']

    csv = ['cls,cfg,seed,source,nfe_ratio,kid_pi,cmmd_pi,fid_real,fid_real_rr,distinct,distinct_rr,nfam40,nfam5,ess_frac,'
           'n_res,seconds_sample']
    for (c, cfg), rs in sorted(cell.items()):
        for s, r in sorted(rs.items()):
            csv.append(','.join(str(v) for v in (
                c, cfg, s, 'new' if new.get(r['unit']['name']) is r else 'vr', round(r['nfe_per_run_ratio_base'], 4),
                r['metrics']['kid_pi'], r['metrics']['cmmd_pi'], r['metrics']['fid_real'], r['metrics_rr']['fid_real'],
                r['metrics']['distinct'], r['metrics_rr']['distinct'], r['n_fam_mean'].get('40'),
                r['n_fam_mean'].get('5'), r['ess_final_frac_mean'], r['n_resample_mean'],
                round(r['seconds_sample'], 1))))
    (out / 'units.csv').write_text('\n'.join(csv) + '\n')

    lines += ['## 主表：对 FK + DAS 的配对比值与判定', '',
              '配对比值为两类 × seed 的几何平均，括号内为更好的对数 / 对数。判定列为 KID 两类 | CMMD 两类（类 1/类 3）与总判定。', '',
              '| 配置 | NFE 倍数（类 1 / 类 3） | KID 比值 | CMMD 比值 | 对 FK + DAS：KID | CMMD | 判定 | '
              '对同 NFE 加粒子：KID | CMMD | 判定 |', '|---|---|---|---|---|---|---|---|---|---|']
    for cfg in METHODS + CURVE[1:]:
        if not any(cell.get((c, cfg)) for c in CLASSES):
            continue
        pk, pc = paired(cell, cfg, 'base', 'kid_pi'), paired(cell, cfg, 'base', 'cmmd_pi')
        sb, sc = sides_vs(cell, cfg, 'base'), (sides_vs(cell, cfg) if cfg in METHODS else {})
        nf = ' / '.join(f'{nfe(cell, c, cfg):.2f}' for c in CLASSES if cell.get((c, cfg)))
        lines.append(f'| {LABEL[cfg]} | {nf} | {fmt_p(pk, True)} | {fmt_p(pc, True)} | {sides_str(sb)} | {verdict(sb)} | '
                     + (f'{sides_str(sc)} | {verdict(sc)} |' if sc else '— | — | — |'))
    lines += ['', '## 分类的配对比值', '', '| 配置 | 类 | KID 比值 | CMMD 比值 |', '|---|---|---|---|']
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
        lines.append(f'| {LABEL[a]} / {LABEL[b]} | {fmt_p(pk, True)} | {fmt_p(pc, True)} | {sides_str(sd)} | {verdict(sd)} |')

    lines += ['', '## 均值与相对曲线的位置（全部 seed，均值 ± seed 间标准差；曲线值为同 NFE 的插值）', '',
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
    for c in CLASSES:
        for cfg in CURVE + METHODS:
            rs = list(cell.get((c, cfg), {}).values())
            if not rs:
                continue

            def f(v, dg):
                s = stats(v)
                return '—' if s is None else f'{s[0]:.{dg}f} ± {s[1]:.{dg}f}'
            lines.append(
                f"| {c} | {LABEL[cfg]} | {f([r['metrics']['fid_real'] for r in rs], 1)} | "
                f"{f([r['metrics_rr']['fid_real'] for r in rs], 1)} | {f([r['metrics']['distinct'] for r in rs], 0)} | "
                f"{f([r['metrics_rr']['distinct'] for r in rs], 0)} | {f([r['n_fam_mean'].get('40') for r in rs], 1)} | "
                f"{f([r['n_fam_mean'].get('5') for r in rs], 1)} | {f([r['ess_final_frac_mean'] for r in rs], 2)} | "
                f"{f([r['n_resample_mean'] for r in rs], 2)} |")

    lines += ['', '## 方法的事件诊断（每次运行的事件加权均值，再对 seed 平均）', '',
              '| 类 | 配置 | 事件/运行 | 首个事件 $t$ | 被删比例 | 被删质量 | $\\tau$ | 提前结束 | 惰性质量 | 补回槽位 | 补回父节点 | pilot 节点比例 | 救回槽位 | 被截断 | 选择后 ESS/$K$ | pilot NFE / 基线 | 补算 NFE / 基线 |',
              '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for c in CLASSES:
        for cfg in ('base',) + METHODS:
            rs = list(cell.get((c, cfg), {}).values())
            if not rs:
                continue

            def g(key, dg=2):
                v = mv_mean(rs, key)
                return '—' if v is None else f'{v:.{dg}f}'
            base_nfe = [r['nfe_total'] / r['nfe_per_run_ratio_base'] for r in rs]
            pil = sum(r['moves'].get('nfe_pilots', 0) / b for r, b in zip(rs, base_nfe)) / len(rs)
            cu = sum(r['moves'].get('nfe_catchup', 0) / b for r, b in zip(rs, base_nfe)) / len(rs)
            first = [50 - r['moves']['first_state'] for r in rs if 'first_state' in r['moves']]
            lines.append(f"| {c} | {LABEL[cfg]} | {sum(r['n_resample_mean'] for r in rs) / len(rs):.2f} | "
                         f"{(sum(first) / len(first)) if first else float('nan'):.1f} | {g('dead_frac')} | {g('killed_mass')} | "
                         f"{g('tau')} | {g('early')} | {g('lazy_mass')} | {g('lazy_slots')} | {g('lazy_distinct')} | "
                         f"{g('piloted_frac')} | {g('rescued_slots')} | {g('capped')} | {g('ess_after_frac')} | "
                         f"{pil:.3f} | {cu:.3f} |")

    # event-time distribution of the methods
    lines += ['', '## 事件时刻分布（全部运行的事件数，按 $t$ 段；末列为按普通 resampling 处理的事件比例）', '',
              '| 类 | 配置 | ≥30 | 20–29 | 13–19 | 7–12 | 2–6 | 普通 resampling |', '|---|---|---|---|---|---|---|---|']
    bins = ((49, 30), (29, 20), (19, 13), (12, 7), (6, 2))
    for c in CLASSES:
        for cfg in ('base',) + METHODS:
            rs = list(cell.get((c, cfg), {}).values())
            if not rs:
                continue
            cnt = [0] * len(bins)
            n_plain = n_all = 0
            for r in rs:
                for e in r['events']:
                    n_all += e['runs']
                    n_plain += e['runs'] if e.get('plain') else 0
                    t = 50 - e['state']
                    for b, (hi, lo) in enumerate(bins):
                        if lo <= t <= hi:
                            cnt[b] += e['runs']
            lines.append(f"| {c} | {LABEL[cfg]} | " + ' | '.join(str(x) for x in cnt)
                         + (f' | {n_plain / n_all:.2f} |' if cfg != 'base' and n_all else ' | — |'))

    fig, axs = plt.subplots(2, 2, figsize=(12, 8))
    marks = dict(zip(METHODS, ('o', 's', '^', 'v', 'P', 'D', 'X', '*')))
    for col, key in enumerate(KEYS):
        for row, c in enumerate(CLASSES):
            ax = axs[row, col]
            pts = [(nfe(cell, c, cfg), cstats(cell, c, cfg, key)[0]) for cfg in CURVE if cell.get((c, cfg))]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], 'o-', color='k', label='particles x m')
            for cfg in METHODS:
                if cell.get((c, cfg)):
                    s = cstats(cell, c, cfg, key)
                    ax.errorbar([nfe(cell, c, cfg)], [s[0]], yerr=[[s[1] / math.sqrt(s[2])], [s[1] / math.sqrt(s[2])]],
                                fmt=marks[cfg], label=LABEL[cfg], capsize=2)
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
