"""Stage 3 of lookahead 降方差 for FK + DAS at K = 1000 on all seeds: seeds 0-5 from smc-lookahead-vr and the added
seeds (lavr_run.py --plan lavr_seeds).

Table 4 of the results document: per class and config, the NFE ratio range and the paired ratio to kpA of the same
seed (exp of the mean log ratio of the pi*_0 KID or CMMD, with the pairs below 1 and the paired t), on all seeds and on
the seed subsets 0-5 and 6-17. Verdict against the particle-count curve (base and kpA, log metric linear in log NFE,
end segments extended, the curve sd the larger of the two points; rule of lavr_summary.side / verdict) and the score
q = sqrt(KID / KID_curve * CMMD / CMMD_curve) of the seed means, geometric mean over the classes.
Usage: python lavr_seeds_summary.py --vr-root <smc-lookahead-vr run dir> --root <run dir> --out <dir>
"""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from lavr_summary import side, stats, verdict

CFGS = ('base', 'kpA', 'crn-regen_L1n2', 'la-reuse_L4n4')
KEYS = ('kid_pi', 'cmmd_pi')


def load(root):
    out = {}
    for p in (Path(root) / 'units').glob('s3_das_*.json'):
        r = json.loads(p.read_text())
        out[r['unit']['name']] = r
    return out


def paired(cell, c, a, b, key, seeds):
    lr = []
    for s in seeds:
        if s in cell[(c, a)] and s in cell[(c, b)]:
            lr.append(math.log(cell[(c, a)][s]['metrics'][key] / cell[(c, b)][s]['metrics'][key]))
    if not lr:
        return None
    m = sum(lr) / len(lr)
    sd = math.sqrt(sum((x - m) ** 2 for x in lr) / (len(lr) - 1)) if len(lr) > 1 else 0.0
    return math.exp(m), sum(x < 0 for x in lr), len(lr), (m / (sd / math.sqrt(len(lr))) if sd > 0 else float('nan'))


def curve_at(cell, c, key, x):
    pts = []
    for cfg in ('base', 'kpA'):
        rs = list(cell[(c, cfg)].values())
        s = stats([r['metrics'][key] for r in rs])
        pts.append((math.log(sum(r['nfe_per_run_ratio_base'] for r in rs) / len(rs)), math.log(s[0]), s[1], s[2]))
    (x0, y0, s0, n0), (x1, y1, s1, n1) = sorted(pts)
    f = (x - x0) / (x1 - x0)
    return math.exp(y0 + f * (y1 - y0)), max(s0, s1), min(n0, n1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--vr-root', required=True)
    ap.add_argument('--root', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    vr, new = load(args.vr_root), load(args.root)
    cell = defaultdict(dict)
    for r in list(vr.values()) + list(new.values()):
        u = r['unit']
        cell[(u['cls'], u['cfg'])][u['seed']] = r
    all_seeds = sorted({s for d in cell.values() for s in d})
    k_runs = sorted({(r['unit']['cls'], r['K_run']) for r in list(vr.values()) + list(new.values())
                     if r['unit']['cfg'] == 'kpA'})
    commits = sorted({r['commit'][:7] for r in new.values()})
    gpu_s = sum(r['seconds_sample'] + r['seconds_eval'] for r in new.values())
    lines = ['# lookahead 降方差阶段 3（FK + DAS，$K=1000$）：全部 seed', '',
             f'smc-lookahead-vr 单元 {len(vr)}，本批单元 {len(new)}（commit {", ".join(commits)}，采样 + 评测 '
             f'{gpu_s / 3600:.2f} 卡时）；seed {all_seeds[0]}–{all_seeds[-1]}；kpA 的 (类, K_run) {k_runs}', '']
    subsets = (('全部', all_seeds), ('0–5', [s for s in all_seeds if s <= 5]), ('6–17', [s for s in all_seeds if s >= 6]))
    lines += ['## 表 4：相对同 seed kpA 的配对比值（更好的对数 / 对数，配对 $t$）', '',
              '| 配置 | seed | NFE 倍数 | 类 1：KID | 类 1：CMMD | 类 3：KID | 类 3：CMMD |', '|---|---|---|---|---|---|---|']
    for cfg in CFGS:
        if not any(cell[(c, cfg)] for c in (1, 3)):
            continue
        for name, seeds in subsets:
            row = [cfg, name]
            nf = [cell[(c, cfg)][s]['nfe_per_run_ratio_base'] for c in (1, 3) for s in seeds if s in cell[(c, cfg)]]
            row.append(f'{min(nf):.2f}–{max(nf):.2f}' if nf else '—')
            for c in (1, 3):
                for key in KEYS:
                    p = paired(cell, c, cfg, 'kpA', key, seeds)
                    row.append('—' if p is None else f'{p[0]:.2f}（{p[1]}/{p[2]}，{p[3]:.1f}）')
            lines.append('| ' + ' | '.join(row) + ' |')
    lines += ['', '## 相对加粒子曲线的判定（全部 seed）', '',
              '| 配置 | 类 | KID 均值 ± sd | 曲线 | CMMD 均值 ± sd | 曲线 | 侧（KID/CMMD） |', '|---|---|---|---|---|---|---|']
    sym = {-1: '优', 0: '平', 1: '劣'}
    for cfg in CFGS[2:]:
        if not any(cell[(c, cfg)] for c in (1, 3)):
            continue
        sides, logs = {}, []
        for c in (1, 3):
            rs = list(cell[(c, cfg)].values())
            x = math.log(sum(r['nfe_per_run_ratio_base'] for r in rs) / len(rs))
            row = [cfg, str(c)]
            sd_c = []
            for key in KEYS:
                a = stats([r['metrics'][key] for r in rs])
                ref = curve_at(cell, c, key, x)
                sides.setdefault(key, {})[c] = side(a, ref)
                logs.append(math.log(a[0] / ref[0]))
                row += [f'{a[0]:.3f} ± {a[1]:.3f}（{a[2]}）', f'{ref[0]:.3f} ± {ref[1]:.3f}']
                sd_c.append(sym[sides[key][c]])
            row.append('/'.join(sd_c))
            lines.append('| ' + ' | '.join(row) + ' |')
        lines.append(f'| {cfg} | 判定 | {verdict(sides)} | q = {math.exp(sum(logs) / len(logs)):.2f} | | | |')
    lines += ['', '## 相对 baseline 的配对比值（全部 seed）', '', '| 配置 | 类 1：KID | 类 1：CMMD | 类 3：KID | 类 3：CMMD |',
              '|---|---|---|---|---|']
    for cfg in CFGS[1:]:
        row = [cfg]
        for c in (1, 3):
            for key in KEYS:
                p = paired(cell, c, cfg, 'base', key, all_seeds)
                row.append('—' if p is None else f'{p[0]:.2f}（{p[1]}/{p[2]}，{p[3]:.1f}）')
        lines.append('| ' + ' | '.join(row) + ' |')
    lines += ['', '## 次要指标（均值 ± seed 间标准差）', '',
              '| 配置 | 类 | seed 数 | NFE 倍数 | KID→π\\* ×10³ | CMMD→π\\* ×10³ | FID | 不重复样本 | $N_{\\rm fam}(40)$ | 终点 ESS/$K$ |',
              '|---|---|---|---|---|---|---|---|---|---|']
    for cfg in CFGS:
        for c in (1, 3):
            rs = list(cell[(c, cfg)].values())
            if not rs:
                continue

            def f(v, dg):
                s = stats(v)
                return f'{s[0]:.{dg}f} ± {s[1]:.{dg}f}'
            lines.append(f"| {cfg} | {c} | {len(rs)} | {f([r['nfe_per_run_ratio_base'] for r in rs], 2)} | "
                         f"{f([r['metrics']['kid_pi'] for r in rs], 2)} | {f([r['metrics']['cmmd_pi'] for r in rs], 3)} | "
                         f"{f([r['metrics_rr']['fid_real'] for r in rs], 1)} | {f([r['metrics']['distinct'] for r in rs], 0)} | "
                         f"{f([r['n_fam_mean'].get('40') for r in rs], 1)} | {f([r['ess_final_frac_mean'] for r in rs], 2)} |")
    csv = ['cls,cfg,seed,source,K_run,nfe_ratio,kid_pi,cmmd_pi,fid_real_rr,distinct,nfam40,ess_frac']
    for (c, cfg), d in sorted(cell.items()):
        for s, r in sorted(d.items()):
            csv.append(','.join(str(v) for v in (c, cfg, s, 'new' if r['unit']['name'] in new else 'vr', r['K_run'],
                                                  round(r['nfe_per_run_ratio_base'], 4), r['metrics']['kid_pi'],
                                                  r['metrics']['cmmd_pi'], r['metrics_rr']['fid_real'],
                                                  r['metrics']['distinct'], r['n_fam_mean'].get('40'),
                                                  r['ess_final_frac_mean'])))
    (out / 'units.csv').write_text('\n'.join(csv) + '\n')
    (out / 'summary.md').write_text('\n'.join(lines) + '\n')
    print(f'wrote {out / "summary.md"}')


if __name__ == '__main__':
    main()
