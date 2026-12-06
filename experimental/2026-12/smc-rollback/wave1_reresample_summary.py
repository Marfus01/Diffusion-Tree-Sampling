"""Tables of wave1_reresample: the moves of wave 1 against their particle-count control with one more equal-weight
resampling step per run block, and the effect of that step alone on baseline, the controls and two moves.

Per cell (group x class x K): move metrics from the wave-1 units, control metrics as the replicate mean of the
re-resampled sets of each seed; mean ± sd over seeds; ordering and verdict rules of wave1_summary (§5).
Pooled ratio of a move to its control: per cell the mean over seeds of log(move / control) paired by seed, then the
mean over cells, exponentiated (geometric-mean ratio); the same pooling for re-resampled / original of one config.
Usage: python wave1_reresample_summary.py --wave1 <wave-1 run dir> --root <reresample dir> --out <summary.md>
       [--csv <units.csv>]
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

from wave1_summary import CFG_NAME, GROUP_NAME, LEVELS, compare, fmt, stats

CONTROL = {'multichild': 'kp', 'is': 'kp', 'mh': 'kp', 'seqmh': 'kp', 'pcn': 'kp', 'look': 'kpp', 'rej': 'kppp'}
# (key, label, lower is better, scale, digits)
METRICS = [('kid_pi', 'KID→π\\* ×10³', True, 1, 2), ('cmmd_pi', 'CMMD→π\\* ×10³', True, 1, 3),
           ('fid_real', 'FID（真实图像）', True, 1, 1), ('cmmd_real', 'CMMD（真实图像）×10³', True, 1, 3),
           ('held_acc', '留出 ConvNeXt 准确率 %', False, 100, 1), ('distinct', '不重复样本数', False, 1, 0)]
RATIO_KEYS = ('kid_pi', 'cmmd_pi', 'fid_real')
PENALTY_KEYS = ('fid_real', 'cmmd_real', 'kid_pi', 'cmmd_pi')
PENALTY_CFGS = ('base', 'mh', 'multichild', 'kp', 'kpp', 'kppp')
CELLS = [(K, g, c) for K in (16, 64, 250, 1000) for g in ('fk', 'das') for c in (1, 3)]
SYM = {1: '+', -1: '−', 0: '0', None: '·'}


def pooled_log_ratio(cells_pairs):
    """cells_pairs: per cell a list of (a, b) paired by seed; mean over cells of the mean over seeds of log(a / b)."""
    per_cell, skipped = [], 0
    for pairs in cells_pairs:
        logs = [math.log(a / b) for a, b in pairs if a > 0 and b > 0]
        skipped += len(pairs) - len(logs)
        if logs:
            per_cell.append(sum(logs) / len(logs))
    return (math.exp(sum(per_cell) / len(per_cell)) if per_cell else None), len(per_cell), skipped


def ratio_txt(g, skipped, extra=''):
    if g is None:
        return '—'
    return f'{g:.3f}{extra}' + (f'，{skipped} 对非正值未计' if skipped else '')


def verdict(per):
    """per: {cls: (kid sign, cmmd sign)} -> wave1_summary verdict."""
    eff = any(any(per[c][t] == 1 for c in per) and all(per[c][t] is not None and per[c][t] >= 0 for c in per)
              for t in range(2))
    worse = any(v == -1 for c in per for v in per[c])
    better = any(v == 1 for c in per for v in per[c])
    return '有效' if eff else ('劣于对照' if worse and not better else '未分开' if not worse else '混合')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--wave1', required=True)
    ap.add_argument('--root', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--csv', default=None)
    args = ap.parse_args()
    orig = defaultdict(dict)   # (K, g, c) -> cfg -> seed -> metrics (wave 1)
    rr = defaultdict(dict)     # (K, g, c) -> cfg -> seed -> replicate-mean metrics
    rr_res = []
    for p in sorted(Path(args.wave1, 'units').glob('*.json')):
        r = json.loads(p.read_text())
        u = r['unit']
        orig[(u['K'], u['group'], u['cls'])].setdefault(u['cfg'], {})[u['seed']] = r['metrics']
    for p in sorted(Path(args.root, 'units').glob('*.json')):
        r = json.loads(p.read_text())
        u = r['unit']
        rr[(u['K'], u['group'], u['cls'])].setdefault(u['cfg'], {})[u['seed']] = r['mean']
        rr_res.append(r)
    if args.csv:
        keys = [k for k, *_ in METRICS] + ['clip_div', 'log_r_dev']
        with open(args.csv, 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['name', 'group', 'cls', 'K', 'cfg', 'seed', 'K_run', 'reps', 'identity_max_rel_dev'] +
                       [f'{s}_{k}' for k in keys for s in ('orig', 'rr_mean', 'rr_sd')])
            for r in rr_res:
                u = r['unit']
                row = [u['name'], u['group'], u['cls'], u['K'], u['cfg'], u['seed'], r['K_run'], r['reps_n'],
                       r['identity_max_rel_dev']]
                for k in keys:
                    s = stats([q[k] for q in r['reps']])
                    row += [r['orig'][k], s[0], s[1]]
                w.writerow(row)
    dev = max(r['identity_max_rel_dev'] for r in rr_res)
    commits = sorted({r['commit'] for r in rr_res})
    st = lambda d, cfg, key: stats([m[key] for m in d[cfg].values()]) if cfg in d else None
    L = ['# 回退移动 wave 1：加粒子对照再做一次等权 resampling', '',
         f'重评样本组数：{len(rr_res)}（每组 {rr_res[0]["reps_n"]} 个重复）；代码 commit：{", ".join(c[:7] for c in commits)}；'
         f'不重抽时（原 draws）重算的指标与 wave 1 结果的最大相对差 {dev:.1e}。', '',
         '每次运行的 $K$ 个 draws 视为 $K$ 粒子等权总体，再有放回均匀抽 $K$ 个（最后一个不满 $K$ 的块按其大小重抽），'
         '合并为 1000 个。加粒子对照取各 seed 的重复均值；改造取 wave 1 原值。均值 ± 标准差取自各 seed；排序与判定规则同 wave 1。', '']
    # verdict overview
    L += ['## 判定总览（对照再 resampling 后）', '',
          '每格为新判定，括号内为类 1 / 类 3 的 KID→π\\*、CMMD→π\\* 比较（+ 优，− 劣，0 持平，· 未跑），其后为 wave 1 判定。', '',
          '| K | 组 | ' + ' | '.join(CFG_NAME[m] for m in CONTROL) + ' |', '|' + ' --- |' * (2 + len(CONTROL))]
    changes = []
    for K in LEVELS:
        for g in ('fk', 'das'):
            cells = []
            for m, ctl in CONTROL.items():
                new, old = {}, {}
                for c in (1, 3):
                    d, e = orig.get((K, g, c), {}), rr.get((K, g, c), {})
                    if m not in d or ctl not in e:
                        continue
                    new[c] = tuple(compare(st(d, m, k), st(e, ctl, k), True) for k in ('kid_pi', 'cmmd_pi'))
                    old[c] = tuple(compare(st(d, m, k), st(d, ctl, k), True) for k in ('kid_pi', 'cmmd_pi'))
                if not new:
                    cells.append('—')
                    continue
                vn, vo = verdict(new), verdict(old)
                if vn != vo:
                    changes.append(f'K = {K}，{GROUP_NAME[g]}，{CFG_NAME[m]}：{vo} → {vn}')
                detail = ' / '.join(''.join(SYM[v] for v in new[c]) if c in new else '··' for c in (1, 3))
                cells.append(f'{vn}（{detail}）；原 {vo}')
            L.append(f'| {K} | {GROUP_NAME[g]} | ' + ' | '.join(cells) + ' |')
    L += ['', '判定改变的格：' + ('；'.join(changes) if changes else '无') + '。', '']
    # pooled ratios
    L += ['## 合并比值：改造 / 加粒子', '',
          '几何平均比值（<1 为改造更好）；括号内为显著优 / 劣的格数（共 n 格）。', '',
          '| 改造 | 对照 | n | ' + ' | '.join(f'{lab}，原对照 | {lab}，再 resampling 对照' for k, lab, *_ in METRICS if k in RATIO_KEYS) + ' |',
          '|' + ' --- |' * (3 + 2 * len(RATIO_KEYS))]
    for m, ctl in CONTROL.items():
        row, n = [], 0
        for key, _, lower, *_ in [x for x in METRICS if x[0] in RATIO_KEYS]:
            for ref in (orig, rr):
                pairs, b, w = [], 0, 0
                for cell in CELLS:
                    d, e = orig.get(cell, {}), ref.get(cell, {})
                    if m not in d or ctl not in e:
                        continue
                    pairs.append([(d[m][s][key], e[ctl][s][key]) for s in d[m] if s in e[ctl]])
                    v = compare(st(d, m, key), st(e, ctl, key), lower)
                    b, w = b + (v == 1), w + (v == -1)
                g, n, sk = pooled_log_ratio(pairs)
                row.append(ratio_txt(g, sk, f'（{b} / {w}）'))
        L.append(f'| {CFG_NAME[m]} | {CFG_NAME[ctl]} | {n} | ' + ' | '.join(row) + ' |')
    # duplicate penalty
    L += ['', '## 再 resampling 本身的影响', '',
          '几何平均比值 再 resampling / 原值（按 seed 配对，16 格合并；加粒子 K\'\'\' 为 12 格），以及不重复样本数的格均值。', '',
          '| 配置 | 格数 | ' + ' | '.join(lab for k, lab, *_ in METRICS if k in PENALTY_KEYS) + ' | 不重复样本数（原 → 再 resampling） |',
          '|' + ' --- |' * (3 + len(PENALTY_KEYS))]
    for cfg in PENALTY_CFGS:
        row = []
        for key in PENALTY_KEYS:
            pairs = [[(rr[cell][cfg][s][key], orig[cell][cfg][s][key]) for s in rr[cell][cfg]]
                     for cell in CELLS if cfg in rr.get(cell, {})]
            g, n, sk = pooled_log_ratio(pairs)
            row.append(ratio_txt(g, sk))
        cells = [cell for cell in CELLS if cfg in rr.get(cell, {})]
        do = sum(st(orig[c], cfg, 'distinct')[0] for c in cells) / len(cells)
        dr = sum(st(rr[c], cfg, 'distinct')[0] for c in cells) / len(cells)
        L.append(f'| {CFG_NAME[cfg]} | {len(cells)} | ' + ' | '.join(row) + f' | {do:.0f} → {dr:.0f} |')
    L += ['', '按 K 分开的不重复样本数（各组各类各 seed 的均值，原 → 再 resampling）与 FID 比值：', '',
          '| 配置 | ' + ' | '.join(f'K = {K}' for K in (16, 64, 250, 1000)) + ' |', '|' + ' --- |' * 5]
    for cfg in PENALTY_CFGS:
        row = []
        for K in (16, 64, 250, 1000):
            cells = [cell for cell in CELLS if cell[0] == K and cfg in rr.get(cell, {})]
            do = sum(st(orig[c], cfg, 'distinct')[0] for c in cells) / len(cells)
            dr = sum(st(rr[c], cfg, 'distinct')[0] for c in cells) / len(cells)
            g, _, _ = pooled_log_ratio([[(rr[c][cfg][s]['fid_real'], orig[c][cfg][s]['fid_real']) for s in rr[c][cfg]] for c in cells])
            row.append(f'{do:.0f} → {dr:.0f}（FID ×{g:.3f}）')
        L.append(f'| {CFG_NAME[cfg]} | ' + ' | '.join(row) + ' |')
    # per-cell tables
    L += ['', '## 各格：改造（原值）对加粒子（再 resampling）', '',
          '每行一个指标；比较符号 + 改造优，− 改造劣，0 持平。', '']
    for K, g, c in CELLS:
        d, e = orig.get((K, g, c), {}), rr.get((K, g, c), {})
        ctls = [x for x in ('kp', 'kpp', 'kppp') if x in e]
        moves = [m for m in CONTROL if m in d and CONTROL[m] in e]
        if not moves:
            continue
        L += [f'### {GROUP_NAME[g]}，类 {c}，K = {K}', '',
              '| 指标 | ' + ' | '.join(f'{CFG_NAME[x]}（再 resampling）' for x in ctls) + ' | ' +
              ' | '.join(CFG_NAME[m] for m in moves) + ' |', '|' + ' --- |' * (1 + len(ctls) + len(moves))]
        L.append('| seed 数 | ' + ' | '.join(str(len(e[x])) for x in ctls) + ' | ' + ' | '.join(str(len(d[m])) for m in moves) + ' |')
        for key, lab, lower, sc, dg in METRICS:
            row = [fmt(st(e, x, key), sc, dg) for x in ctls]
            for m in moves:
                a, b = st(d, m, key), st(e, CONTROL[m], key)
                row.append(f'{fmt(a, sc, dg)} {SYM[compare(a, b, lower)]}')
            L.append(f'| {lab} | ' + ' | '.join(row) + ' |')
        L.append('')
    Path(args.out).write_text('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
