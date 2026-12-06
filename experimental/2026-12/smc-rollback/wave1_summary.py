"""Tables of wave 1 from units/*.json (实验计划 §4, §5): per K, group and class the main metrics, the pi*_0 metrics,
the secondary metrics and the move diagnostics (mean ± sd over seeds), the NFE alignment, the verdict of every move
against the particle-count control of equal NFE, and the ordering of the configs.

Ordering rule (§5): a and b are ordered when |mean_a - mean_b| > 2 sqrt((sd_a^2 + sd_b^2) / n), n the smaller seed
count; otherwise tied. Verdict: a move is effective when, on the pi*_0 KID or on the pi*_0 CMMD, it is better than
its control in at least one class and not worse in the other (a single class where only one was run).
Usage: python wave1_summary.py --root <run dir> --out <summary.md> [--csv <units.csv>]
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

GROUP_NAME = {'fk': 'FK-SMC', 'das': 'FK + DAS tempering'}
CFG_NAME = {'base': 'baseline', 'kp': "加粒子 K'", 'restart': '+ Restart 无修正', 'multichild': '+ multi-child',
            'is': '+ 一次性 + IS', 'mh': '+ 一次性 + MH', 'seqmh': '+ 逐次 + MH', 'pcn': '+ 一次性 + pCN',
            'look': '+ lookahead k=2', 'kpp': "加粒子 K''", 'rej': '+ 逐次 + rejection', 'kppp': "加粒子 K'''"}
ORDER = ['base', 'kp', 'restart', 'multichild', 'is', 'mh', 'seqmh', 'pcn', 'look', 'kpp', 'rej', 'kppp']
CONTROL = {'restart': 'kp', 'multichild': 'kp', 'is': 'kp', 'mh': 'kp', 'seqmh': 'kp', 'pcn': 'kp', 'look': 'kpp',
           'rej': 'kppp'}
LEVELS = (1000, 16, 64, 250)
# (key, label, lower is better, scale, digits)
MAIN = [('fid_real', 'FID（真实图像）', True, 1, 1), ('cmmd_real', 'CMMD（真实图像）×10³', True, 1, 3),
        ('held_acc', '留出 ConvNeXt 准确率 %', False, 100, 1)]
PISTAR = [('kid_pi', 'KID→π\\* ×10³', True, 1, 2), ('cmmd_pi', 'CMMD→π\\* ×10³', True, 1, 3)]
SECOND = [('log_r_dev', 'reward 偏差', None, 1, 3), ('distinct', '不重复样本数', False, 1, 0),
          ('clip_div', 'CLIP 多样性', False, 1, 3), ('nfam40', 'N_fam(40)', False, 1, 2), ('nfam5', 'N_fam(5)', False, 1, 2),
          ('ess_frac', '终点 ESS/K', False, 1, 3), ('n_res', 'resampling 次数', None, 1, 1),
          ('guide_acc', '引导分类器准确率 %', False, 100, 1)]
MOVE = [('mean_a', 'E[min(1,ρ)]', 3), ('accept', 'MH 实际接受率', 3), ('is_ess_frac', 'IS 的 ESS/K', 3),
        ('disp', '位移 RMS', 3), ('disp_aw', '按接受概率加权的位移', 3), ('gap', '平均回退步数', 2),
        ('rej_accept_rate', 'rejection 接受率', 4), ('rej_attempts_run', 'rejection 尝试数/运行', 0),
        ('rej_capped_runs', '触及上限的事件（运行×事件）', 0), ('rej_filled', '上限处补位槽数', 0)]


def flat(r):
    m, mv, u = r['metrics'], r['moves'], r['unit']
    row = {**m, 'nfe_run': r['nfe_per_run'], 'nfe_ratio': r['nfe_per_run_ratio_base'], 'K_run': r['K_run'],
           'nfam40': r['n_fam_mean'].get('40'), 'nfam5': r['n_fam_mean'].get('5'), 'ess': r['ess_final_mean'],
           'ess_frac': r['ess_final_frac_mean'], 'n_res': r['n_resample_mean'], 'sec': r['seconds_sample'] + r['seconds_eval'],
           'sec_sample': r['seconds_sample'], 'sec_eval': r['seconds_eval']}
    for k in ('mean_a', 'accept', 'is_ess_frac', 'disp', 'disp_aw', 'gap', 'rej_accept_rate', 'rej_capped_runs', 'rej_filled'):
        if mv.get(k) is not None:
            row[k] = mv[k]
    if 'rej_attempts' in mv:
        row['rej_attempts_run'] = mv['rej_attempts'] / u['R']
    return row


def stats(vals):
    v = [x for x in vals if x is not None]
    if not v:
        return None
    mu = sum(v) / len(v)
    sd = math.sqrt(sum((x - mu) ** 2 for x in v) / (len(v) - 1)) if len(v) > 1 else 0.0
    return mu, sd, len(v)


def fmt(s, scale=1, digits=3):
    if s is None:
        return '—'
    mu, sd, _ = s
    return f'{mu * scale:.{digits}f} ± {sd * scale:.{digits}f}'


def compare(a, b, lower):
    """+1 when a is better than b, -1 when worse, 0 when tied (§5)."""
    if a is None or b is None:
        return None
    n = min(a[2], b[2])
    thr = 2 * math.sqrt((a[1] ** 2 + b[1] ** 2) / n)
    d = a[0] - b[0]
    if abs(d) <= thr:
        return 0
    return (1 if d < 0 else -1) * (1 if lower else -1)


def ordering(cells, key, lower):
    items = sorted(((c, s) for c, s in cells.items() if s is not None), key=lambda t: t[1][0] * (1 if lower else -1))
    out = []
    for i, (c, s) in enumerate(items):
        if i:
            out.append(' > ' if compare(items[i - 1][1], s, lower) == 1 else ' ≈ ')
        out.append(CFG_NAME[c])
    return ''.join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--csv', default=None)
    args = ap.parse_args()
    rows = []
    for p in sorted(Path(args.root, 'units').glob('*.json')):
        r = json.loads(p.read_text())
        rows.append((r['unit'], flat(r), r))
    data = defaultdict(lambda: defaultdict(list))
    for u, f, _ in rows:
        data[(u['K'], u['group'], u['cls'])][u['cfg']].append(f)
    if args.csv:
        keys = sorted({k for _, f, _ in rows for k in f})
        with open(args.csv, 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(['name', 'group', 'cls', 'K', 'cfg', 'seed', 'R'] + keys)
            for u, f, _ in rows:
                w.writerow([u['name'], u['group'], u['cls'], u['K'], u['cfg'], u['seed'], u['R']] + [f.get(k) for k in keys])
    commits = sorted({r['commit'] for _, _, r in rows})
    sec = sum(f['sec'] for _, f, _ in rows)
    L = [f'# 回退移动 wave 1 汇总', '',
         f'评测样本组数：{len(rows)}；代码 commit：{", ".join(c[:7] for c in commits)}；各组采样与评测用时合计 {sec / 3600:.2f} 卡时'
         '（不含作业启动、模型加载与排队等待）。', '',
         '每组评测样本为 1000 个等权样本：$K<1000$ 时由 $\\lceil1000/K\\rceil$ 次独立运行各按终点权重 multinomial 抽 $K$ 个后合并、取前 1000 个'
         "（加粒子配置每次运行的粒子数为 $K'$、$K''$、$K'''$，每次运行同样抽 $K$ 个）。均值 ± 标准差取自各 seed（$K=1000$ 为 6 个，其余 3 个）。"
         "排序与判定按实验计划 §5：两配置之差超过 $2\\sqrt{(\\mathrm{sd}_a^2+\\mathrm{sd}_b^2)/n}$ 才排序；某改造在 π\\* 参照的 KID 或 CMMD 上至少一类优于"
         "同 NFE 的加粒子且另一类不劣，记为有效。", '']
    # verdict overview
    L += ['## 判定总览', '',
          '每格为该改造相对同 NFE 加粒子的判定；括号内为类 1 / 类 3 的 KID→π\\*、CMMD→π\\* 比较（+ 优，− 劣，0 持平，· 未跑）。', '',
          '| K | 组 | ' + ' | '.join(CFG_NAME[c] for c in CONTROL) + ' |', '|' + ' --- |' * (2 + len(CONTROL))]
    verdicts = {}
    for K in LEVELS:
        for g in ('fk', 'das'):
            cells = []
            for m, ctl in CONTROL.items():
                per = {}
                for c in (1, 3):
                    d = data.get((K, g, c), {})
                    if m not in d or ctl not in d:
                        continue
                    per[c] = tuple(compare(stats([f[k] for f in d[m]]), stats([f[k] for f in d[ctl]]), True)
                                   for k in ('kid_pi', 'cmmd_pi'))
                if not per:
                    cells.append('—')
                    continue
                eff = False
                for t in range(2):
                    vals = [per[c][t] for c in per]
                    if any(v == 1 for v in vals) and all(v is not None and v >= 0 for v in vals):
                        eff = True
                worse = any(v == -1 for c in per for v in per[c])
                verdict = '有效' if eff else ('劣于对照' if worse and not any(v == 1 for c in per for v in per[c]) else '未分开' if not worse else '混合')
                sym = lambda v: {1: '+', -1: '−', 0: '0', None: '·'}[v]
                detail = ' / '.join(''.join(sym(v) for v in per[c]) if c in per else '··' for c in (1, 3))
                verdicts[(K, g, m)] = verdict
                cells.append(f'{verdict}（{detail}）')
            if any(x != '—' for x in cells):
                L.append(f'| {K} | {GROUP_NAME[g]} | ' + ' | '.join(cells) + ' |')
    L += ['', '「混合」：KID 与 CMMD 的方向不一致或一类优一类劣，不满足有效的条件。', '']
    # NFE alignment
    L += ['## NFE 与对齐', '',
          "每次运行的实际 NFE 除以 baseline（$50K$）。$K'$ 取 multi-child、一次性 IS / MH / pCN、逐次 MH 各 seed 的平均 NFE，$K''$ 取 lookahead，$K'''$ 取逐次 + rejection。", '',
          "| K | 组 | 类 | K' | K'' | K''' | " + ' | '.join(CFG_NAME[c] for c in ORDER if c != 'base') + ' |',
          '|' + ' --- |' * (6 + len(ORDER) - 1)]
    for K in LEVELS:
        for g in ('fk', 'das'):
            for c in (1, 3):
                d = data.get((K, g, c))
                if not d:
                    continue
                kk = [str(d[k][0]['K_run']) if k in d else '—' for k in ('kp', 'kpp', 'kppp')]
                L.append(f'| {K} | {GROUP_NAME[g]} | {c} | ' + ' | '.join(kk) + ' | ' +
                         ' | '.join(fmt(stats([f['nfe_ratio'] for f in d[m]]), 1, 2) if m in d else '—'
                                    for m in ORDER if m != 'base') + ' |')
    L.append('')
    for K in LEVELS:
        if not any(k[0] == K for k in data):
            continue
        L += [f'## K = {K}', '']
        for g in ('fk', 'das'):
            for c in (1, 3):
                d = data.get((K, g, c))
                if not d:
                    continue
                cfgs = [m for m in ORDER if m in d]
                L += [f'### {GROUP_NAME[g]}，类 {c}（K = {K}）', '']
                head = '| 指标 | ' + ' | '.join(CFG_NAME[m] for m in cfgs) + ' |'
                sep = '|' + ' --- |' * (len(cfgs) + 1)
                L += ['主指标与 π\\* 参照：', '', head, sep]
                L.append('| seed 数 | ' + ' | '.join(str(len(d[m])) for m in cfgs) + ' |')
                for key, lab, _, sc, dg in MAIN + PISTAR:
                    L.append(f'| {lab} | ' + ' | '.join(fmt(stats([f[key] for f in d[m]]), sc, dg) for m in cfgs) + ' |')
                L += ['', '副指标：', '', head, sep]
                for key, lab, _, sc, dg in SECOND:
                    L.append(f'| {lab} | ' + ' | '.join(fmt(stats([f.get(key) for f in d[m]]), sc, dg) for m in cfgs) + ' |')
                mv = [m for m in cfgs if m not in ('base', 'kp', 'kpp', 'kppp')]
                L += ['', '移动诊断：', '', '| 指标 | ' + ' | '.join(CFG_NAME[m] for m in mv) + ' |', '|' + ' --- |' * (len(mv) + 1)]
                for key, lab, dg in MOVE:
                    vals = [fmt(stats([f.get(key) for f in d[m]]), 1, dg) for m in mv]
                    if any(v != '—' for v in vals):
                        L.append(f'| {lab} | ' + ' | '.join(vals) + ' |')
                L += ['', '排序（好者在前；「>」差异超过 seed 间波动，「≈」未分开）：', '']
                for key, lab, lower, _, _ in PISTAR + MAIN:
                    L.append(f'- {lab}：' + ordering({m: stats([f[key] for f in d[m]]) for m in cfgs}, key, lower))
                L += ['', '相对同 NFE 加粒子（KID→π\\* / CMMD→π\\*；+ 优，− 劣，0 持平）：', '']
                for m, ctl in CONTROL.items():
                    if m in d and ctl in d:
                        res = []
                        for key in ('kid_pi', 'cmmd_pi'):
                            a, b = stats([f[key] for f in d[m]]), stats([f[key] for f in d[ctl]])
                            v = compare(a, b, True)
                            res.append(f"{ {1: '+', -1: '−', 0: '0'}[v] }（{a[0]:.3f} 对 {b[0]:.3f}）")
                        L.append(f'- {CFG_NAME[m]} 对 {CFG_NAME[ctl]}：KID {res[0]}，CMMD {res[1]}')
                L.append('')
    Path(args.out).write_text('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
