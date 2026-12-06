"""Tables of schedule_diag.py and schedule_eval.py output.

Rejection cost ratio: sum over events of (j - s) / A over sum of (j - s), i.e. the expected extra U-Net passes of the
rejection version per equally weighted particle relative to the MH / IS versions, A the split estimate.
Usage: python sched_summary.py <dir> [--out <summary.md>]
"""
import argparse
import json
import statistics
from pathlib import Path

SCHEMES = [('adapt_plain', '(a) adaptive'), ('fix40-30-20-10_plain', '(b) 每 10 步'),
           ('fix45-40-35-30-25-20-15-10-5_plain', '(c) 每 5 步'), ('adapt_das', '(d) DAS + adaptive'),
           ('fix40-30-20-10_das', '(e) DAS + 每 10 步'), ('fix45-40-35-30-25-20-15-10-5_das', '(f) DAS + 每 5 步')]
T_SHOW = (49, 48, 45, 40, 35, 30, 25, 20, 15, 10, 5, 2, 1)


def mean(v):
    return sum(v) / len(v) if v else float('nan')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dir')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    d = Path(args.dir)
    ev = {r['file'][4:-3]: r for r in json.loads((d / 'eval.json').read_text())}
    lines = ['| 类 | 方案 | resampling 次数 | 平均间隔 | resampling 前 ESS 中位数 | anc_last 接受率 | anc_last IS ESS/K | anc_last 加权位移 '
             '| pCN 接受率 | pCN IS ESS/K | pCN 加权位移 | rejection 成本比 | 终点 ESS | $N_{\\rm fam}(40)$ | $N_{\\rm fam}(5)$ | FID→π\\* | 准确率 |',
             '|' + ' --- |' * 17]
    for c in (1, 3):
        for key, label in SCHEMES:
            f = d / f'diag_c{c}_{key}.json'
            if not f.exists():
                continue
            g = json.loads(f.read_text())
            es = g['events']
            mv = lambda m, k: mean([e['moves'][m][k] for e in es])
            cost = sum(e['rejection']['nfe_per_sample_split'] for e in es) / max(sum(e['gap'] for e in es), 1)
            e2 = ev[f'c{c}_{key}']
            nf = g['end']['n_fam']
            lines.append(f"| {c} | {label} | {len(es)} | {mean([e['gap'] for e in es]):.2f} "
                         f"| {statistics.median([e['ess_before'] for e in es]) if es else float('nan'):.0f} "
                         f"| {mv('anc_last', 'mh_accept'):.3f} | {mv('anc_last', 'is_ess_frac'):.3f} | {mv('anc_last', 'rms_xj_accept_weighted'):.3f} "
                         f"| {mv('pcn_last', 'mh_accept'):.3f} | {mv('pcn_last', 'is_ess_frac'):.3f} | {mv('pcn_last', 'rms_xj_accept_weighted'):.3f} "
                         f"| {cost:.3g} | {g['end']['ess_final']:.0f} | {nf.get('40', float('nan')):.1f} | {nf.get('5', float('nan')):.1f} "
                         f"| {e2['fid_target']:.1f} | {100 * e2['heldout_acc']:.1f} |")
    lines += ['', '逐事件（t、间隔、ESS 前、父节点数、A、anc_last 与 pCN 接受率）：', '']
    for c in (1, 3):
        for key, label in SCHEMES:
            f = d / f'diag_c{c}_{key}.json'
            if not f.exists():
                continue
            es = json.loads(f.read_text())['events']
            lines.append(f"- 类 {c} {label}：" + '；'.join(
                f"t={e['t']} 间隔 {e['gap']} ESS {e['ess_before']:.0f} 父 {e['n_parents']} A {e['rejection']['A_split']:.2g} "
                f"接受 {e['moves']['anc_last']['mh_accept']:.2f}/{e['moves']['pcn_last']['mh_accept']:.2f}" for e in es))
    lines += ['', '逐步观察（不 resample 的 K=1000 base 链；增量从等权出发）：', '',
              '| 类 | t | $\\beta_t$（DAS） | $\\lambda\\log p$ 均值 | 其标准差 | 与上一步的相关 | $\\hat x_0$ 准确率 | 增量标准差（无 tempering） | 单步 ESS/K | 增量标准差（DAS） | 单步 ESS/K（DAS） |',
              '|' + ' --- |' * 11]
    for c in (1, 3):
        rows = {r['t']: r for r in json.loads((d / f'stepwise_c{c}_K1000_r0.json').read_text())['rows']}
        for t in T_SHOW:
            r = rows[t]
            cp = '—' if r['corr_prev'] is None else f"{r['corr_prev']:.3f}"
            lines.append(f"| {c} | {t} | {r['beta_das']:.3f} | {r['lr_mean']:.2f} | {r['lr_sd']:.2f} | {cp} | {100 * r['acc_x0c']:.1f} "
                         f"| {r['incr_sd_plain']:.3f} | {r['step_ess_frac_plain']:.3f} | {r['incr_sd_das']:.3f} | {r['step_ess_frac_das']:.3f} |")
    text = '\n'.join(lines)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + '\n')
    print(text)


if __name__ == '__main__':
    main()
