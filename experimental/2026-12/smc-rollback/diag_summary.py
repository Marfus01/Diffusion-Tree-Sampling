"""Tables of rollback_diag.py output: per class, moves averaged over resampling events and per-event rows.

Usage: python diag_summary.py <dir with diag_c*_K*_r*.json> [--out <summary.md>]
"""
import argparse
import json
import math
from pathlib import Path

ORDER = ('anc_last', 'anc_k1', 'noise_k1', 'two_k1', 'pcnfwd_k1', 'anc_k2', 'noise_k2', 'two_k2', 'pcnfwd_k2',
         'anc_k5', 'noise_k5', 'two_k5', 'pcnfwd_k5')


def mean(v):
    v = [x for x in v if x is not None and math.isfinite(x)]
    return sum(v) / len(v) if v else float('nan')


def class_tables(d):
    ev = d['events']
    lines = [f"### 类 {d['args']['target']}，K = {d['args']['K']}，{len(ev)} 次 resampling", '',
             '按 resampling 事件平均（log ρ、B、Δlog ψ 为各事件中位数的平均；距离为 RMS 像素距离，各事件中位数的平均）：', '',
             '| 移动 | 事件数 | 新状态数（NFE/槽位） | MH 接受率 | log 接受率 | 实际接受数/K | IS ESS/K | log ρ | B | Δlog ψ | $\\|x\'_t-x_t\\|$ | 接受加权距离 |',
             '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    names = [m for m in ORDER if any(m in e['moves'] for e in ev)]
    K = d['args']['K']
    for m in names:
        rows = [e['moves'][m] for e in ev if m in e['moves']]
        nfe = 'var' if m == 'anc_last' and len({r['nfe_per_slot'] for r in rows}) > 1 else rows[0]['nfe_per_slot']
        lines.append(f"| {m} | {len(rows)} | {nfe} | {mean([r['mh_accept'] for r in rows]):.4f} "
                     f"| {mean([r['log_mh_accept'] for r in rows]):.1f} | {mean([r['mh_accepted'] / K for r in rows]):.4f} "
                     f"| {mean([r['is_ess_frac'] for r in rows]):.4f} | {mean([r['log_rho']['0.5'] for r in rows]):.1f} "
                     f"| {mean([r['boundary']['0.5'] for r in rows]):.1f} | {mean([r['dlog_psi']['0.5'] for r in rows]):.2f} "
                     f"| {mean([r['rms_xj']['0.5'] for r in rows]):.3f} | {mean([r['rms_xj_accept_weighted'] for r in rows]):.4f} |")
    lines += ['', '逐事件（t 为剩余步数；A 为 rejection 版的零 NFE 接受率估计，NFE/样本 = (j-s)/A）：', '',
              '| t | ESS 前 | 父节点数 | 祖先间距离 | j-s | A（分摊） | A（标准） | NFE/样本（分摊） | anc_last 接受 | anc_k1 | noise_k1 | two_k1 | pcnfwd_k1 | noise_k1 的 B 中位数 / 标准差 |',
              '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for e in ev:
        mv, p = e['moves'], e['rejection']
        g = lambda m: f"{mv[m]['mh_accept']:.3f}" if m in mv else '—'
        nb = f"{mv['noise_k1']['boundary']['0.5']:.0f} / {mv['noise_k1']['boundary']['sd']:.0f}" if 'noise_k1' in mv else '—'
        lines.append(f"| {e['t']} | {e['ess_before']:.0f} | {e['n_parents']} | {e['rms_between_parents']['0.5']:.3f} "
                     f"| {p['cost_block']} | {p['A_split']:.2e} | {p['A_std']:.2e} | {p['nfe_per_sample_split']:.3g} "
                     f"| {g('anc_last')} | {g('anc_k1')} | {g('noise_k1')} | {g('two_k1')} | {g('pcnfwd_k1')} | {nb} |")
    tot_mh = sum(e['rejection']['cost_block'] for e in ev)
    tot_rej = sum(e['rejection']['nfe_per_sample_split'] for e in ev)
    tot_std = sum(e['rejection']['nfe_per_sample_std'] for e in ev)
    lines += ['', f"每槽位全部事件合计：MH/IS 版额外 NFE {tot_mh}，rejection 版期望额外 NFE {tot_rej:.3g}（分摊）、"
                  f"{tot_std:.3g}（标准），比值 {tot_rej / tot_mh:.3g} 与 {tot_std / tot_mh:.3g}；"
                  f"逐事件 1/A 的平均 {mean([1 / e['rejection']['A_split'] for e in ev]):.3g}。", '']
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dir')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    out = []
    for f in sorted(Path(args.dir).glob('diag_c*_K*_r*.json')):
        out += class_tables(json.loads(f.read_text()))
    text = '\n'.join(out)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + '\n')
    print(text)


if __name__ == '__main__':
    main()
