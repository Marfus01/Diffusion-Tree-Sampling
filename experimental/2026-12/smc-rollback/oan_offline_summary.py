"""Part A of ODE 终点加噪全节点打分的修正与 bridge 变体 from oan_offline.py: analysis/summary.md, analysis/tables.json.

Populations, truth and rescue metrics as odenoise_summary.py (budget_summary.Pop, FK + DAS, K = S = 128, equal weights,
plug-in lw = beta_t log psi_t). Estimators of a state from untempered log readings [S, n]:
  fwd8, bridge8, fwd1, bridge1  oan_offline.py at s' = oan.settings(t)[1], n = 16 (m = 8 / m = 1)
  half                          bridge, z = Tweedie mean, s' = floor(t / 2), n = 23
  ch23                          the first 23 one-step pilots of the time-profile run (k = 1, reading psi_{t-1})
  mj<M>, mj<M>e                 N trajectories of M bridge jumps to floor(t / 2), or to the last grid state (reading
                                log R(x_0)), (M, N) in oan_offline.MJ (M N = 24 passes per node)
  pb<k>                         N trajectories of k base steps, then one bridge jump to floor(t / 2), (k, N) in
                                oan_offline.PB ((k + 1) N passes per node; oan_offline_pb_c<c>.npz)
Ranking reading log mean_f exp(r_f) (Spearman with M per population, averaged over populations); rescue score (F1)
lH = beta_t log mean_f exp(r_f): precision, MR, NRM at phi = 1 pooled over populations (budget_lib.rescue_sums,
metrics) and the post-selection second moment m(H)/m* of full usage (geometric mean over populations).
Paired bootstrap: per (class, population) --boot resamples of the 128 trajectories shared by every estimator; 95%
percentile intervals of the differences in PAIRS (log ratio for the second moment).
Usage: python oan_offline_summary.py --root <oan_offline run> --budget <time-profile run> [--boot 1000]
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from budget_lib import boot_mult, log_second_moment, metrics, rescue_sums
from budget_summary import Pop, beta, load
from oan_offline import MJ, PB
from odenoise_summary import spearman_mult

CLASSES = (1, 3)
MJ_EST = tuple(f'mj{M}{w}' for M, _ in MJ for w in ('', 'e'))
PB_EST = tuple(f'pb{k}' for k, _ in PB)
EST = ('fwd8', 'bridge8', 'fwd1', 'bridge1', 'half', 'ch23') + MJ_EST + PB_EST
NAME = {'fwd8': '前向加噪 m=8', 'bridge8': 'bridge m=8', 'fwd1': '前向加噪 m=1', 'bridge1': 'bridge m=1',
        'half': 'bridge m=1, s=t/2, n=23', 'ch23': '一步 children N=23'}
NAME.update({f'mj{M}': f'多跳 bridge ({M},{N})→t/2' for M, N in MJ})
NAME.update({f'mj{M}e': f'多跳 bridge ({M},{N})→终点' for M, N in MJ})
NAME.update({f'pb{k}': f'pilot {k} 步 + bridge, n={N}' for k, N in PB})
PAIRS = (('bridge8', 'fwd8'), ('bridge1', 'fwd1'), ('fwd1', 'fwd8'), ('bridge1', 'bridge8'), ('half', 'ch23'),
         ('half', 'bridge1')) + tuple(p for M, _ in MJ for p in ((f'mj{M}', 'half'), (f'mj{M}', 'ch23'),
                                                                   (f'mj{M}', f'mj{M}e'))) + tuple(
    p for k, _ in PB for p in ((f'pb{k}', 'half'), (f'pb{k}', 'mj2'), (f'pb{k}', 'ch23')))
STATS = ('rho', 'prec', 'MR', 'NRM', 'lsm')


def lme(r):
    return logsumexp(r, -1) - np.log(r.shape[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--budget', required=True)
    ap.add_argument('--boot', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    root = Path(a.root)
    rng = np.random.default_rng(a.seed)
    bd = load(Path(a.budget))
    out = root / 'analysis'
    out.mkdir(exist_ok=True)
    od = {c: dict(np.load(root / f'oan_offline_c{c}.npz')) for c in CLASSES}
    for c in CLASSES:
        od[c].update(np.load(root / f'oan_offline_pb_c{c}.npz'))
    info = {c: json.loads((root / f'oan_offline_c{c}.json').read_text()) for c in CLASSES}
    ts, ms = [int(t) for t in od[1]['ts']], [int(m) for m in od[1]['ms']]
    npop = len(od[1]['seeds'])
    S = od[1]['fwd'].shape[3]
    mult = {c: [boot_mult(S, a.boot, rng) for _ in range(npop)] for c in CLASSES}
    tables = {}
    lines = ['# 前向加噪与 bridge 的离线比较：汇总', '',
             'replay：前向加噪读数与 odenoise.py 存档的最大差 ' + ', '.join(
                 f'类 {c} {max(info[c]["replay_fwd_maxdiff"].values()):.2g}' for c in CLASSES) +
             '；Tweedie 读数最大差 ' + ', '.join(f'类 {c} {max(info[c]["replay_tweedie_maxdiff"].values()):.2g}'
                                         for c in CLASSES), '',
             '| 类 | $t$ | $s\'$ | 估值 | Spearman | 精确率 | MR | NRM | $\\mathfrak m/\\mathfrak m^\\star$ |',
             '|---|---|---|---|---|---|---|---|---|']
    diff_lines = ['', '## 配对差值（95% 区间）', '',
                  '| 类 | $t$ | 比较 | ΔSpearman | Δ精确率 | ΔMR | ΔNRM | 二阶矩比值 |', '|---|---|---|---|---|---|---|---|']
    for c in CLASSES:
        for ti, t in enumerate(ts):
            tb = bd[c]['ts'].index(t)
            pops = [Pop(bd[c], pi, tb, 'das') for pi in range(npop)]
            raw = {}
            for pi in range(npop):
                assert np.array_equal(bd[c]['tweedie'][pi, tb], pops[pi].logpsi)
                for mi, m in enumerate(ms):
                    raw.setdefault(f'fwd{m}', []).append(od[c]['fwd'][pi, ti, mi].astype(np.float64))
                    raw.setdefault(f'bridge{m}', []).append(od[c]['bridge'][pi, ti, mi].astype(np.float64))
                raw.setdefault('half', []).append(od[c]['half'][pi, ti].astype(np.float64))
                raw.setdefault('ch23', []).append(bd[c]['pil_k1'][pi, tb][:, :23].astype(np.float64))
                for M, _ in MJ:
                    raw.setdefault(f'mj{M}', []).append(od[c][f'mj{M}_mid'][pi, ti].astype(np.float64))
                    raw.setdefault(f'mj{M}e', []).append(od[c][f'mj{M}_end'][pi, ti].astype(np.float64))
                for k, _ in PB:
                    raw.setdefault(f'pb{k}', []).append(od[c][f'pb{k}'][pi, ti].astype(np.float64))
            bt = beta(t, 'das')
            res = {}
            for e in EST:
                acc, rho, lsm = 0.0, 0.0, 0.0
                for pi, P in enumerate(pops):
                    mm = mult[c][pi]
                    lH = bt * lme(raw[e][pi])
                    acc = acc + rescue_sums(P.lw, P.lq, lH[None], S, mm, (1.0,))[1.0]
                    rho = rho + spearman_mult(lme(raw[e][pi])[None], P.lq, mm)[:, 0]
                    lsm = lsm + log_second_moment(lH, P.lq, P.lS, mm)
                mt = metrics(acc)
                res[e] = {'rho': rho / npop, 'prec': mt['prec'], 'MR': mt['MR'], 'NRM': mt['NRM'], 'lsm': lsm / npop}
            s_t = int(od[c]['ss'][ti])
            tables[f'c{c}_t{t}'] = {'s': s_t, 'point': {e: {k: float(v[0]) for k, v in r.items()} for e, r in res.items()},
                                    'diff': {}}
            for e in EST:
                p = tables[f'c{c}_t{t}']['point'][e]
                sp = {'half': f'{t // 2}', 'ch23': f'{t - 1}'}.get(e, f'{s_t}')
                if e.startswith('pb'):
                    sp = f'{t // 2}'
                if e.startswith('mj'):
                    sp = '0' if e.endswith('e') else f'{t // 2}'
                lines.append(f"| {c} | {t} | {sp} | {NAME[e]} | {p['rho']:.2f} | {p['prec']:.2f} | {p['MR']:.2f} | "
                             f"{p['NRM']:.2f} | {np.exp(p['lsm']):.3g} |")
            for x, y in PAIRS:
                cells = []
                dd = {}
                for k in STATS:
                    d = res[x][k] - res[y][k]
                    lo, hi = np.nanpercentile(d[1:], [2.5, 97.5])
                    dd[k] = [float(d[0]), float(lo), float(hi)]
                    if k == 'lsm':
                        cells.append(f'{np.exp(d[0]):.2f} [{np.exp(lo):.2f}, {np.exp(hi):.2f}]')
                    else:
                        cells.append(f'{d[0]:+.2f} [{lo:+.2f}, {hi:+.2f}]')
                tables[f'c{c}_t{t}']['diff'][f'{x}-{y}'] = dd
                diff_lines.append(f'| {c} | {t} | {NAME[x]} − {NAME[y]} | ' + ' | '.join(cells) + ' |')
    sel = ['', '## 多跳 bridge 的选择：NRM 在 12 格上的平均', '', '| $(M,N)$ | 平均 NRM（→t/2） | 平均 NRM（→终点） |', '|---|---|---|']
    avg = {}
    for M, N in MJ:
        v = [tables[k]['point'][f'mj{M}']['NRM'] for k in tables]
        ve = [tables[k]['point'][f'mj{M}e']['NRM'] for k in tables]
        avg[f'mj{M}n{N}'] = float(np.mean(v))
        sel.append(f'| ({M},{N}) | {np.mean(v):.3f} | {np.mean(ve):.3f} |')
    best = max(avg, key=avg.get)
    sel += ['', f'选中：{best}', '', '## pilot + bridge 的选择：NRM 在 12 格上的平均', '', '| $k$ | $n$ | 平均 NRM |', '|---|---|---|']
    avg_pb = {}
    for k, N in PB:
        avg_pb[f'pb{k}n{N}'] = float(np.mean([tables[key]['point'][f'pb{k}']['NRM'] for key in tables]))
        sel.append(f'| {k} | {N} | {avg_pb[f"pb{k}n{N}"]:.3f} |')
    best_pb = max(avg_pb, key=avg_pb.get)
    sel += ['', f'选中：{best_pb}']
    tables['mj_selection'] = {'avg_nrm_mid': avg, 'best': best}
    tables['pb_selection'] = {'avg_nrm': avg_pb, 'best': best_pb}
    (out / 'summary.md').write_text('\n'.join(lines + diff_lines + sel) + '\n')
    (out / 'tables.json').write_text(json.dumps(tables, indent=1))
    print(f'wrote {out / "summary.md"}')


if __name__ == '__main__':
    main()
