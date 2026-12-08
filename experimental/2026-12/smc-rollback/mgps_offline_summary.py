"""MGPS 中点估值的离线检验 from mgps_offline.py: analysis/summary.md, analysis/tables.json.

Populations, truth and rescue metrics as oan_offline_summary.py (FK + DAS, K = S = 128, equal weights, plug-in
lw = beta_t log psi_t). Estimators (log M_hat per state, repetition 0): self, parent (log mean exp of the N_SELF
readings), vi_is_J<J>, vi_elbo_J<J> per (J, n) of mgps_offline.py, and ch23 (the first 23 one-step pilots of the
time-profile run). Spearman of log M_hat with M; F1 shares lH = beta_t log M_hat: precision, MR, NRM at phi = 1 and
the post-selection second moment; paired bootstrap intervals against self and against ch23.
Variance diagnostic per (class, t) for self, parent and vi_is at J0: within-node sd of log M_hat over the R
repetitions (root mean square over nodes) and between-node sd of the repetition-mean log M_hat (per population,
averaged).
Usage: python mgps_offline_summary.py --root <mgps_offline run> --budget <time-profile run> [--boot 1000]
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from budget_lib import boot_mult, log_second_moment, metrics, rescue_sums
from budget_summary import Pop, beta, load
from odenoise_summary import spearman_mult

CLASSES = (1, 3)
STATS = ('rho', 'prec', 'MR', 'NRM', 'lsm')


def lme(r, axis=-1):
    return logsumexp(r, axis) - np.log(r.shape[axis])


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
    md = {c: np.load(root / f'mgps_offline_c{c}.npz') for c in CLASSES}
    info = {c: json.loads((root / f'mgps_offline_c{c}.json').read_text()) for c in CLASSES}
    ts = [int(t) for t in md[1]['ts']]
    Js, ns = [int(x) for x in md[1]['Js']], [int(x) for x in md[1]['ns']]
    J0 = info[1]['J0']
    assert all([int(x) for x in md[c]['Js']] == Js and [int(x) for x in md[c]['ns']] == ns and info[c]['J0'] == J0
               for c in CLASSES), 'the classes must share the (J, n) plans'
    npop = len(md[1]['seeds'])
    S = md[1]['self'].shape[3]
    est = ['self', 'parent'] + [f'vi_is_J{J}' for J in Js] + [f'vi_elbo_J{J}' for J in Js] + ['ch23']
    name = {'self': '自锚 bridge', 'parent': '父锚 bridge', 'ch23': '一步 children N=23'}
    name.update({f'vi_is_J{J}': f'VI–IS J={J}, n={m}' for J, m in zip(Js, ns)})
    name.update({f'vi_elbo_J{J}': f'VI–ELBO J={J}, n={m}' for J, m in zip(Js, ns)})
    mult = {c: [boot_mult(S, a.boot, rng) for _ in range(npop)] for c in CLASSES}
    tables = {}
    lines = ['# MGPS 中点估值的离线检验：汇总', '',
             f"c_vjp：类 1 {info[1]['c_vjp']:.2f}，类 3 {info[3]['c_vjp']:.2f}；(J, n)：{info[1]['plans']}，"
             f"未能放入预算：{info[1]['skipped']}；J0 = {J0}。",
             '自锚 bridge 重复 0 与 oan_offline 的 half 读数最大差：' + ', '.join(
                 f"类 {c} {max(info[c]['self_vs_half_maxdiff'].values()):.2g}" for c in CLASSES), '',
             '| 类 | $t$ | 估值 | Spearman | 精确率 | MR | NRM | $\\mathfrak m/\\mathfrak m^\\star$ |', '|---|---|---|---|---|---|---|---|']
    dl = ['', '## 配对差值（95% 区间）', '', '| 类 | $t$ | 比较 | ΔSpearman | Δ精确率 | ΔMR | ΔNRM | 二阶矩比值 |',
          '|---|---|---|---|---|---|---|---|']
    vl = ['', '## 方差诊断：节点内 / 节点间 $\\log\\widehat M$ 的标准差', '',
          '| 类 | $t$ | 自锚 bridge | 父锚 bridge | VI–IS J0 |', '|---|---|---|---|---|']
    for c in CLASSES:
        for ti, t in enumerate(ts):
            tb = bd[c]['ts'].index(t)
            pops = [Pop(bd[c], pi, tb, 'das') for pi in range(npop)]
            lm = {e: [] for e in est}
            for pi in range(npop):
                lm['self'].append(lme(md[c]['self'][pi, ti, 0].astype(np.float64)))
                lm['parent'].append(lme(md[c]['parent'][pi, ti, 0].astype(np.float64)))
                for li, J in enumerate(Js):
                    lm[f'vi_is_J{J}'].append(md[c]['vi_is'][pi, ti, li, 0])
                    lm[f'vi_elbo_J{J}'].append(md[c]['vi_elbo'][pi, ti, li, 0])
                lm['ch23'].append(lme(bd[c]['pil_k1'][pi, tb][:, :23].astype(np.float64)))
            bt = beta(t, 'das')
            res = {}
            for e in est:
                acc, rho, lsm = 0.0, 0.0, 0.0
                for pi, P in enumerate(pops):
                    mm = mult[c][pi]
                    lH = bt * lm[e][pi]
                    acc = acc + rescue_sums(P.lw, P.lq, lH[None], S, mm, (1.0,))[1.0]
                    rho = rho + spearman_mult(lm[e][pi][None], P.lq, mm)[:, 0]
                    lsm = lsm + log_second_moment(lH, P.lq, P.lS, mm)
                mt = metrics(acc)
                res[e] = {'rho': rho / npop, 'prec': mt['prec'], 'MR': mt['MR'], 'NRM': mt['NRM'], 'lsm': lsm / npop}
            key = f'c{c}_t{t}'
            tables[key] = {'point': {e: {k: float(v[0]) for k, v in r.items()} for e, r in res.items()}, 'diff': {},
                           'var': {}}
            for e in est:
                p = tables[key]['point'][e]
                lines.append(f"| {c} | {t} | {name[e]} | {p['rho']:.2f} | {p['prec']:.2f} | {p['MR']:.2f} | "
                             f"{p['NRM']:.2f} | {np.exp(p['lsm']):.3g} |")
            for x in est:
                for y in ('self', 'ch23'):
                    if x in ('self', 'ch23') and (x == y or x == 'ch23'):
                        continue
                    cells, dd = [], {}
                    for k in STATS:
                        df = res[x][k] - res[y][k]
                        lo, hi = np.nanpercentile(df[1:], [2.5, 97.5])
                        dd[k] = [float(df[0]), float(lo), float(hi)]
                        cells.append(f'{np.exp(df[0]):.2f} [{np.exp(lo):.2f}, {np.exp(hi):.2f}]' if k == 'lsm'
                                     else f'{df[0]:+.2f} [{lo:+.2f}, {hi:+.2f}]')
                    tables[key]['diff'][f'{x}-{y}'] = dd
                    dl.append(f'| {c} | {t} | {name[x]} − {name[y]} | ' + ' | '.join(cells) + ' |')
            vcells = []
            li0 = Js.index(J0)
            for e, arr in (('self', lme(md[c]['self'][:, ti].astype(np.float64))),
                           ('parent', lme(md[c]['parent'][:, ti].astype(np.float64))),
                           ('vi_is', md[c]['vi_is'][:, ti, li0])):
                within = float(np.sqrt((arr.std(1, ddof=1) ** 2).mean()))
                between = float(np.mean([arr[pi].mean(0).std(ddof=1) for pi in range(npop)]))
                tables[key]['var'][e] = [within, between]
                vcells.append(f'{within:.3f} / {between:.3f}')
            vl.append(f'| {c} | {t} | ' + ' | '.join(vcells) + ' |')
    (out / 'summary.md').write_text('\n'.join(lines + dl + vl) + '\n')
    (out / 'tables.json').write_text(json.dumps(tables, indent=1))
    print(f'wrote {out / "summary.md"}')


if __name__ == '__main__':
    main()
