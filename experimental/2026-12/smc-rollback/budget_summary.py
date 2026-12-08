"""Stages 1-3 of the per-time lookahead budget (lookahead 预算的时刻刻画_实验计划 §4-§6) from budget.py:
analysis/summary.md, analysis/units.csv, analysis/configs.csv, analysis/schedule.json, analysis/tables.json,
analysis/figs/*.png.

Populations: per (class c, seed, t) the S = K = 128 states of budget.py with equal weights; shares, killed set,
true and pilot rescue as budget_lib. Settings (plug-in log score lw, pilot reading at t' = t - k, end: R):
  das    lw = beta_t log psi_t, reading psi_{t'}^beta_{t'} (beta = 1 at end)      FK + DAS, main setting
  das_u  lw = beta_t log psi_t, reading psi_{t'}                                    FK + DAS, untempered pilots
  fk     lw = log psi_t, reading psi_{t'}                                           FK-SMC
  beta_t = min(1, 2^((n - t) / (rho n)) - 1), rho = wave1_plan.GROUPS['das'], n = 50; lq = log M, M the mean of the
  B = 64 rollout rewards, S the mean of their squares.
Stage 1 (per population, then the mean over populations; second-moment ratios: geometric mean): TV(p, q),
  Spearman(psi, M), E|D|, E|T|, m_T = sum kappa q 1[T], O = {K p >= 1, p >= 2 q}, |O|, m_O = sum_O (p - q),
  ESS/K = 1 / (K sum p^2), m(p)/m*. Noise floor (superscript 0): p from the first 32 rollouts, q from the last 32,
  and the reverse, averaged. Event share at t: fraction of the ESS-triggered events of the baseline runs of
  smc-lookahead-vr (FK + DAS for das, FK-SMC for fk; K = 16, 64; seeds 0-2) at t; in the event range when
  positive. Needs rescue: m_T - m_T^0 >= GAP and in the event range; over-copying: m_O - m_O^0 >= GAP.
Stage 2 (pooled over populations, averaged over the F / n disjoint pilot subsets): precision, recall, mass recall
  MR, net rescued mass NRM (budget_lib.metrics) for n in NS, k in KS with t - k > 1 and k = end, prescreen phi in
  PHIS; cost per event C = (mean over populations of the selected kappa) n k, k = end costing t - 1; full usage
  costs K n k and has the rescue metrics of phi = 1 plus m(H)/m* (mean over subsets, geometric mean over
  populations). Halves: pilot = first 32 rollouts, truth = last 32, and the reverse, metrics averaged over the two
  directions; plug-in killed set.
Stage 3 (das and fk): reference REF = (32, end, 1). Pareto frontier of the prescreen configurations in (C, MR).
  Schedules over the times that need rescue in at least one class; per class only cells that need rescue with
  pooled E|T| >= T_MIN; per t the costlier of the classes' picks; equal neighbouring times merged into segments.
  provisional  MR >= 0.8 MR_ref (cheap tier 0.5) and precision >= precision_ref - 0.1; least C, ties to smaller k
  net mass     NRM >= 0.8 NRM_ref (cheap tier 0.5), defined when NRM_ref > 0; least C, ties to smaller k
  full-node    g = (log m(p) - log m(n, k)) / (log m(p) - log m_ref) >= 0.8, defined when m_ref < m(p); least K n k,
               ties to smaller k
Bootstrap (das and fk): per population --boot resamples of the 128 trajectories, the same multiplicities at every t
  and configuration (paired); percentile 95% intervals for the stage-1 gaps, and for the provisional picks the MR
  difference to the reference and to the neighbouring frontier configurations.
K = 16 (das): each population split by trajectory index into 8 subpopulations of 16 states; the provisional picks
  and the reference recomputed with K = 16, pooled over the 32 subpopulations.
Usage: python budget_summary.py --root <budget run> --events <smc-lookahead-vr run> [--boot 2000]
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

import wave1_plan as plan  # noqa: E402
from budget_lib import (boot_mult, halves_sums, killed_truth, log_second_moment, metrics, rescue_sums,  # noqa: E402
                        shares, subset_means)

N = plan.N_STEPS
RHO = plan.GROUPS['das']
CLASSES = (1, 3)
NS = (1, 2, 4, 8, 16, 32)
KS = (1, 2, 4, 8, 16)
PHIS = (0.25, 0.5, 1.0)
SETTINGS = ('das', 'das_u', 'fk')
GAP = 0.05
T_MIN = 20.0
REF = (32, 'end', 1.0)
TIERS = (0.8, 0.5)
BLUE, ORANGE, AQUA, YELLOW, VIOLET, GRAY, RED, GREEN = ('#257de0', '#f47230', '#00b894', '#f2a600', '#6a4ce2',
                                                       '#7a7a7a', '#d63c3c', '#2e8b57')
KCOL = {1: BLUE, 2: AQUA, 4: ORANGE, 8: VIOLET, 16: YELLOW, 'end': RED}


def beta(t, setting):
    return 1.0 if setting == 'fk' else min(1.0, 2 ** ((N - t) / (RHO * N)) - 1)


def kvalid(t):
    return [k for k in KS if t - k > 1] + ['end']


def keff(k, t):
    return t - 1 if k == 'end' else k


def load(root):
    data = {}
    for c in CLASSES:
        seeds = sorted(int(p.stem.split('_s')[1]) for p in root.glob(f'budget_c{c}_s*.npz'))
        fs = [np.load(root / f'budget_c{c}_s{s}.npz') for s in seeds]
        info = [json.loads((root / f'budget_c{c}_s{s}.json').read_text()) for s in seeds]
        ts = [int(t) for t in fs[0]['ts']]
        assert all([int(t) for t in f['ts']] == ts for f in fs)
        d = {'seeds': seeds, 'ts': ts, 'info': info}
        for key in ['tweedie', 'mc', 'truth_src', 'pil_end'] + [f'pil_k{k}' for k in KS]:
            d[key] = np.stack([f[key] for f in fs])
        data[c] = d
    return data


class Pop:
    """One population (class, seed index pi, time index ti) under a setting."""

    def __init__(self, d, pi, ti, setting):
        t = d['ts'][ti]
        self.t, self.setting = t, setting
        self.logpsi = d['tweedie'][pi, ti]
        self.lw = beta(t, setting) * self.logpsi
        lr = d['mc'][pi, ti]
        B = lr.shape[1]
        R = np.exp(lr)
        self.lq, self.lS = np.log(R.mean(1)), np.log((R * R).mean(1))
        self.lq1, self.lq2 = np.log(R[:, :B // 2].mean(1)), np.log(R[:, B // 2:].mean(1))
        self.lS1, self.lS2 = np.log((R[:, :B // 2] ** 2).mean(1)), np.log((R[:, B // 2:] ** 2).mean(1))
        self.d, self.pi, self.ti = d, pi, ti

    def reading(self, k):
        """log pilot readings [S, F] at k under the setting."""
        if k == 'end':
            return self.d['pil_end'][self.pi, self.ti]
        v = self.d[f'pil_k{k}'][self.pi, self.ti]
        return beta(self.t - k, 'das') * v if self.setting == 'das' else v

    def sub(self, idx):
        """Copy restricted to the states idx (K = 16 subpopulations)."""
        s = object.__new__(Pop)
        s.__dict__ = dict(self.__dict__)
        for a in ('logpsi', 'lw', 'lq', 'lS', 'lq1', 'lq2', 'lS1', 'lS2'):
            setattr(s, a, getattr(self, a)[idx])
        s.idx = idx
        return s

    def reading_sub(self, k):
        v = self.reading(k)
        return v[self.idx] if hasattr(self, 'idx') else v


def stage1_pop(P, K, m):
    """Stage-1 statistics [Bt] of one population under multiplicities m [Bt, S]."""
    p, q, kap, kil, T = killed_truth(P.lw, P.lq, K, m)
    O = (K * p >= 1) & (p >= 2 * q)
    out = {'TV': 0.5 * (m * np.abs(p - q)).sum(1), 'ESS': 1 / (K * (m * p * p).sum(1)), 'D': (m * kap).sum(1),
           'ET': (m * kap * T).sum(1), 'mT': (m * kap * q * T).sum(1), 'nO': (m * O).sum(1),
           'mO': (m * O * (p - q)).sum(1), 'lsm': log_second_moment(P.lw, P.lq, P.lS, m)}
    z = {k: 0.0 for k in ('TV', 'ET', 'mT', 'nO', 'mO', 'lsm')}
    for la, lb, lSb in ((P.lq1, P.lq2, P.lS2), (P.lq2, P.lq1, P.lS1)):
        pa, qb, ka, kia, Ta = killed_truth(la, lb, K, m)
        Oa = (K * pa >= 1) & (pa >= 2 * qb)
        z['TV'] = z['TV'] + 0.25 * (m * np.abs(pa - qb)).sum(1)
        z['ET'] = z['ET'] + 0.5 * (m * ka * Ta).sum(1)
        z['mT'] = z['mT'] + 0.5 * (m * ka * qb * Ta).sum(1)
        z['nO'] = z['nO'] + 0.5 * (m * Oa).sum(1)
        z['mO'] = z['mO'] + 0.5 * (m * Oa * (pa - qb)).sum(1)
        z['lsm'] = z['lsm'] + 0.5 * log_second_moment(la, lb, lSb, m)
    out |= {f'{k}0': v for k, v in z.items()}
    return out


def pilot_eval(P, k, n, K, m, phis=PHIS, second=False):
    lH = subset_means(P.reading_sub(k), n)
    s = rescue_sums(P.lw, P.lq, lH, K, m, phis)
    if second:
        return s, np.log(np.exp(log_second_moment(lH, P.lq, P.lS, m)).mean(1))
    return s, None


def pareto(rows):
    """Indices of the (C, MR) Pareto frontier: least cost for each attainable MR (ties in C to the higher MR, then
    the smaller k)."""
    order = sorted(range(len(rows)), key=lambda i: (rows[i]['C'], -np.nan_to_num(rows[i]['MR'], nan=-1),
                                                    rows[i]['keff']))
    out, best = [], -np.inf
    for i in order:
        mr = rows[i]['MR']
        if np.isfinite(mr) and mr > best + 1e-12:
            out.append(i)
            best = mr
    return out


def pick(rows, ok, cost='C'):
    cands = [r for r in rows if ok(r)]
    if not cands:
        return None
    return min(cands, key=lambda r: (r[cost], r['keff'], r['n']))


def lbl(r):
    if r is None:
        return '—'
    phi = r.get('phi')
    return f"({r['n']}, {r['k']}" + (f", {phi:g})" if phi is not None else ')')


def segments(grid, sched):
    """[(t_hi, t_lo, label)] in descending t: runs of neighbouring grid times in sched with the same label."""
    out, prev = [], None
    for t in sorted(grid, reverse=True):
        if t not in sched:
            prev = None
            continue
        if prev is not None and out[-1][2] == sched[t]:
            out[-1] = (out[-1][0], t, sched[t])
        else:
            out.append((t, t, sched[t]))
        prev = t
    return out


def fmt(x, d=2):
    if x is None:
        return '—'
    x = float(x)
    return '—' if not np.isfinite(x) else f'{x:.{d}f}'


def event_shares(path):
    """{(setting, c): {t: share}} from the baseline units of smc-lookahead-vr."""
    out = {}
    for g, st in (('das', 'das'), ('fk', 'fk')):
        for c in CLASSES:
            cnt, tot = {}, 0
            for K in (16, 64):
                for s in range(3):
                    u = json.loads((path / 'units' / f's1_{g}_c{c}_K{K}_base_s{s}.json').read_text())
                    for e in u['events']:
                        t = N - e['state']
                        cnt[t] = cnt.get(t, 0) + e['runs']
                        tot += e['runs']
            out[(st, c)] = {t: v / tot for t, v in cnt.items()}
    out |= {('das_u', c): out[('das', c)] for c in CLASSES}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--events', required=True, help='smc-lookahead-vr run directory (baseline event times)')
    ap.add_argument('--boot', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    root = Path(args.root)
    out = root / 'analysis'
    (out / 'figs').mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    data = load(root)
    ts = data[1]['ts']
    npop = len(data[1]['seeds'])
    S = data[1]['tweedie'].shape[-1]
    K = S
    ev = event_shares(Path(args.events))
    one = np.ones((1, S))
    mult = {c: [boot_mult(S, args.boot, rng) for _ in range(npop)] for c in CLASSES}
    L = []

    # ---- run facts
    L.append('# Per-time lookahead budget: stages 1-3\n')
    for c in CLASSES:
        for s, inf in zip(data[c]['seeds'], data[c]['info']):
            rep = inf['replay']
            src = dict(zip(inf['ts'], [r['truth_src'] for r in inf['per_t']]))
            L.append(f'- class {c}, seed {s}: {inf["passes"]} U-Net passes, {inf["seconds"]:.0f} s; replay '
                     f'max |Δ log psi| = {max(rep.values()) if rep else "—"} over {sorted(rep)}; reused truth at t = '
                     f'{sorted([t for t, v in src.items() if v > 0], reverse=True)}'
                     + (f'; rescue reproduction {inf["check_rescue"]}' if 'check_rescue' in inf else ''))
    L.append('')

    # ---- stage 1
    st1, st1_boot = {}, {}
    for st in SETTINGS:
        for c in CLASSES:
            for ti, t in enumerate(ts):
                pops = [Pop(data[c], pi, ti, st) for pi in range(npop)]
                use_boot = st in ('das', 'fk')
                res = [stage1_pop(P, K, mult[c][pi] if use_boot else one) for pi, P in enumerate(pops)]
                agg = {}
                for key in res[0]:
                    v = np.mean([r[key] for r in res], 0)        # mean over populations (log for lsm: geometric)
                    agg[key] = v
                d = {key: float(v[0]) for key, v in agg.items()}
                d['rho'] = float(np.mean([spearmanr(P.logpsi, P.lq)[0] for P in pops]))
                d['rho0'] = float(np.mean([spearmanr(P.lq1, P.lq2)[0] for P in pops]))
                d['sm'], d['sm0'] = float(np.exp(d['lsm'])), float(np.exp(d['lsm0']))
                d['ET_sum'] = d['ET'] * npop
                d['event'] = ev[(st, c)].get(t, 0.0)
                d['in_range'] = d['event'] > 0
                d['gT'], d['gO'] = d['mT'] - d['mT0'], d['mO'] - d['mO0']
                d['need'] = bool(d['gT'] >= GAP and d['in_range'])
                d['over'] = bool(d['gO'] >= GAP)
                d['beta'] = beta(t, st)
                if use_boot:
                    for g, a, b in (('gT', 'mT', 'mT0'), ('gO', 'mO', 'mO0')):
                        diff = agg[a][1:] - agg[b][1:]
                        d[f'{g}_ci'] = [float(x) for x in np.percentile(diff, [2.5, 97.5])]
                st1[(st, c, t)] = d

    L.append('## 1. Plug-in against ideal shares (mean over populations; superscript 0: rollout halves)\n')
    L.append(f'needs rescue: m_T - m_T^0 >= {GAP} and an event at t; over-copying: m_O - m_O^0 >= {GAP}. '
             f'Intervals: {args.boot} trajectory resamples per population. E|T| sum: over the {npop} populations.\n')
    for st in ('das', 'fk', 'das_u'):
        if st == 'das_u':
            continue                                      # identical shares to das
        L.append(f'### setting {st}\n')
        L.append('| class | t | beta | TV (TV0) | rho (rho0) | E D | E T (E T0) | E T sum | m_T (m_T0) | m_T - m_T0 [95%] | '
                 '|O| (|O|0) | m_O (m_O0) | m_O - m_O0 [95%] | ESS/K | m(p)/m* (halves) | event share | needs rescue | '
                 'over-copying |')
        L.append('| --- ' * 18 + '|')
        for c in CLASSES:
            for t in ts:
                d = st1[(st, c, t)]
                L.append(f'| {c} | {t} | {d["beta"]:.2f} | {fmt(d["TV"])} ({fmt(d["TV0"])}) | {fmt(d["rho"])} '
                         f'({fmt(d["rho0"])}) | {d["D"]:.1f} | {d["ET"]:.1f} ({d["ET0"]:.1f}) | {d["ET_sum"]:.0f} | '
                         f'{fmt(d["mT"])} ({fmt(d["mT0"])}) | {fmt(d["gT"])} [{fmt(d["gT_ci"][0])}, {fmt(d["gT_ci"][1])}] | '
                         f'{d["nO"]:.1f} ({d["nO0"]:.1f}) | {fmt(d["mO"])} ({fmt(d["mO0"])}) | {fmt(d["gO"])} '
                         f'[{fmt(d["gO_ci"][0])}, {fmt(d["gO_ci"][1])}] | {fmt(d["ESS"])} | {d["sm"]:.3g} '
                         f'({d["sm0"]:.3g}) | {d["event"]:.3f} | {"yes" if d["need"] else ""} | '
                         f'{"yes" if d["over"] else ""} |')
        L.append('')

    # ---- stage 2: every configuration, point estimates
    rows = {}            # (st, c, t) -> list of prescreen rows
    full = {}            # (st, c, t) -> list of full-usage rows
    halves = {}
    for st in SETTINGS:
        for c in CLASSES:
            for ti, t in enumerate(ts):
                pops = [Pop(data[c], pi, ti, st) for pi in range(npop)]
                hm = [metrics(sum(halves_sums(P.lw, a(P), b(P), K, one)[0] for P in pops))
                      for a, b in ((lambda P: P.lq1, lambda P: P.lq2), (lambda P: P.lq2, lambda P: P.lq1))]
                halves[(st, c, t)] = {key: float((hm[0][key] + hm[1][key]) / 2) for key in hm[0]}
                rr, ff = [], []
                for k in kvalid(t):
                    for n in NS:
                        acc = {phi: 0.0 for phi in PHIS}
                        lsm = []
                        for P in pops:
                            s, l = pilot_eval(P, k, n, K, one, second=True)
                            lsm.append(l[0])
                            for phi in PHIS:
                                acc[phi] = acc[phi] + s[phi][0]
                        for phi in PHIS:
                            mt = metrics(acc[phi])
                            C = acc[phi][-1] / npop * n * keff(k, t)
                            rr.append({'n': n, 'k': k, 'phi': phi, 'keff': keff(k, t), 'C': float(C)}
                                      | {key: float(v) for key, v in mt.items()})
                        mt = metrics(acc[1.0])
                        ff.append({'n': n, 'k': k, 'keff': keff(k, t), 'Cfull': float(K * n * keff(k, t)),
                                   'lsm': float(np.mean(lsm)), 'sm': float(np.exp(np.mean(lsm)))}
                                  | {key: float(v) for key, v in mt.items()})
                rows[(st, c, t)], full[(st, c, t)] = rr, ff

    def ref_of(st, c, t):
        return next(r for r in rows[(st, c, t)] if (r['n'], r['k'], r['phi']) == REF)

    L.append('## 2. Pilot rescue (pooled over populations; full usage = phi 1)\n')
    L.append('Cells: precision / recall (MR) at phi = 1; halves: 32 rollouts against the other 32 on the plug-in killed '
             'set. m(H)/m*: full usage, geometric mean over populations of the mean over subsets. Every configuration '
             'with phi and its cost is in configs.csv.\n')
    for st in SETTINGS:
        L.append(f'### setting {st}\n')
        L.append('| class | t | k | ' + ' | '.join(f'n={n}' for n in NS) + ' | m(H)/m* n=1 / 8 / 32 |')
        L.append('| --- ' * (4 + len(NS)) + '|')
        for c in CLASSES:
            for t in ts:
                h = halves[(st, c, t)]
                L.append(f'| {c} | {t} | halves | {fmt(h["prec"])} / {fmt(h["rec"])} ({fmt(h["MR"])}) |'
                         + ' |' * (len(NS) - 1) + f' m(p)/m* = {st1[(st, c, t)]["sm"]:.3g} |')
                for k in kvalid(t):
                    cells = []
                    for n in NS:
                        r = next(r for r in rows[(st, c, t)] if r['n'] == n and r['k'] == k and r['phi'] == 1.0)
                        cells.append(f'{fmt(r["prec"])} / {fmt(r["rec"])} ({fmt(r["MR"])})')
                    sm = [next(f for f in full[(st, c, t)] if f['n'] == n and f['k'] == k)['sm'] for n in (1, 8, 32)]
                    L.append(f'| {c} | {t} | {k} | ' + ' | '.join(cells) + ' | ' + ' / '.join(f'{v:.3g}' for v in sm)
                             + ' |')
        L.append('')

    # ---- stage 3
    sched = {}
    boot_tab = []
    for st in ('das', 'fk'):
        per = {}
        for c in CLASSES:
            for t in ts:
                rr = rows[(st, c, t)]
                ref = ref_of(st, c, t)
                fr = pareto(rr)
                for i, r in enumerate(rr):
                    r['pareto'] = i in fr
                    r['MR_rel'] = r['MR'] / ref['MR'] if ref['MR'] > 0 else float('nan')
                    r['NRM_rel'] = r['NRM'] / ref['NRM'] if ref['NRM'] > 0 else float('nan')
                    r['sm_full'] = next(f['sm'] for f in full[(st, c, t)] if f['n'] == r['n'] and f['k'] == r['k'])
                d1 = st1[(st, c, t)]
                usable = d1['need'] and d1['ET_sum'] >= T_MIN
                e = {'usable': usable, 'need': d1['need'], 'ref': ref}
                for tier in TIERS:
                    e[f'prov{tier}'] = pick(rr, lambda r: np.isfinite(r['MR']) and r['MR'] >= tier * ref['MR'] and
                                            np.isfinite(r['prec']) and r['prec'] >= ref['prec'] - 0.1)
                    e[f'nrm{tier}'] = (pick(rr, lambda r: np.isfinite(r['NRM']) and r['NRM'] >= tier * ref['NRM'])
                                       if ref['NRM'] > 0 else None)
                fl = full[(st, c, t)]
                fref = next(f for f in fl if (f['n'], f['k']) == REF[:2])
                lp = d1['lsm']
                for f in fl:
                    f['g'] = (lp - f['lsm']) / (lp - fref['lsm']) if lp > fref['lsm'] else float('nan')
                e['fullm'] = pick(fl, lambda f: np.isfinite(f['g']) and f['g'] >= 0.8, cost='Cfull')
                e['fref'] = fref
                per[(c, t)] = e
        comb = {}
        for crit in [f'prov{x}' for x in TIERS] + [f'nrm{x}' for x in TIERS] + ['fullm']:
            cost = 'Cfull' if crit == 'fullm' else 'C'
            cs = {}
            for t in ts:
                if not any(per[(c, t)]['need'] for c in CLASSES):
                    continue
                cand = [(c, per[(c, t)][crit]) for c in CLASSES if per[(c, t)]['usable'] and per[(c, t)][crit]]
                if not cand:
                    cs[t] = None
                    continue
                c, r = max(cand, key=lambda x: (x[1][cost], x[1]['keff']))
                cs[t] = {'class': c, 'cfg': lbl(r), 'n': r['n'], 'k': r['k'], 'phi': r.get('phi'),
                         'C_over_K': r[cost] / K,
                         'per_class': {cc: (lbl(x), x[cost] / K) for cc, x in cand}}
            comb[crit] = cs
        sched[st] = {'per_class': per, 'combined': comb}

        # bootstrap of the provisional picks (paired with reference and frontier neighbours)
        for c in CLASSES:
            for ti, t in enumerate(ts):
                e = sched[st]['per_class'][(c, t)]
                r = e['prov0.8']
                if not e['usable'] or r is None:
                    continue
                rr = rows[(st, c, t)]
                fr = sorted([x for x in rr if x['pareto']], key=lambda x: x['C'])
                pos = next((i for i, x in enumerate(fr) if (x['n'], x['k'], x['phi']) == (r['n'], r['k'], r['phi'])),
                           None)
                comp = {'ref': e['ref']}
                if pos is not None:
                    if pos > 0:
                        comp['cheaper'] = fr[pos - 1]
                    if pos + 1 < len(fr):
                        comp['costlier'] = fr[pos + 1]
                pops = [Pop(data[c], pi, ti, st) for pi in range(npop)]

                def boot(cfg):
                    tot = 0.0
                    for pi, P in enumerate(pops):
                        s, _ = pilot_eval(P, cfg['k'], cfg['n'], K, mult[c][pi], phis=(cfg['phi'],))
                        tot = tot + s[cfg['phi']]
                    return metrics(tot)
                mb = boot(r)
                row = {'setting': st, 'class': c, 't': t, 'pick': lbl(r), 'MR': r['MR'],
                       'MR_ci': [float(x) for x in np.nanpercentile(mb['MR'][1:], [2.5, 97.5])]}
                for nm, cfg in comp.items():
                    mo = boot(cfg)
                    dd = mb['MR'][1:] - mo['MR'][1:]
                    row[nm] = {'cfg': lbl(cfg), 'MR': cfg['MR'], 'C': cfg['C'],
                               'diff_ci': [float(x) for x in np.nanpercentile(dd, [2.5, 97.5])]}
                boot_tab.append(row)

    L.append('## 3. Schedules and frontier\n')
    for st in ('das', 'fk'):
        per, comb = sched[st]['per_class'], sched[st]['combined']
        L.append(f'### setting {st}: per class (cells that need rescue; E|T| sum >= {T_MIN:g} marked usable)\n')
        L.append('| class | t | usable | ref MR / prec / NRM | prov 0.8: cfg, C/K, MR/ref, prec | prov 0.5 | NRM 0.8: cfg, '
                 'C/K, NRM/ref, MR/ref, prec | NRM 0.5 | full-node m: (n, k), Knk/K, g, m/m* |')
        L.append('| --- ' * 9 + '|')
        for c in CLASSES:
            for t in ts:
                e = per[(c, t)]
                if not e['need']:
                    continue
                ref = e['ref']

                def cell(r, kind):
                    if r is None:
                        return '—'
                    if kind == 'prov':
                        return f'{lbl(r)}, {r["C"] / K:.2f}, {fmt(r["MR_rel"])}, {fmt(r["prec"])}'
                    return f'{lbl(r)}, {r["C"] / K:.2f}, {fmt(r["NRM_rel"])}, {fmt(r["MR_rel"])}, {fmt(r["prec"])}'
                f = e['fullm']
                fc = f'{lbl(f)}, {f["Cfull"] / K:.0f}, {fmt(f["g"])}, {f["sm"]:.3g}' if f else '—'
                L.append(f'| {c} | {t} | {"yes" if e["usable"] else "no"} | {fmt(ref["MR"])} / {fmt(ref["prec"])} / '
                         f'{fmt(ref["NRM"])} | {cell(e["prov0.8"], "prov")} | {cell(e["prov0.5"], "prov")} | '
                         f'{cell(e["nrm0.8"], "nrm")} | {cell(e["nrm0.5"], "nrm")} | {fc} |')
        L.append('')
        L.append(f'### setting {st}: combined schedule (costlier usable class per t), segments\n')
        for crit, cs in comb.items():
            seg = segments(ts, {t: (v['cfg'] if v else None) for t, v in cs.items()})
            parts = []
            for a, b, lab in seg:
                if lab is None:
                    parts.append(f't {a}–{b}: no usable cell')
                    continue
                costs = ', '.join('%.2f' % cs[t]['C_over_K'] for t in sorted(cs, reverse=True) if b <= t <= a)
                parts.append(f't {a}–{b}: {lab} (C/K {costs})')
            L.append(f'- {crit}: ' + '; '.join(parts))
        L.append('')
    L.append('### Bootstrap of the provisional picks (MR 95% interval; paired MR difference pick − other)\n')
    L.append('| setting | class | t | pick | MR [95%] | vs reference | vs cheaper frontier | vs costlier frontier |')
    L.append('| --- ' * 8 + '|')
    for b in boot_tab:
        def cc(nm):
            if nm not in b:
                return '—'
            x = b[nm]
            return f'{x["cfg"]} MR {fmt(x["MR"])} C/K {x["C"] / K:.2f}: [{fmt(x["diff_ci"][0])}, {fmt(x["diff_ci"][1])}]'
        L.append(f'| {b["setting"]} | {b["class"]} | {b["t"]} | {b["pick"]} | {fmt(b["MR"])} [{fmt(b["MR_ci"][0])}, '
                 f'{fmt(b["MR_ci"][1])}] | {cc("ref")} | {cc("cheaper")} | {cc("costlier")} |')
    L.append('')
    L.append('### Pareto frontier (das), C/K: MR (precision)\n')
    for c in CLASSES:
        for t in ts:
            fr = sorted([r for r in rows[('das', c, t)] if r['pareto']], key=lambda r: r['C'])
            L.append(f'- class {c}, t {t}: ' + '; '.join(f'{lbl(r)} {r["C"] / K:.2f}: {fmt(r["MR"])} ({fmt(r["prec"])})'
                                                       for r in fr))
    L.append('')

    # ---- K = 16 subpopulations (das)
    k16 = []
    for c in CLASSES:
        for ti, t in enumerate(ts):
            e = sched['das']['per_class'][(c, t)]
            if not e['usable']:
                continue
            cfgs = {'ref': e['ref'], 'prov0.8': e['prov0.8'], 'prov0.5': e['prov0.5']}
            res = {}
            for nm, cfg in cfgs.items():
                if cfg is None:
                    continue
                tot = 0.0
                for pi in range(npop):
                    P = Pop(data[c], pi, ti, 'das')
                    for g in range(S // 16):
                        Q = P.sub(np.arange(16 * g, 16 * (g + 1)))
                        s, _ = pilot_eval(Q, cfg['k'], cfg['n'], 16, np.ones((1, 16)), phis=(cfg['phi'],))
                        tot = tot + s[cfg['phi']][0]
                res[nm] = (lbl(cfg), metrics(tot), tot[1])
            refm = res['ref'][1]
            for nm in ('prov0.8', 'prov0.5'):
                if nm in res:
                    m_ = res[nm][1]
                    k16.append({'class': c, 't': t, 'tier': nm, 'cfg': res[nm][0], 'MR16': float(m_['MR']),
                                'MR16_ref': float(refm['MR']), 'prec16': float(m_['prec']),
                                'prec16_ref': float(refm['prec']), 'rec16': float(m_['rec']), 'ET16': float(res[nm][2]),
                                'MR128_rel': e[nm]['MR_rel']})
    L.append('## 4. K = 16 subpopulations (das, provisional picks)\n')
    L.append('| class | t | tier | cfg | E T (K=16, sum) | MR / MR_ref (K=16) | MR/ref at K=128 | prec (ref) K=16 | recall K=16 |')
    L.append('| --- ' * 9 + '|')
    for r in k16:
        L.append(f'| {r["class"]} | {r["t"]} | {r["tier"]} | {r["cfg"]} | {r["ET16"]:.0f} | '
                 f'{fmt(r["MR16"] / r["MR16_ref"] if r["MR16_ref"] > 0 else float("nan"))} | {fmt(r["MR128_rel"])} | '
                 f'{fmt(r["prec16"])} ({fmt(r["prec16_ref"])}) | {fmt(r["rec16"])} |')
    L.append('')
    (out / 'summary.md').write_text('\n'.join(L) + '\n')

    # ---- csv outputs
    with open(out / 'configs.csv', 'w', newline='') as fh:
        wr = csv.writer(fh)
        head = ['setting', 'class', 't', 'n', 'k', 'phi', 'k_steps', 'C', 'C_over_K', 'prec', 'rec', 'MR', 'NRM',
                'MR_rel', 'NRM_rel', 'E_P', 'pareto', 'sm_full']
        wr.writerow(head)
        for (st, c, t), rr in rows.items():
            for r in rr:
                wr.writerow([st, c, t, r['n'], r['k'], r['phi'], r['keff'], f'{r["C"]:.4g}', f'{r["C"] / K:.4g}']
                            + [f'{r.get(x, float("nan")):.4g}' for x in ('prec', 'rec', 'MR', 'NRM', 'MR_rel',
                                                                       'NRM_rel')]
                            + [f'{r["P"] / npop:.3g}', int(r.get('pareto', False)), f'{r.get("sm_full", float("nan")):.4g}'])
    with open(out / 'units.csv', 'w', newline='') as fh:
        wr = csv.writer(fh)
        head = ['class', 'seed', 't', 'state', 'truth_src', 'log_psi', 'beta', 'p_das', 'kappa_das', 'p_fk', 'kappa_fk',
                'M', 'M_half1', 'M_half2', 'S', 'q', 'T_das', 'T_fk'] + \
               [f'logH_das_k{k}_n32' for k in list(KS) + ['end']]
        wr.writerow(head)
        for c in CLASSES:
            d = data[c]
            for pi, seed in enumerate(d['seeds']):
                for ti, t in enumerate(ts):
                    Pd, Pf = Pop(d, pi, ti, 'das'), Pop(d, pi, ti, 'fk')
                    pd_, q, kd, _, Td = (x[0] for x in killed_truth(Pd.lw, Pd.lq, K, one))
                    pf, _, kf, _, Tf = (x[0] for x in killed_truth(Pf.lw, Pf.lq, K, one))
                    H = {k: (subset_means(Pd.reading(k), 32)[0] if k in kvalid(t) else np.full(S, np.nan))
                         for k in list(KS) + ['end']}
                    for i in range(S):
                        wr.writerow([c, seed, t, i, int(d['truth_src'][pi, ti])]
                                    + [f'{v:.6g}' for v in (Pd.logpsi[i], beta(t, 'das'), pd_[i], kd[i], pf[i], kf[i],
                                                            np.exp(Pd.lq[i]), np.exp(Pd.lq1[i]), np.exp(Pd.lq2[i]),
                                                            np.exp(Pd.lS[i]), q[i])]
                                    + [int(Td[i]), int(Tf[i])] + [f'{H[k][i]:.6g}' for k in list(KS) + ['end']])

    def jsonable(x):
        if isinstance(x, dict):
            return {str(k): jsonable(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [jsonable(v) for v in x]
        if isinstance(x, (np.floating, np.integer)):
            return x.item()
        return x
    (out / 'schedule.json').write_text(json.dumps(jsonable({
        st: {'per_class': {f'c{c}_t{t}': {key: (({kk: e[key][kk] for kk in ('n', 'k', 'phi', 'C', 'MR', 'prec', 'NRM',
                                                                             'MR_rel', 'NRM_rel', 'keff', 'Cfull', 'g', 'sm')
                                                   if kk in e[key]}) if isinstance(e[key], dict) else e[key])
                                              for key in e}
                             for (c, t), e in sched[st]['per_class'].items()},
             'combined': sched[st]['combined']} for st in sched}), indent=1))
    (out / 'tables.json').write_text(json.dumps(jsonable({
        'stage1': {f'{k}': v for k, v in st1.items()}, 'halves': {f'{k}': v for k, v in halves.items()},
        'boot': boot_tab, 'k16': k16, 'events': {f'{k}': v for k, v in ev.items()}}), indent=1, default=float))

    # ---- figures
    fig, axes = plt.subplots(2, 5, figsize=(19, 7))
    for ri, st in enumerate(('das', 'fk')):
        for ci, c in enumerate(CLASSES):
            col = (BLUE, ORANGE)[ci]
            for ax, (a, b, title) in zip(axes[ri], (('mT', 'mT0', 'ideal mass of true rescues m_T'),
                                                    ('mO', 'mO0', 'excess plug-in mass on over-copied m_O'),
                                                    ('TV', 'TV0', 'TV(p, q)'), ('ESS', None, 'ESS/K of p'),
                                                    ('sm', 'sm0', 'm(p)/m*'))):
                ax.plot(ts, [st1[(st, c, t)][a] for t in ts], '-o', ms=3, color=col, label=f'class {c}')
                if b:
                    ax.plot(ts, [st1[(st, c, t)][b] for t in ts], ':', color=col, label=f'class {c}, halves')
                if a == 'mT':
                    for t in ts:
                        if st1[(st, c, t)]['need']:
                            ax.plot(t, st1[(st, c, t)][a], 's', ms=7, mfc='none', color=col)
                ax.set_title(f'{st}: {title}', fontsize=9)
                if a == 'sm':
                    ax.set_yscale('log')
                ax.set_xlabel('t')
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / 'figs/stage1.png', dpi=150)
    plt.close(fig)

    ncol = 5
    nrow = int(np.ceil(len(ts) / ncol))
    for st in ('das', 'fk'):
        for c in CLASSES:
            fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 2.6 * nrow), squeeze=False)
            for ax, t in zip(axes.flat, sorted(ts, reverse=True)):
                rr = rows[(st, c, t)]
                for k in kvalid(t):
                    x = [r['C'] / K for r in rr if r['k'] == k]
                    y = [r['MR'] for r in rr if r['k'] == k]
                    ax.scatter(x, y, s=8, color=KCOL[k], alpha=0.5, label=f'k={k}')
                fr = sorted([r for r in rr if r['pareto']], key=lambda r: r['C'])
                ax.plot([r['C'] / K for r in fr], [r['MR'] for r in fr], '-', color='k', lw=1)
                ref = ref_of(st, c, t)
                ax.plot(ref['C'] / K, ref['MR'], '*', ms=10, color='k')
                e = sched[st]['per_class'][(c, t)]
                for nm, mk in (('prov0.8', 'o'), ('nrm0.8', 's')):
                    r = e[nm]
                    if r is not None:
                        ax.plot(r['C'] / K, r['MR'], mk, ms=9, mfc='none', color=GREEN if nm == 'prov0.8' else RED)
                ax.set_xscale('log')
                ax.set_ylim(-0.02, 1.02)
                ax.set_title(f't = {t}' + (' (needs rescue)' if e['need'] else ''), fontsize=8)
            for ax in axes.flat[len(ts):]:
                ax.axis('off')
            axes[0, 0].legend(fontsize=6)
            fig.supxlabel('extra NFE per event / K')
            fig.supylabel('mass recall MR')
            fig.tight_layout()
            fig.savefig(out / f'figs/frontier_{st}_c{c}.png', dpi=130)
            plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(15, 7), sharey=True)
    ncols = {1: BLUE, 2: AQUA, 4: ORANGE, 8: VIOLET, 16: YELLOW, 32: RED}
    for ci, c in enumerate(CLASSES):
        for ax, (mode, fixed) in zip(axes[ci], (('k', 8), ('n', 4), ('n', 'end'))):
            for v in (list(KS) + ['end'] if mode == 'k' else NS):
                xs, ys = [], []
                for t in ts:
                    n, k = (fixed, v) if mode == 'k' else (v, fixed)
                    if k not in kvalid(t):
                        continue
                    r = next(r for r in rows[('das', c, t)] if r['n'] == n and r['k'] == k and r['phi'] == 1.0)
                    xs.append(t)
                    ys.append(r['MR_rel'])
                ax.plot(xs, ys, '-o', ms=3, color=(KCOL[v] if mode == 'k' else ncols[v]),
                        label=(f'k={v}' if mode == 'k' else f'n={v}'))
            ax.axhline(1, color=GRAY, lw=0.8)
            ax.set_title(f'class {c}, ' + (f'n = {fixed}' if mode == 'k' else f'k = {fixed}'), fontsize=9)
            ax.set_xlabel('t')
            ax.legend(fontsize=7, ncol=2)
        axes[ci, 0].set_ylabel('MR / MR_ref (phi = 1)')
    fig.tight_layout()
    fig.savefig(out / 'figs/scaling_das.png', dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 2.6 * nrow), squeeze=False)
    for ax, t in zip(axes.flat, sorted(ts, reverse=True)):
        for ci, c in enumerate(CLASSES):
            fl = full[('das', c, t)]
            for k in kvalid(t):
                xs = [f['Cfull'] / K for f in fl if f['k'] == k]
                ys = [f['sm'] for f in fl if f['k'] == k]
                ax.plot(xs, ys, ('-' if ci == 0 else '--'), color=KCOL[k], lw=1, label=f'c{c} k={k}' if t == ts[0] else None)
            ax.axhline(st1[('das', c, t)]['sm'], color=(BLUE, ORANGE)[ci], lw=0.8, ls=':')
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_title(f't = {t}', fontsize=8)
    for ax in axes.flat[len(ts):]:
        ax.axis('off')
    fig.supxlabel('n k (extra NFE per event / K, full usage)')
    fig.supylabel('m(H)/m*  (dotted: plug-in)')
    fig.tight_layout()
    fig.savefig(out / 'figs/second_moment_das.png', dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, st in zip(axes, ('das', 'fk')):
        for crit, col, mk in (('prov0.8', GREEN, '-o'), ('prov0.5', AQUA, '--o'), ('nrm0.8', RED, '-s'),
                              ('nrm0.5', ORANGE, '--s'), ('fullm', GRAY, ':^')):
            cs = sched[st]['combined'][crit]
            xs = sorted(t for t, v in cs.items() if v)
            ax.plot(xs, [cs[t]['C_over_K'] for t in xs], mk, ms=4, color=col, label=crit)
        ax.set_yscale('log')
        ax.set_xlabel('t')
        ax.set_title(f'{st}: cost of the schedule per event', fontsize=9)
        ax.legend(fontsize=7)
    axes[0].set_ylabel('extra NFE per event / K')
    fig.tight_layout()
    fig.savefig(out / 'figs/schedule.png', dpi=150)
    plt.close(fig)
    print((out / 'summary.md').read_text()[:20000])


if __name__ == '__main__':
    main()
