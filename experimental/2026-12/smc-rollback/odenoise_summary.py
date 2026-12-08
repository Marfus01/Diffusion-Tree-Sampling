"""ODE endpoint plus forward noise against the stochastic pilots of the time-profile run (ODE 终点加噪估值的离线检验):
analysis/summary.md, analysis/units.csv, analysis/configs.csv, analysis/tables.json, analysis/figs/*.png.

Populations, truth, killed set and rescue metrics as budget_summary.py under the FK + DAS setting (das): per
(class c, seed, t) the S = K = 128 replayed states with equal weights, plug-in log score lw = beta_t log psi_t,
lq = log M (mean of the 64 rollout rewards), S the mean of their squares; budget_lib's kappa-weighted precision,
recall, mass recall MR, net rescued mass NRM, prescreen phi and post-selection second moment m(b)/m* (full usage,
mean over subsets, geometric mean over populations). Estimators of a state (log scores; rescue reading / ranking
reading):
  ons(m, s, n)  mean over n of the readings psi_s(x_s^(f)) of odenoise.py: rescue psi_s^beta_s (tempered as the
                pilots at t - k), ranking psi_s; the F = 16 noises split into 16 / n disjoint subsets, metrics
                averaged over subsets. Extra NFE per selected node m - 1 + n.
  rz(m)         r(z_m) = log p(c | z_m), untempered in both uses (the convention of the k = end readings). m - 1 NFE;
                rz(1) = log psi_t, so its rescue shares are the untempered plug-in.
  tweedie       lw itself: the pilot shares equal the plug-in shares and rescue nothing (MR = 0 by construction);
                ranking log psi_t.
  stoch(n, k)   the time-profile pilots (budget.py): rescue psi_{t-k}^beta_{t-k}, R at k = end; ranking untempered;
                n k NFE per node, k = end costing t - 1.
Cost per event C = (selected kappa per population) x NFE per node, as budget_summary.py.
Spearman: per population with M, averaged over the subsets, then over the populations.
Frontier: the (C, MR) Pareto set of the stochastic configurations (n in NS, k, phi in PHIS) of budget_summary.py;
the matched stochastic pilot of a configuration with cost C is the frontier point of largest MR with cost <= C
(none: MR 0, the plug-in). Bootstrap: per (class, population) --boot resamples of the 128 trajectories, shared by
all t and configurations (paired); percentile 95% intervals of MR - MR(matched), MR - MR(rz(m)) and of the
Spearman difference to rz(m); Spearman SE = standard deviation over the resamples.
Precision-aware checks: the NRM frontier (Pareto set in (C, NRM); matched point of largest NRM with cost <= C, none:
NRM 0) and the Spearman of the best stochastic (n, k) with at most the same NFE per node (none: the Tweedie
plug-in), both with paired intervals; reported next to the MR rule.
Decision rule (doc §研究问题): a candidate if at some t that needs rescue in both classes one configuration lies
above the frontier with the paired interval above 0 in both classes, or one configuration beats rz at the same m
with MR and Spearman intervals above 0 in both classes.
units.csv: per state log psi, M, the das shares, r(z_m) and the tempered mean reading of all 16 noises per (m, target).
Usage: python odenoise_summary.py --root <odenoise run> --budget <time-profile run> [--boot 1000]
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from budget_lib import boot_mult, log_second_moment, metrics, rescue_sums, subset_means  # noqa: E402
from budget_summary import KS, NS, PHIS, REF, Pop, beta, keff, kvalid, load, pareto  # noqa: E402

CLASSES = (1, 3)
NOISE_NS = (1, 4, 16)
BLUE, ORANGE, AQUA, YELLOW, VIOLET, GRAY, RED, GREEN = ('#257de0', '#f47230', '#00b894', '#f2a600', '#6a4ce2',
                                                       '#7a7a7a', '#d63c3c', '#2e8b57')
MCOL = {1: BLUE, 2: AQUA, 4: ORANGE, 8: VIOLET}
NMARK = {1: 'v', 4: 'o', 16: 's'}


def midranks(x, m):
    """Average ranks in the resample with multiplicities m [Bt, S]: x [S] -> [Bt, S], x [R, S] -> [Bt, R, S]. All
    copies of states with equal x share one rank (copies of one state and equal readings of different states)."""
    if x.ndim == 2:
        return np.stack([midranks(r, m) for r in x], 1)
    o = np.argsort(x, kind='stable')
    xs = x[o]
    start = np.flatnonzero(np.r_[True, xs[1:] != xs[:-1]])
    size = np.diff(np.r_[start, x.size])
    ms = m[:, o]
    G = np.add.reduceat(ms, start, axis=-1)                       # [Bt, groups]
    before = np.cumsum(G, -1) - G
    r = np.empty_like(ms)
    r[:, o] = np.repeat(before + (G + 1) / 2, size, axis=-1)
    return r


def spearman_mult(x, y, m):
    """Spearman of each row of x [R, S] with y [S] on the resamples m [Bt, S] -> [Bt, R]: weighted Pearson of the
    midranks with weights m (a row of ones gives the plain Spearman)."""
    rx, ry = midranks(x, m), midranks(y, m)[:, None]
    w = m[:, None]
    tot = w.sum(-1, keepdims=True)
    rx = rx - (w * rx).sum(-1, keepdims=True) / tot
    ry = ry - (w * ry).sum(-1, keepdims=True) / tot
    return (w * rx * ry).sum(-1) / np.sqrt((w * rx * rx).sum(-1) * (w * ry * ry).sum(-1))


def labels(t, s_list, ks, fixed):
    """[(label, s)]: k-offset targets 'k<k>' (s = t - k >= 1) and fixed targets 's<s>' below t."""
    out = [(f'k{k}', t - k) for k in ks if t - k >= 1]
    out += [(f's{s}', s) for s in fixed if 1 <= s < t]
    assert all(s in s_list for _, s in out)
    return out


def fmt(x, d=2):
    if x is None:
        return '—'
    x = float(x)
    return '—' if not np.isfinite(x) else f'{x:.{d}f}'


def ci(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return [float(x) for x in np.percentile(v, [2.5, 97.5])] if v.size else [float('nan')] * 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--budget', required=True, help='budget.py run directory (truth, stochastic pilots, tables.json)')
    ap.add_argument('--boot', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    root, broot = Path(args.root), Path(args.budget)
    out = root / 'analysis'
    (out / 'figs').mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    bd = load(broot)
    st1 = json.loads((broot / 'analysis' / 'tables.json').read_text())['stage1']
    need = {(c, t): st1[str(('das', c, t))]['need'] for c in CLASSES for t in bd[1]['ts']}
    od, oinfo = {}, {}
    for c in CLASSES:
        f = np.load(root / f'odenoise_c{c}.npz')
        od[c] = {k: f[k] for k in f.files}
        oinfo[c] = json.loads((root / f'odenoise_c{c}.json').read_text())
        assert [int(s) for s in od[c]['seeds']] == bd[c]['seeds']
    ts = [int(t) for t in od[1]['ts']]
    ms = [int(m) for m in od[1]['ms']]
    ss_all = [int(s) for s in od[1]['ss_all']]
    a0 = oinfo[1]['args']
    ks_o = [int(k) for k in a0['ks'].split(',')]
    fixed = [int(s) for s in a0['fixed_s'].split(',')]
    npop = len(bd[1]['seeds'])
    S = bd[1]['tweedie'].shape[-1]
    K = S
    one = np.ones((1, S))
    mult = {c: [boot_mult(S, args.boot, rng) for _ in range(npop)] for c in CLASSES}

    # replay against budget.py, locally as well
    for c in CLASSES:
        for ti, t in enumerate(ts):
            tb = bd[c]['ts'].index(t)
            assert np.array_equal(od[c]['tweedie'][:, ti], bd[c]['tweedie'][:, tb]), (c, t)
            assert np.array_equal(od[c]['rz'][:, ti, ms.index(1)], od[c]['tweedie'][:, ti]), (c, t)

    cells = {}
    for c in CLASSES:
        for ti, t in enumerate(ts):
            tb = bd[c]['ts'].index(t)
            pops = [Pop(bd[c], pi, tb, 'das') for pi in range(npop)]
            lab = labels(t, ss_all, ks_o, fixed)
            cfgs = []
            for mi, m in enumerate(ms):
                cfgs.append({'fam': 'rz', 'm': m, 'n': 1, 'nfe': m - 1,
                             'resc': [od[c]['rz'][pi, ti, mi][None] for pi in range(npop)],
                             'rank': [od[c]['rz'][pi, ti, mi][None] for pi in range(npop)]})
                for s in sorted({s for _, s in lab}, reverse=True):
                    raw = [od[c]['ons'][pi, ti, mi, ss_all.index(s)].astype(np.float64) for pi in range(npop)]
                    assert all(np.isfinite(r).all() for r in raw), (c, t, m, s)
                    for n in NOISE_NS:
                        cfgs.append({'fam': 'ons', 'm': m, 's': s, 'n': n, 'nfe': m - 1 + n,
                                     'lab': '/'.join(l for l, s_ in lab if s_ == s),
                                     'resc': [subset_means(beta(s, 'das') * r, n) for r in raw],
                                     'rank': [subset_means(r, n) for r in raw]})
            cfgs.append({'fam': 'tweedie', 'n': 1, 'nfe': 0, 'resc': [P.lw[None] for P in pops],
                         'rank': [P.logpsi[None] for P in pops]})
            stoch = {}
            for k in kvalid(t):
                for n in NS:
                    unt = [(bd[c]['pil_end'] if k == 'end' else bd[c][f'pil_k{k}'])[pi, tb] for pi in range(npop)]
                    stoch[(n, k)] = {'fam': 'stoch', 'n': n, 'k': k, 'nfe': n * keff(k, t),
                                     'resc': [subset_means(P.reading(k), n) for P in pops],
                                     'rank': [subset_means(u, n) for u in unt]}

            def evaluate(cfg, boot):
                """Point (or bootstrap) rescue sums per phi [Bt, 8], Spearman [Bt], log second moment (point)."""
                acc = {phi: 0.0 for phi in PHIS}
                rho = 0.0
                for pi, P in enumerate(pops):
                    mm = mult[c][pi] if boot else one
                    s = rescue_sums(P.lw, P.lq, cfg['resc'][pi], K, mm, PHIS)
                    for phi in PHIS:
                        acc[phi] = acc[phi] + s[phi]
                    rho = rho + spearman_mult(cfg['rank'][pi], P.lq, mm).mean(1)
                cfg['lsm'] = float(np.mean([np.log(np.exp(log_second_moment(cfg['resc'][pi], P.lq, P.lS, one)[0])
                                                   .mean()) for pi, P in enumerate(pops)]))
                return acc, rho / npop

            def point_rows(cfg, acc, rho):
                rows = []
                for phi in PHIS:
                    mt = metrics(acc[phi][0])
                    C = float(acc[phi][0][-1] / npop * cfg['nfe'])
                    rows.append({'phi': phi, 'C': C, 'keff': cfg.get('k_steps', cfg['nfe']), 'rho': float(rho[0]),
                                 'sm': float(np.exp(cfg['lsm']))} | {k: float(v) for k, v in mt.items()})
                return rows

            # point estimates
            srows = []
            for (n, k), cfg in stoch.items():
                acc, rho = evaluate(cfg, False)
                cfg['k_steps'] = keff(k, t)
                cfg['rows'] = point_rows(cfg, acc, rho)
                for r in cfg['rows']:
                    srows.append(r | {'n': n, 'k': k, 'keff': keff(k, t)})
            front = sorted([srows[i] for i in pareto(srows)], key=lambda r: r['C'])
            front_n = sorted([srows[i] for i in pareto([dict(r, MR=r['NRM']) for r in srows])], key=lambda r: r['C'])
            ref = next(r for r in srows if (r['n'], r['k'], r['phi']) == REF)
            for cfg in cfgs:
                acc, rho = evaluate(cfg, False)
                cfg['rows'] = point_rows(cfg, acc, rho)
                for r in cfg['rows']:
                    cand = [f for f in front if f['C'] <= r['C'] * (1 + 1e-9)]
                    r['match'] = max(cand, key=lambda f: f['MR']) if cand else None
                    cand = [f for f in front_n if f['C'] <= r['C'] * (1 + 1e-9)]
                    r['match_n'] = max(cand, key=lambda f: f['NRM']) if cand else None
                cand = [x for x in stoch.values() if x['nfe'] <= cfg['nfe']]
                cfg['match_rho'] = max(cand, key=lambda x: x['rows'][0]['rho']) if cand else None
            cells[(c, t)] = {'cfgs': cfgs, 'stoch': stoch, 'srows': srows, 'front': front, 'ref': ref, 'pops': pops,
                             'evaluate': evaluate}

            # bootstrap: every configuration of ours, the matched stochastic configurations on demand
            sboot = {}

            def stoch_boot(n, k):
                if (n, k) not in sboot:
                    acc, rho = evaluate(stoch[(n, k)], True)
                    sboot[(n, k)] = ({phi: metrics(acc[phi])['MR'] for phi in PHIS}, rho,
                                     {phi: metrics(acc[phi])['NRM'] for phi in PHIS})
                return sboot[(n, k)]
            bt = {}
            for cfg in cfgs:
                acc, rho = evaluate(cfg, True)
                bt[id(cfg)] = ({phi: metrics(acc[phi])['MR'] for phi in PHIS}, rho,
                               {phi: metrics(acc[phi])['NRM'] for phi in PHIS})
            tw_rho = bt[id(next(x for x in cfgs if x['fam'] == 'tweedie'))][1]
            for cfg in cfgs:
                mrb, rhob, nrmb = bt[id(cfg)]
                cfg['rho_se'] = float(np.std(rhob[1:]))
                mr_ = cfg['match_rho']
                base_rho = stoch_boot(mr_['n'], mr_['k'])[1] if mr_ else tw_rho
                cfg['d_rho_front'] = float(rhob[0] - base_rho[0])
                cfg['d_rho_front_ci'] = ci(rhob[1:] - base_rho[1:])
                rz = next(x for x in cfgs if x['fam'] == 'rz' and x.get('m') == cfg.get('m')) if 'm' in cfg else None
                for r in cfg['rows']:
                    phi = r['phi']
                    mf = r['match']
                    base_mr = stoch_boot(mf['n'], mf['k'])[0][mf['phi']] if mf else np.zeros_like(mrb[phi])
                    r['d_front'] = float(mrb[phi][0] - base_mr[0])
                    r['d_front_ci'] = ci(mrb[phi][1:] - base_mr[1:])
                    mn = r['match_n']
                    base_n = stoch_boot(mn['n'], mn['k'])[2][mn['phi']] if mn else np.zeros_like(nrmb[phi])
                    r['d_nrm_front'] = float(nrmb[phi][0] - base_n[0])
                    r['d_nrm_front_ci'] = ci(nrmb[phi][1:] - base_n[1:])
                    if rz is not None and rz is not cfg:
                        r['d_rz'] = float(mrb[phi][0] - bt[id(rz)][0][phi][0])
                        r['d_rz_ci'] = ci(mrb[phi][1:] - bt[id(rz)][0][phi][1:])
                        r['d_rho_rz'] = float(rhob[0] - bt[id(rz)][1][0])
                        r['d_rho_rz_ci'] = ci(rhob[1:] - bt[id(rz)][1][1:])
                    if mf:
                        r['match_rho'] = float(stoch_boot(mf['n'], mf['k'])[1][0])
                        r['match_sm'] = float(next(x for x in stoch[(mf['n'], mf['k'])]['rows']
                                                   if x['phi'] == mf['phi'])['sm'])
            print(f'class {c}, t {t}: {len(cfgs)} configurations', flush=True)

    # ---- summary
    L = ['# ODE endpoint plus forward noise: offline check\n']
    for c in CLASSES:
        inf = oinfo[c]
        L.append(f'- class {c}: seeds {inf["args"]["seeds"]}, {inf["passes"]} U-Net passes, {inf["seconds"]:.0f} s; '
                 f'replay max |Δ log psi| against budget.py = {max(inf["replay"].values())} over '
                 f'{len(inf["replay"])} (seed, t); noises F = {inf["args"]["noises"]}')
    L.append(f'- targets per t: ' + '; '.join(f't {t}: ' + ', '.join(f'{l}→{s}' for l, s in labels(t, ss_all, ks_o,
                                                                                             fixed)) for t in ts))
    L.append(f'- grids per m (state indices): ' + '; '.join(f'm {m}: ' + ', '.join(f't {t} {g}' for t, g in
                                                                                     oinfo[1]['grids'][str(m)].items())
                                                             for m in ms if m > 1))
    L.append(f'- needs rescue (time-profile stage 1, das): ' + ', '.join(
        f'class {c}: {[t for t in ts if need[(c, t)]]}' for c in CLASSES))
    L.append(f'- bootstrap: {args.boot} trajectory resamples per (class, population), paired across t and '
             f'configurations\n')

    def mlabel(r):
        mf = r.get('match')
        return '— (0 NFE: MR 0)' if not mf else f"({mf['n']}, {mf['k']}, {mf['phi']:g}) C/K {mf['C'] / K:.2f}: {fmt(mf['MR'])}"

    def nlabel(r):
        mf = r.get('match_n')
        return '— (NRM 0)' if not mf else f"({mf['n']}, {mf['k']}, {mf['phi']:g}) C/K {mf['C'] / K:.2f}: {fmt(mf['NRM'])}"

    def rlabel(cfg):
        mf = cfg.get('match_rho')
        return 'tweedie' if not mf else f"({mf['n']}, {mf['k']}) {mf['nfe']} NFE: {fmt(mf['rows'][0]['rho'])}"

    def name(cfg):
        if cfg['fam'] == 'ons':
            return f"ons m={cfg['m']} s={cfg['s']} ({cfg['lab']}) n={cfg['n']}"
        if cfg['fam'] == 'rz':
            return f"r(z) m={cfg['m']}"
        return cfg['fam']

    L.append('## 1. Every configuration at phi = 1 (FK + DAS readings)\n')
    L.append('Spearman (SE) with M; precision / recall / MR / NRM on the kappa-weighted killed set; m/m* full usage; '
             'matched stochastic = frontier point of largest MR with cost <= C; Δ intervals paired 95%.\n')
    for c in CLASSES:
        for t in ts:
            e = cells[(c, t)]
            L.append(f'### class {c}, t {t}' + (' (needs rescue)' if need[(c, t)] else '') +
                     f" — reference (32, end, 1): MR {fmt(e['ref']['MR'])}, prec {fmt(e['ref']['prec'])}, "
                     f"C/K {e['ref']['C'] / K:.1f}\n")
            L.append('| estimator | NFE/node | C/K | Spearman (SE) | prec | rec | MR | NRM | m/m* | matched stochastic | '
                     'ΔMR vs matched [95%] | NRM-matched stochastic | ΔNRM [95%] | best stochastic ρ at <= NFE/node | '
                     'Δρ [95%] | ΔMR vs r(z) [95%] | Δρ vs r(z) [95%] |')
            L.append('| --- ' * 17 + '|')
            for cfg in e['cfgs']:
                r = next(x for x in cfg['rows'] if x['phi'] == 1.0)
                drz = (f"{fmt(r['d_rz'])} [{fmt(r['d_rz_ci'][0])}, {fmt(r['d_rz_ci'][1])}]" if 'd_rz' in r else '—')
                drho = (f"{fmt(r['d_rho_rz'])} [{fmt(r['d_rho_rz_ci'][0])}, {fmt(r['d_rho_rz_ci'][1])}]"
                        if 'd_rho_rz' in r else '—')
                L.append(f"| {name(cfg)} | {cfg['nfe']} | {r['C'] / K:.2f} | {fmt(r['rho'])} ({fmt(cfg['rho_se'])}) | "
                         f"{fmt(r['prec'])} | {fmt(r['rec'])} | {fmt(r['MR'])} | {fmt(r['NRM'])} | {r['sm']:.3g} | "
                         f"{mlabel(r)} | {fmt(r['d_front'])} [{fmt(r['d_front_ci'][0])}, {fmt(r['d_front_ci'][1])}] | "
                         f"{nlabel(r)} | {fmt(r['d_nrm_front'])} [{fmt(r['d_nrm_front_ci'][0])}, "
                         f"{fmt(r['d_nrm_front_ci'][1])}] | {rlabel(cfg)} | {fmt(cfg['d_rho_front'])} "
                         f"[{fmt(cfg['d_rho_front_ci'][0])}, {fmt(cfg['d_rho_front_ci'][1])}] | {drz} | {drho} |")
            L.append('')

    # frontier position over every phi
    L.append('## 2. Position against the stochastic-pilot frontier (every phi)\n')
    L.append('| class | t | needs rescue | configs (ons, all phi) | MR: point above | MR: interval above 0 | '
             'NRM: interval above 0 | ρ (phi-free configs): interval above 0 | best MR margin: config, C/K, MR, prec, '
             'matched, ΔMR [95%] | best NRM margin: config, C/K, NRM, prec, matched, ΔNRM [95%] | best ρ margin: '
             'config, ρ, stochastic, Δρ [95%] | best r(z) MR margin |')
    L.append('| --- ' * 12 + '|')
    pos = {}
    for c in CLASSES:
        for t in ts:
            e = cells[(c, t)]
            rr = [(cfg, r) for cfg in e['cfgs'] if cfg['fam'] == 'ons' for r in cfg['rows']]
            above = [x for x in rr if x[1]['d_front'] > 0]
            sig = [x for x in rr if x[1]['d_front_ci'][0] > 0]
            best = max(rr, key=lambda x: x[1]['d_front'])
            rzb = max([(cfg, r) for cfg in e['cfgs'] if cfg['fam'] == 'rz' for r in cfg['rows']],
                      key=lambda x: x[1]['d_front'])
            sig_n = [x for x in rr if x[1]['d_nrm_front_ci'][0] > 0]
            best_n = max(rr, key=lambda x: x[1]['d_nrm_front'])
            on = [cfg for cfg in e['cfgs'] if cfg['fam'] == 'ons']
            sig_r = [cfg for cfg in on if cfg['d_rho_front_ci'][0] > 0]
            best_r = max(on, key=lambda x: x['d_rho_front'])
            pos[(c, t)] = {'n': len(rr), 'above': len(above), 'sig': [(name(a), b['phi']) for a, b in sig],
                           'sig_n': [(name(a), b['phi']) for a, b in sig_n], 'sig_r': [name(x) for x in sig_r],
                           'best': (best[0], best[1]), 'best_n': best_n, 'best_r': best_r, 'rzb': rzb}
            b, bn = best[1], best_n[1]
            L.append(f"| {c} | {t} | {'yes' if need[(c, t)] else ''} | {len(rr)} | {len(above)} | {len(sig)} | "
                     f"{len(sig_n)} | {len(sig_r)} | "
                     f"{name(best[0])} phi {b['phi']:g}, {b['C'] / K:.2f}, {fmt(b['MR'])}, {fmt(b['prec'])}, {mlabel(b)}, "
                     f"{fmt(b['d_front'])} [{fmt(b['d_front_ci'][0])}, {fmt(b['d_front_ci'][1])}] | "
                     f"{name(best_n[0])} phi {bn['phi']:g}, {bn['C'] / K:.2f}, {fmt(bn['NRM'])}, {fmt(bn['prec'])}, "
                     f"{nlabel(bn)}, {fmt(bn['d_nrm_front'])} [{fmt(bn['d_nrm_front_ci'][0])}, "
                     f"{fmt(bn['d_nrm_front_ci'][1])}] | {name(best_r)}, {fmt(best_r['rows'][0]['rho'])}, "
                     f"{rlabel(best_r)}, {fmt(best_r['d_rho_front'])} [{fmt(best_r['d_rho_front_ci'][0])}, "
                     f"{fmt(best_r['d_rho_front_ci'][1])}] | "
                     f"{name(rzb[0])} phi {rzb[1]['phi']:g}: {fmt(rzb[1]['d_front'])} "
                     f"[{fmt(rzb[1]['d_front_ci'][0])}, {fmt(rzb[1]['d_front_ci'][1])}] |")
    L.append('')
    both = [t for t in ts if need[(1, t)] and need[(3, t)]]
    dec_front = [t for t in both if pos[(1, t)]['sig'] and pos[(3, t)]['sig']]
    dec_front_same = {t: sorted(set(pos[(1, t)]['sig']) & set(pos[(3, t)]['sig'])) for t in dec_front}
    dec_front_same = {t: v for t, v in dec_front_same.items() if v}

    def beats_rz(c, t):
        return [(name(cfg), r['phi']) for cfg in cells[(c, t)]['cfgs'] if cfg['fam'] == 'ons' for r in cfg['rows']
                if r['phi'] == 1.0 and r['d_rz_ci'][0] > 0 and r['d_rho_rz_ci'][0] > 0]
    dec_rz = {t: (beats_rz(1, t), beats_rz(3, t)) for t in both}
    dec_rz_same = {t: sorted(set(a) & set(b)) for t, (a, b) in dec_rz.items() if set(a) & set(b)}
    L.append(f'- times that need rescue in both classes: {both}')
    L.append(f'- above the frontier with the interval above 0 in both classes (some configuration in each): '
             f'{dec_front or "none"}; the same configuration in both: {dec_front_same or "none"}')
    L.append('- beats r(z) at the same m (MR and Spearman intervals above 0, phi = 1): ' + '; '.join(
        f't {t}: class 1 {len(a)}, class 3 {len(b)} configurations' for t, (a, b) in dec_rz.items())
             + f'; the same configuration in both: {dec_rz_same or "none"}')
    dec_nrm_same = {t: sorted(set(pos[(1, t)]['sig_n']) & set(pos[(3, t)]['sig_n'])) for t in both}
    dec_nrm_same = {t: v for t, v in dec_nrm_same.items() if v}
    dec_rho_same = {t: sorted(set(pos[(1, t)]['sig_r']) & set(pos[(3, t)]['sig_r'])) for t in both}
    dec_rho_same = {t: v for t, v in dec_rho_same.items() if v}
    L.append(f'- above the NRM frontier (interval above 0) with the same configuration in both classes: '
             f'{dec_nrm_same or "none"}')
    L.append(f'- Spearman above the best stochastic pilot with at most the same NFE per node (interval above 0), '
             f'same configuration in both classes: {dec_rho_same or "none"}')
    cand = bool(dec_front_same) or bool(dec_rz_same)
    L.append(f'- decision: {"candidate" if cand else "not a candidate"}\n')

    # effects of m, s, n
    L.append('## 3. Effects of m, s and n (phi = 1; means over the targets of each t)\n')
    L.append('| class | t | m | r(z): ρ / MR | ons n=16 over s: ρ range / MR range | best s (n=16) by MR: s, ρ, MR | '
             'n = 1 / 4 / 16 at that s: MR | n = 1 / 4 / 16 at that s: ρ |')
    L.append('| --- ' * 8 + '|')
    eff = []
    for c in CLASSES:
        for t in ts:
            e = cells[(c, t)]
            for m in ms:
                rz = next(cfg for cfg in e['cfgs'] if cfg['fam'] == 'rz' and cfg['m'] == m)
                rzr = next(x for x in rz['rows'] if x['phi'] == 1.0)
                on = [cfg for cfg in e['cfgs'] if cfg['fam'] == 'ons' and cfg['m'] == m]
                o16 = [(cfg, next(x for x in cfg['rows'] if x['phi'] == 1.0)) for cfg in on if cfg['n'] == 16]
                bs = max(o16, key=lambda x: x[1]['MR'])
                per_n = [next(x for x in cfg['rows'] if x['phi'] == 1.0) for cfg in on if cfg['s'] == bs[0]['s']]
                eff.append({'class': c, 't': t, 'm': m, 'rz_rho': rzr['rho'], 'rz_MR': rzr['MR'],
                            'ons16': [(cfg['s'], r['rho'], r['MR'], r['sm']) for cfg, r in o16]})
                L.append(f"| {c} | {t} | {m} | {fmt(rzr['rho'])} / {fmt(rzr['MR'])} | "
                         f"{fmt(min(r['rho'] for _, r in o16))}–{fmt(max(r['rho'] for _, r in o16))} / "
                         f"{fmt(min(r['MR'] for _, r in o16))}–{fmt(max(r['MR'] for _, r in o16))} | "
                         f"{bs[0]['s']}, {fmt(bs[1]['rho'])}, {fmt(bs[1]['MR'])} | "
                         + ' / '.join(fmt(x['MR']) for x in per_n) + ' | ' + ' / '.join(fmt(x['rho']) for x in per_n)
                         + ' |')
    L.append('')
    L.append('## 4. Stochastic pilots for reference (phi = 1): Spearman (untempered mean) / MR\n')
    L.append('| class | t | ' + ' | '.join(f'k={k}' for k in list(KS) + ['end']) + ' |')
    L.append('| --- ' * (3 + len(KS)) + '|')
    for c in CLASSES:
        for t in ts:
            st = cells[(c, t)]['stoch']
            row = []
            for k in list(KS) + ['end']:
                if (8, k) not in st:
                    row.append('—')
                    continue
                r = next(x for x in st[(8, k)]['rows'] if x['phi'] == 1.0)
                row.append(f"n=8: {fmt(r['rho'])} / {fmt(r['MR'])} (C/K {r['C'] / K:.1f})")
            L.append(f'| {c} | {t} | ' + ' | '.join(row) + ' |')
    L.append('')
    (out / 'summary.md').write_text('\n'.join(L) + '\n')

    # ---- configs.csv
    with open(out / 'configs.csv', 'w', newline='') as fh:
        wr = csv.writer(fh)
        wr.writerow(['class', 't', 'family', 'm', 's', 'target', 'n', 'k', 'phi', 'nfe_per_node', 'C_over_K', 'spearman',
                     'spearman_se', 'prec', 'rec', 'MR', 'NRM', 'MR_rel_ref', 'sm_full', 'match_n', 'match_k',
                     'match_phi', 'match_C_over_K', 'match_MR', 'dMR_front', 'dMR_front_lo', 'dMR_front_hi', 'dMR_rz',
                     'dMR_rz_lo', 'dMR_rz_hi', 'drho_rz', 'drho_rz_lo', 'drho_rz_hi', 'matchN_n', 'matchN_k',
                     'matchN_phi', 'matchN_C_over_K', 'matchN_NRM', 'dNRM_front', 'dNRM_front_lo', 'dNRM_front_hi',
                     'matchR_n', 'matchR_k', 'matchR_rho', 'drho_front', 'drho_front_lo', 'drho_front_hi',
                     'pareto_stoch'])
        for (c, t), e in cells.items():
            fr = {(f['n'], f['k'], f['phi']) for f in e['front']}
            for cfg in e['cfgs'] + list(e['stoch'].values()):
                for r in cfg['rows']:
                    mf = r.get('match')
                    g = lambda key, i=None: (r[key] if i is None else r[key][i]) if key in r else float('nan')  # noqa
                    wr.writerow([c, t, cfg['fam'], cfg.get('m', ''), cfg.get('s', ''), cfg.get('lab', ''), cfg['n'],
                                 cfg.get('k', ''), r['phi'], cfg['nfe'], f"{r['C'] / K:.4g}", f"{r['rho']:.4g}",
                                 f"{cfg.get('rho_se', float('nan')):.3g}"]
                                + [f'{r[x]:.4g}' for x in ('prec', 'rec', 'MR', 'NRM')]
                                + [f"{r['MR'] / e['ref']['MR']:.4g}", f"{r['sm']:.4g}"]
                                + ([mf['n'], mf['k'], mf['phi'], f"{mf['C'] / K:.4g}", f"{mf['MR']:.4g}"] if mf
                                   else ['', '', '', '', ''])
                                + [f'{g(*a):.4g}' for a in (('d_front',), ('d_front_ci', 0), ('d_front_ci', 1),
                                                            ('d_rz',), ('d_rz_ci', 0), ('d_rz_ci', 1), ('d_rho_rz',),
                                                            ('d_rho_rz_ci', 0), ('d_rho_rz_ci', 1))]
                                + ([r['match_n'][x] for x in ('n', 'k', 'phi')] + [f"{r['match_n']['C'] / K:.4g}",
                                                                                   f"{r['match_n']['NRM']:.4g}"]
                                   if r.get('match_n') else ['', '', '', '', ''])
                                + [f'{g(*a):.4g}' for a in (('d_nrm_front',), ('d_nrm_front_ci', 0),
                                                            ('d_nrm_front_ci', 1))]
                                + ([cfg['match_rho']['n'], cfg['match_rho']['k'],
                                    f"{cfg['match_rho']['rows'][0]['rho']:.4g}"] if cfg.get('match_rho') else
                                   ['', '', ''])
                                + ([f"{cfg[x]:.4g}" for x in ('d_rho_front',)]
                                   + [f"{cfg['d_rho_front_ci'][i]:.4g}" for i in (0, 1)] if 'd_rho_front' in cfg
                                   else ['', '', ''])
                                + [int(cfg['fam'] == 'stoch' and (cfg['n'], cfg['k'], r['phi']) in fr)])

    # ---- units.csv
    with open(out / 'units.csv', 'w', newline='') as fh:
        wr = csv.writer(fh)
        labs_all = [f'k{k}' for k in ks_o] + [f's{s}' for s in fixed]
        wr.writerow(['class', 'seed', 't', 'state', 'log_psi', 'M', 'q', 'kappa_das', 'T_das']
                    + [f'rz_m{m}' for m in ms] + [f'logH_das_m{m}_{lb}_n16' for m in ms for lb in labs_all])
        for c in CLASSES:
            for ti, t in enumerate(ts):
                e = cells[(c, t)]
                lab = dict(labels(t, ss_all, ks_o, fixed))
                for pi, P in enumerate(e['pops']):
                    p = np.exp(P.lw - P.lw.max())
                    p /= p.sum()
                    q = np.exp(P.lq - P.lq.max())
                    q /= q.sum()
                    kap = np.maximum(0, 1 - K * p)
                    T = (kap > 0) & (K * q >= 1)
                    H = {}
                    for mi, m in enumerate(ms):
                        for lb in labs_all:
                            if lb in lab:
                                H[(m, lb)] = subset_means(beta(lab[lb], 'das') * od[c]['ons'][
                                    pi, ti, mi, ss_all.index(lab[lb])].astype(np.float64), 16)[0]
                            else:
                                H[(m, lb)] = np.full(S, np.nan)
                    for i in range(S):
                        wr.writerow([c, bd[c]['seeds'][pi], t, i]
                                    + [f'{v:.6g}' for v in (P.logpsi[i], np.exp(P.lq[i]), q[i], kap[i])] + [int(T[i])]
                                    + [f"{od[c]['rz'][pi, ti, mi, i]:.6g}" for mi in range(len(ms))]
                                    + [f'{H[(m, lb)][i]:.6g}' for m in ms for lb in labs_all])

    def jsonable(x):
        if isinstance(x, dict):
            return {str(k): jsonable(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [jsonable(v) for v in x]
        if isinstance(x, (np.floating, np.integer)):
            return x.item()
        return x
    (out / 'tables.json').write_text(json.dumps(jsonable({
        'position': {f'c{c}_t{t}': {'n': v['n'], 'above': v['above'], 'sig': v['sig'],
                                    'best': {'cfg': name(v['best'][0]), 'phi': v['best'][1]['phi'],
                                             'C_over_K': v['best'][1]['C'] / K, 'MR': v['best'][1]['MR'],
                                             'rho': v['best'][1]['rho'], 'prec': v['best'][1]['prec'],
                                             'sm': v['best'][1]['sm'], 'd_front': v['best'][1]['d_front'],
                                             'd_front_ci': v['best'][1]['d_front_ci'],
                                             'match': ({kk: v['best'][1]['match'][kk] for kk in ('n', 'k', 'phi', 'C',
                                                                                                 'MR', 'prec', 'sm')}
                                                       if v['best'][1]['match'] else None)}}
                     for (c, t), v in pos.items()},
        'decision': {'both': both, 'front': dec_front, 'front_same': dec_front_same, 'rz': dec_rz,
                     'rz_same': dec_rz_same, 'nrm_same': dec_nrm_same, 'rho_same': dec_rho_same,
                     'candidate': cand},
        'effects': eff}), indent=1, default=float))

    # ---- figures: cost-MR per class over the stochastic frontier
    for c in CLASSES:
        fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), sharey=True)
        for ax, t in zip(axes.flat, ts):
            e = cells[(c, t)]
            sr = e['srows']
            ax.scatter([max(r['C'] / K, 0.02) for r in sr], [r['MR'] for r in sr], s=6, color=GRAY, alpha=0.35)
            fr = e['front']
            ax.plot([max(r['C'] / K, 0.02) for r in fr], [r['MR'] for r in fr], '-', color='k', lw=1.2,
                    drawstyle='steps-post', label='stochastic frontier')
            ax.plot(e['ref']['C'] / K, e['ref']['MR'], '*', ms=10, color='k')
            for cfg in e['cfgs']:
                r = next(x for x in cfg['rows'] if x['phi'] == 1.0)
                x = max(r['C'] / K, 0.02)
                if cfg['fam'] == 'ons':
                    ax.plot(x, r['MR'], NMARK[cfg['n']], ms=4, mfc='none', color=MCOL[cfg['m']], alpha=0.8)
                elif cfg['fam'] == 'rz':
                    ax.plot(x, r['MR'], 'D', ms=7, color=MCOL[cfg['m']], mec='k')
            ax.set_xscale('log')
            ax.set_ylim(-0.02, 1.0)
            ax.set_title(f'class {c}, t = {t}' + (' (needs rescue)' if need[(c, t)] else ''), fontsize=9)
        hs = [plt.Line2D([], [], color='k', lw=1.2, label='stochastic-pilot frontier'),
              plt.Line2D([], [], marker='*', ls='', color='k', ms=9, label='reference (32, end)')]
        hs += [plt.Line2D([], [], marker='D', ls='', color=MCOL[m], mec='k', label=f'r(z), m = {m}') for m in ms]
        hs += [plt.Line2D([], [], marker=NMARK[n], ls='', mfc='none', color=GRAY, label=f'ODE + noise, n = {n}')
               for n in NOISE_NS]
        axes[0, 0].legend(handles=hs, fontsize=6.5, loc='upper left')
        fig.supxlabel('extra NFE per event / K (0 NFE drawn at 0.02)')
        fig.supylabel('mass recall MR (phi = 1 for ODE + noise; colour = m)')
        fig.tight_layout()
        fig.savefig(out / f'figs/cost_mr_c{c}.png', dpi=140)
        plt.close(fig)

    # Spearman against s per m (n = 16), r(z) as a dashed level
    fig, axes = plt.subplots(2, len(ts), figsize=(3 * len(ts), 6), sharey='row')
    for ri, c in enumerate(CLASSES):
        for ax, t in zip(axes[ri], ts):
            e = cells[(c, t)]
            for m in ms:
                on = sorted([cfg for cfg in e['cfgs'] if cfg['fam'] == 'ons' and cfg['m'] == m and cfg['n'] == 16],
                            key=lambda x: x['s'])
                ax.plot([x['s'] for x in on], [x['rows'][0]['rho'] for x in on], '-o', ms=3, color=MCOL[m],
                        label=f'm={m}')
                rz = next(cfg for cfg in e['cfgs'] if cfg['fam'] == 'rz' and cfg['m'] == m)
                ax.axhline(rz['rows'][0]['rho'], color=MCOL[m], ls='--', lw=0.8)
            tw = next(cfg for cfg in e['cfgs'] if cfg['fam'] == 'tweedie')
            ax.axhline(tw['rows'][0]['rho'], color='k', ls=':', lw=0.8)
            ax.set_title(f'class {c}, t = {t}', fontsize=9)
            ax.set_xlabel('target time s')
        axes[ri, 0].set_ylabel('Spearman with M')
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / 'figs/spearman_s.png', dpi=140)
    plt.close(fig)
    print((out / 'summary.md').read_text()[:6000])


if __name__ == '__main__':
    main()
