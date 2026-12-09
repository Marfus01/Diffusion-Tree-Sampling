"""End-to-end tables of 中点 bridge 估值的超参与同预算比较 (lavr_run.py --plan bt_plan units), FK + DAS, K = 64,
classes 1 and 3, seeds 0-11. Runs on the local machine.

Units: --root (this batch) and --prev-root (smc-odenoise-allnode: base and kp2 at seeds 0-5, same streams and code
path; the rerun of base at class 1, seed 0 is compared field by field).
Metrics per unit: KID and CMMD against pi*_0 (x 10^3), re-resampled FID, distinct samples, N_fam(40); cost C = total
U-Net passes of the 16 runs, x = C / C0, C0 = 16 x 50 x 64.
Paired comparison of method m against reference r in class c: d_j = log(Q_m,j / Q_r,j) over the seeds, reported as
exp(mean d +- t_{n-1, 0.975} sd / sqrt(n)), for seeds 0-11, 0-5 and 6-11.
Equal-average-total-NFE comparison: xbar = mean_j x_j; the curve points b in (1, 2, 4, 8) (base, kp2, kp4, kp8)
around xbar, w = (log xbar - log b_L) / (log b_U - log b_L), R = exp(mean_j [log Q_m,j - (1 - w) log Q_bL,j -
w log Q_bU,j]); 95% interval from a joint bootstrap of the seeds (cost, method metric and every curve metric of a seed
kept together, xbar, the segment and w recomputed); replicates with xbar outside [1, 8] are counted, not clipped; no
value when xbar itself is outside. Sensitivity: interpolation at each seed's own cost, then the mean.
Group 7c: p-values of the paired log-ratio t tests on seeds 6-11, Holm over the at most four comparisons.
Stopping rule: KID ratio to the unstopped config, total-cost ratio sum_j C_stop / sum_j C_full with a seed bootstrap,
stop times, probe events and the share of runs never stopped.
Per event-time segment (pooled over seeds and runs): run-events per run, extra NFE per run-event / K, post-selection
ESS / K, TV of the selection from W, log H - log psi_t^beta_t.
Usage: python bt_summary.py --root <run> --prev-root <smc-odenoise-allnode run> --frozen <bt_frozen.json> --out <dir>
"""
import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats as st  # noqa: E402

CLASSES = (1, 3)
SEEDS = tuple(range(12))
CURVE = (('base', 1), ('kp2', 2), ('kp4', 4), ('kp8', 8))
C0 = 16 * 50 * 64
KEYS = ('kid', 'cmmd')
SEGS = (('[30,49]', 30, 49), ('[20,29]', 20, 29), ('[13,19]', 13, 19), ('[7,12]', 7, 12), ('[2,6]', 2, 6))
BOOT = 4000


def metric(d, key):
    m = d['metrics']
    return {'kid': m['kid_pi'], 'cmmd': m['cmmd_pi'] * 1e3, 'fid_rr': d['metrics_rr']['fid_real'],
            'distinct': m['distinct'], 'nfam40': d['n_fam_mean']['40'], 'x': d['nfe_total'] / C0,
            'bwd': d.get('bwd_total', 0) / C0, 't_sample': d['seconds_sample']}[key]


def fig_label(m):
    """Descriptive ASCII label of a config name for the figure."""
    n = m.replace('bt-', '')
    stop = n.endswith('-stop')
    parts = n.replace('-stop', '').split('-')
    B = parts[0][1:]
    if parts[1] == 'ch':
        return f'children N={B}'
    est, rule = parts[1], parts[2]
    rule = {'old': 'old rule'}.get(rule, rule.replace('r', 'rho ').replace('a', 's0=').replace('x', 'x='))
    fam = est.rstrip('0123456789')
    p = est[len(fam):]
    name = {'oj': f'one-jump n={B}', 'ode': f'ODE ({p},{int(B) + 1 - int(p) if p else 0})',
            'mj': f'multi-jump J={p}', 'pb': f'pilot k={p}'}[fam]
    return f'{name}, {rule}' + (' + stop' if stop else '')


def load(root):
    out = {}
    for p in Path(root, 'units').glob('*.json'):
        d = json.loads(p.read_text())
        u = d['unit']
        out[(u['cfg'], u['cls'], u['seed'])] = d
    return out


def paired(U, m, r, c, seeds, key):
    d = np.array([math.log(metric(U[(m, c, s)], key) / metric(U[(r, c, s)], key)) for s in seeds])
    n = len(d)
    h = st.t.ppf(0.975, n - 1) * d.std(ddof=1) / math.sqrt(n)
    tstat = d.mean() / (d.std(ddof=1) / math.sqrt(n)) if d.std(ddof=1) > 0 else 0.0
    p = 2 * st.t.sf(abs(tstat), n - 1)
    return {'ratio': math.exp(d.mean()), 'lo': math.exp(d.mean() - h), 'hi': math.exp(d.mean() + h),
            'better': int((d < 0).sum()), 'n': n, 'p': float(p)}


def word(r):
    return '更好' if r['hi'] < 1 else ('更差' if r['lo'] > 1 else '未分辨出差异')


def interp_R(xbar, lq_m, lq_curve):
    """log R at mean cost xbar for method log metrics lq_m [n] and curve log metrics {b: [n]}; None outside [1, 8]."""
    bs = [b for _, b in CURVE]
    if not (1 <= xbar <= 8):
        return None
    k = max(i for i in range(len(bs) - 1) if bs[i] <= xbar) if xbar < 8 else len(bs) - 2
    bl, bu = bs[k], bs[k + 1]
    w = (math.log(xbar) - math.log(bl)) / (math.log(bu) - math.log(bl))
    return float(np.mean(lq_m - (1 - w) * lq_curve[bl] - w * lq_curve[bu]))


def same_nfe(U, m, c, key, rng):
    x = np.array([metric(U[(m, c, s)], 'x') for s in SEEDS])
    lq = np.array([math.log(metric(U[(m, c, s)], key)) for s in SEEDS])
    lc = {b: np.array([math.log(metric(U[(cfg, c, s)], key)) for s in SEEDS]) for cfg, b in CURVE}
    pt = interp_R(x.mean(), lq, lc)
    reps, out = [], 0
    for _ in range(BOOT):
        idx = rng.integers(0, len(SEEDS), len(SEEDS))
        v = interp_R(x[idx].mean(), lq[idx], {b: v[idx] for b, v in lc.items()})
        if v is None:
            out += 1
        else:
            reps.append(v)
    res = {'xbar': float(x.mean()), 'R': None if pt is None else math.exp(pt), 'out_of_range': out / BOOT}
    if reps and pt is not None:
        lo, hi = np.percentile(reps, [2.5, 97.5])
        res.update({'lo': math.exp(lo), 'hi': math.exp(hi)})
    # sensitivity: per-seed interpolation
    per = []
    for i in range(len(SEEDS)):
        v = interp_R(x[i], lq[i:i + 1], {b: v[i:i + 1] for b, v in lc.items()})
        per.append(v)
    res['R_per_seed_interp'] = None if any(v is None for v in per) else math.exp(float(np.mean(per)))
    return res


def seg_of(t):
    for name, lo, hi in SEGS:
        if lo <= t <= hi:
            return name
    return None


def seg_stats(U, m, c):
    acc = defaultdict(lambda: defaultdict(float))
    runs = 0
    for s in SEEDS:
        if (m, c, s) not in U:
            continue
        d = U[(m, c, s)]
        runs += d['unit']['R']
        for e in d['events']:
            g = seg_of(50 - e['state'])
            a = acc[g]
            a['n'] += e['runs']
            a['nfe'] += e.get('nfe_moves', 0)
            a['ess'] += e['ess_after_frac'] * e['runs']
            if 'tv_sel' in e:
                a['tv'] += e['tv_sel'] * e['runs']
                a['ntv'] += e['runs']
                a['dlog'] += e['log_h_minus_psi'] * e['runs']
    out = {}
    for g, a in acc.items():
        out[g] = {'events_per_run': a['n'] / runs, 'nfe_per_event_K': a['nfe'] / a['n'] / 64,
                  'ess_after': a['ess'] / a['n'], 'tv': a['tv'] / a['ntv'] if a['ntv'] else None,
                  'dlog': a['dlog'] / a['ntv'] if a['ntv'] else None}
    return out


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj


def main():
    ap = argparse.ArgumentParser()
    for k in ('root', 'prev-root', 'frozen', 'out'):
        ap.add_argument(f'--{k}', required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    U = load(a.root)
    P = load(a.prev_root)
    fr = json.loads(Path(a.frozen).read_text())
    roles = {k: v.replace(' (reused)', '') for k, v in fr['roles'].items()}
    out = Path(a.out)
    (out / 'figs').mkdir(parents=True, exist_ok=True)
    res = {'roles': roles}
    # bit identity of the base rerun
    new, old = U.get(('base', 1, 0)), P.get(('base', 1, 0))
    if new and old:
        fields = ('metrics', 'metrics_rr', 'nfe_total', 'events', 'ess_final_runs', 'n_fam_runs', 'n_resample_mean')
        res['base_rerun_equal'] = {f: new[f] == old[f] for f in fields}
    for c in CLASSES:
        for s in range(6):
            for cfg in ('base', 'kp2'):
                if (cfg, c, s) in P and (cfg, c, s) not in U:
                    U[(cfg, c, s)] = P[(cfg, c, s)]
                elif (cfg, c, s) in P and cfg == 'base' and (c, s) == (1, 0):
                    pass
    methods = [m for m in fr['configs'] if all((m, c, s) in U for c in CLASSES for s in SEEDS)]
    missing = [m for m in fr['configs'] if m not in methods]
    curve_ok = all((cfg, c, s) in U for cfg, _ in CURVE for c in CLASSES for s in SEEDS)
    res['missing'] = missing
    res['curve_complete'] = curve_ok
    allm = [cfg for cfg, _ in CURVE] + methods
    res['cells'] = {m: {c: {k: [float(np.mean([metric(U[(m, c, s)], k) for s in SEEDS])),
                                float(np.std([metric(U[(m, c, s)], k) for s in SEEDS], ddof=1))]
                            for k in ('kid', 'cmmd', 'fid_rr', 'distinct', 'nfam40', 'x', 'bwd', 't_sample')}
                        for c in CLASSES} for m in allm if all((m, c, s) in U for c in CLASSES for s in SEEDS)}
    pairs = []
    for B in (1, 4, 8, 12):
        b, ch = roles.get(f'g7_B{B}_bridge'), roles.get(f'g7_B{B}_children')
        pairs.append((f'g7_B{B}', b, ch))
    s12 = roles.get('g7_B12_bridge')
    pairs.append(('g7b', s12, roles.get('g7b_fixed_ode')))
    c7 = [('g7c_alt', roles.get('g7c_alt'), s12)]
    if 'g7c_matched' in roles:
        c7.append(('g7c_matched', roles['g7c_matched'], s12))
    pairs += c7
    if 'g9_taylor_bridge' in roles:
        pairs.append(('g9_orig', roles['g9_taylor_bridge'], roles['g9_taylor_children']))
        pairs.append(('g9_bridge_vs_ch4', roles['g9_taylor_bridge'], roles['g7_B4_children']))
        pairs.append(('g9_children_vs_ch4', roles['g9_taylor_children'], roles['g7_B4_children']))
    if 'g9_taylor_matched' in roles:
        pairs.append(('g9_matched', roles['g9_taylor_matched'], roles['g7_B4_bridge']))
        pairs.append(('g9_matched_vs_ch4', roles['g9_taylor_matched'], roles['g7_B4_children']))
    pairs.append(('g10', roles['g10_stop'], s12))
    for m in methods:
        pairs.append((f'vs_base:{m}', m, 'base'))
    res['pairs'] = {}
    for name, m, r in pairs:
        if m in methods + ['base'] and r in methods + ['base'] and m != r:
            res['pairs'][name] = {'m': m, 'r': r, 'res': {
                c: {k: {sub: paired(U, m, r, c, seeds, k) for sub, seeds in
                        (('all', SEEDS), ('0-5', range(6)), ('6-11', range(6, 12)))} for k in KEYS}
                for c in CLASSES}}
    # Holm for group 7c on seeds 6-11 (KID, two classes per comparison)
    fam = [(n, c) for n, _, _ in c7 if n in res['pairs'] for c in CLASSES]
    ps = [res['pairs'][n]['res'][c]['kid']['6-11']['p'] for n, c in fam]
    res['holm_7c'] = [{'cmp': n, 'class': c, 'p': p, 'p_holm': q} for (n, c), p, q in zip(fam, ps, holm(ps))]
    if curve_ok:
        res['same_nfe'] = {m: {c: {k: same_nfe(U, m, c, k, rng) for k in KEYS} for c in CLASSES} for m in methods}
    res['segments'] = {m: {c: seg_stats(U, m, c) for c in CLASSES} for m in methods + ['base']}
    # stopping rule
    stop, full = roles['g10_stop'], s12
    if stop in methods and full in methods:
        sr = {}
        for c in CLASSES:
            Cs = np.array([U[(stop, c, s)]['nfe_total'] for s in SEEDS], float)
            Cf = np.array([U[(full, c, s)]['nfe_total'] for s in SEEDS], float)
            reps = []
            for _ in range(BOOT):
                idx = rng.integers(0, 12, 12)
                reps.append(Cs[idx].sum() / Cf[idx].sum())
            st_at = [v for s in SEEDS for v in U[(stop, c, s)]['stop_at']]
            probes = [sum(1 for e in U[(stop, c, s)]['events'] if e.get('score')) for s in SEEDS]
            agree, n_stop = 0, 0
            for s in SEEDS:
                us, uf = U[(stop, c, s)], U[(full, c, s)]
                for q, sa in enumerate(us['stop_at']):
                    if sa is None:
                        continue
                    n_stop += 1
                    se, fe = us['run_events'][q], uf['run_events'][q]
                    k = next(i for i, (t, _) in enumerate(se) if t == sa)
                    agree += se[:k + 1] == fe[:k + 1] and all(f == 0 for _, f in se[k + 1:])
            sr_prefix = {'stopped_runs': n_stop, 'prefix_and_plain_after_ok': agree}
            sr[c] = {'cost_ratio': float(Cs.sum() / Cf.sum()), 'prefix_check': sr_prefix,
                     'probes_runs': [v for s in SEEDS for v in U[(stop, c, s)]['probes_runs']], 'ci': [float(v) for v in np.percentile(reps, [2.5, 97.5])],
                     'never_stopped': float(np.mean([v is None for v in st_at])),
                     'stop_t': [v for v in st_at if v is not None],
                     'probe_run_events_per_run': float(np.sum([sum(e['runs'] for e in U[(stop, c, s)]['events']
                                                                   if e.get('score')) for s in SEEDS]) / (12 * 16)),
                     'score_groups': probes,
                     'x_stop': [float(v) for v in Cs / C0], 'x_full': [float(v) for v in Cf / C0]}
        res['stop'] = sr
    (out / 'tables.json').write_text(json.dumps(res, indent=1, default=str))
    # figure: KID and CMMD against the mean cost
    if curve_ok:
        fig, axes = plt.subplots(2, 2, figsize=(11, 8))
        for i, c in enumerate(CLASSES):
            for k, key in enumerate(KEYS):
                ax = axes[k, i]
                xs = [res['cells'][cfg][c]['x'][0] for cfg, _ in CURVE]
                ys = [res['cells'][cfg][c][key][0] for cfg, _ in CURVE]
                ax.plot(xs, ys, 'k-o', label='FK + DAS / particles')
                for m in methods:
                    ax.plot(res['cells'][m][c]['x'][0], res['cells'][m][c][key][0], 'o', ms=5)
                    ax.annotate(fig_label(m), (res['cells'][m][c]['x'][0], res['cells'][m][c][key][0]),
                                fontsize=6)
                ax.set_xscale('log')
                ax.set_xlabel('mean total NFE / (50 K)')
                ax.set_ylabel(f'{key.upper()} (x1e3)')
                ax.set_title(f'class {c}')
        axes[0, 0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / 'figs' / 'metric_vs_nfe.png', dpi=150)
        plt.close(fig)
    print(json.dumps({'methods': len(methods), 'missing': missing, 'curve_complete': curve_ok,
                      'base_rerun_equal': res.get('base_rerun_equal')}, indent=1))


if __name__ == '__main__':
    main()
