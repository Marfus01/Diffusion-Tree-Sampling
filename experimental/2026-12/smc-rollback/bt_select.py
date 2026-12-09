"""Offline selection and diagnostics of 中点 bridge 估值的超参与同预算比较 from bt_offline.py readings (runs on the
local machine). Three steps, each reading the previous step's JSON and writing the next GPU task file:
  stage1  groups 1-2: per budget B in (1, 4, 8, 12) the joint grid (15 rules x the allocations of bt_lib.ALLOCS[B],
          eta = 1) on the 12 cells, selection and the 46-event check -> (allocation, s*_B); s_{1,4} (B = 4 one-jump);
          the B = 12 alternative-family combination; heatmaps; task of step 2.
  stage2  group 3 (eta per budget and for the alternative family), groups 4, 4b, 4c, the original Taylor gate
          (group 6) and the group-5 table; task of step 3.
  stage3  repetition and sample-number diagnostics, the matched Taylor gate, the stopping-rule diagnostic, and the
          frozen end-to-end list (bt_frozen.json).

12 cells (classes 1, 3 x t in 29, 25, 21, 17, 13, 9; populations 0-3 of the time-profile run, K = S = 128, equal
weights): plug-in lw = beta_t log psi_t, ideal lq = log M (64 rollouts), score lH = beta_t log M_hat; NRM per cell
pooled over the populations (budget_lib.rescue_sums at phi = 1, metrics), Spearman of log M_hat with M and the
post-selection second moment averaged over the populations. Bootstrap: per (class, population) --boot resamples of
the 128 trajectories, the same multiplicities at every t and for every candidate; a resample gives the full 12-cell
mean, and paired 95% percentile intervals are taken on the differences.
Selection: the highest 12-cell mean NRM; candidates whose difference to it has an interval containing 0 form the
indistinguishable set; the first of the set in the tie order (allocation family oj, ode, mj, pb; smaller parameter;
rule order of bt_lib.RULES; eta 1, 0.7, 0.5, 0.3) is selected.
Event check (46 archived FK + DAS events, K = 128, real a_i = W_i / psi_t^beta_t): plug-in lw = log W, ideal
lq = log a + log M, score lH = log a + beta_t log M_hat; event NRM (undefined events, no true rescue mass, are left
out and counted); per class the mean over its events, the two classes weighted equally; interval from resampling the
runs of each class with all their events (shared indices). The selected candidate is replaced only by candidates of
the set that exceed it significantly: the highest event mean, then the first in tie order among those also exceeding
it and indistinguishable from the highest.
Usage: python bt_select.py stage1|stage2|stage3 --off <dir>[,<dir>...] --budget-run <dir> --smc-run <dir> --out <dir>
"""
import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.special import logsumexp  # noqa: E402

import bt_lib as L  # noqa: E402
from budget_lib import boot_mult, log_second_moment, metrics, rescue_sums  # noqa: E402
from budget_summary import Pop, beta, load  # noqa: E402
from odenoise_summary import spearman_mult  # noqa: E402

CLASSES = (1, 3)
POPS = (0, 1, 2, 3)
CELL_TS = (29, 25, 21, 17, 13, 9)
FINE_TS = (29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16, 15, 14, 13, 12, 11, 10, 9, 7, 5)
FAM_NAME = {'oj': '一跳', 'ode': 'ODE', 'mj': '多跳', 'pb': 'pilot'}
RULE_SHOW = ('r0.1', 'r0.2', 'r0.3', 'r0.4', 'r0.5', 'r0.6', 'r0.7', 'a4', 'a8', 'a12', 'x2', 'x4', 'x8', 'x16', 'old')


def lme(r):
    return logsumexp(r, -1) - np.log(r.shape[-1])


def alloc_label(f, p, B):
    if f == 'oj':
        return f'oj n={B}'
    if f == 'ode':
        return f'ode ({p},{B + 1 - p})'
    if f == 'mj':
        return f'mj ({p},{B // p})'
    return f'pb ({p},{B // (p + 1)})'


def ci(d):
    lo, hi = np.nanpercentile(d[1:], [2.5, 97.5])
    return float(lo), float(hi)


def same_everywhere(a, b):
    """True when two configs have the same kernel and n_t at every t = 2..49 (same readout distribution and cost)."""
    for t in range(2, L.N_STEPS):
        ka, na, fa, ba = L.effective(a, t)
        kb, nb, fb, bb = L.effective(b, t)
        if (L.kernel_key(ka), na, fa, ba) != (L.kernel_key(kb), nb, fb, bb):
            return False
    return True


class Readings:
    def __init__(self, dirs):
        self.files, self.idx = [], {}
        for d in dirs:
            for p in sorted(Path(d).glob('bt_*.npz')):
                z = np.load(p)
                self.files.append(z)
                for k in z.files:
                    self.idx[k] = z
        self.cache = {}

    def get(self, gkey, kkey):
        key = f'{gkey}|{kkey}'
        if key not in self.cache:
            if key not in self.idx:
                raise KeyError(key)
            self.cache[key] = self.idx[key][key].astype(np.float64)
        return self.cache[key]

    def log_m(self, c, gkey, t):
        """log M_hat [128] of config c (with optional 'rep') at a node group at time t."""
        k, n, _, _ = L.effective(c, t)
        r = self.get(gkey, L.kernel_key(k, c.get('rep', 0)))
        if k['kind'] in ('tay', 'taych'):
            return r[:, 0 if c.get('var') == 'taycap' else 1]
        assert r.shape[1] >= n, (gkey, c, r.shape, n)
        return lme(r[:, :n])

    def raw(self, c, gkey, t):
        k, n, _, _ = L.effective(c, t)
        r = self.get(gkey, L.kernel_key(k, c.get('rep', 0)))
        return r if k['kind'] in ('tay', 'taych') else r[:, :n]


class Cells:
    def __init__(self, R, budget_run, boot, seed):
        self.R = R
        bd = load(Path(budget_run))
        rng = np.random.default_rng(seed)
        self.pops = {}
        self.mult = {c: [boot_mult(128, boot, rng) for _ in POPS] for c in CLASSES}
        for c in CLASSES:
            assert bd[c]['seeds'] == list(POPS)
            for t in FINE_TS:
                ti = bd[c]['ts'].index(t)
                self.pops[(c, t)] = [Pop(bd[c], pi, ti, 'das') for pi in POPS]
        self.memo = {}

    def cell(self, cfg, c, t, want=('NRM',)):
        key = (L.cfg_name(cfg), cfg.get('rep', 0), c, t, want)
        if key in self.memo:
            return self.memo[key]
        bt = beta(t, 'das')
        acc, rho, lsm = 0.0, 0.0, 0.0
        for pi, P in enumerate(self.pops[(c, t)]):
            mm = self.mult[c][pi]
            lm = self.R.log_m(cfg, f'c{c}_p{pi}_t{t}', t)
            lH = bt * lm
            acc = acc + rescue_sums(P.lw, P.lq, lH[None], 128, mm, (1.0,))[1.0]
            if 'rho' in want:
                rho = rho + spearman_mult(lm[None], P.lq, mm)[:, 0]
            if 'lsm' in want:
                lsm = lsm + log_second_moment(lH, P.lq, P.lS, mm)
        mt = metrics(acc)
        out = {'NRM': mt['NRM'], 'num': acc[:, 5] - acc[:, 6], 'den': acc[:, 4]}
        if 'rho' in want:
            out['rho'] = rho / len(POPS)
        if 'lsm' in want:
            out['lsm'] = lsm / len(POPS)
        self.memo[key] = out
        return out

    def mean12(self, cfg, stat='NRM', classes=CLASSES):
        want = ('NRM',) if stat == 'NRM' else ('NRM', 'rho', 'lsm')
        return np.mean([self.cell(cfg, c, t, want)[stat] for c in classes for t in CELL_TS], 0)

    def plugin_nrm(self, c, t):
        acc = 0.0
        for pi, P in enumerate(self.pops[(c, t)]):
            acc = acc + rescue_sums(P.lw, P.lq, P.lw[None], 128, self.mult[c][pi][:1], (1.0,))[1.0]
        return float(metrics(acc)['NRM'][0])


class Events:
    def __init__(self, R, smc_run, boot, seed):
        self.R = R
        self.ev = []
        for p in sorted(Path(smc_run).glob('smc_c*_s*.npz')):
            d = np.load(p)
            info = json.loads(p.with_suffix('.json').read_text())
            for t in (int(x) for x in d['ts']):
                b = beta(t, 'das')
                la = d[f'e{t}_logw'] - b * d[f'e{t}_logp']
                Rr = np.exp(d[f'e{t}_mc'])
                self.ev.append({'c': info['class'], 'seed': info['seed'], 't': t, 'beta': b, 'lw': d[f'e{t}_logw'],
                                'la': la, 'lq': la + np.log(Rr.mean(1)), 'lS': 2 * la + np.log((Rr * Rr).mean(1)),
                                'logp': d[f'e{t}_logp'], 'gkey': f"e_c{info['class']}_s{info['seed']}_t{t}"})
        self.ev.sort(key=lambda e: (e['c'], e['seed'], -e['t']))
        rng = np.random.default_rng(seed + 1)
        self.runs = {c: sorted({e['seed'] for e in self.ev if e['c'] == c}) for c in CLASSES}
        self.cnt = {}
        for c in CLASSES:
            nr = len(self.runs[c])
            draws = rng.integers(0, nr, size=(boot, nr))
            cnt = np.zeros((boot, nr))
            np.add.at(cnt, (np.repeat(np.arange(boot), nr), draws.ravel()), 1.0)
            self.cnt[c] = np.concatenate([np.ones((1, nr)), cnt])
        self.memo = {}
        self.one = np.ones((1, 128))

    def nrm(self, cfg):
        """[46] event NRM (nan without true rescue mass) of config cfg, in self.ev order."""
        key = (L.cfg_name(cfg), cfg.get('rep', 0))
        if key not in self.memo:
            out = []
            for e in self.ev:
                lm = self.R.log_m(cfg, e['gkey'], e['t'])
                s = rescue_sums(e['lw'], e['lq'], (e['la'] + e['beta'] * lm)[None], 128, self.one, (1.0,))[1.0]
                out.append(float(metrics(s)['NRM'][0]))
            self.memo[key] = np.array(out)
        return self.memo[key]

    def agg(self, v, classes=CLASSES):
        """[1 + boot] class-mean event NRM (equal class weights) of the per-event values v [46]."""
        res = []
        for c in classes:
            S, N = [], []
            for s in self.runs[c]:
                x = np.array([v[i] for i, e in enumerate(self.ev) if e['c'] == c and e['seed'] == s])
                S.append(np.nansum(x))
                N.append(np.isfinite(x).sum())
            res.append(self.cnt[c] @ np.array(S) / (self.cnt[c] @ np.array(N)))
        return np.mean(res, 0)

    def n_undefined(self, v):
        return int((~np.isfinite(v)).sum())


def select(cands, stat):
    """(selected, indistinguishable set, top) by the point estimate of stat(c) [1 + boot] and the tie order."""
    vals = {L.cfg_name(c): stat(c) for c in cands}
    top = max(cands, key=lambda c: (vals[L.cfg_name(c)][0], tuple(-v for v in L.tie_key(c))))
    tv = vals[L.cfg_name(top)]
    ind = []
    for c in cands:
        lo, hi = ci(vals[L.cfg_name(c)] - tv)
        if lo <= 0 <= hi or L.cfg_name(c) == L.cfg_name(top):
            ind.append(c)
    return min(ind, key=L.tie_key), ind, top, vals


def event_check(orig, cands, E):
    """(frozen, rows) after the event check of the selected orig against the other candidates of its set."""
    ev = {L.cfg_name(c): E.agg(E.nrm(c)) for c in cands}
    o = ev[L.cfg_name(orig)]
    rows = []
    sig = []
    for c in cands:
        d = ev[L.cfg_name(c)] - o
        lo, hi = ci(d)
        rows.append({'cfg': L.cfg_name(c), 'event_nrm': float(ev[L.cfg_name(c)][0]), 'diff_vs_selected': float(d[0]),
                     'ci': [lo, hi], 'undefined_events': E.n_undefined(E.nrm(c))})
        if L.cfg_name(c) != L.cfg_name(orig) and lo > 0:
            sig.append(c)
    if not sig:
        return orig, rows
    best = max(sig, key=lambda c: ev[L.cfg_name(c)][0])
    pool = [c for c in sig if (lambda lh: lh[0] <= 0 <= lh[1])(ci(ev[L.cfg_name(c)] - ev[L.cfg_name(best)]))
            or L.cfg_name(c) == L.cfg_name(best)]
    return min(pool, key=L.tie_key), rows


def sel_record(pick, ind, top, vals, frozen, rows):
    tv = vals[L.cfg_name(top)]
    return {'selected': L.cfg_name(pick), 'top': L.cfg_name(top), 'frozen': L.cfg_name(frozen),
            'frozen_cfg': frozen, 'indist': [{'cfg': L.cfg_name(c), 'nrm': float(vals[L.cfg_name(c)][0]),
                                              'ci_vs_top': list(ci(vals[L.cfg_name(c)] - tv))} for c in ind],
            'event_check': rows}


def grid_cfgs(B, eta=1.0):
    return [{'B': B, 'fam': f, 'p': p, 'rule': r, 'eta': eta} for f, p in L.ALLOCS[B] for r in L.RULES]


def heatmap(B, vals, mark, ind_names, path, title):
    allocs = L.ALLOCS[B]
    M = np.array([[vals[L.cfg_name({'B': B, 'fam': f, 'p': p, 'rule': r, 'eta': 1.0})] for f, p in allocs]
                  for r in RULE_SHOW])
    fig, ax = plt.subplots(figsize=(1.1 * len(allocs) + 2.4, 6.2))
    im = ax.imshow(M, cmap='viridis', aspect='auto')
    for i, r in enumerate(RULE_SHOW):
        for k, (f, p) in enumerate(allocs):
            name = L.cfg_name({'B': B, 'fam': f, 'p': p, 'rule': r, 'eta': 1.0})
            txt = f'{M[i, k]:.2f}' + ('*' if name in ind_names else '')
            ax.text(k, i, txt, ha='center', va='center', fontsize=7,
                    color='white' if M[i, k] < np.nanmean(M) else 'black')
            if name == mark:
                ax.add_patch(plt.Rectangle((k - 0.5, i - 0.5), 1, 1, fill=False, ec='red', lw=2))
    ax.set_xticks(range(len(allocs)))
    ax.set_xticklabels([alloc_label(f, p, B) for f, p in allocs], rotation=45, ha='right', fontsize=8)
    ax.set_yticks(range(len(RULE_SHOW)))
    ax.set_yticklabels(RULE_SHOW, fontsize=8)
    ax.set_title(title, fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def diff_table(C, a, b, want=('NRM', 'rho', 'lsm'), E=None):
    """Per-cell and 12-cell differences a - b (log ratio for the second moment) with paired intervals."""
    out = {'a': L.cfg_name(a), 'b': L.cfg_name(b), 'cells': {}}
    for c in CLASSES:
        for t in CELL_TS:
            ra, rb = C.cell(a, c, t, ('NRM', 'rho', 'lsm')), C.cell(b, c, t, ('NRM', 'rho', 'lsm'))
            out['cells'][f'c{c}_t{t}'] = {k: [float(ra[k][0] - rb[k][0]), *ci(ra[k] - rb[k])] for k in want}
    for k in want:
        d = C.mean12(a, k) - C.mean12(b, k)
        out[f'mean12_{k}'] = [float(d[0]), *ci(d)]
        out[f'a_{k}'] = float(C.mean12(a, k)[0])
        out[f'b_{k}'] = float(C.mean12(b, k)[0])
        out[f'sig_cells_{k}'] = [sum(v[k][1] > 0 for v in out['cells'].values()),
                                 sum(v[k][2] < 0 for v in out['cells'].values())]
    if E is not None:
        d = E.agg(E.nrm(a)) - E.agg(E.nrm(b))
        out['event_NRM'] = [float(d[0]), *ci(d)]
    return out


def gate(C, cand, ref, E=None):
    """Exploratory gate: 12-cell mean NRM difference >= 0 and, per class, the 6-cell mean difference's interval not
    entirely below 0; with E also the event mean difference >= 0 and, per class, its interval not entirely below 0."""
    d = C.mean12(cand) - C.mean12(ref)
    res = {'d12': [float(d[0]), *ci(d)], 'per_class': {}}
    ok = d[0] >= 0
    for c in CLASSES:
        dc = C.mean12(cand, classes=(c,)) - C.mean12(ref, classes=(c,))
        lo, hi = ci(dc)
        res['per_class'][c] = [float(dc[0]), lo, hi]
        ok &= hi >= 0
    if E is not None:
        de = E.agg(E.nrm(cand)) - E.agg(E.nrm(ref))
        res['event'] = [float(de[0]), *ci(de)]
        ok &= de[0] >= 0
        res['event_per_class'] = {}
        for c in CLASSES:
            dc = E.agg(E.nrm(cand), (c,)) - E.agg(E.nrm(ref), (c,))
            lo, hi = ci(dc)
            res['event_per_class'][c] = [float(dc[0]), lo, hi]
            ok &= hi >= 0
    res['pass'] = bool(ok)
    return res


def with_sets(c, sets, rep=0):
    return dict(c, sets=list(sets), rep=rep)


def stage1(a, R, C, E, out):
    res = {'grid': {}, 'select': {}}
    task = []
    figs = out / 'figs'
    figs.mkdir(exist_ok=True)
    for B in L.BUDGETS:
        cands = grid_cfgs(B)
        pick, ind, top, vals = select(cands, lambda c: C.mean12(c))
        frozen, rows = event_check(pick, ind, E)
        res['select'][f'B{B}'] = sel_record(pick, ind, top, vals, frozen, rows)
        names = [L.cfg_name(c) for c in ind]
        pt = {k: float(v[0]) for k, v in vals.items()}
        res['grid'][f'B{B}'] = {'nrm12': pt,
                                'event_nrm': {L.cfg_name(c): float(E.agg(E.nrm(c))[0]) for c in cands},
                                'per_class': {c: {L.cfg_name(x): float(C.mean12(x, classes=(c,))[0]) for x in cands}
                                              for c in CLASSES}}
        # best allocation per rule and its indistinguishable allocations
        per_rule = {}
        for r in L.RULES:
            rc = [x for x in cands if x['rule'] == r]
            best = max(rc, key=lambda x: vals[L.cfg_name(x)][0])
            ind_r = [L.cfg_name(x) for x in rc
                     if (lambda lh: lh[0] <= 0 <= lh[1])(ci(vals[L.cfg_name(x)] - vals[L.cfg_name(best)]))]
            per_rule[r] = {'best': L.cfg_name(best), 'nrm': pt[L.cfg_name(best)], 'indist': ind_r}
        res['grid'][f'B{B}']['per_rule'] = per_rule
        heatmap(B, pt, L.cfg_name(frozen), names, figs / f'heatmap_B{B}.png',
                f'B={B}: 12-cell mean NRM (eta=1); box = frozen, * = indistinguishable from the top')
        for c in CLASSES:
            heatmap(B, res['grid'][f'B{B}']['per_class'][c], L.cfg_name(frozen), [],
                    figs / f'heatmap_B{B}_c{c}.png', f'B={B}, class {c}: 6-cell mean NRM (eta=1)')
        heatmap(B, res['grid'][f'B{B}']['event_nrm'], L.cfg_name(frozen), [], figs / f'heatmap_B{B}_events.png',
                f'B={B}: event NRM (46 events, eta=1)')
        print(f'B={B}: top {L.cfg_name(top)}, selected {L.cfg_name(pick)}, set {len(ind)}, frozen {L.cfg_name(frozen)}',
              flush=True)
    # s_{1,4}
    cands = [c for c in grid_cfgs(4) if c['fam'] == 'oj']
    pick, ind, top, vals = select(cands, lambda c: C.mean12(c))
    frozen, rows = event_check(pick, ind, E)
    res['select']['s14'] = sel_record(pick, ind, top, vals, frozen, rows)
    # alternative family at B = 12
    main = res['select']['B12']['frozen_cfg']
    cands = [c for c in grid_cfgs(12) if c['fam'] != main['fam'] and not same_everywhere(c, main)]
    excluded = [L.cfg_name(c) for c in grid_cfgs(12) if c['fam'] != main['fam'] and same_everywhere(c, main)]
    pick, ind, top, vals = select(cands, lambda c: C.mean12(c))
    frozen, rows = event_check(pick, ind, E)
    res['select']['alt12'] = sel_record(pick, ind, top, vals, frozen, rows) | {'excluded_identical': excluded}
    res['plugin_nrm'] = {f'c{c}_t{t}': C.plugin_nrm(c, t) for c in CLASSES for t in CELL_TS}
    res['undefined_events_plugin_truth'] = E.n_undefined(E.nrm(dict(main)))
    # task of step 2
    for B in L.BUDGETS:
        f = res['select'][f'B{B}']['frozen_cfg']
        task += [with_sets(dict(f, eta=e), ('cells', 'events')) for e in L.ETAS[1:]]
    f = res['select']['alt12']['frozen_cfg']
    task += [with_sets(dict(f, eta=e), ('cells', 'events')) for e in L.ETAS[1:]]
    task += [with_sets({'B': 12, 'fam': 'oj', 'rule': 'r0.7', 'eta': 1.0, 'var': v}, ('cells', 'events'))
             for v in ('ptraw', 'ptcor')]
    s12 = main['rule']
    task += [with_sets({'B': 12, 'fam': 'oj', 'rule': s12, 'eta': 1.0, 'var': 'fwd'}, ('cells', 'events')),
             with_sets({'B': 12, 'fam': 'ode', 'p': 8, 'rule': s12, 'eta': 1.0, 'var': 'fwd'}, ('cells', 'events')),
             with_sets({'B': 12, 'fam': 'ode', 'p': 8, 'rule': s12, 'eta': 1.0}, ('cells', 'events'))]
    if main['fam'] in ('oj', 'ode'):
        task += [with_sets(dict(main, eta=1.0, var=v), ('cells', 'events')) for v in ('ptraw', 'ptcor', 'fwd')]
    s14 = res['select']['s14']['frozen_cfg']['rule']
    task += [with_sets({'B': 4, 'fam': 'oj', 'rule': s14, 'eta': 1.0, 'var': 'taycap'}, ('cells',)),
             with_sets({'B': 4, 'fam': 'ch', 'var': 'taycap'}, ('cells',))]
    (out / 'stage1.json').write_text(json.dumps(res, indent=1))
    (out / 'task2.json').write_text(json.dumps({'configs': task}, indent=1))
    print(f'wrote {out / "stage1.json"}, {out / "task2.json"} ({len(task)} configs)')


def stage2(a, R, C, E, out):
    s1 = json.loads((out / 'stage1.json').read_text())
    res = {'eta': {}}
    for key in [f'B{B}' for B in L.BUDGETS] + ['alt12']:
        f = s1['select'][key]['frozen_cfg']
        cands = [dict(f, eta=e) for e in L.ETAS]
        pick, ind, top, vals = select(cands, lambda c: C.mean12(c))
        frozen, rows = event_check(pick, ind, E)
        res['eta'][key] = sel_record(pick, ind, top, vals, frozen, rows) | {
            'nrm12': {L.cfg_name(c): float(vals[L.cfg_name(c)][0]) for c in cands},
            'event_nrm': {L.cfg_name(c): float(E.agg(E.nrm(c))[0]) for c in cands}}
        print(f'{key}: eta frozen {L.cfg_name(frozen)}', flush=True)
    star = {B: res['eta'][f'B{B}']['frozen_cfg'] for B in L.BUDGETS}
    alt = res['eta']['alt12']['frozen_cfg']
    s12 = star[12]
    main1 = dict(s12, eta=1.0)
    # group 4: fixed rho = 0.7
    raw = {'B': 12, 'fam': 'oj', 'rule': 'r0.7', 'eta': 1.0, 'var': 'ptraw'}
    cor = dict(raw, var='ptcor')
    oj07 = {'B': 12, 'fam': 'oj', 'rule': 'r0.7', 'eta': 1.0}
    g4 = {'raw_vs_cor': diff_table(C, cor, raw), 'cor_vs_oj': diff_table(C, cor, oj07)}
    g4['u_pos_cells'] = [t for t in CELL_TS if 2 * L.rule_s('r0.7', t) - t > 0]
    g4['u_pos_events'] = sum(2 * L.rule_s('r0.7', e['t']) - e['t'] > 0 for e in E.ev)
    g4['matched'] = None
    cands4c = []
    if s12['fam'] in ('oj', 'ode'):
        mraw, mcor, mfwd = (dict(main1, var=v) for v in ('ptraw', 'ptcor', 'fwd'))
        g4['matched'] = {'raw_vs_cor': diff_table(C, mcor, mraw, E=E), 'cor_vs_eta1': diff_table(C, mcor, main1, E=E),
                         'cor_vs_star': diff_table(C, mcor, s12, E=E),
                         'u_pos_cells': [t for t in CELL_TS if 2 * L.rule_s(s12['rule'], t) - t > 0],
                         'u_pos_events': sum(2 * L.rule_s(s12['rule'], e['t']) - e['t'] > 0 for e in E.ev)}
        cands4c = [mcor, mfwd]
    # group 4b
    s = s12['rule']
    ojb, ojf = {'B': 12, 'fam': 'oj', 'rule': s, 'eta': 1.0}, {'B': 12, 'fam': 'oj', 'rule': s, 'eta': 1.0, 'var': 'fwd'}
    odb = {'B': 12, 'fam': 'ode', 'p': 8, 'rule': s, 'eta': 1.0}
    odf = dict(odb, var='fwd')
    g4b = {'oj_fwd_vs_bridge': diff_table(C, ojf, ojb), 'ode8_fwd_vs_bridge': diff_table(C, odf, odb), 'matched': None}
    if s12['fam'] in ('oj', 'ode'):
        mfwd = dict(main1, var='fwd')
        g4b['matched'] = {'fwd_vs_eta1': diff_table(C, mfwd, main1, E=E), 'fwd_vs_star': diff_table(C, mfwd, s12, E=E)}
    # group 4c
    g4c = {'candidates': {}, 'selected': None}
    passed = []
    for cand in cands4c:
        identical = same_everywhere(cand, s12)
        gr = gate(C, cand, s12, E) | {'identical_to_star': identical}
        g4c['candidates'][L.cfg_name(cand)] = gr
        if gr['pass'] and not identical:
            passed.append(cand)
    if len(passed) == 1:
        g4c['selected'] = passed[0]
    elif len(passed) == 2:
        d = C.mean12(passed[0]) - C.mean12(passed[1])        # passed[0] is the corrected variant
        lo, hi = ci(d)
        g4c['selected'] = passed[1] if (d[0] < 0 and not lo <= 0 <= hi) else passed[0]
    # group 5 table and group 6 original Taylor gate
    s14 = s1['select']['s14']['frozen_cfg']['rule']
    oj4 = {'B': 4, 'fam': 'oj', 'rule': s14, 'eta': 1.0}
    oj3 = dict(oj4, B=3)
    ch4, ch3 = {'B': 4, 'fam': 'ch'}, {'B': 3, 'fam': 'ch'}
    g5 = {}
    for cfg in (oj4, oj3, ch4, ch3):
        g5[L.cfg_name(cfg)] = {k: float(C.mean12(cfg, k)[0]) for k in ('NRM', 'rho', 'lsm')}
    g6 = {}
    for kern, ref in (('oj', oj4), ('ch', ch4)):
        vers = [dict(ref, var=v) for v in L.TAYLOR]
        gs = {L.cfg_name(v): gate(C, v, ref) | {k: float(C.mean12(v, k)[0]) for k in ('NRM', 'rho', 'lsm')}
              for v in vers}
        ok = [v for v in vers if gs[L.cfg_name(v)]['pass']]
        pick = None
        if len(ok) == 1:
            pick = ok[0]
        elif len(ok) == 2:
            d = C.mean12(ok[1]) - C.mean12(ok[0])
            lo, hi = ci(d)
            pick = ok[1] if (d[0] > 0 and not lo <= 0 <= hi) else ok[0]
        g6[kern] = {'versions': gs, 'pass': pick is not None, 'pick': pick}
    res.update({'star': {f'B{B}': star[B] for B in L.BUDGETS}, 'alt12': alt, 'g4': g4, 'g4b': g4b, 'g4c': g4c,
                'g5': g5, 'g6_original': g6})
    # task of step 3
    task = []
    for B in L.BUDGETS:
        f = star[B]
        oj = {'B': B, 'fam': 'oj', 'rule': f['rule'], 'eta': f['eta']}
        for rep in range(1, 5):
            task.append(with_sets(oj, ('cells',), rep))
            if not same_everywhere(f, oj):
                task.append(with_sets(f, ('cells',), rep))
    if star[4]['fam'] in ('oj', 'ode'):
        task.append(with_sets(dict(star[4], var='taycap'), ('cells',)))
    task.append(with_sets(s12, ('fine',)))
    (out / 'stage2.json').write_text(json.dumps(res, indent=1, default=str))
    (out / 'task3.json').write_text(json.dumps({'configs': task}, indent=1))
    print(f'wrote {out / "stage2.json"}, {out / "task3.json"} ({len(task)} configs)')


def splits_for(n, k=4):
    """Up to k fixed splits of n readings into floor(n/2) + ceil(n/2), pairwise distinct as partitions (a split and
    its complement are the same partition): the online split (first floor(n/2) trajectories), odd indices, then
    seeded permutations. [(name, group-1 indices)]."""
    n1 = n // 2
    cands = [('first', list(range(n1))), ('odd', list(range(1, n, 2))[:n1])]
    cands += [(f'perm{s}', sorted(np.random.default_rng(s).permutation(n)[:n1].tolist())) for s in range(1, 40)]
    out, seen = [], set()
    for name, idx in cands:
        g1 = frozenset(idx)
        g2 = frozenset(range(n)) - g1
        if len(g1) != n1 or g1 in seen or (len(g2) == n1 and g2 in seen):
            continue
        seen.add(g1)
        out.append((name, idx))
        if len(out) == k:
            break
    return out


def stop_stats(rd, la, beta_t, lw, idx):
    """(S, N_full) of the stopping rule for readings rd [S, n] with log a, beta_t, plug-in log weights lw."""
    n = rd.shape[1]
    n1 = len(idx)
    rest = [i for i in range(n) if i not in idx]

    def p(r):
        x = la + beta_t * lme(r)
        return np.exp(x - logsumexp(x))
    pw = np.exp(lw - logsumexp(lw))
    S = 0.5 * np.abs(pw - p(rd)).sum()
    N = math.sqrt(n1 * (n - n1)) / n * 0.5 * np.abs(p(rd[:, idx]) - p(rd[:, rest])).sum()
    return float(S), float(N)


def stage3(a, R, C, E, out):
    s2 = json.loads((out / 'stage2.json').read_text())
    s1 = json.loads((out / 'stage1.json').read_text())
    star = {B: s2['star'][f'B{B}'] for B in L.BUDGETS}
    res = {'repeat': {}, 'sample_number': {}}
    # repetition diagnostic
    for B in L.BUDGETS:
        f = star[B]
        oj = {'B': B, 'fam': 'oj', 'rule': f['rule'], 'eta': f['eta']}
        rows = {}
        for name, cfg in (('oj', oj), ('star', f)):
            if name == 'star' and same_everywhere(f, oj):
                rows['star'] = 'same as oj'
                continue
            per = {}
            for c in CLASSES:
                for t in CELL_TS:
                    within, between = [], []
                    for pi in POPS:
                        lm = np.stack([R.log_m(dict(cfg, rep=r), f'c{c}_p{pi}_t{t}', t) for r in range(1, 5)])
                        within.append(np.sqrt(np.mean(lm.var(0, ddof=1))))
                        between.append(lm.mean(0).std(ddof=1))
                    per[f'c{c}_t{t}'] = {'within': float(np.mean(within)), 'between': float(np.mean(between))}
            reps = {r: {k: float(C.mean12(dict(cfg, rep=r), k)[0]) for k in ('NRM', 'rho')} for r in range(1, 5)}
            rows[name] = {'cfg': L.cfg_name(cfg), 'cells': per, 'reps': reps}
        res['repeat'][f'B{B}'] = rows
    # sample number diagnostic: B = 12 one-jump readings at s*_12, eta*_12, n = 1, 4, 8, 12 per repetition
    f = star[12]
    for nn in (1, 4, 8, 12):
        cfg = {'B': nn, 'fam': 'oj', 'rule': f['rule'], 'eta': f['eta']}
        res['sample_number'][nn] = {r: {k: float(C.mean12(dict(cfg, rep=r), k)[0]) for k in ('NRM', 'rho', 'lsm')}
                                    for r in range(1, 5)}
        for r in range(1, 5):
            res['sample_number'][nn][r]['NRM_ci_vs_n12'] = list(ci(C.mean12(dict(cfg, rep=r)) - C.mean12(
                dict(cfg, B=12, rep=r))))
    # matched Taylor gate
    g6m = None
    if star[4]['fam'] in ('oj', 'ode'):
        vers = [dict(star[4], var=v) for v in L.TAYLOR]
        s14 = s1['select']['s14']['frozen_cfg']['rule']
        orig = {'B': 4, 'fam': 'oj', 'rule': s14, 'eta': 1.0, 'var': 'taycap'}
        identical = same_everywhere(vers[0], orig)
        gs = {L.cfg_name(v): gate(C, v, star[4]) | {k: float(C.mean12(v, k)[0]) for k in ('NRM', 'rho', 'lsm')}
              for v in vers}
        ok = [v for v in vers if gs[L.cfg_name(v)]['pass']]
        pick = None
        if len(ok) == 1:
            pick = ok[0]
        elif len(ok) == 2:
            d = C.mean12(ok[1]) - C.mean12(ok[0])
            lo, hi = ci(d)
            pick = ok[1] if (d[0] > 0 and not lo <= 0 <= hi) else ok[0]
        g6m = {'versions': gs, 'pass': pick is not None, 'pick': pick, 'identical_to_original': identical}
    res['g6_matched'] = g6m
    # Taylor diagnostics
    s14 = s1['select']['s14']['frozen_cfg']['rule']
    tay = {'B': 4, 'fam': 'oj', 'rule': s14, 'eta': 1.0, 'var': 'taycap'}
    tch = {'B': 4, 'fam': 'ch', 'var': 'taycap'}
    oj12 = {'B': 12, 'fam': 'oj', 'rule': s14, 'eta': 1.0}
    td = {}
    for name, cfg in (('bridge', tay), ('children', tch)):
        ratio, rho12 = [], []
        for c in CLASSES:
            for t in CELL_TS:
                for pi in POPS:
                    g = f'c{c}_p{pi}_t{t}'
                    r = R.raw(cfg, g, t)
                    ratio.append(np.mean(r[:, 3]) / np.std(r[:, 2]))
                    if name == 'bridge':
                        x, y = r[:, 1], R.log_m(oj12, g, t)
                        rho12.append(float(spearman_mult(x[None], y, np.ones((1, 128)))[0, 0]))
        td[name] = {'half_sigma2_over_sd_a': float(np.mean(ratio))}
        if rho12:
            td[name]['spearman_vs_oj_n12'] = float(np.mean(rho12))
    res['taylor_diag'] = td
    # stopping-rule diagnostic on the fine grid and the 46 events
    f = star[12]
    fine = {}
    for c in CLASSES:
        for t in FINE_TS:
            k, n, _, _ = L.effective(f, t)
            row = {'n_t': n, 'split': [n // 2, n - n // 2]}
            spl = splits_for(n)
            Ss, Ns = {sp: [] for sp, _ in spl}, {sp: [] for sp, _ in spl}
            for pi, P in enumerate(C.pops[(c, t)]):
                rd = R.raw(f, f'c{c}_p{pi}_t{t}', t)
                for sp, idx in spl:
                    S, N = stop_stats(rd, np.zeros(128), beta(t, 'das'), P.lw, idx)
                    Ss[sp].append(S)
                    Ns[sp].append(N)
            row['S'] = float(np.mean(Ss['first']))
            row['N'] = {sp: float(np.mean(Ns[sp])) for sp, _ in spl}
            row['trigger_pops'] = {sp: int(sum(a <= b for a, b in zip(Ss[sp], Ns[sp]))) for sp, _ in spl}
            row['nrm_gain'] = float(C.cell(f, c, t)['NRM'][0]) - C.plugin_nrm(c, t)
            fine[f'c{c}_t{t}'] = row
    evs = {}
    nrm_ev = E.nrm(f)
    for c in CLASSES:
        for sd in E.runs[c]:
            ids = [i for i, e in enumerate(E.ev) if e['c'] == c and e['seed'] == sd]
            seq = {}
            for si in range(4):
                sp = si
                trig = None
                rows = []
                for pos, i in enumerate(ids):
                    e = E.ev[i]
                    rd = R.raw(f, e['gkey'], e['t'])
                    spl = splits_for(rd.shape[1])
                    if si >= len(spl):
                        rows = None
                        break
                    S, N = stop_stats(rd, e['la'], e['beta'], e['lw'], spl[si][1])
                    rows.append({'t': e['t'], 'S': S, 'N': N, 'nrm': float(nrm_ev[i])})
                    if trig is None and S <= N:
                        trig = pos
                if rows is None:
                    continue
                abandoned = rows[trig + 1:] if trig is not None else []
                seq[sp] = {'trigger_t': rows[trig]['t'] if trig is not None else None,
                           'events': rows if sp == 0 else None,
                           'abandoned_pos_gain': float(sum(max(r['nrm'], 0) for r in abandoned
                                                           if np.isfinite(r['nrm']))),
                           'abandoned_n': len(abandoned),
                           'abandoned_n_pos': sum(1 for r in abandoned if np.isfinite(r['nrm']) and r['nrm'] > 0)}
            evs[f'c{c}_s{sd}'] = seq
    res['stop'] = {'fine': fine, 'events': evs}
    # frozen end-to-end list
    cfgs = {}
    for B in L.BUDGETS:
        cfgs[f'g7_B{B}_bridge'] = 'bt-' + L.cfg_name(star[B])
        cfgs[f'g7_B{B}_children'] = 'bt-' + L.cfg_name({'B': B, 'fam': 'ch'})
    fixed = {'B': 12, 'fam': 'ode', 'p': 8, 'rule': 'old', 'eta': 1.0}
    cfgs['g7b_fixed_ode'] = 'bt-' + L.cfg_name(star[12] if same_everywhere(fixed, star[12]) else fixed)
    alt = s2['alt12']
    cfgs['g7c_alt'] = 'bt-' + L.cfg_name(alt)
    if s2['g4c']['selected'] is not None:
        cfgs['g7c_matched'] = 'bt-' + L.cfg_name(s2['g4c']['selected'])
    g6 = s2['g6_original']
    if g6['oj']['pass'] or g6['ch']['pass']:
        vo = (g6['oj']['pick'] or g6['ch']['pick'])['var']
        vc = (g6['ch']['pick'] or g6['oj']['pick'])['var']
        cfgs['g9_taylor_bridge'] = 'bt-' + L.cfg_name(dict(tay, var=vo))
        cfgs['g9_taylor_children'] = 'bt-' + L.cfg_name(dict(tch, var=vc))
    if g6m and g6m['pass']:
        name = 'bt-' + L.cfg_name(g6m['pick'])
        if name not in cfgs.values():
            cfgs['g9_taylor_matched'] = name
        else:
            cfgs['g9_taylor_matched'] = name + ' (reused)'
    cfgs['g10_stop'] = 'bt-' + L.cfg_name(star[12]) + '-stop'
    run_list = []
    for v in cfgs.values():
        v = v.replace(' (reused)', '')
        if v not in run_list:
            run_list.append(v)
    res['frozen'] = {'roles': cfgs, 'configs': run_list}
    (out / 'stage3.json').write_text(json.dumps(res, indent=1, default=str))
    (out / 'bt_frozen.json').write_text(json.dumps({'roles': cfgs, 'configs': run_list}, indent=1))
    print(json.dumps(res['frozen'], indent=1))


def report(a, R, C, E, out):
    """Extra tables of the results document: per budget the one-jump readout scan and the children with NRM,
    Spearman, second moment and event NRM; the frozen configs and the alternative-family candidate with the same
    statistics; offline passes and seconds per kernel kind."""
    s1 = json.loads((out / 'stage1.json').read_text())
    s2 = json.loads((out / 'stage2.json').read_text())
    res = {'g1': {}, 'frozen': {}, 'timing': {}}

    def row(c):
        r = {k: float(C.mean12(c, k)[0]) for k in ('NRM', 'rho', 'lsm')}
        r['event_NRM'] = float(E.agg(E.nrm(c))[0]) if c.get('var') not in L.TAYLOR else None
        r['per_class_NRM'] = {cl: float(C.mean12(c, classes=(cl,))[0]) for cl in CLASSES}
        return r
    for B in L.BUDGETS:
        res['g1'][f'B{B}'] = {r: row({'B': B, 'fam': 'oj', 'rule': r, 'eta': 1.0}) for r in L.RULES}
        res['g1'][f'B{B}']['children'] = row({'B': B, 'fam': 'ch'})
    for key, c in list(s2['star'].items()) + [('alt12', s2['alt12']), ('fixed_ode', {'B': 12, 'fam': 'ode', 'p': 8,
                                                                                      'rule': 'old', 'eta': 1.0})]:
        res['frozen'][key] = {'cfg': L.cfg_name(c)} | row(c)
    for key in ('B4', 'B8', 'B12'):
        c = s2['star'][key]
        ch = {'B': c['B'], 'fam': 'ch'}
        d = C.mean12(c) - C.mean12(ch)
        res['frozen'][key]['vs_children_NRM'] = [float(d[0]), *ci(d)]
    c, ch = s2['star']['B1'], {'B': 1, 'fam': 'ch'}
    d = C.mean12(c) - C.mean12(ch)
    res['frozen']['B1']['vs_children_NRM'] = [float(d[0]), *ci(d)]
    tim = {}
    for d in a.off.split(','):
        for p in Path(d).glob('bt_*.json'):
            info = json.loads(p.read_text())
            for k, v in info['timing'].items():
                t = tim.setdefault(k, {'seconds': 0.0, 'fwd': 0, 'bwd': 0})
                for f in t:
                    t[f] += v[f]
    res['timing'] = tim
    (out / 'report.json').write_text(json.dumps(res, indent=1))
    print(json.dumps(res['frozen'], indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('step', choices=('stage1', 'stage2', 'stage3', 'report'))
    ap.add_argument('--off', required=True)
    ap.add_argument('--budget-run', required=True)
    ap.add_argument('--smc-run', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--boot', type=int, default=1000)
    ap.add_argument('--event-boot', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    R = Readings(a.off.split(','))
    C = Cells(R, a.budget_run, a.boot, a.seed)
    E = Events(R, a.smc_run, a.event_boot, a.seed)
    {'stage1': stage1, 'stage2': stage2, 'stage3': stage3, 'report': report}[a.step](a, R, C, E, out)


if __name__ == '__main__':
    main()
