"""Tables and figures of genealogy_weights.py output: analysis/summary.md, analysis/units.csv, analysis/figs/*.png.

Per (sampler, class, seed, s, t') and parent i, in log space, with log a_j = log W_s^j - log psi_s(x_s^j) (SMC;
constant for the reference pool), rel_ij = log q_ij - log q_ii and log psi_t'(Z_j) the sampler's potential at t':
  actual weights   wt_ij = a_j q_ij / sum_l a_l q_il,          borrowed share b_i = sum_{j != i} wt_ij = 1 - wt_ii;
  bare kernel      q_ij / sum_l q_il,                          b_i^bare;
  ESS              1 / sum_j wt_ij^2 (and of the bare kernel);
  numerator share  1 - a_i psi_i q_ii / sum_l a_l psi_l q_il;
  log H_i - log psi_t'(Z_i), H_i = sum_j wt_ij psi_t'(Z_j);
  group weight     sum_{j in G} wt_ij over the parents j whose split age with i is in G (genealogy_summary.AGE_GROUPS).
The reference pool (same class and seed, independent base trajectories, a_j constant, so actual = bare) is evaluated
with the potential of each sampler. Pooled over seeds: mean of b (log of the mean of exp), quantiles of log b, fractions
above 0.1 / 0.5 / 0.9; shares below the float64 range print as 1e<exponent>. Horizon tables: rows s, columns
L = s - t' (t' = 0 last); cells actual / bare / reference, bold where |actual - bare| >= BOLD.
Figures: per sampler and class, ECDF of b_i (actual, bare kernel, reference) for the cells whose mean actual or bare b
exceeds FIG_MIN.
Usage: python genealogy_weights_summary.py --root <genealogy_weights.py output dir>
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from genealogy_summary import AGE_GROUPS, GNAMES, SAMPLERS, fmt, fmt_log, group_masks, lse  # noqa: E402

QS = (10, 25, 50, 75, 90)
THR = (0.1, 0.5, 0.9)
BOLD = 0.05
FIG_MIN = 0.05
COL = {'actual': '#257de0', 'bare': '#f47230', 'ref': '#8a8a8a'}


def off_lse(lw):
    """log sum_{j != i} exp lw_ij [K]."""
    return lse(np.where(np.eye(lw.shape[0], dtype=bool), -np.inf, lw), 1)


def norm_rows(L):
    return L - lse(L, 1)[:, None]


def parent_stats(rel, la, lpsi):
    """Per-parent quantities (all [K]) and the actual log-weights [K, K]; la = log a_j, lpsi = log psi_t'(Z_j)."""
    rel = rel.astype(np.float64)
    lw_bare = norm_rows(rel)
    L = la[None, :] + rel
    lw = norm_rows(L)
    Ln = L + lpsi[None, :]
    return {'log_b': off_lse(lw), 'log_own': np.diagonal(lw).copy(), 'log_b_bare': off_lse(lw_bare),
            'ess': 1 / np.exp(2 * lw).sum(1),
            'ess_bare': 1 / np.exp(2 * lw_bare).sum(1), 'log_b_num': off_lse(norm_rows(Ln)),
            'dlogH': lse(Ln, 1) - lse(L, 1) - lpsi}, lw


def log_psi_tp(logp, tp, beta, lam, n):
    return (lam if tp == 0 else beta[n - tp] * lam) * logp


def log_mean(a):
    return lse(a) - np.log(a.size)


def ecdf(ax, log_v, **kw):
    v = np.sort(np.exp(log_v))
    ax.step(np.concatenate([[0], v, [1]]), np.concatenate([[0], np.arange(1, v.size + 1) / v.size, [1]]),
            where='post', lw=2, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    args = ap.parse_args()
    root = Path(args.root)
    outd = root / 'analysis'
    (outd / 'figs').mkdir(parents=True, exist_ok=True)
    rep = json.loads((root / 'weights_replay.json').read_text())
    n, lam, ss = rep['n'], rep['lam'], rep['ss']
    tps = {s: rep['tps_main'][str(s)] + rep['tps_ext'][str(s)] for s in ss}
    runs = [u for u in rep['runs'] if u['setting'] != 'ref']
    samplers = [g for g in SAMPLERS if any(u['setting'] == g for u in runs)]
    classes = sorted({u['class'] for u in runs})
    seeds = sorted({u['seed'] for u in runs})
    all_L = sorted({s - tp for s in ss for tp in tps[s] if tp > 0})
    cols_h = [('L', Lh) for Lh in all_L] + [('t0', 0)]

    def tp_of(s, col):
        kind, v = col
        tp = 0 if kind == 't0' else s - v
        return tp if tp in tps[s] else None

    units, P, R = [], {}, {}
    for c in classes:
        for r in seeds:
            Rd = np.load(root / f'w_ref_c{c}_seed{r}.npz')
            K = Rd[f's{ss[0]}_{tps[ss[0]][0]}_rel'].shape[0]
            for g in samplers:
                for s in ss:
                    for tp in tps[s]:
                        lpsi = log_psi_tp(Rd[f's{s}_{tp}_logp'], tp, rep['beta'][g], lam, n)
                        st, _ = parent_stats(Rd[f's{s}_{tp}_rel'], np.zeros(K), lpsi)
                        e = R.setdefault((g, c, s, tp), {k: [] for k in st})
                        for k in st:
                            e[k].append(st[k])
                        for i in range(K):
                            units.append({'setting': 'ref', 'potential': g, 'class': c, 'seed': r, 's': s, 'tp': tp,
                                          'i': i} | {k: st[k][i] for k in st})
            for g in samplers:
                d = np.load(root / f'w_{g}_c{c}_seed{r}.npz')
                for s in ss:
                    la = d[f's{s}_logw'] - d[f's{s}_logpsi']
                    gm = group_masks(d[f's{s}_age'])
                    for tp in tps[s]:
                        lpsi = log_psi_tp(d[f's{s}_{tp}_logp'], tp, rep['beta'][g], lam, n)
                        st, lw = parent_stats(d[f's{s}_{tp}_rel'], la, lpsi)
                        st |= {f'log_w_{k}': lse(np.where(gm[k], lw, -np.inf), 1) for k in GNAMES}
                        e = P.setdefault((g, c, s, tp), {k: [] for k in st})
                        for k in st:
                            e[k].append(st[k])
                        for i in range(K):
                            units.append({'setting': g, 'potential': g, 'class': c, 'seed': r, 's': s, 'tp': tp,
                                          'i': i} | {k: st[k][i] for k in st})
    P = {k: {q: np.concatenate(v) for q, v in e.items()} for k, e in P.items()}
    R = {k: {q: np.concatenate(v) for q, v in e.items()} for k, e in R.items()}

    def csv_val(k, v):
        if k.startswith('log_'):
            return f'{float(np.exp(v)):.6g}' if v > -700 else '0'
        return f'{v:.6g}' if isinstance(v, (float, np.floating)) else v

    cols = (['setting', 'potential', 'class', 'seed', 's', 'tp', 'i', 'b', 'b_bare', 'ess', 'ess_bare', 'b_num',
             'dlogH', 'log10_b', 'log10_b_bare'] + [f'w_{k}' for k in GNAMES])
    with open(outd / 'units.csv', 'w', newline='') as f:
        wr = csv.DictWriter(f, cols)
        wr.writeheader()
        for u in units:
            row = {k: u[k] for k in ('setting', 'potential', 'class', 'seed', 's', 'tp', 'i')}
            row |= {'b': csv_val('log_', u['log_b']), 'b_bare': csv_val('log_', u['log_b_bare']),
                    'ess': csv_val('', u['ess']), 'ess_bare': csv_val('', u['ess_bare']),
                    'b_num': csv_val('log_', u['log_b_num']), 'dlogH': csv_val('', u['dlogH']),
                    'log10_b': f'{u["log_b"] / np.log(10):.6g}', 'log10_b_bare': f'{u["log_b_bare"] / np.log(10):.6g}'}
            row |= {f'w_{k}': csv_val('log_', u[f'log_w_{k}']) for k in GNAMES if f'log_w_{k}' in u}
            wr.writerow(row)

    def mean_b(lb):
        return float(np.exp(log_mean(lb)))

    def frac(lb, t):
        return float((lb > np.log(t)).mean())

    def cell3(a, b, c_, log):
        """a, b, c_ given as values, or as natural logs when log."""
        f_ = fmt_log if log else fmt
        s_ = f'{f_(a)} / {f_(b)} / {f_(c_)}'
        diff = abs(np.exp(a) - np.exp(b)) if log else abs(a - b)
        return f'**{s_}**' if diff >= BOLD else s_

    def cell2(la_, lb_):
        return f'{fmt_log(la_)} / {fmt_log(lb_)}'

    def hdr(cols_):
        return ['| s | ' + ' | '.join(f't\' = 0' if k == 't0' else f'L = {v}' for k, v in cols_) + ' |',
                '| --- ' * (len(cols_) + 1) + '|']

    L = ['# Actual weights of the shared-pool estimate by parent\n']
    L.append(f'Samplers {", ".join(SAMPLERS[g] for g in samplers)}; classes {classes}; seeds {seeds}; '
             f'K = {rep["K"]}; λ = {lam}. Per parent i at (s, t\'): actual weights '
             'wt_ij = a_j q_ij / Σ_ℓ a_ℓ q_iℓ, a_j = W_s^j / ψ_s(x_s^j); borrowed share b_i = 1 − wt_ii; '
             'bare kernel q_ij / Σ_ℓ q_iℓ; numerator share 1 − a_i ψ_i q_ii / Σ_ℓ a_ℓ ψ_ℓ q_iℓ; '
             'ΔlogĤ_i = log Ĥ_i − log ψ_t\'(Z_i). Statistics pool the seeds × K parents. Reference: independent '
             'base pool of the same class and seed, a_j constant (actual = bare), evaluated with the potential of '
             'each sampler. Columns L = 10, 20, 30 exist only for s = 39.\n')
    L.append('## Replay checks\n')
    L.append('| setting | class | seed | event states equal | split ages equal | max rel. diff of d² | '
             'max abs diff of log W | max abs diff of kernel rel_ij |')
    L.append('| --- | --- | --- | --- | --- | --- | --- | --- |')
    for u in rep['runs']:
        if u['setting'] == 'ref':
            row = ['ref', u['class'], u['seed'], '—', '—', f'{u["d2_max_rel_diff"]:.1e}', '—']
        else:
            row = [SAMPLERS[u['setting']], u['class'], u['seed'], u['events_equal'], u['age_equal'],
                   f'{u["d2_max_rel_diff"]:.1e}', f'{u["logw_max_abs_diff"]:.1e}']
        L.append('| ' + ' | '.join(str(v) for v in row + [f'{u["rel_max_abs_diff"]:.1e}']) + ' |')
    L.append('')

    L.append('## Horizon tables\n')
    L.append(f'Cells: actual / bare kernel / reference; bold where actual and bare differ by at least {BOLD}.\n')
    for g in samplers:
        for c in classes:
            for title, fn, log in (('mean b_i', log_mean, True),
                                   ('fraction b_i > 0.5', lambda lb: frac(lb, 0.5), False)):
                L.append(f'### {title}: {SAMPLERS[g]}, class {c}\n')
                L += hdr(cols_h)
                for s in ss:
                    row = []
                    for col in cols_h:
                        tp = tp_of(s, col)
                        if tp is None:
                            row.append('')
                            continue
                        e, f_ = P[g, c, s, tp], R[g, c, s, tp]
                        row.append(cell3(fn(e['log_b']), fn(e['log_b_bare']), fn(f_['log_b']), log))
                    L.append(f'| {s} | ' + ' | '.join(row) + ' |')
                L.append('')

    L.append('## Distribution of b_i\n')
    L.append('Cells: actual / bare kernel. Reference rows give the independent pool (actual = bare).\n')
    qh = ' | '.join(f'q{q}' for q in QS)
    th = ' | '.join(f'> {t}' for t in THR)
    for g in samplers:
        for c in classes:
            L.append(f'### {SAMPLERS[g]}, class {c}\n')
            L.append(f'| s | t\' | mean | {qh} | {th} | ref mean | ref q50 | ref > 0.5 |')
            L.append('| --- ' * (3 + len(QS) + len(THR) + 3) + '|')
            for s in ss:
                for col in cols_h:
                    tp = tp_of(s, col)
                    if tp is None:
                        continue
                    e, f_ = P[g, c, s, tp], R[g, c, s, tp]
                    a, b = e['log_b'], e['log_b_bare']
                    qa, qb = np.percentile(a, QS), np.percentile(b, QS)
                    row = [cell2(log_mean(a), log_mean(b))] + [cell2(x, y) for x, y in zip(qa, qb)]
                    row += [f'{fmt(frac(a, t))} / {fmt(frac(b, t))}' for t in THR]
                    row += [fmt_log(log_mean(f_['log_b'])), fmt_log(float(np.median(f_['log_b']))),
                            fmt(frac(f_['log_b'], 0.5))]
                    L.append(f'| {s} | {tp} | ' + ' | '.join(row) + ' |')
            L.append('')

    L.append('## ESS, weight by split age, numerator share and ΔlogĤ\n')
    L.append('Median ESS (actual / bare); mean actual weight wt given to the pilots of each split-age group (own: '
             'wt_ii; the row sums to 1; —: no pair in the group); mean numerator share; median and IQR of '
             '|ΔlogĤ_i| (SMC, then reference with the same potential).\n')
    for g in samplers:
        for c in classes:
            L.append(f'### {SAMPLERS[g]}, class {c}\n')
            L.append('| s | t\' | ESS | own | ' + ' | '.join(GNAMES) + ' | num. share | med \\|ΔlogĤ\\| | IQR | '
                     'ref med | ref IQR |')
            L.append('| --- ' * (6 + len(GNAMES) + 4) + '|')
            for s in ss:
                for col in cols_h:
                    tp = tp_of(s, col)
                    if tp is None:
                        continue
                    e, f_ = P[g, c, s, tp], R[g, c, s, tp]
                    dh, dr = np.abs(e['dlogH']), np.abs(f_['dlogH'])
                    row = [f'{fmt(float(np.median(e["ess"])))} / {fmt(float(np.median(e["ess_bare"])))}',
                           fmt_log(log_mean(e['log_own']))]
                    row += [fmt_log(log_mean(e[f'log_w_{k}'])) if np.isfinite(e[f'log_w_{k}']).any() else '—'
                            for k in GNAMES]
                    row += [fmt_log(log_mean(e['log_b_num'])), fmt(float(np.median(dh))),
                            fmt(float(np.subtract(*np.percentile(dh, [75, 25])))), fmt(float(np.median(dr))),
                            fmt(float(np.subtract(*np.percentile(dr, [75, 25]))))]
                    L.append(f'| {s} | {tp} | ' + ' | '.join(row) + ' |')
            L.append('')

    figs = []
    for g in samplers:
        for c in classes:
            cells = [(s, tp) for s in ss for col in cols_h if (tp := tp_of(s, col)) is not None
                     and max(mean_b(P[g, c, s, tp]['log_b']), mean_b(P[g, c, s, tp]['log_b_bare'])) > FIG_MIN]
            if not cells:
                continue
            nc = min(4, len(cells))
            nr = -(-len(cells) // nc)
            fig, axs = plt.subplots(nr, nc, figsize=(3.2 * nc, 2.7 * nr), squeeze=False, sharex=True, sharey=True)
            for ax, (s, tp) in zip(axs.flat, cells):
                e, f_ = P[g, c, s, tp], R[g, c, s, tp]
                ecdf(ax, f_['log_b'], color=COL['ref'], ls=':', label='reference')
                ecdf(ax, e['log_b'], color=COL['actual'], label='actual')
                ecdf(ax, e['log_b_bare'], color=COL['bare'], ls='--', label='bare kernel')
                ax.set_title(f"s = {s}, t' = {tp}" + ('' if tp == 0 else f' (L = {s - tp})'), fontsize=10)
                ax.tick_params(labelbottom=True)
                ax.grid(alpha=0.25, lw=0.5)
                ax.set_xlim(0, 1)
                ax.set_ylim(0, 1.01)
            for ax in axs.flat[len(cells):]:
                ax.axis('off')
            for k in range(nc):
                axs[(len(cells) - 1 - k) // nc, k].set_xlabel('borrowed share $b_i$')
            for ax in axs[:, 0]:
                ax.set_ylabel('ECDF over parents')
            axs.flat[0].legend(fontsize=8, loc='lower right', frameon=False)
            fig.suptitle(f'{SAMPLERS[g]}, class {c}: borrowed share, {len(seeds)} seeds × {rep["K"]} parents',
                         fontsize=11)
            fig.tight_layout()
            name = f'ecdf_b_{g}_c{c}.png'
            fig.savefig(outd / 'figs' / name, dpi=150)
            plt.close(fig)
            figs.append((name, cells))
    L.append('## Figures\n')
    for name, cells in figs:
        L.append(f'- `figs/{name}`: ' + ', '.join(f'(s = {s}, t\' = {tp})' for s, tp in cells))
    (outd / 'summary.md').write_text('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
