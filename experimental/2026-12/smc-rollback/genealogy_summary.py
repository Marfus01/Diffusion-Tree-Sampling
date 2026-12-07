"""Tables and figures of genealogy.py output: analysis/summary.md, analysis/units.csv, analysis/figs/*.png.

Per (sampler, class, seed, s, t') and parent i, from rel_ij = log q_ij - log q_ii: kernel weights w_ij = softmax_j,
own share w_ii, Kish ESS 1 / sum_j w_ij^2, and the weight sum_{j in G} w_ij that i gives to the pilots of the parents j
whose split age with i falls in group G (AGE_GROUPS; 'never': no common ancestor). Pair statistics per group, pooled
over seeds: unordered pairs per seed; median ||x_s^i - x_s^j||^2 normalised per seed by the median over the 'never'
pairs of that run, or over the reference pool (same class, seed, s) when the run has no 'never' pair; median
Delta_ij = -rel_ij over ordered pairs. Kernel-weight shares are means over parents and seeds, so own share plus the
group shares is 1; they are computed in log space, so a share below the float64 range is printed as 1e<exponent>.
The reference is the independent pool of the same class and seed, all its pairs in one group.
Figures: median Delta by split age (symlog axis) and mean kernel weight by group vs s for L = s - t' <= 8, plus vs t'
for the longer pilots (log axis; shares below FLOOR drawn at FLOOR with open markers; gaps where a group is empty).
Usage: python genealogy_summary.py --root <run dir>
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

AGE_GROUPS = [('1', 1, 1), ('2', 2, 2), ('3-5', 3, 5), ('6-10', 6, 10), ('>10', 11, 10 ** 6), ('never', -1, -1)]
GNAMES = [g for g, _, _ in AGE_GROUPS]
SAMPLERS = {'fk': 'FK-SMC', 'das': 'FK + DAS'}
GCOL = {'own': '#1a1a1a', '1': '#6a4ce2', '2': '#257de0', '3-5': '#00b894', '6-10': '#f2a600', '>10': '#f47230',
        'never': '#c2185b'}
REF_COL = '#8a8a8a'
FLOOR = 1e-20


def lse(a, axis=None):
    """log sum exp, -inf for an empty or all -inf slice."""
    m = np.max(a, axis=axis, keepdims=True) if a.size else np.array(-np.inf)
    m = np.where(np.isfinite(m), m, 0.0)
    with np.errstate(divide='ignore'):
        out = np.log(np.exp(a - m).sum(axis=axis, keepdims=True)) + m
    return out.squeeze(axis) if axis is not None else float(out.squeeze())


def log_mean(v):
    """log of the mean of exp over the concatenation of the arrays v."""
    a = np.concatenate(v)
    return lse(a) - np.log(a.size) if a.size else float('nan')


def group_masks(age):
    off = ~np.eye(age.shape[0], dtype=bool)
    return {g: off & ((age == -1) if lo == -1 else ((age >= lo) & (age <= hi))) for g, lo, hi in AGE_GROUPS}


def kernel_stats(rel):
    """(log w [K, K], log own share [K], ESS [K]) from rel [K, K] with rel_ii = 0."""
    rel = rel.astype(np.float64)
    lw = rel - lse(rel, 1)[:, None]
    return lw, np.diagonal(lw).copy(), 1 / np.exp(2 * lw).sum(1)


def group_logw(lw, mask):
    return lse(np.where(mask, lw, -np.inf), 1)


def fmt(v, d=3):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return '—'
    if isinstance(v, (int, np.integer)):
        return str(v)
    a = abs(v)
    if a != 0 and (a < 1e-3 or a >= 1e5):
        return f'{v:.2e}'
    return f'{v:.0f}' if a >= 100 else f'{v:.{d}g}'


def fmt_log(lv):
    """A share given by its natural log."""
    if np.isnan(lv):
        return '—'
    if lv == -np.inf:
        return '0'
    l10 = lv / np.log(10)
    if l10 >= -300:
        return fmt(float(np.exp(lv)))
    return f'1e{l10:.0f}'


def fmt_count(v):
    return f'{v:.0f}' if float(v).is_integer() else f'{v:.1f}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    args = ap.parse_args()
    root = Path(args.root)
    outd = root / 'analysis'
    (outd / 'figs').mkdir(parents=True, exist_ok=True)
    runs = sorted(root.glob('gen_*_c*_seed*.json'))
    infos = [json.loads(p.read_text()) for p in runs]
    samplers = [g for g in SAMPLERS if any(i['sampler'] == g for i in infos)]
    classes = sorted({i['class'] for i in infos})
    seeds = sorted({i['seed'] for i in infos})
    ss = [q['s'] for q in infos[0]['per_s']]
    tps = {q['s']: q['tps'] for q in infos[0]['per_s']}

    ref = {}
    for c in classes:
        for r in seeds:
            d = np.load(root / f'ref_c{c}_seed{r}.npz')
            ref[c, r] = {k: d[k] for k in d.files}
    # pooled[(g, c, s, tp)] -> lists; ctx[(g, c, s)] -> lists
    pooled, ctx, units = {}, {}, []
    refp = {}
    for c in classes:
        for r in seeds:
            R = ref[c, r]
            K = R[f's{ss[0]}_d2'].shape[0]
            off = ~np.eye(K, dtype=bool)
            for s in ss:
                for tp in tps[s]:
                    lw, lown, ess = kernel_stats(R[f's{s}_{tp}_rel'])
                    lothers = group_logw(lw, off)
                    e = refp.setdefault((c, s, tp), {'own': [], 'ess': [], 'delta': [], 'others': []})
                    e['own'].append(lown)
                    e['ess'].append(ess)
                    e['delta'].append(-R[f's{s}_{tp}_rel'][off])
                    e['others'].append(lothers)
                    for i in range(K):
                        units.append({'setting': 'ref', 'class': c, 'seed': r, 's': s, 'tp': tp, 'i': i,
                                      'own_share': np.exp(lown[i]), 'ess': ess[i], 'w_indep': np.exp(lothers[i])})
    for info in infos:
        g, c, r = info['sampler'], info['class'], info['seed']
        d = np.load(root / f'gen_{g}_c{c}_seed{r}.npz')
        R = ref[c, r]
        for q in info['per_s']:
            s = q['s']
            age = d[f's{s}_age']
            K = age.shape[0]
            off = ~np.eye(K, dtype=bool)
            gm = group_masks(age)
            d2 = d[f's{s}_d2']
            if gm['never'].any():
                norm, norm_kind = np.median(d2[gm['never']]), 'never'
            else:
                norm, norm_kind = np.median(R[f's{s}_d2'][off]), 'ref'
            cx = ctx.setdefault((g, c, s), {'n_events': [], 'last_t': [], 'pop_ess': [], 'norm': [],
                                            'pairs': {k: [] for k in GNAMES}, 'd2n': {k: [] for k in GNAMES}})
            cx['n_events'].append(q['n_events_before'])
            cx['last_t'].append(q.get('last_event_t'))
            cx['pop_ess'].append(q['pop_ess'] / K)
            cx['norm'].append(norm_kind)
            for k in GNAMES:
                cx['pairs'][k].append(int(gm[k].sum()) // 2)
                cx['d2n'][k].append(d2[np.triu(gm[k], 1)] / norm)
            for tp in tps[s]:
                rel = d[f's{s}_{tp}_rel']
                lw, lown, ess = kernel_stats(rel)
                e = pooled.setdefault((g, c, s, tp), {'own': [], 'ess': [], 'w': {k: [] for k in GNAMES},
                                                      'delta': {k: [] for k in GNAMES}})
                e['own'].append(lown)
                e['ess'].append(ess)
                gw = {k: group_logw(lw, gm[k]) for k in GNAMES}
                for k in GNAMES:
                    e['w'][k].append(gw[k])
                    e['delta'][k].append(-rel[gm[k]])
                for i in range(K):
                    units.append({'setting': g, 'class': c, 'seed': r, 's': s, 'tp': tp, 'i': i,
                                  'own_share': np.exp(lown[i]), 'ess': ess[i]}
                                 | {f'w_{k}': np.exp(gw[k][i]) for k in GNAMES})

    cols = ['setting', 'class', 'seed', 's', 'tp', 'i', 'own_share', 'ess'] + [f'w_{k}' for k in GNAMES] + ['w_indep']
    with open(outd / 'units.csv', 'w', newline='') as f:
        wr = csv.DictWriter(f, cols)
        wr.writeheader()
        for u in units:
            wr.writerow({k: (f'{v:.6g}' if isinstance(v, (float, np.floating)) else v) for k, v in u.items()})

    def cat(v):
        return np.concatenate(v) if v else np.array([])

    def med(v):
        a = cat(v)
        return float(np.median(a)) if a.size else float('nan')


    L = []
    L.append('# SMC genealogy and pilot-kernel weight by split age\n')
    L.append(f'Samplers {", ".join(SAMPLERS[g] for g in samplers)}; classes {classes}; seeds {seeds}; '
             f'K = {infos[0]["K"]}. Split age k = u - s (u: time of the most recent common ancestor state); '
             '"never": no common ancestor. Medians and means pool the seeds. Reference: independent base-chain pool '
             'of the same class and seed.\n')
    L.append('## Genealogy checks\n')
    L.append('| sampler | class | seed | events | first event t | symmetric | backward trace agrees | '
             'copies at last event: age = t_last − s |')
    L.append('| --- | --- | --- | --- | --- | --- | --- | --- |')
    for info in infos:
        ps = info['per_s']
        cp = [q for q in ps if 'copy_age_ok' in q]
        L.append(f'| {SAMPLERS[info["sampler"]]} | {info["class"]} | {info["seed"]} | {len(info["events"])} | '
                 f'{info["events"][0]["t"] if info["events"] else "—"} | '
                 f'{sum(q["symmetric"] for q in ps)}/{len(ps)} | {sum(q["backward_agrees"] for q in ps)}/{len(ps)} | '
                 f'{sum(q["copy_age_ok"] for q in cp)}/{len(cp)} ({sum(q["n_copy_pairs"] for q in cp)} pairs) |')
    L.append('')
    L.append('## Population at s: pairs and distances by split age\n')
    L.append('Pairs: unordered pairs per seed (mean). d²: median ||x_s^i − x_s^j||² over the group, normalised per seed '
             'by the "never" group of the run, else by the reference pool (norm column: runs per normaliser). '
             'ESS/K: Kish ESS of the SMC weights W_s at capture.\n')
    for g in samplers:
        for c in classes:
            L.append(f'### {SAMPLERS[g]}, class {c}\n')
            L.append('| s | events before s | last event t | ESS/K | norm | ' + ' | '.join(f'pairs {k}' for k in GNAMES)
                     + ' | ' + ' | '.join(f'd² {k}' for k in GNAMES) + ' |')
            L.append('| ' + ' | '.join(['---'] * (5 + 2 * len(GNAMES))) + ' |')
            for s in ss:
                cx = ctx[g, c, s]
                lt = [v for v in cx['last_t'] if v is not None]
                nk = ', '.join(f'{k}×{cx["norm"].count(k)}' for k in ('never', 'ref') if cx['norm'].count(k))
                L.append(f'| {s} | {fmt_count(np.mean(cx["n_events"]))} | {"/".join(map(str, lt)) if lt else "—"} | '
                         f'{fmt(float(np.mean(cx["pop_ess"])))} | {nk} | '
                         + ' | '.join(fmt_count(np.mean(cx['pairs'][k])) for k in GNAMES) + ' | '
                         + ' | '.join(fmt(med(cx['d2n'][k])) for k in GNAMES) + ' |')
            L.append('')

    L.append('## Kernel weight by split age\n')
    L.append('Own: mean w_ii (median in brackets); ESS: median kernel ESS; group columns: mean total weight a parent '
             'gives to the pilots of that group. Ref: the same within the independent pool ("others" = 1 − own).\n')
    for g in samplers:
        for c in classes:
            L.append(f'### {SAMPLERS[g]}, class {c}\n')
            L.append("| s → t' | own | ESS | " + ' | '.join(f'w {k}' for k in GNAMES) + ' | ref own | ref ESS | ref others |')
            L.append('| ' + ' | '.join(['---'] * (3 + len(GNAMES) + 3)) + ' |')
            for s in ss:
                for tp in tps[s]:
                    e, rp = pooled[g, c, s, tp], refp[c, s, tp]
                    L.append(f'| {s} → {tp} | {fmt_log(log_mean(e["own"]))} ({fmt_log(med(e["own"]))}) | '
                             f'{fmt(med(e["ess"]))} | '
                             + ' | '.join(fmt_log(log_mean(e['w'][k])) if cx_pairs(ctx, g, c, s, k) else '—'
                                          for k in GNAMES)
                             + f' | {fmt_log(log_mean(rp["own"]))} | {fmt(med(rp["ess"]))} | '
                             f'{fmt_log(log_mean(rp["others"]))} |')
            L.append('')

    L.append('## Median Δ by split age\n')
    L.append('Δ_ij = log q_ii − log q_ij over ordered pairs (i, j), j ≠ i, pooled over seeds; ref: all pairs of the '
             'independent pool.\n')
    for g in samplers:
        for c in classes:
            L.append(f'### {SAMPLERS[g]}, class {c}\n')
            L.append("| s → t' | " + ' | '.join(f'Δ {k}' for k in GNAMES) + ' | Δ ref |')
            L.append('| ' + ' | '.join(['---'] * (2 + len(GNAMES))) + ' |')
            for s in ss:
                for tp in tps[s]:
                    e, rp = pooled[g, c, s, tp], refp[c, s, tp]
                    L.append(f'| {s} → {tp} | ' + ' | '.join(fmt(med(e['delta'][k])) for k in GNAMES)
                             + f' | {fmt(med(rp["delta"]))} |')
            L.append('')
    (outd / 'summary.md').write_text('\n'.join(L))

    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
    Ls = sorted({s - tp for s in ss for tp in tps[s] if s - tp <= 8})
    cmap = plt.get_cmap('viridis')
    for g in samplers:
        for c in classes:
            fig, axes = plt.subplots(1, len(Ls), figsize=(4.2 * len(Ls), 3.6), sharey=True)
            xs = np.arange(len(GNAMES) + 1)
            for ax, Lk in zip(np.atleast_1d(axes), Ls):
                for si, s in enumerate(ss):
                    tp = s - Lk
                    if (g, c, s, tp) not in pooled:
                        continue
                    col = cmap(si / max(len(ss) - 1, 1))
                    y = [med(pooled[g, c, s, tp]['delta'][k]) for k in GNAMES]
                    ax.plot(xs[:-1], y, '-o', color=col, ms=3.5, lw=1.2, label=f's={s}')
                    ax.plot(xs[-1], med(refp[c, s, tp]['delta']), 'o', mfc='none', mec=col, ms=5)
                ax.set_yscale('symlog', linthresh=1)
                ax.set_xticks(xs, GNAMES + ['ref'])
                ax.set_xlabel('split age k')
                ax.set_title(f"t' = s − {Lk}")
            np.atleast_1d(axes)[0].set_ylabel('median Δ')
            np.atleast_1d(axes)[-1].legend(frameon=False, fontsize=8, loc='upper left', bbox_to_anchor=(1.0, 1.0))
            fig.suptitle(f'{SAMPLERS[g]}, class {c}', fontsize=10)
            fig.tight_layout()
            fig.savefig(outd / 'figs' / f'delta_by_age_{g}_c{c}.png', dpi=150)
            plt.close(fig)

            panels = [(f"t' = s − {Lk}", 's', [(s, s, s - Lk) for s in ss if (g, c, s, s - Lk) in pooled]) for Lk in Ls]
            panels += [(f's = {s}, longer pilots', "t'", [(tp, s, tp) for tp in tps[s] if s - tp > 8])
                       for s in ss if any(s - tp > 8 for tp in tps[s])]
            fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.6), sharey=True)
            for ax, (title, xlabel, pts) in zip(np.atleast_1d(axes), panels):
                share_line(ax, [(x, log_mean(pooled[g, c, s, tp]['own'])) for x, s, tp in pts], GCOL['own'], '-',
                           'own pilot')
                for k in GNAMES:
                    if any(cx_pairs(ctx, g, c, s, k) for _, s, _ in pts):
                        share_line(ax, [(x, log_mean(pooled[g, c, s, tp]['w'][k]) if cx_pairs(ctx, g, c, s, k)
                                         else np.nan) for x, s, tp in pts], GCOL[k], '-', f'k = {k}')
                share_line(ax, [(x, log_mean(refp[c, s, tp]['others'])) for x, s, tp in pts], REF_COL, '--',
                           'ref: other pilots')
                ax.set_yscale('log')
                ax.set_ylim(FLOOR / 3, 3)
                ax.set_xticks([x for x, _, _ in pts])
                ax.invert_xaxis()
                ax.set_xlabel(xlabel)
                ax.set_title(title)
            np.atleast_1d(axes)[0].set_ylabel('mean kernel weight')
            hl = {}
            for ax in np.atleast_1d(axes):
                for h, lab in zip(*ax.get_legend_handles_labels()):
                    hl.setdefault(lab, h)
            order = ['own pilot'] + [f'k = {k}' for k in GNAMES] + ['ref: other pilots']
            labs = [lab for lab in order if lab in hl]
            np.atleast_1d(axes)[-1].legend([hl[lab] for lab in labs], labs, frameon=False, fontsize=8, loc='upper left',
                                           bbox_to_anchor=(1.0, 1.0))
            fig.suptitle(f'{SAMPLERS[g]}, class {c}', fontsize=10)
            fig.tight_layout()
            fig.savefig(outd / 'figs' / f'share_by_age_{g}_c{c}.png', dpi=150)
            plt.close(fig)
    print(f'wrote {outd}')


def share_line(ax, pts, col, ls, label):
    """Shares given by their natural logs; those below FLOOR at FLOOR with open markers."""
    x = np.array([p[0] for p in pts])
    lv = np.array([p[1] for p in pts], dtype=float)
    y = np.exp(np.maximum(lv, np.log(FLOOR)))
    low = lv < np.log(FLOOR)
    ax.plot(x, y, ls, color=col, lw=1.3, label=label)
    ax.plot(x[~low], y[~low], 'o', color=col, ms=3.5)
    ax.plot(x[low], y[low], 'o', mfc='none', mec=col, ms=4.5)


def cx_pairs(ctx, g, c, s, k):
    return sum(ctx[g, c, s]['pairs'][k]) > 0


if __name__ == '__main__':
    main()
