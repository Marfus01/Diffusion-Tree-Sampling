"""Tables and figures of landscape.py output: analysis/summary.md, analysis/units.csv, analysis/figs/*.png.

M_MC is the mean of the B rollout rewards R of a unit; the split-half noise floor compares the means of the first and
second B/2. Every estimate enters logs as log max(M_hat, FLOOR). Per (class, t) and estimator:
  delta    log M_hat - log M_MC;  centered: delta minus its mean over the units (per pool for single-pool LiDAR,
           whose bias is shared by every state that uses the pool);
  rho      Spearman of M_hat with M_MC over the units (median over pools for single-pool LiDAR);
  |dM|     |M_hat - M_MC|.
Single-pool LiDAR pools all units x pools in the delta distributions; 'pool mean' averages M_hat over the pools first.
Dispersion of the true value: Var(M) = Var_units(M_MC) - mean_units(Var_branches(R)) / B (both unbiased),
relative dispersion Var(M) / mean(M_MC)^2.
With landscape_pool_c<c>.npz present (landscape_pool.py), the shared pilot pool H at every (class, t, t'): kernel ESS
and own-pilot share, and H, its leave-one-out version and the own single pilot psi_t' against M_MC, plus H against the
own pilot.
Usage: python landscape_summary.py --root <run dir>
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

FLOOR = 1e-6
CLASSES = (1, 3)
BLUE, ORANGE, AQUA, YELLOW, VIOLET, GRAY = '#257de0', '#f47230', '#00b894', '#f2a600', '#6a4ce2', '#7a7a7a'
# key, label, colour, line style
ESTS = [('tweedie', 'Tweedie', BLUE, '-'),
        ('lidar50', 'LiDAR n=50', ORANGE, '-'), ('lidar50_avg', 'LiDAR n=50, pool mean', ORANGE, ':'),
        ('lidar100', 'LiDAR n=100', ORANGE, '--'), ('lidar100_avg', 'LiDAR n=100, pool mean', ORANGE, '-.'),
        ('doit32', 'DOIT n=32', AQUA, '-'),
        ('child4', 'children N=4', YELLOW, '-'), ('child8', 'children N=8', YELLOW, '--'),
        ('pilot1', 'pilot L=1', VIOLET, '-'), ('pilot4', 'pilot L=4', VIOLET, '--'), ('pilot8', 'pilot L=8', VIOLET, ':')]
LABEL = {k: l for k, l, _, _ in ESTS}


def lg(v):
    return np.log(np.maximum(v, FLOOR))


def load(root, c):
    d = np.load(root / f'landscape_c{c}.npz')
    info = json.loads((root / f'landscape_c{c}.json').read_text())
    R = np.exp(d['mc'])
    B = R.shape[-1]
    est = {'tweedie': np.exp(d['tweedie'])[..., None], 'doit32': np.exp(d['doit']).mean(-1, keepdims=True),
           'child4': np.exp(d['child'][..., :4]).mean(-1, keepdims=True),
           'child8': np.exp(d['child']).mean(-1, keepdims=True)}
    for L in (1, 4, 8):
        est[f'pilot{L}'] = np.exp(d[f'pilot{L}'])[..., None]
    ess = {}
    for k in (50, 100):
        m = np.exp(d[f'lidar{k}_logm'])
        est[f'lidar{k}'] = m
        est[f'lidar{k}_avg'] = m.mean(-1, keepdims=True)
        ess[k] = d[f'lidar{k}_ess']
    return {'info': info, 'ts': d['ts'], 'js': d['js'], 'abar': d['abar'], 'timestep': d['timestep'], 'R': R,
            'M': R.mean(-1), 'h1': R[..., :B // 2].mean(-1), 'h2': R[..., B // 2:].mean(-1), 'B': B, 'est': est,
            'ess': ess}


def spear(a, b):
    r = spearmanr(a, b).statistic
    return float(r) if np.isfinite(r) else float('nan')


def cell_stats(v, M):
    """v [S, P] estimates, M [S] reference; None when v is all NaN (pilot beyond x_0)."""
    if np.all(np.isnan(v)):
        return None
    delta = lg(v) - lg(M)[:, None]
    cen = delta - delta.mean(0, keepdims=True)
    rho = [spear(v[:, p], M) for p in range(v.shape[1])]
    return {'delta': delta.ravel(), 'cen': cen.ravel(), 'rho': float(np.nanmedian(rho)),
            'absdiff': np.abs(v - M[:, None]).ravel(), 'floor': int((v < FLOOR).sum()), 'n': int(v.size)}


def q(a, p):
    return float(np.quantile(a, p))


def fmt(x, d=3):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return '—'
    if isinstance(x, int):
        return str(x)
    if x != 0 and (abs(x) < 10 ** -d or abs(x) >= 1e4):
        return f'{x:.2e}'
    return f'{x:.{d}f}'


def table(head, rows):
    out = ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)]
    out += ['| ' + ' | '.join(fmt(x) if not isinstance(x, str) else x for x in r) + ' |' for r in rows]
    return '\n'.join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    args = ap.parse_args()
    root = Path(args.root)
    out = root / 'analysis'
    (out / 'figs').mkdir(parents=True, exist_ok=True)
    data = {c: load(root, c) for c in CLASSES}

    disp, noise, ests, essrows, units = [], [], [], [], []
    stats = {}
    for c, D in data.items():
        S = D['M'].shape[1]
        for ti, t in enumerate(D['ts']):
            R, M, h1, h2, B = D['R'][ti], D['M'][ti], D['h1'][ti], D['h2'][ti], D['B']
            wv = R.var(-1, ddof=1)
            vb = M.var(ddof=1)
            var_m = vb - wv.mean() / B
            disp.append([str(c), str(int(t)), str(int(D['timestep'][ti])), float(D['abar'][ti]), float(M.mean()),
                         float(vb), float(wv.mean() / B), float(var_m), float(var_m / M.mean() ** 2),
                         float(wv.mean()), float(lg(M).std(ddof=1)), int((M < FLOOR).sum())])
            d = lg(h1) - lg(h2)
            noise.append([str(c), str(int(t)), q(d, .5), q(d, .75) - q(d, .25), float(d.std(ddof=1)),
                          float(d.std(ddof=1) / 2), float(np.median(np.abs(d))), float(np.median(np.abs(h1 - h2))),
                          spear(h1, h2), int((h1 < FLOOR).sum() + (h2 < FLOOR).sum())])
            stats[c, int(t), 'split'] = {'delta': d, 'cen': d - d.mean(), 'rho': spear(h1, h2)}
            for k, *_ in ESTS:
                s = cell_stats(D['est'][k][ti], M)
                stats[c, int(t), k] = s
                if s is None:
                    continue
                ests.append([str(c), str(int(t)), LABEL[k], s['n'], s['floor'], q(s['delta'], .5),
                             q(s['delta'], .75) - q(s['delta'], .25), q(s['cen'], .5), float(np.median(np.abs(s['cen']))),
                             float(s['cen'].std()), s['rho'], float(np.median(s['absdiff']))])
            for k in (50, 100):
                m = D['est'][f'lidar{k}'][ti]
                essrows.append([str(c), str(int(t)), str(k), float(np.median(D['ess'][k][ti])),
                                q(D['ess'][k][ti], .05), q(D['ess'][k][ti], .95),
                                float(np.median(lg(m).std(-1, ddof=1))), float(np.median(m.std(-1, ddof=1))),
                                float(np.median(m.std(-1, ddof=1) / M))])
            for s in range(S):
                row = {'class': c, 't': int(t), 'j': int(D['js'][ti]), 'timestep': int(D['timestep'][ti]),
                       'abar': float(D['abar'][ti]), 'state': s, 'M_mc': M[s], 'M_mc_half1': h1[s],
                       'M_mc_half2': h2[s], 'var_R': wv[s]}
                for k, *_ in ESTS:
                    v = D['est'][k][ti][s]
                    if k in ('lidar50', 'lidar100'):
                        row[f'{k}_sd'] = v.std(ddof=1)
                        row[f'{k}_logsd'] = lg(v).std(ddof=1)
                        row[f'{k}_ess'] = D['ess'][int(k[5:])][ti][s].mean()
                    elif k.endswith('_avg'):
                        row[k[:-4] + '_mean'] = v[0]
                    else:
                        row[k] = v[0]
                units.append(row)

    with open(out / 'units.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(units[0]))
        w.writeheader()
        for r in units:
            w.writerow({k: (f'{v:.6g}' if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})

    D0 = data[CLASSES[0]]
    B = D0['B']
    md = [f'# Soft value landscape（CIFAR-10 base 链，λ = 1）\n',
          f'每个 (类, t)：{D0["M"].shape[1]} 个状态，各来自一条独立的 base 轨迹；MC 参照每个状态 {B} 条 rollout；'
          f'log 内取 max(M̂, {FLOOR:g})。t = 50 − j，j 为代码中的状态下标（j = 0 为 x_T）。\n',
          '## 真值在状态间的离散度\n',
          table(['类', 't', 'timestep', 'ᾱ_t', 'mean M_MC', 'Var_between(M_MC)', 'mean Var_within(R)/B',
                 'Var(M) 修正', 'Var(M)/E[M]²', 'mean Var_within(R)', 'sd(log M_MC)', 'M_MC < floor'], disp),
          f'\n## MC 噪声底（{B // 2} + {B // 2} 分半，d = log M̂_half1 − log M̂_half2）\n',
          '「隐含 sd」= sd(d)/2，即 64 条 rollout 的 log M̂_MC 的噪声 sd 估计；ρ 为两半之间的 Spearman。\n',
          table(['类', 't', 'median d', 'IQR d', 'sd d', '隐含 sd(log M̂_MC)', 'median |d|', 'median |ΔM|', 'ρ 两半',
                 'floor 次数'], noise),
          '\n## 各估计相对 MC 参照\n',
          'δ = log M̂ − log M̂_MC；δc 为 δ 减去其在该 (类, t) 的均值（单池 LiDAR 按池分别减）；'
          'ρ 为与 M̂_MC 的 Spearman（单池 LiDAR 取 10 个池的中位数）。\n',
          table(['类', 't', '估计', '个数', 'floor 次数', 'median δ', 'IQR δ', 'median δc', 'median |δc|', 'sd δc',
                 'ρ', 'median |M̂ − M̂_MC|'], ests)]
    for name, key in (('Spearman ρ', 'rho'), ('median |δc|', 'abscen')):
        head = ['类', 't', 'MC 分半'] + [LABEL[k] for k, *_ in ESTS]
        rows = []
        for c in CLASSES:
            for t in data[c]['ts']:
                t = int(t)
                sp = stats[c, t, 'split']
                r = [str(c), str(t), sp['rho'] if key == 'rho' else float(np.median(np.abs(sp['cen'])))]
                for k, *_ in ESTS:
                    s = stats[c, t, k]
                    r.append(float('nan') if s is None else (s['rho'] if key == 'rho' else float(np.median(np.abs(s['cen'])))))
                rows.append(r)
        md += [f'\n### {name}（汇总）\n', table(head, rows)]
    md += ['\n## LiDAR 的核权重 ESS 与池间离散\n',
           '每个状态 10 个互不相交的池；ESS 为 1/Σw²，按状态取中位数与 5%、95% 分位；池间 sd 先在每个状态的 10 个池上算，再取状态中位数。\n',
           table(['类', 't', '池大小', 'median ESS', 'ESS 5%', 'ESS 95%', 'median 池间 sd(log M̂)', 'median 池间 sd(M̂)',
                  'median 池间 sd(M̂)/M_MC'], essrows)]
    md += ['\n## 计算量\n',
           table(['类', 'U-Net passes', '秒'], [[str(c), int(data[c]['info']['passes']), float(data[c]['info']['seconds'])]
                                              for c in CLASSES]),
           '\n图：`figs/logdiff_c<类>.png`、`figs/logdiff_centered_c<类>.png`、`figs/spearman_vs_t.png`、`figs/dispersion_vs_t.png`。\n']
    pool = {c: np.load(root / f'landscape_pool_c{c}.npz') for c in CLASSES if (root / f'landscape_pool_c{c}.npz').exists()}
    if pool:
        md += pool_section(data, pool, out / 'figs')
    (out / 'summary.md').write_text('\n'.join(md))

    figures(data, stats, out / 'figs')
    print(f'wrote {out}')


POOL_KINDS = [('single', '单条 pilot ψ_t′', VIOLET), ('H', '共享池 Ĥ', BLUE), ('H_loo', '共享池 Ĥ（留一）', AQUA)]


def pool_section(data, pool, figs):
    rows, cells = [], {}
    for c, P in pool.items():
        D = data[c]
        pairs = sorted({(int(k.split('_')[0][1:]), int(k.split('_')[1])) for k in P.files}, key=lambda p: (-p[0], -p[1]))
        for t, tp in pairs:
            ti = list(D['ts']).index(t)
            M = D['M'][ti]
            g = lambda k: P[f't{t}_{tp}_{k}']
            v = {'single': np.exp(g('own_logpsi')), 'H': np.exp(g('logH')), 'H_loo': np.exp(g('logH_loo'))}
            st = {k: cell_stats(x[:, None], M) for k, x in v.items()}
            cells[c, t, tp] = st
            rows.append([str(c), str(t), str(tp), float(np.median(g('ess'))), float(np.median(g('own_share')))]
                        + [st[k]['rho'] for k, *_ in POOL_KINDS]
                        + [float(np.median(np.abs(st[k]['cen']))) for k, *_ in POOL_KINDS]
                        + [q(st[k]['delta'], .5) for k, *_ in POOL_KINDS]
                        + [spear(v['H'], v['single']), float(np.median(np.abs(lg(v['H']) - lg(v['single'])))),
                           st['H']['floor']])
    head = ['类', 't', 't′', 'median ESS', 'median 自身份额', 'ρ 单条', 'ρ Ĥ', 'ρ Ĥ留一', 'median |δc| 单条',
            'median |δc| Ĥ', 'median |δc| Ĥ留一', 'median δ 单条', 'median δ Ĥ', 'median δ Ĥ留一', 'ρ(Ĥ, 单条)',
            'median |log Ĥ − log ψ_t′|', 'Ĥ floor 次数']
    md = ['\n## 共享 pilot 池（§3.3）\n',
          '每个 (类, t) 的 128 个状态为等权父节点，各有一条 base pilot 到 t′；'
          'Ĥ_i = Σ_j ψ_j q_ij / Σ_j q_ij，q_ij = N(x_t^i; √(ᾱ_t/ᾱ_t′) Z_j, (1 − ᾱ_t/ᾱ_t′) I)，含自身 pilot；'
          'ESS 为 (Σq)²/Σq²，自身份额为 q_ii/Σ_j q_ij；δ、δc、ρ 的定义同上一节。t′ = t − L 的单条 pilot 即上一节的 pilot L。\n',
          table(head, rows), '\n图：`figs/pool_centered_c<类>.png`。\n']
    for c in pool:
        keys = sorted({(t, tp) for (cc, t, tp) in cells if cc == c}, key=lambda p: (-p[0], -p[1]))
        tlist = sorted({t for t, _ in keys}, reverse=True)
        fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
        for ax, t in zip(axes.ravel(), tlist):
            tps = [tp for tt, tp in keys if tt == t]
            for a, tp in enumerate(tps):
                for b, (k, lab, col) in enumerate(POOL_KINDS):
                    x = a * 4 + b
                    bp = ax.boxplot([cells[c, t, tp][k]['cen']], positions=[x], widths=0.8, whis=(5, 95),
                                    showfliers=False, patch_artist=True, medianprops={'color': 'black', 'lw': 1})
                    bp['boxes'][0].set(facecolor=col, alpha=0.55, edgecolor=col)
            ax.set_xticks([a * 4 + 1 for a in range(len(tps))])
            ax.set_xticklabels([f't′ = {tp}' for tp in tps], fontsize=7)
            ax.axhline(0, color='black', lw=0.6)
            ax.set_title(f't = {t}')
            ax.grid(axis='y', color='#dddddd', lw=0.5)
        for ax in axes.ravel()[len(tlist):]:
            ax.axis('off')
        handles = [plt.Rectangle((0, 0), 1, 1, color=col, alpha=0.55) for _, _, col in POOL_KINDS]
        fig.legend(handles, ['single pilot ψ_t′', 'shared pool Ĥ', 'shared pool Ĥ, leave-one-out'], loc='lower center',
                   ncol=3, frameon=False, fontsize=8)
        axes[0, 0].set_ylabel('log M̂ − log M̂_MC, centered per (class, t, t′)')
        axes[1, 0].set_ylabel('log M̂ − log M̂_MC, centered per (class, t, t′)')
        fig.suptitle(f'class {c}: shared pilot pool, boxes 25–75 %, whiskers 5–95 %', fontsize=9)
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        fig.savefig(figs / f'pool_centered_c{c}.png', dpi=150)
        plt.close(fig)
    return md


def figures(data, stats, figs):
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
    keys = ['split'] + [k for k, *_ in ESTS]
    labels = ['MC split-half'] + [LABEL[k] for k, *_ in ESTS]
    colours = [GRAY] + [col for _, _, col, _ in ESTS]
    for c in CLASSES:
        ts = [int(t) for t in data[c]['ts']]
        for field, name, ylab in (('delta', 'logdiff', 'log M̂ − log M̂_MC'),
                                  ('cen', 'logdiff_centered', 'log M̂ − log M̂_MC, centered per (class, t)')):
            fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), sharey=False)
            for ax, t in zip(axes.ravel(), ts):
                vals, pos, cols = [], [], []
                for p, k in enumerate(keys):
                    s = stats[c, t, k]
                    if s is not None:
                        vals.append(s[field]), pos.append(p), cols.append(colours[p])
                bp = ax.boxplot(vals, positions=pos, widths=0.6, whis=(5, 95), showfliers=False, patch_artist=True,
                                medianprops={'color': 'black', 'lw': 1})
                for patch, col in zip(bp['boxes'], cols):
                    patch.set(facecolor=col, alpha=0.55, edgecolor=col)
                sp = stats[c, t, 'split'][field]
                lo, hi = np.quantile(sp, [0.05, 0.95])
                ax.axhspan(lo / 2, hi / 2, color=GRAY, alpha=0.15, lw=0)
                ax.axhline(0, color='black', lw=0.6)
                ax.set_xticks(range(len(keys)))
                ax.set_xticklabels(labels, rotation=60, ha='right', fontsize=7)
                ax.set_title(f't = {t}')
                ax.grid(axis='y', color='#dddddd', lw=0.5)
            axes[0, 0].set_ylabel(ylab)
            axes[1, 0].set_ylabel(ylab)
            fig.suptitle(f'class {c}: boxes 25–75 %, whiskers 5–95 %; grey band = 5–95 % of the split-half difference / 2 '
                         '(noise of the 64-rollout reference)', fontsize=9)
            fig.tight_layout()
            fig.savefig(figs / f'{name}_c{c}.png', dpi=150)
            plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, c in zip(axes, CLASSES):
        ts = [int(t) for t in data[c]['ts']]
        ax.plot(ts, [stats[c, t, 'split']['rho'] for t in ts], color=GRAY, lw=2, marker='o', ms=4,
                label='MC split-half (32 vs 32)')
        for k, lab, col, ls in ESTS:
            ys = [np.nan if stats[c, t, k] is None else stats[c, t, k]['rho'] for t in ts]
            ax.plot(ts, ys, color=col, ls=ls, lw=1.6, marker='o', ms=3.5, label=lab)
        ax.set_xlim(max(ts) + 1, min(ts) - 1)
        ax.set_xlabel('t (sampling runs left to right)')
        ax.set_title(f'class {c}')
        ax.axhline(0, color='black', lw=0.5)
        ax.grid(color='#dddddd', lw=0.5)
    axes[0].set_ylabel('Spearman ρ with M̂_MC')
    axes[1].legend(fontsize=7, loc='center left', bbox_to_anchor=(1.01, 0.5), frameon=False)
    fig.tight_layout()
    fig.savefig(figs / 'spearman_vs_t.png', dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    for c, col in zip(CLASSES, (BLUE, ORANGE)):
        D = data[c]
        rel = []
        for ti in range(len(D['ts'])):
            M, R = D['M'][ti], D['R'][ti]
            rel.append((M.var(ddof=1) - R.var(-1, ddof=1).mean() / D['B']) / M.mean() ** 2)
        rel = np.array(rel)
        pos = rel > 0
        ax.plot(D['ts'][pos], rel[pos], color=col, lw=2, marker='o', ms=5, label=f'class {c}')
        for t in D['ts'][~pos]:
            ax.annotate(f'class {c}, t = {t}: ≤ 0', (0.02, 0.04 + 0.07 * CLASSES.index(c)), xycoords='axes fraction',
                        fontsize=7, color='#555555')
    ax.set_yscale('log')
    ax.set_xlim(max(D['ts']) + 1, min(D['ts']) - 1)
    ax.set_xlabel('t')
    ax.set_ylabel('Var(M_t) / E[M_t]²  (MC-noise corrected)')
    ax.grid(color='#dddddd', lw=0.5, which='both')
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(figs / 'dispersion_vs_t.png', dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    main()
