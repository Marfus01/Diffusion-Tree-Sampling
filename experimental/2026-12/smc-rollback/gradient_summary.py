"""Tables and figures of gradient.py output: analysis/summary.md, analysis/units.csv, analysis/figs/*.png.

Per state, with B held-out pairs split into halves a, b (gradient.py), A = (R_a + R_b) |g|^2 / B,
Bc = <g, G_a + G_b> / B, and
  dL0  = A - 2 Bc                                   L(g) - L(0) (negative is better),
  dL0_a, dL0_b                                      the same from one half (B/2 pairs),
  dLT  = dL0 - dL0(tweedie)                         L(g) - L(Tweedie),
  D    = <G_a, G_b> / ((B/2)^2 M_mc)                |grad M|^2 / M, so -D estimates L(grad log M) - L(0).
Per (class, t) and estimator, means over states with standard errors (sd / sqrt(S)); c* = mean Bc / mean A over all
states with the linearised standard error se(Bc - c* A) / mean A; min_c dL0 cross-fitted: c* from one half of the states, dL0 at that c on the other, both ways, averaged over
all states. Held-out noise: sd(dL0_a - dL0_b) / (2 sqrt(S)), the part of the standard error of mean dL0 that comes
from the held-out pairs. Single-pool estimators (lidar<n>, bc<n>) give each statistic per pool and report the median
over the pools.
Usage: python gradient_summary.py --root <run dir>
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

CLASSES = (1, 3)
BLUE, ORANGE, AQUA, YELLOW, VIOLET, GRAY, RED, GREEN = ('#257de0', '#f47230', '#00b894', '#f2a600', '#6a4ce2',
                                                        '#7a7a7a', '#d63b5a', '#5a8f29')
ESTS = [('tweedie', 'Tweedie', BLUE, '-'),
        ('sf4', 'children SF N=4', YELLOW, ':'), ('sf8', 'children SF N=8', YELLOW, ':'),
        ('sf32', 'children SF N=32', YELLOW, ':'),
        ('sfc4', 'children SF centered N=4', YELLOW, '-'), ('sfc8', 'children SF centered N=8', YELLOW, '--'),
        ('sfc32', 'children SF centered N=32', YELLOW, '-.'),
        ('pw4', 'children pathwise N=4', VIOLET, '-'), ('pw8', 'children pathwise N=8', VIOLET, '--'),
        ('doit32', 'DOIT n=32', AQUA, '-'),
        ('lidar50', 'LiDAR n=50 (median pool)', ORANGE, ':'), ('lidar100', 'LiDAR n=100 (median pool)', ORANGE, '-'),
        ('lidar50_avg', 'LiDAR n=50, 10-pool mean', ORANGE, '-.'),
        ('lidar100_avg', 'LiDAR n=100, 10-pool mean', ORANGE, '--'),
        ('lidar50_mbar', 'LiDAR n=50, grad log pool-mean M', ORANGE, ':'),
        ('lidar100_mbar', 'LiDAR n=100, grad log pool-mean M', ORANGE, ':'),
        ('bc50', 'B–c n=50 (median pool)', GREEN, ':'), ('bc100', 'B–c n=100 (median pool)', GREEN, '-'),
        ('bc50_avg', 'B–c n=50, 10-pool mean', GREEN, '-.'), ('bc100_avg', 'B–c n=100, 10-pool mean', GREEN, '--'),
        ('bc50_mbar', 'B–c n=50, grad log pool-mean M', GREEN, ':'),
        ('bc100_mbar', 'B–c n=100, grad log pool-mean M', GREEN, ':')]
LABEL = {k: lab for k, lab, _, _ in ESTS}
STYLE = {k: (col, ls) for k, _, col, ls in ESTS}
FIG_ESTS = ['tweedie', 'sf32', 'sfc4', 'sfc8', 'sfc32', 'pw4', 'pw8', 'doit32', 'lidar100', 'lidar100_avg', 'bc100',
            'bc100_avg']
A_MIN = 1e-30
POOLED = ('lidar50', 'lidar100', 'bc50', 'bc100')
# per state: extra U-Net forwards without grad, U-Net forward+backward passes, classifier forwards, reward gradients
COST = {'zero': (0, 0, 0, 0), 'tweedie': (0, 1, 1, 1), 'doit32': (0, 1, 32, 0)}
for N in (4, 8, 32):
    COST[f'sf{N}'] = COST[f'sfc{N}'] = (N, 1, N, 0)
for N in (4, 8):
    COST[f'pw{N}'] = (0, 1 + N, N, N)


def se(v, axis=0):
    return v.std(axis, ddof=1) / np.sqrt(v.shape[axis])


def per_state(a, Ra, Rb, B):
    """a [..., 3] = (gg, ga, gb) -> dict of per-state arrays."""
    gg, ga, gb = a[..., 0], a[..., 1], a[..., 2]
    Ra, Rb = (np.expand_dims(r, tuple(range(r.ndim, gg.ndim))) for r in (Ra, Rb))
    h = B / 2
    A, Bc = (Ra + Rb) * gg / B, (ga + gb) / B
    return {'gnorm': np.sqrt(gg), 'A': A, 'Bc': Bc, 'dL0': A - 2 * Bc,
            'dL0_a': (Ra * gg - 2 * ga) / h, 'dL0_b': (Rb * gg - 2 * gb) / h}


def ratio(b, a, fill):
    """b / a, fill where a <= A_MIN: a pool estimate whose kernel ESS is 1 at every state is zero up to underflow
    (|g|^2 down to 1e-240), and its ratio would only scale that residue."""
    b, a = np.asarray(b, float), np.asarray(a, float)
    return np.divide(b, a, out=np.full_like(b, fill), where=a > A_MIN)


def cell(u, tw):
    """Statistics over the state axis 0 of per-state arrays u (and Tweedie's dL0 tw)."""
    S = u['dL0'].shape[0]
    h1, h2 = slice(0, S // 2), slice(S // 2, S)
    xf = np.empty_like(u['dL0'])
    for fit, ev in ((h1, h2), (h2, h1)):
        c = ratio(u['Bc'][fit].mean(0), u['A'][fit].mean(0), 0.0)
        xf[ev] = c * c * u['A'][ev] - 2 * c * u['Bc'][ev]
    cstar = ratio(u['Bc'].mean(0), u['A'].mean(0), np.nan)
    dT = u['dL0'] - (tw if u['dL0'].ndim == 1 else tw[:, None])
    return {'dL0': u['dL0'].mean(0), 'dL0_se': se(u['dL0']), 'dLT': dT.mean(0), 'dLT_se': se(dT),
            'cstar': cstar, 'cstar_se': ratio(se(u['Bc'] - np.nan_to_num(cstar) * u['A']), u['A'].mean(0), np.nan),
            'xfit': xf.mean(0), 'xfit_se': se(xf),
            'dL0_a': u['dL0_a'].mean(0), 'dL0_b': u['dL0_b'].mean(0),
            'se_heldout': (u['dL0_a'] - u['dL0_b']).std(0, ddof=1) / (2 * np.sqrt(S)),
            'gnorm': np.median(u['gnorm'], 0)}


def load(root, c):
    d = np.load(root / f'gradient_c{c}.npz')
    info = json.loads((root / f'gradient_c{c}.json').read_text())
    return d, info


def fmt(x, d=3):
    if x is None or not np.isfinite(x):
        return '—'
    if x == 0:
        return '0'
    return f'{x:.{d}g}' if abs(x) >= 1e-3 else f'{x:.2e}'


def pm(m, s):
    return f'{fmt(m)} ± {fmt(s, 2)}'


def table(head, rows):
    out = ['| ' + ' | '.join(head) + ' |', '| ' + ' | '.join('---' for _ in head) + ' |']
    out += ['| ' + ' | '.join(str(v) for v in r) + ' |' for r in rows]
    return '\n'.join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    args = ap.parse_args()
    root = Path(args.root)
    an = root / 'analysis'
    figs = an / 'figs'
    figs.mkdir(parents=True, exist_ok=True)
    stats, data, csv_rows = {}, {}, []
    for c in CLASSES:
        if not (root / f'gradient_c{c}.npz').exists():
            continue
        d, info = load(root, c)
        data[c] = info
        B = int(d['heldout'])
        ts = [int(t) for t in d['ts']]
        for ti, t in enumerate(ts):
            Ra, Rb = d['Ra'][ti], d['Rb'][ti]
            D = d['GaGb'][ti] / ((B / 2) ** 2 * d['m_mc'][ti])
            ut = per_state(d['tweedie'][ti], Ra, Rb, B)
            tw = ut['dL0']
            st = {'_D': (-D.mean(), se(D)), '_eta': float(d['doit_eta_active'][ti].mean()),
                  '_meanR': float((Ra + Rb).mean() / B), '_S': len(tw)}
            for k in LABEL:
                base_k = k if k not in POOLED else f'{k}_p'
                u = per_state(d[base_k][ti], Ra, Rb, B)
                s = cell(u, tw)
                if k in POOLED:
                    s = {q: float(np.median(v)) for q, v in s.items()}
                    names = [f'{k}_p{p}' for p in range(u['dL0'].shape[1])]
                    us = [{q: v[:, p] for q, v in u.items()} for p in range(len(names))]
                else:
                    names, us = [k], [u]
                st[k] = s
                for name, uu in zip(names, us):
                    for i in range(len(tw)):
                        csv_rows.append([c, t, i, name, uu['gnorm'][i], uu['A'][i], uu['Bc'][i], uu['dL0'][i],
                                         uu['dL0_a'][i], uu['dL0_b'][i], uu['dL0'][i] - tw[i], d['m_mc'][ti][i], D[i]])
            for i in range(len(tw)):
                csv_rows.append([c, t, i, 'zero', 0, 0, 0, 0, 0, 0, -tw[i], d['m_mc'][ti][i], D[i]])
            stats[(c, t)] = st
    with open(an / 'units.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['class', 't', 'state', 'estimator', 'gnorm', 'A', 'Bc', 'dL0', 'dL0_a', 'dL0_b', 'dL_vs_tweedie',
                    'M_mc', 'D'])
        w.writerows([[v if isinstance(v, (int, str)) else f'{float(v):.6g}' for v in r] for r in csv_rows])
    write_md(an, stats, data)
    figures(stats, data, figs)


def write_md(an, stats, data):
    classes = sorted(data)
    L = ['# 梯度诊断 summary', '']
    ts_of = {c: data[c]['ts'] for c in classes}
    for c in classes:
        info = data[c]
        L.append(f"- 类 {c}：每个（类，$t$）{stats[(c, ts_of[c][0])]['_S']} 个状态，{info['args']['heldout']} 对留出样本；"
                 f"replay 的 Tweedie $\\log\\psi$ 最大差 {fmt(max(info['replay'].values(), default=float('nan')))}"
                 f"（$t$ = {', '.join(map(str, info['replay']))}）；零检验 max $\\lVert\\hat g\\rVert$ = "
                 f"{fmt(max(info['zero_test'].values()))}；用时 {info['seconds'] / 60:.1f} min，"
                 f"{info['passes']} 次 U-Net 前向（不含求导）。")
    L.append('')
    metrics = [('dL0', 'dL0_se', '$L(\\hat g)-L(0)$，均值 ± 标准误'),
               ('dLT', 'dLT_se', '$L(\\hat g)-L(\\text{Tweedie})$，均值 ± 标准误'),
               ('cstar', 'cstar_se', '$c^*=B/A$（全部状态），± 线性化标准误 $\\mathrm{se}(B_i-c^*A_i)/\\bar A$'),
               ('xfit', 'xfit_se', '$\\min_cL-L(0)$，$c^*$ 在一半状态上估计、在另一半上评估，均值 ± 标准误')]
    for c in classes:
        ts = ts_of[c]
        for key, sek, title in metrics:
            L += [f'## 类 {c}：{title}', '']
            rows = []
            if key in ('dL0', 'xfit'):
                rows.append(['oracle $-\\hat D$'] + [pm(*stats[(c, t)]['_D']) for t in ts])
            for k in LABEL:
                if key == 'dLT' and k == 'tweedie':
                    continue
                s = [stats[(c, t)][k] for t in ts]
                rows.append([LABEL[k]] + [pm(x[key], x[sek]) if sek else fmt(x[key]) for x in s])
            if key == 'dLT':
                rows.append(['zero'] + [pm(-stats[(c, t)]['tweedie']['dL0'], stats[(c, t)]['tweedie']['dL0_se'])
                                        for t in ts])
            L += [table(['估计'] + [f'$t={t}$' for t in ts], rows), '']
    L += ['## 损失估计的噪声', '',
          '留出样本两半（各 B/2 对）分别算出的 $L(\\hat g)-L(0)$ 均值；「留出噪声」为 $\\mathrm{sd}(\\Delta_a-\\Delta_b)/(2\\sqrt S)$，'
          '「总标准误」为 64 对时的标准误（含状态间差异）。', '']
    rows = []
    for c in classes:
        for t in ts_of[c]:
            st = stats[(c, t)]
            for k in ('tweedie', 'sfc8', 'sfc32', 'pw8', 'lidar100_avg'):
                s = st[k]
                rows.append([c, t, LABEL[k], fmt(s['dL0_a']), fmt(s['dL0_b']), fmt(s['se_heldout'], 2),
                             fmt(s['dL0_se'], 2)])
    L += [table(['类', '$t$', '估计', '半 a', '半 b', '留出噪声', '总标准误'], rows), '']
    L += ['## 其他读数', '']
    rows = []
    for c in classes:
        for ti, t in enumerate(ts_of[c]):
            st, pt = stats[(c, t)], data[c]['per_t'][ti]
            rows.append([c, t, fmt(pt['sigma']), fmt(pt['abar']), fmt(st['_meanR']), fmt(st['_eta'], 2),
                         fmt(st['tweedie']['gnorm']), fmt(st['sfc32']['gnorm']), fmt(st['pw8']['gnorm']),
                         fmt(st['lidar100']['gnorm']), fmt(st['bc100']['gnorm'])])
    L += [table(['类', '$t$', '$\\sigma_t$', '$\\bar\\alpha_t$', '留出 $R$ 均值', 'DOIT 截断生效比例',
                 '中位 $\\lVert g\\rVert$：Tweedie', 'SF 中心化 32', 'pathwise 8', 'LiDAR 100', 'B–c 100'], rows), '']
    L += ['## 每状态成本', '',
          '无梯度的额外 U-Net 前向（children）、带梯度的 U-Net 前向加反传次数、分类器前向、reward 梯度；'
          'LiDAR 与 B–c 只有 $n$ 个核权重，不调用网络。父节点自身的 U-Net 前向不计。', '']
    rows = [[LABEL.get(k, k)] + list(v) for k, v in COST.items()]
    rows += [[LABEL[k], 0, 0, 0, 0] for k in LABEL if k.startswith(('lidar', 'bc'))]
    L += [table(['估计', 'children 前向', 'U-Net 前向+反传', '分类器前向', 'reward 梯度'], rows), '']
    L += ['实测用时（秒，各 $t$ 合计；children 前向由 SF 与 pathwise 共用，pathwise 列为其求导部分）：', '']
    keys = list(data[classes[0]]['per_t'][0]['seconds'])
    rows = [[c] + [fmt(sum(p['seconds'][k] for p in data[c]['per_t'])) for k in keys] for c in classes]
    L += [table(['类'] + keys, rows), '']
    (an / 'summary.md').write_text('\n'.join(L) + '\n')


def figures(stats, data, figs):
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
    classes = sorted(data)
    for c in classes:
        ts = data[c]['ts']
        fig, ax = plt.subplots(figsize=(8, 5))
        for k in FIG_ESTS:
            col, ls = STYLE[k]
            m = [stats[(c, t)][k]['dL0'] for t in ts]
            s = [stats[(c, t)][k]['dL0_se'] for t in ts]
            ax.errorbar(ts, m, yerr=s, color=col, ls=ls, marker='o', ms=3, capsize=2, lw=1.2, label=LABEL[k])
        ax.plot(ts, [stats[(c, t)]['_D'][0] for t in ts], color='k', ls='--', lw=1, label='oracle $-\\hat D$')
        ax.axhline(0, color=GRAY, lw=0.8)
        ax.set_yscale('symlog', linthresh=max(1e-3, np.median([abs(stats[(c, t)]['_D'][0]) for t in ts]) / 10))
        ax.set_xlim(max(ts) + 1, min(ts) - 1)
        ax.set_xlabel('$t$')
        ax.set_ylabel('$L(\\hat g)-L(0)$ (lower is better)')
        ax.set_title(f'class {c}: paired held-out loss vs no guidance (mean ± s.e. over states)')
        ax.legend(fontsize=7, ncol=2, frameon=False)
        fig.tight_layout()
        fig.savefig(figs / f'dL0_vs_t_c{c}.png', dpi=150)
        plt.close(fig)

    fig, axes = plt.subplots(1, len(classes), figsize=(5.5 * len(classes), 4.2), sharey=True, squeeze=False)
    for ax, c in zip(axes[0], classes):
        ts = data[c]['ts']
        for k in FIG_ESTS:
            col, ls = STYLE[k]
            ax.errorbar(ts, [stats[(c, t)][k]['cstar'] for t in ts], yerr=[stats[(c, t)][k]['cstar_se'] for t in ts],
                        color=col, ls=ls, marker='o', ms=3, capsize=2, lw=1.2, label=LABEL[k])
        ax.axhline(1, color=GRAY, lw=0.8)
        ax.axhline(0, color=GRAY, lw=0.5)
        ax.set_yscale('symlog', linthresh=0.1)
        ax.set_xlim(max(ts) + 1, min(ts) - 1)
        ax.set_xlabel('$t$')
        ax.set_title(f'class {c}')
    axes[0][0].set_ylabel('$c^*=B/A$')
    axes[0][-1].legend(fontsize=7, frameon=False, bbox_to_anchor=(1.02, 1), loc='upper left')
    fig.tight_layout()
    fig.savefig(figs / 'cstar_vs_t.png', dpi=150)
    plt.close(fig)

    bar_ests = [k for k in FIG_ESTS if k != 'tweedie']
    for c in classes:
        ts = data[c]['ts']
        cols = 4
        rows = int(np.ceil(len(ts) / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 3.4 * rows), squeeze=False)
        for ax, t in zip(axes.flat, ts):
            m = np.array([stats[(c, t)][k]['dLT'] for k in bar_ests] + [-stats[(c, t)]['tweedie']['dL0']])
            s = np.array([stats[(c, t)][k]['dLT_se'] for k in bar_ests] + [stats[(c, t)]['tweedie']['dL0_se']])
            y = np.arange(len(m))
            ax.barh(y, m, xerr=s, color=[STYLE[k][0] for k in bar_ests] + [GRAY], alpha=0.75, capsize=2)
            ax.axvline(0, color='k', lw=0.8)
            ax.set_xscale('symlog', linthresh=max(np.median(s), 1e-6))
            ax.set_yticks(y, [LABEL[k] for k in bar_ests] + ['zero'], fontsize=6)
            ax.invert_yaxis()
            ax.set_title(f'$t={t}$', fontsize=9)
        for ax in axes.flat[len(ts):]:
            ax.axis('off')
        fig.suptitle(f'class {c}: $L(\\hat g)-L(\\mathrm{{Tweedie}})$, mean ± s.e. (negative: better than Tweedie)')
        fig.tight_layout()
        fig.savefig(figs / f'vs_tweedie_c{c}.png', dpi=150)
        plt.close(fig)


if __name__ == '__main__':
    main()
