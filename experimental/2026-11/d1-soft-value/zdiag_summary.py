"""Aggregates and Markdown tables of S1-zdiag items 1, 3, 4 from the zdiag_audit.py outputs (one .pt per class and
tilt pool). Every quantity is a quadratic form in the per-query Gram matrix saved there.

Configurations (replicate r; kappa* = 1 / (2 - eta_r), eta_r the frozen mixture-family fit):
  A-b = A_r; k.75 = .75 A_r + .25 Bc_r; k.75-mix = .75 A_r + .25 Bd_r; k*-mix = kappa* A_r + (1 - kappa*) Bd_r;
  bal-mix, label, concat, BAR the union-pool vectors.
L_P terms: l_k = R (||g_k||^2 - 2 <g_k, S>) per query (R ||S||^2 cancels in differences). Unit u = E_q[R ||g_A-b||^2]
of the same replicate; differences are reported in that unit.
Intervals: bootstrap over queries (--n-boot resamples, one index set shared by all replicates and configurations),
2.5% and 97.5% quantiles of the mean over the three replicates; per-replicate point values are listed as well.
Item 1.3: a* = E<g_U, g_V> / E||g_U||^2 on the even queries, E_scale = E||g_V - a* g_U||^2 / E||g_V||^2 and the
aggregate cosine on the odd queries. Item 3: g_ij = .75 A_i + .25 B_j (B = Bd_j or Bc_j),
D_pair = mean_i L(g_ii) - mean_{i != j} L(g_ij), row effect_i = mean_j L(g_ij) - grand mean, column effect likewise.
Item 4: B(v) = E[R <v, S - g_ref>]; v = g_ref / ||g_ref|| reported as B / E[R ||g_ref||]; v_c = e_c / ||e_c||,
e_c = g_c - g_ref, reported as rho_c = B(v_c) / E[R ||e_c||] (1: the chain moments move from g_ref by all of g_c's
deviation along it, 0: none of it).
Usage: python zdiag_summary.py --inputs <all .pt> --json zdiag.json --md tables.md [--n-boot 2000]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

POOL = {'old': '旧', 'new': '新'}
STEPS = ['fwd9', 'traj16', 'traj19', 'traj22']
TRAJ = ['traj16', 'traj19', 'traj22']
UNION = ['balmix', 'label', 'concat', 'bar']
UNAME = {'balmix': 'bal-mix', 'label': 'label', 'concat': 'concat', 'bar': 'BAR'}
CONFIGS = ['κ.75', 'κ.75-mix', 'κ*-mix', 'bal-mix', 'label', 'concat', 'BAR']
PAIRS = [('label', 'κ*-mix'), ('label', 'bal-mix'), ('κ.75-mix', 'bal-mix'), ('κ.75-mix', 'A–b'), ('concat', 'A–b')]
CHAIN = ['A–b', 'κ.75-mix', 'label', 'concat']
REFS = ['ref20k', 'ref40k', 'ref50k', 'ref20kB']


class Block:
    """Gram matrix of one (class, pool, N, step) with coefficient vectors per configuration and replicate."""

    def __init__(self, gram, names, fits, n, reps):
        self.G = gram.numpy()
        self.idx = {k: i for i, k in enumerate(names)}
        self.K = len(names)
        self.n, self.reps, self.fits = n, reps, fits

    def e(self, name):
        v = np.zeros(self.K)
        v[self.idx[name]] = 1.0
        return v

    def cfg(self, name, r):
        e = self.e
        if name == 'A–b':
            return e(f'A_{r}')
        if name == 'κ.75':
            return .75 * e(f'A_{r}') + .25 * e(f'Bc_{r}')
        if name == 'κ.75-mix':
            return .75 * e(f'A_{r}') + .25 * e(f'Bd_{r}')
        if name == 'κ*-mix':
            k = 1 / (2 - self.fits[f'n{self.n}_r{r}']['eta'])
            return k * e(f'A_{r}') + (1 - k) * e(f'Bd_{r}')
        if name == 'B(d)':
            return e(f'Bd_{r}')
        inv = {v: k for k, v in UNAME.items()}
        return e(f'{inv[name]}_{r}')

    def q(self, u, v):
        """per-query u^T G v, [Q]."""
        return np.einsum('i,qij,j->q', u, self.G, v)


def boot_ci(per_rep, idx):
    """per_rep: [reps, Q] per-query values; mean over queries then replicates, with bootstrap quantiles."""
    pr = np.asarray(per_rep)
    point = pr.mean(1)
    bs = pr[:, idx].mean(2).mean(0)
    return {'mean': float(point.mean()), 'lo': float(np.quantile(bs, .025)), 'hi': float(np.quantile(bs, .975)),
            'per_rep': point.tolist()}


def ratio_ci(num, den, idx):
    """sum-ratio E[num] / E[den] per replicate, averaged over replicates, bootstrap over queries."""
    num, den = np.asarray(num), np.asarray(den)
    point = num.mean(1) / den.mean(1)
    bs = (num[:, idx].mean(2) / den[:, idx].mean(2)).mean(0)
    return {'mean': float(point.mean()), 'lo': float(np.quantile(bs, .025)), 'hi': float(np.quantile(bs, .975)),
            'per_rep': point.tolist()}


def merge(parts):
    """One (class, pool) from the zdiag_audit.py files of its size and step subsets. Checks: maxima of the
    deviations, conjunction of the boolean checks, the overlap counts of the file that ran them."""
    d = {k: parts[0][k] for k in ('meta', 'R', 'abar')}
    for k in ('fits', 'gram', 'names', 'union', 'ess', 'ref_ess'):
        d[k] = {}
        for p in parts:
            for kk, v in p[k].items():
                if k == 'ref_ess':
                    d[k].setdefault(kk, {}).update(v)
                else:
                    d[k][kk] = v
    d['checks'] = {}
    for p in parts:
        for k, v in p['checks'].items():
            if k == 'overlap':
                d['checks'][k] = v
            elif isinstance(v, dict):
                dd = d['checks'].setdefault(k, {})
                for kk, x in v.items():
                    dd[kk] = max(dd.get(kk, 0.0), x)
            elif isinstance(v, bool):
                d['checks'][k] = d['checks'].get(k, True) and v
            else:
                d['checks'][k] = max(d['checks'].get(k, 0.0), v)
    return d


def analyse(d, n_boot, rng):
    meta = d['meta']
    R = d['R'].numpy()
    Q = len(R)
    idx = rng.integers(0, Q, (n_boot, Q))
    reps = sorted({int(k.split('_r')[1]) for k in d['fits']})
    sizes = sorted({int(k.split('_')[0][1:]) for k in d['fits']})
    res = {'class': meta['class'], 'pool': meta['pool'], 'Q': Q, 'fits': d['fits'], 'checks': d['checks'],
           'blocks': {}, 'ref_ess': {k: {n: [float(v['ess0'].median()), float(v['ess1'].median())]
                                         for n, v in dd.items()} for k, dd in d['ref_ess'].items()},
           'ess': d['ess']}
    for n in sizes:
        for step in STEPS:
            key = f'n{n}_{step}'
            b = Block(d['gram'][key], d['names'][key], d['fits'], n, reps)
            even, odd = np.arange(b.G.shape[0]) % 2 == 0, np.arange(b.G.shape[0]) % 2 == 1
            out = {'abar': d['abar'][step]}
            # 1.1 share decomposition
            un = {}
            for cfg in UNION:
                rows = [d['union'][f'n{n}_r{r}_{step}'][cfg] for r in reps]
                t0 = np.array([x['tau0'].numpy() for x in rows])
                t1 = np.array([x['tau1'].numpy() for x in rows])
                cr = np.array([(x['cross_norm'] / x['g_norm']).numpy() for x in rows])
                rms_ratio = [float(np.sqrt((x['cross_norm'] ** 2).mean() / (x['g_norm'] ** 2).mean())) for x in rows]
                un[UNAME[cfg]] = {'tau0_med': np.median(t0, 1).tolist(), 'tau1_med': np.median(t1, 1).tolist(),
                                  'tau0_q': np.quantile(t0, [.1, .9], 1).mean(1).tolist(),
                                  'tau1_q': np.quantile(t1, [.1, .9], 1).mean(1).tolist(),
                                  'dtau_med': np.median(t1 - t0, 1).tolist(),
                                  'cross_ratio_med': np.median(cr, 1).tolist(), 'cross_rms_ratio': rms_ratio}
            out['shares'] = un
            # 1.2 norms and angle of A and B(d)
            nr = []
            for r in reps:
                A, Bd = b.cfg('A–b', r), b.cfg('B(d)', r)
                aa, bb, ab = b.q(A, A), b.q(Bd, Bd), b.q(A, Bd)
                nr.append({'rms_A': float(np.sqrt(aa.mean())), 'rms_Bd': float(np.sqrt(bb.mean())),
                           'cos_agg': float(ab.mean() / np.sqrt(aa.mean() * bb.mean())),
                           'cos_med': float(np.median(ab / np.sqrt(aa * bb)))})
            out['AB'] = nr
            # 1.3 scale alignment
            sc = {}
            for V, U in PAIRS:
                rows = []
                for r in reps:
                    u, v = b.cfg(U, r), b.cfg(V, r)
                    uu, vv, uv = b.q(u, u), b.q(v, v), b.q(u, v)
                    a = uv[even].mean() / uu[even].mean()
                    rows.append({'a_star': float(a),
                                 'E_scale': float((vv[odd] - 2 * a * uv[odd] + a * a * uu[odd]).mean() / vv[odd].mean()),
                                 'E_raw': float((vv[odd] - 2 * uv[odd] + uu[odd]).mean() / vv[odd].mean()),
                                 'cos': float(uv[odd].mean() / np.sqrt(uu[odd].mean() * vv[odd].mean()))})
                sc[f'{V} | {U}'] = rows
            out['scale'] = sc
            if step in TRAJ:
                S = b.e('S')
                l = {}
                unit = []
                for name in ['A–b'] + CONFIGS:
                    l[name] = np.array([R * (b.q(b.cfg(name, r), b.cfg(name, r)) - 2 * b.q(b.cfg(name, r), S))
                                        for r in reps])
                unit = np.array([(R * b.q(b.cfg('A–b', r), b.cfg('A–b', r))).mean() for r in reps])
                out['unit'] = unit.tolist()
                # 1.4 L_P differences vs A-b, c = 1 and per-configuration scalar c fitted on the even queries
                lp = {}
                for name in CONFIGS:
                    lp[name] = boot_ci((l[name] - l['A–b']) / unit[:, None], idx)
                    cdiff = []
                    for j, r in enumerate(reps):
                        def best(nm):
                            g = b.cfg(nm, r)
                            aa, bs_ = R * b.q(g, g), R * b.q(g, S)
                            c = bs_[even].mean() / aa[even].mean()
                            return c, (c * c * aa - 2 * c * bs_)[odd].mean()
                        ck, lk = best(name)
                        ca, la = best('A–b')
                        cdiff.append({'c_k': float(ck), 'c_A': float(ca), 'diff': float((lk - la) / unit[j])})
                    lp[name]['best_c'] = cdiff
                out['LP'] = lp
                # 3 cross pairing
                cross = {}
                for bname in ('Bd', 'Bc'):
                    L9 = np.zeros((3, 3, Q))
                    for i in reps:
                        for j in reps:
                            g = .75 * b.e(f'A_{i}') + .25 * b.e(f'{bname}_{j}')
                            L9[i, j] = R * (b.q(g, g) - 2 * b.q(g, S))
                    L9 = L9 / unit.mean()
                    diag = np.array([L9[i, i] for i in reps]).mean(0)
                    off = np.array([L9[i, j] for i in reps for j in reps if i != j]).mean(0)
                    dp = diag - off
                    bs = dp[idx].mean(1)
                    m = L9.mean(2)
                    cross[bname] = {'D_pair': float(dp.mean()), 'lo': float(np.quantile(bs, .025)),
                                    'hi': float(np.quantile(bs, .975)), 'table': m.tolist(),
                                    'row_effect': (m.mean(1) - m.mean()).tolist(),
                                    'col_effect': (m.mean(0) - m.mean()).tolist()}
                out['cross'] = cross
                # 4 chain residual
                ch = {}
                for ref in REFS:
                    gr = b.e(ref)
                    rr, rs = b.q(gr, gr), b.q(gr, S)
                    nrm = np.sqrt(rr)
                    one = ratio_ci(np.array([R * (rs - rr) / nrm]), np.array([R * nrm]), idx)
                    one['B_raw'] = boot_ci(np.array([R * (rs - rr) / nrm]), idx)
                    dirs = {}
                    for name in CHAIN:
                        num, den = [], []
                        for r in reps:
                            ev = b.cfg(name, r) - gr
                            ne = np.sqrt(b.q(ev, ev))
                            num.append(R * (b.q(ev, S) - b.q(ev, gr)) / ne)
                            den.append(R * ne)
                        dirs[name] = ratio_ci(num, den, idx)
                        dirs[name]['dev_rel'] = float(np.mean([np.sqrt(b.q(b.cfg(name, r) - gr, b.cfg(name, r) - gr).mean()
                                                                       / rr.mean()) for r in reps]))
                    ch[ref] = {'ref_dir': one, 'dirs': dirs}
                halves = b.e('ref20k') - b.e('ref20kB')
                ch['halves_rel_rms'] = float(np.sqrt(b.q(halves, halves).mean() / b.q(b.e('ref20k'), b.e('ref20k')).mean()))
                for big in ('ref40k', 'ref50k'):
                    dv = b.e('ref20k') - b.e(big)
                    ch[f'ref20k_vs_{big}_rel_rms'] = float(np.sqrt(b.q(dv, dv).mean() / b.q(b.e(big), b.e(big)).mean()))
                out['chain'] = ch
            res['blocks'][key] = out
    return res


def f(v, nd=2):
    return f'{v:.{nd}f}'


def ci(x, nd=2):
    return f"{f(x['mean'], nd)} [{f(x['lo'], nd)}, {f(x['hi'], nd)}]"


def rng_(v, nd=2):
    return f"{f(min(v), nd)}–{f(max(v), nd)}"


def tables(all_res):
    out = []
    key = lambda r: (r['class'], {'old': 0, 'new': 1}[r['pool']])
    res = sorted(all_res, key=key)
    sizes = sorted({int(k.split('_')[0][1:]) for k in res[0]['blocks']})

    out += ['### 1.1 合并池的份额分解（查询中位数，3 次建池均值；括号内为 3 次建池范围）', '',
            '$\\tau_0,\\tau_1$ 为 tilt 池在 $u$、$uR$ 权重下的份额；跨池项比为 $\\lVert(\\tau_1-\\tau_0)(\\mu_{1,0}-\\mu_{0,0})\\rVert/\\lVert\\widehat g\\rVert$'
            '（逐查询中位数；括号前另列均方根比）。', '',
            '| 类 | 池 | $N$ | 档 | 配置 | $\\tau_0$ | $\\tau_1$ | $\\tau_1-\\tau_0$ | 跨池项比（中位） | 跨池项比（RMS） |',
            '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for r in res:
        for n in sizes:
            for s in STEPS:
                for cfg, v in r['blocks'][f'n{n}_{s}']['shares'].items():
                    out.append(f"| {r['class']} | {POOL[r['pool']]} | {n} | {s} | {cfg} | {f(np.mean(v['tau0_med']))} | "
                               f"{f(np.mean(v['tau1_med']))} | {f(np.mean(v['dtau_med']))} | "
                               f"{f(np.mean(v['cross_ratio_med']))} ({rng_(v['cross_ratio_med'])}) | {f(np.mean(v['cross_rms_ratio']))} |")
    out += ['', '### 1.2 $\\widehat g_{\\rm A}$ 与 $\\widehat g_{\\rm B}(d)$ 的范数与夹角（3 次建池均值）', '',
            '| 类 | 池 | $N$ | 档 | RMS $\\lVert g_A\\rVert$ | RMS $\\lVert g_B(d)\\rVert$ | 比 | cos（聚合） | cos（逐查询中位） |',
            '| --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for r in res:
        for n in sizes:
            for s in STEPS:
                v = r['blocks'][f'n{n}_{s}']['AB']
                m = lambda k: np.mean([x[k] for x in v])
                out.append(f"| {r['class']} | {POOL[r['pool']]} | {n} | {s} | {f(m('rms_A'), 3)} | {f(m('rms_Bd'), 3)} | "
                           f"{f(m('rms_Bd') / m('rms_A'))} | {f(m('cos_agg'))} | {f(m('cos_med'))} |")
    out += ['', '### 1.3 尺度对齐（$V\\approx a^*U$；$a^*$ 在偶数查询上估，$E_{\\rm scale}$、cos 在奇数查询上；3 次建池均值，括号为范围）', '',
            '| 类 | 池 | $N$ | 档 | $V$ \\| $U$ | $a^*$ | $E_{\\rm scale}$ | 未对齐 $E$ | cos |',
            '| --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for r in res:
        for n in sizes:
            for s in STEPS:
                for pair, v in r['blocks'][f'n{n}_{s}']['scale'].items():
                    m = lambda k: [x[k] for x in v]
                    out.append(f"| {r['class']} | {POOL[r['pool']]} | {n} | {s} | {pair} | {f(np.mean(m('a_star')))} ({rng_(m('a_star'))}) | "
                               f"{f(np.mean(m('E_scale')), 3)} ({rng_(m('E_scale'), 3)}) | {f(np.mean(m('E_raw')), 3)} | {f(np.mean(m('cos')), 3)} |")
    out += ['', '### 1.4 $L_P$ 配对差（相对 A–b，单位为同一建池 A–b 的 $\\mathbb E[R\\lVert g\\rVert^2]$；均值 [95% bootstrap]，及各建池值）', '',
            '| 类 | 池 | $N$ | 档 | 配置 | $c=1$ | 各建池 | 各自最优 $c$（奇数查询） |',
            '| --- | --- | --- | --- | --- | --- | --- | --- |']
    for r in res:
        for n in sizes:
            for s in TRAJ:
                for cfg, v in r['blocks'][f'n{n}_{s}']['LP'].items():
                    out.append(f"| {r['class']} | {POOL[r['pool']]} | {n} | {s} | {cfg} | {ci(v)} | "
                               f"{', '.join(f(x) for x in v['per_rep'])} | {f(np.mean([x['diff'] for x in v['best_c']]))} "
                               f"({rng_([x['diff'] for x in v['best_c']])}) |")
    out += ['', '### 3 三套池交叉配对（$D_{\\rm pair}$ 与行、列效应，单位同 1.4，取 3 次建池 A–b 单位的均值）', '',
            '| 类 | 池 | $N$ | 档 | B 项 | $D_{\\rm pair}$ [95%] | 行效应（base $B_i$） | 列效应（tilt $Q_j$） |',
            '| --- | --- | --- | --- | --- | --- | --- | --- |']
    for r in res:
        for n in sizes:
            for s in TRAJ:
                for bn, v in r['blocks'][f'n{n}_{s}']['cross'].items():
                    out.append(f"| {r['class']} | {POOL[r['pool']]} | {n} | {s} | {'B(d)' if bn == 'Bd' else 'B–c'} | "
                               f"{f(v['D_pair'], 3)} [{f(v['lo'], 3)}, {f(v['hi'], 3)}] | "
                               f"{', '.join(f(x, 3) for x in v['row_effect'])} | {', '.join(f(x, 3) for x in v['col_effect'])} |")
    out += ['', '### 4a 参照方向上的真实链残差 $\\mathcal B(\\hat g_{\\rm ref})/\\mathbb E[R\\lVert g_{\\rm ref}\\rVert]$ 与参照核 ESS', '',
            '| 类 | 档 | 参照 | 比值 [95%] | ESS K / KR（中位） | 两半相对差 RMS | 对大参照相对差 RMS |',
            '| --- | --- | --- | --- | --- | --- | --- |']
    seen = set()
    for r in res:
        if r['class'] in seen:
            continue
        seen.add(r['class'])
        blk = r['blocks'][f'n{sizes[-1]}_traj16']
        for s in TRAJ:
            ch = r['blocks'][f'n{sizes[-1]}_{s}']['chain']
            for ref in REFS:
                e = r['ref_ess'][s][ref]
                extra = f"{f(ch['halves_rel_rms'], 3)}" if ref == 'ref20kB' else ''
                big = f"{f(ch['ref20k_vs_' + ref + '_rel_rms'], 3)}" if ref in ('ref40k', 'ref50k') else ''
                out.append(f"| {r['class']} | {s} | {ref} | {ci(ch[ref]['ref_dir'], 3)} | {f(e[0], 1)} / {f(e[1], 1)} | {extra} | {big} |")
        del blk
    out += ['', '### 4b 配置偏差方向上的真实链残差 $\\rho_c=\\mathcal B(v_c)/\\mathbb E[R\\lVert\\hat g_c-g_{\\rm ref}\\rVert]$（参照 ref50k，括号为 ref20k / ref20kB 的均值）', '',
            '| 类 | 池 | $N$ | 档 | ' + ' | '.join(CHAIN) + ' |', '| --- | --- | --- | --- | ' + ' | '.join(['---'] * len(CHAIN)) + ' |']
    for r in res:
        for n in sizes:
            for s in TRAJ:
                ch = r['blocks'][f'n{n}_{s}']['chain']
                cells = [f"{ci(ch['ref50k']['dirs'][c])} ({f(ch['ref20k']['dirs'][c]['mean'])} / {f(ch['ref20kB']['dirs'][c]['mean'])})"
                         for c in CHAIN]
                out.append(f"| {r['class']} | {POOL[r['pool']]} | {n} | {s} | " + ' | '.join(cells) + ' |')
    out += ['', '### 附表：第 26、30、36 步的核 ESS（$N=10^4$，查询中位数，3 次建池均值；K / KR 行）', '',
            '| 类 | 池 | 档 | A–b | B(d) | label | bal-mix | ref50k |', '| --- | --- | --- | --- | --- | --- | --- | --- |']
    for r in res:
        for s in ('traj26', 'traj30', 'traj36'):
            rows = [r['ess'][f'n{sizes[-1]}_r{k}_{s}'] for k in range(3)]
            cell = lambda c: f"{f(np.mean([x[c][0] for x in rows]), 1)} / {f(np.mean([x[c][1] for x in rows]), 1)}"
            e = r['ref_ess'][s]['ref50k']
            out.append(f"| {r['class']} | {POOL[r['pool']]} | {s} | {cell('A')} | {cell('Bd')} | {cell('label')} | {cell('balmix')} | "
                       f"{f(e[0], 1)} / {f(e[1], 1)} |")
    out += ['', '### 附表：主表各档的核 ESS（查询中位数，3 次建池均值；K / KR 行）', '',
            '| 类 | 池 | $N$ | 档 | A–b | B(d) | label | bal-mix | concat | BAR |', '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for r in res:
        for n in sizes:
            for s in STEPS:
                rows = [r['ess'][f'n{n}_r{k}_{s}'] for k in range(3)]
                cell = lambda c: f"{f(np.mean([x[c][0] for x in rows]), 1)} / {f(np.mean([x[c][1] for x in rows]), 1)}"
                out.append(f"| {r['class']} | {POOL[r['pool']]} | {n} | {s} | " + ' | '.join(cell(c) for c in ('A', 'Bd', 'label', 'balmix', 'concat', 'bar')) + ' |')
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--inputs', nargs='+', required=True)
    ap.add_argument('--json', required=True)
    ap.add_argument('--md', required=True)
    ap.add_argument('--n-boot', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    groups = {}
    for p in args.inputs:
        d = torch.load(p, map_location='cpu')
        groups.setdefault((d['meta']['class'], d['meta']['pool']), []).append((p, d))
    res = []
    for (c, pool), parts in sorted(groups.items()):
        res.append(analyse(merge([d for _, d in parts]), args.n_boot, rng))
        res[-1]['meta'] = {'files': [p for p, _ in parts], 'seconds': sum(d['meta']['seconds'] for _, d in parts),
                           'maxrss_gb': max(d['meta']['maxrss_gb'] for _, d in parts)}
        del parts
    Path(args.json).write_text(json.dumps(res, indent=1))
    Path(args.md).write_text('\n'.join(tables(res)) + '\n')


if __name__ == '__main__':
    main()
