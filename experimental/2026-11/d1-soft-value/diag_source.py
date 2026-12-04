"""Zero-NFE diagnostics of the power-family source correction of B–c, CPU only, endpoints and stored queries.

Queries: the test split (odd trajectory index) of traj_s301 shards 0–1, the first 512, at their stored bands
(steps 16, 19, 22, 26, 30, 36); `ess` adds 512 forward-noised endpoints x = sqrt(abar) z + sqrt(1 - abar) eps
of base_s201_shard4 at steps 9 and 39, which the stored bands do not reach (the timestep > 200 guidance window is
steps 0–39), and at step 19 for comparison with the trajectory queries. Forward-noised queries follow the
data-forward marginal, not the sampler's.

ess        For each class, N in {50, 10^3, 10^4}, replicate r and tilt pool (old, new), with eta_hat the power-family
           fit of 20261203-etafit on that pool:
             tilt pool   ESS of R^-eta and of R^(1-eta) over the N tilt endpoints;
             per step    medians over queries of ESS(K), ESS(K R^-eta), ESS(K R^(1-eta)) on the tilt pool, the
                         fraction of queries whose two normalised weight sets K R^-eta, K R^(1-eta) have their
                         largest weight on the same atom, and the fraction where that atom also carries >= 0.9 of
                         both; the same for K, K R on the N-subset base pool (A–b).
residual   Per class, tilt pool and replicate at N = 10^4: a seeded permutation of the 10^4 tilt endpoints gives
           2000 for fitting eta (power family, with the 10^4 base subset), Q_A and Q_B (4000 each). Base
           references P_A = base_s201 shards 0–1, P_B = shards 2–3 (20000 each); shard 4 fixes the bin edges, the
           quantiles of lambda r under weights R^eta_hat (equal mass under the fitted tilt reward marginal). For a
           weighted endpoint measure nu,
               G_x(nu) = c_t [nu(K R Z) / nu(K R) - nu(K Z) / nu(K)].
           mix:  nu = alpha P_j / D + (1 - alpha) Q_j / D, D = alpha + (1 - alpha) R^eta / Z_eta, alpha = 1/2, each
                 source averaged on its own; the substitute replaces Q_j by
                 Q_j^R = sum_b Q_j(R in I_b) P_j( . | R in I_b), i.e. P_j atoms with weight Q_j(b) / #P_j(b).
           B:    nu = Q_j R^-eta (the B term of the current kappa = 0.75 estimator), substitute Q_j^R R^-eta.
           Steps 16 (control) and 19 (main) only. Delta_j(x) = G_x(nu(Q_j)) - G_x(nu(Q_j^R)); S = RMS_x (Delta_A + Delta_B)/2, N_split = RMS_x
           (Delta_A - Delta_B)/2, signal = sqrt((S^2 - N_split^2)_+), unit = RMS_x of the actual gradient G_x(nu(Q_j))
           averaged over j. A replicate passes at a step when the median ESS of the K and K R rows of every measure
           compared is >= 10, S >= 2 N_split and signal >= 0.1 unit, for both 8 and 16 bins; the pair of class and
           pool continues when at least two of the three replicates pass at step 19 (step 16 as the control).
           Null control: the same comparison with Q_A, Q_B replaced by the two halves of the replicate's base pool
           base_s10{1+r} weighted by R^eta_hat, which follow the power family exactly given R; what it measures is
           the within-bin reward difference finite binning leaves, not source shape.
Usage: python diag_source.py {ess|residual} --run <S1-run root> --prev <e2e root> --tiltbest <tiltbest root>
       --eta-fit <eta_fit.json> --out <json> [--threads k]
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

import estimators as est
from e2e_plan import CLASSES, REPS
from eta_fit import fit_pow
from generate import subset_index
from image_models import tfg_timesteps

SIZES = [50, 1000, 10000]
N_QUERY = 512
FWD_STEPS = [9, 19, 39]
BINS = [8, 16]
N_FIT, N_HALF = 2000, 4000
ALPHA = 0.5
ESS_MIN, SIGNAL_MIN = 10.0, 0.1
RES_STEPS = (16, 19)


def abar_of_step(i, steps=50):
    abar = np.cumprod(1 - np.linspace(1e-4, 0.02, 1000))
    return float(abar[tfg_timesteps(1000, steps)[i]])


def load(path, c=None):
    d = torch.load(path, map_location='cpu')
    z = d['z'].flatten(1).double()
    return z, (d['logp'][:, c].double() if c is not None else d['logp'].double())


def queries(run):
    """{step: (abar, x [512, d] float64)} from the trajectory test split, plus forward-noised steps."""
    xs, meta = [], None
    for k in range(2):
        t = torch.load(f'{run}/l2/traj_s301_shard{k}.pt', map_location='cpu')
        meta = t['meta']
        xs.append(t['X'])
        del t
    X = torch.cat(xs)[1::2][:N_QUERY]
    q = {i: (a, X[:, j].flatten(1).double()) for j, (i, a) in enumerate(zip(meta['bands'], meta['abar']))}
    return q


def fwd_queries(run):
    z, _ = load(f'{run}/l2/base_s201_shard4.pt')
    z = z[:N_QUERY]
    g = torch.Generator().manual_seed(9001)
    out = {}
    for i in FWD_STEPS:
        a = abar_of_step(i)
        out[i] = (a, math.sqrt(a) * z + math.sqrt(1 - a) * torch.randn(z.shape, generator=g, dtype=torch.float64))
    return out


def ess_vec(logw):
    """Kish ESS of the weights exp(logw) along the last axis."""
    return torch.exp(2 * torch.logsumexp(logw, -1) - torch.logsumexp(2 * logw, -1))


def weight_rows(lk, lr, priors):
    """For each prior p: ESS of K e^p and of K e^(p + lr) per query, same-argmax fraction and fraction with both
    maxima >= 0.9 on the same atom."""
    out = {}
    for name, p in priors.items():
        l0, l1 = lk + p, lk + p + lr
        w0, w1 = torch.softmax(l0, -1), torch.softmax(l1, -1)
        m0, i0 = w0.max(-1)
        m1, i1 = w1.max(-1)
        same = i0 == i1
        out[name] = {'ess0_med': float(ess_vec(l0).median()), 'ess1_med': float(ess_vec(l1).median()),
                     'same_atom': float(same.double().mean()),
                     'same_atom_09': float((same & (m0 >= 0.9) & (m1 >= 0.9)).double().mean())}
    return out


def run_ess(args, eta_fit):
    qs = {'traj': queries(args.run), 'fwd': fwd_queries(args.run)}
    tilt_dir = {'old': f'{args.prev}/tilt', 'new': f'{args.tiltbest}/tilt'}
    res = {}
    for c in CLASSES:
        for r in REPS:
            zb_all, lb_all = load(f'{args.run}/l2/base_s{101 + r}_shard0.pt', c)
            for n in SIZES:
                idx = subset_index(zb_all.shape[0], n, 500 + r)
                zb, lb = zb_all[idx], lb_all[idx]
                tilt = {p: load(f'{tilt_dir[p]}/lidar_c{c}_s{401 + r}_shard{n}.pt', c) for p in tilt_dir}
                eta = {p: eta_fit[f'c{c}_n{n}_r{r}_{p}']['pow']['eta'] for p in tilt_dir}
                base_rows = {}
                pool_rows = {p: {} for p in tilt_dir}
                for src, qd in qs.items():
                    for i, (a, x) in qd.items():
                        key = f'{src}{i}'
                        base_rows[key] = {'abar': a, **weight_rows(est.kernel_logits(x, zb, a), lb,
                                                                   {'ab': torch.zeros_like(lb)})['ab']}
                        for p, (zt, lt) in tilt.items():
                            lk = est.kernel_logits(x, zt, a)
                            pool_rows[p][key] = {'abar': a, **weight_rows(lk, lt, {'k': torch.zeros_like(lt),
                                                                                   'src': -eta[p] * lt})}
                for p, (zt, lt) in tilt.items():
                    k = f'c{c}_n{n}_r{r}_{p}'
                    res[k] = {'class': c, 'pool_n': n, 'rep': r, 'pool': p, 'eta': eta[p],
                              'tilt_ess_src': float(ess_vec(-eta[p] * lt)),
                              'tilt_ess_src_star': float(ess_vec((1 - eta[p]) * lt)),
                              'steps': pool_rows[p], 'base_steps': base_rows}
                    s19 = pool_rows[p]['traj19']
                    print(f"{k}: eta {eta[p]:.3f} ESS(R^-eta) {res[k]['tilt_ess_src']:.0f} | step19 ESS K "
                          f"{s19['k']['ess0_med']:.1f} KR^-eta {s19['src']['ess0_med']:.1f} KR^(1-eta) "
                          f"{s19['src']['ess1_med']:.1f} same {s19['src']['same_atom']:.2f} | A–b K "
                          f"{base_rows['traj19']['ess0_med']:.1f} KR {base_rows['traj19']['ess1_med']:.1f}", flush=True)
    return res


def bin_index(lr, edges):
    return torch.bucketize(lr, edges)


def substitute_logw(lr_q, lw_q, lr_p, edges, nb):
    """Log weights on the P atoms of Q^R = sum_b Q(b) P(. | b), Q(b) the mass of the normalised log weights lw_q:
    Q(b) / #P(b). Q mass in a bin without P atoms is dropped and reported. Also the per-bin counts and the
    Q-weighted minus P mean of lambda r per bin (the within-bin reward difference that binning leaves)."""
    bq, bp = bin_index(lr_q, edges), bin_index(lr_p, edges)
    wq = torch.exp(lw_q)
    mass = torch.zeros(nb, dtype=torch.float64).index_add_(0, bq, wq)
    cnt = torch.bincount(bp, minlength=nb).double()
    lost = float(mass[cnt == 0].sum())
    mq = torch.zeros(nb, dtype=torch.float64).index_add_(0, bq, wq * lr_q) / mass.clamp(min=1e-300)
    mp = torch.zeros(nb, dtype=torch.float64).index_add_(0, bp, lr_p) / cnt.clamp(min=1)
    info = {'q_mass': mass.tolist(), 'count_q': torch.bincount(bq, minlength=nb).tolist(), 'count_p': cnt.tolist(),
            'mean_lr_q_minus_p': (mq - mp).tolist()}
    return torch.log(mass[bp] / cnt[bp]), lost, info


def rms(v):
    return float(torch.sqrt((v * v).sum(-1).mean()))


def compare(Q, P, qs, edges, eta, log_d, tag):
    """Delta of both variants for the halves Q[j] = (z, log R, log weight) against the substitutes built on P[j].

    Each measure is (atom set, log atom weights) with atom set P, Q or PQ (P rows first); the kernel logits of an
    atom set are computed once per query batch. The substitute of the mixture keeps the base half and its
    Q^R half on the same P atoms, so their weights add. Kernel logits and gradients in float32."""
    out = {'bins': {}, 'steps': {}}
    meas = {}
    for j in 'AB':
        zp, lp = P[j]
        zq, lq, wq = Q[j]
        lwq = torch.log_softmax(wq, 0)
        base_w = math.log(ALPHA / len(lp)) + log_d(lp)
        m = {'P': ('P', torch.zeros_like(lp)),
             'mix': ('PQ', torch.cat([base_w, math.log(1 - ALPHA) + lwq + log_d(lq)])),
             'B': ('Q', lwq - eta * lq)}
        for nb in BINS:
            lw, lost, info = substitute_logw(lq, lwq, lp, edges[nb], nb)
            out['bins'][f'{j}{nb}'] = {**info, 'q_mass_lost': lost}
            m[f'mixR{nb}'] = ('P', torch.logaddexp(base_w, math.log(1 - ALPHA) + lw + log_d(lp)))
            m[f'BR{nb}'] = ('P', lw - eta * lp)
        meas[j] = m
    for i, (a, x) in qs.items():
        x = x.float()
        g, e0, e1 = {}, {}, {}
        for j in 'AB':
            zp, lp = P[j]
            zq, lq, _ = Q[j]
            zp32, zq32 = zp.float(), zq.float()
            L = {'P': est.kernel_logits(x, zp32, a), 'Q': est.kernel_logits(x, zq32, a)}
            L['PQ'] = torch.cat([L['P'], L['Q']], 1)
            LR = {'P': lp, 'Q': lq, 'PQ': torch.cat([lp, lq])}
            for k, (aset, logw) in meas[j].items():
                lk = L[aset] + logw.float()
                l1 = lk + LR[aset].float()
                dw = torch.softmax(l1, -1) - torch.softmax(lk, -1)
                gk = dw[:, :len(lp)] @ zp32 + dw[:, len(lp):] @ zq32 if aset == 'PQ' else dw @ (zp32 if aset == 'P' else zq32)
                key = (j, k)
                g[key], e0[key], e1[key] = (est.c_t(a) * gk).double(), ess_vec(lk.double()), ess_vec(l1.double())
            del L
        st = {'abar': a, 'ess_med': {f'{k[0]}_{k[1]}': [float(e0[k].median()), float(e1[k].median())] for k in g}}
        for var in ('mix', 'B'):
            unit = 0.5 * (rms(g[('A', var)]) + rms(g[('B', var)]))
            st[var] = {'unit': unit, 'total_vs_P': [rms(g[(j, var)] - g[(j, 'P')]) / unit for j in 'AB']}
            for nb in BINS:
                dA = g[('A', var)] - g[('A', f'{var}R{nb}')]
                dB = g[('B', var)] - g[('B', f'{var}R{nb}')]
                S, Ns = rms(0.5 * (dA + dB)), rms(0.5 * (dA - dB))
                sig = math.sqrt(max(S * S - Ns * Ns, 0.0))
                ess_min = min(min(st['ess_med'][f'{j}_{k}']) for j in 'AB' for k in (var, f'{var}R{nb}', 'P'))
                cos = float((dA * dB).sum(-1).mean() / torch.sqrt((dA * dA).sum(-1).mean() * (dB * dB).sum(-1).mean()))
                st[var][f'bins{nb}'] = {'S': S, 'N_split': Ns, 'signal': sig, 'S_over_N': S / Ns if Ns > 0 else math.inf,
                                        'signal_over_unit': sig / unit, 'rms_A_over_unit': rms(dA) / unit,
                                        'rms_B_over_unit': rms(dB) / unit, 'cos_AB': cos, 'ess_min_med': ess_min,
                                        'pass': bool(ess_min >= ESS_MIN and S >= 2 * Ns and sig >= SIGNAL_MIN * unit)}
        out['steps'][str(i)] = st
        if i in (16, 19):
            m, b = st['mix'], st['B']
            print(f"{tag} step {i}: eta {eta:.3f} | mix S/N {m['bins8']['S_over_N']:.2f}/{m['bins16']['S_over_N']:.2f} "
                  f"signal/unit {m['bins8']['signal_over_unit']:.3f}/{m['bins16']['signal_over_unit']:.3f} essmin "
                  f"{m['bins8']['ess_min_med']:.1f} | B S/N {b['bins8']['S_over_N']:.2f}/{b['bins16']['S_over_N']:.2f} "
                  f"signal/unit {b['bins8']['signal_over_unit']:.3f}/{b['bins16']['signal_over_unit']:.3f} essmin "
                  f"{b['bins8']['ess_min_med']:.1f}", flush=True)
    return out


def run_residual(args, eta_fit):
    qs = {i: v for i, v in queries(args.run).items() if i in RES_STEPS}
    tilt_dir = {'old': f'{args.prev}/tilt', 'new': f'{args.tiltbest}/tilt'}
    pairs = [(c, p) for c in CLASSES for p in ('new', 'old')]
    if args.only:
        pairs = [tuple([int(s.split('_')[0][1:]), s.split('_')[1]]) for s in args.only.split(',')]
    res = {}
    for c in sorted({c for c, _ in pairs}):
        P = {}
        for j, shards in (('A', (0, 1)), ('B', (2, 3))):
            parts = [load(f'{args.run}/l2/base_s201_shard{k}.pt', c) for k in shards]
            P[j] = (torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts]))
        _, l_edge = load(f'{args.run}/l2/base_s201_shard4.pt', c)
        for pool in [p for cc, p in pairs if cc == c]:
            for r in REPS:
                zb_all, lb_all = load(f'{args.run}/l2/base_s{101 + r}_shard0.pt', c)
                lb = lb_all[subset_index(zb_all.shape[0], 10000, 500 + r)]
                zt, lt = load(f'{tilt_dir[pool]}/lidar_c{c}_s{401 + r}_shard10000.pt', c)
                perm = torch.randperm(zt.shape[0], generator=torch.Generator().manual_seed(700 + r))
                i_fit, i_a, i_b = perm[:N_FIT], perm[N_FIT:N_FIT + N_HALF], perm[N_FIT + N_HALF:N_FIT + 2 * N_HALF]
                lr_fit = torch.cat([lb, lt[i_fit]]).numpy()
                y = np.r_[np.zeros(len(lb)), np.ones(N_FIT)]
                a_fit = len(lb) / len(lr_fit)
                fit = fit_pow(lr_fit, y, math.log((1 - a_fit) / a_fit))
                eta, log_z = fit['eta'], fit['log_z']
                log_d = lambda lr: -torch.logaddexp(torch.full_like(lr, math.log(ALPHA)),
                                                    math.log1p(-ALPHA) + eta * lr - log_z)   # log 1 / D
                key = f'c{c}_{pool}_r{r}'
                out = {'class': c, 'pool': pool, 'rep': r, 'eta_frozen': eta, 'log_z_frozen': log_z,
                       'se_eta_frozen': fit['se_eta'], 'eta_full': eta_fit[f'c{c}_n10000_r{r}_{pool}']['pow']['eta']}
                # bin edges: interior quantiles of lambda r over shard 4 under weights R^eta
                o = torch.argsort(l_edge)
                cw = torch.cumsum(torch.softmax(eta * l_edge[o], 0), 0)
                edges = {nb: l_edge[o][torch.searchsorted(cw, torch.arange(1, nb, dtype=torch.float64) / nb)]
                         for nb in BINS}
                sources = {'tilt': {'A': (zt[i_a], lt[i_a], torch.zeros(N_HALF, dtype=torch.float64)),
                                    'B': (zt[i_b], lt[i_b], torch.zeros(N_HALF, dtype=torch.float64))}}
                # null control: base endpoints weighted by R^eta are exactly power-family given R, so any
                # reproducible Delta there is the within-bin reward leak of finite binning
                h = zb_all.shape[0] // 2
                sources['null'] = {'A': (zb_all[:h], lb_all[:h], eta * lb_all[:h]),
                                   'B': (zb_all[h:], lb_all[h:], eta * lb_all[h:])}
                for src, Q in sources.items():
                    out[src] = compare(Q, P, qs, edges, eta, log_d, f'{key} {src}')
                res[key] = out
    verdict = {}
    for c, pool in pairs:
        for var in ('mix', 'B'):
            for i in (16, 19):
                null = [all(res[f'c{c}_{pool}_r{r}']['null']['steps'][str(i)][var][f'bins{nb}']['pass'] for nb in BINS) for r in REPS]
                passes = [all(res[f'c{c}_{pool}_r{r}']['tilt']['steps'][str(i)][var][f'bins{nb}']['pass'] for nb in BINS) for r in REPS]
                verdict[f'c{c}_{pool}_{var}_step{i}'] = {'per_rep': passes, 'continue': sum(passes) >= 2, 'null_per_rep': null}
    print(json.dumps(verdict))
    return {'verdict': verdict, **res}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('part', choices=['ess', 'residual'])
    ap.add_argument('--run', required=True)
    ap.add_argument('--prev', required=True)
    ap.add_argument('--tiltbest', required=True)
    ap.add_argument('--eta-fit', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--only', default=None, help='residual: comma list like c1_new')
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    t0 = time.time()
    eta_fit = json.loads(Path(args.eta_fit).read_text())
    res = run_ess(args, eta_fit) if args.part == 'ess' else run_residual(args, eta_fit)
    res = {'meta': {'args': vars(args), 'seconds': time.time() - t0}, **res}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1))
    print(f'saved {args.out} in {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
