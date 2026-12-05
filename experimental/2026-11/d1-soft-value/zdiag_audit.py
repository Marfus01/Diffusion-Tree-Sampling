"""Zero-NFE diagnostics S1-zdiag, items 1, 3 and 4 (fixed-query audit, cross pairing of the three pool sets, chain
residual against a large base reference). CPU only, existing pools, stored trajectories and the frozen etafit fits.

One process handles one (class, tilt pool) and a subset of pool sizes and steps (--sizes, --steps) and writes
per-query raw numbers; zdiag_summary.py merges the files of a (class, pool) and aggregates them. The login node of
n46 terminates python processes after a few minutes, so a full (class, pool) is split into processes of about two
minutes each.

Queries: the test split (odd trajectory index) of traj_s301 shards 0-1, the first --n-query (512, as in
diag_source.py), at the stored steps 16, 19, 22, with their transition score S = S_X(Y) and R = R(Z_0); plus the
forward-noised endpoints of base_s201_shard4 at step 9 (diag_source.fwd_queries, no S). Steps 26, 30, 36 enter only
the kernel-ESS appendix (N = 10^4 and the references).

Pools per (N, replicate r): base subset B_r = subset_index(10^4, N, 500 + r) of base_s{101 + r}_shard0 and tilt pool
Q_r = lidar_c{c}_s{401 + r}_shard{N} (old: e2e run, A-b at s = 1; new: tilt-best run). Source parameters are the
etafit fits of key c{c}_n{N}_r{r}_{pool}, frozen: mixture family (eta, zeta = log Z), d = 1 - eta + eta R / Z.

Single-pool gradients (estimators.same_pool on that pool's kernel logits):
  A    A-b on B_r;   Bc   B-c on Q_r (weights K / R, K);   Bd   B term reweighted by the mixture family (K / d, K R / d),
  the B term of estimators.kappa_mix(family='mixture'), i.e. of S1-bcmix.
Union-pool gradients over B_r + Q_r with atom weights u (base rows first):
  balmix  u = K / (alpha + (1 - alpha) d), alpha = 1/2 (estimators.mixture_log_prior, the S1-etafit union pool)
  label   u = K on base atoms, psi K on tilt atoms, psi = (1 - eta) / d (label_log_prior)
  concat  u = K;   bar  u = K / (alpha + (1 - alpha) R / Z_BAR) (estimators.balance_log_prior with the BAR log Z)
For each union configuration the share decomposition of the spec: U_l = sum_base u R^l, V_l = sum_tilt u R^l,
tau_l = V_l / (U_l + V_l), mu_{i,l} the u R^l-weighted mean of z over pool i, and
  g = c_t [(1 - tau_1)(mu_01 - mu_00) + tau_1 (mu_11 - mu_10) + (tau_1 - tau_0)(mu_10 - mu_00)];
stored per query: tau_0, tau_1, ||cross term||, ||g||, and the K / K R-row ESS.
Constant-kappa averages (kappa A + (1 - kappa) Bc or Bd) are linear in these vectors and are formed in the summary.

References for item 4: g_ref = A-b on base_s201 shards 0-1 (2 x 10^4, ref20k), 0-3 (ref40k), 0-4 (ref50k, every base
endpoint outside the B_r) and shards 2-3 (ref20kB, the other half of ref40k); kernel logits once over shards 0-4.

Per (N, step) the Gram matrix over queries of [A_r, Bc_r, Bd_r, balmix_r, label_r, concat_r, bar_r (r = 0, 1, 2),
S, ref20k, ref40k, ref50k, ref20kB] (fwd step: the 21 configuration vectors only) is saved in float64; every
squared norm, inner product, L_P term R (||g||^2 - 2 <g, S>), scale fit and chain residual
R <v, S - g_ref> of the summary is a quadratic form in it.

Checks on the first --n-check queries of every (N, r, step), max deviations stored under 'checks':
  decomposition vs the moment form of g (an algebraic identity on the same sums), and the moment form vs
  estimators.same_pool on the union (relative to ||g|| and to c_t ||zbar||: the two posterior means cancel where
  both weight sets sit on one atom); label at eta = 0 vs concat (bitwise), at eta = 1 vs A-b, at eta = 1 - e for
  e = 1e-3 ... 1e-12 vs A-b; 0.75 A + 0.25 Bd vs estimators.kappa_mix(family='mixture') in float64 and in float32
  (the dtype of S1-bcmix); the kernel logits here come from one product over the union, sliced, so float64 agrees
  to rounding, not bit for bit. Overlap of the reference set
  with every B_r and with the trajectory endpoints (whose z is not stored: matched on the 10-class log p row), and
  among the three B_r at each N.
Usage: python zdiag_audit.py --class 1 --pool new --run <S1-run root> --prev <e2e root> --tiltbest <tiltbest root>
       --eta-fit <eta_fit.json> --out <pt> [--n-query 512] [--sizes 50,1000,10000] [--reps 0,1,2]
"""
import argparse
import json
import math
import resource
import time
from pathlib import Path

import torch

import estimators as est
from diag_source import ess_vec, fwd_queries, load
from e2e_plan import REPS
from generate import subset_index

SIZES = [50, 1000, 10000]
MAIN_STEPS = (16, 19, 22)
ESS_STEPS = (26, 30, 36)
FWD_STEP = 9
ALPHA = 0.5
UNION = ('balmix', 'label', 'concat', 'bar')
SINGLE = ('A', 'Bc', 'Bd')
REFS = {'ref20k': (0, 20000), 'ref40k': (0, 40000), 'ref50k': (0, 50000), 'ref20kB': (20000, 40000)}


def traj_queries(run, n_query, c):
    """{step: (abar, X [Q, d], S [Q, d])} and R [Q] for the test split of traj_s301 shards 0-1, float64."""
    X, S, LP, meta = [], [], [], None
    for k in range(2):
        t = torch.load(f'{run}/l2/traj_s301_shard{k}.pt', map_location='cpu')
        meta = t['meta']
        X.append(t['X'][1::2])
        S.append(t['S'][1::2])
        LP.append(t['logp'][1::2])
        del t
    X, S, LP = (torch.cat(v)[:n_query] for v in (X, S, LP))
    q = {i: (a, X[:, j].flatten(1).double(), S[:, j].flatten(1).double())
         for j, (i, a) in enumerate(zip(meta['bands'], meta['abar']))}
    return q, torch.exp(LP[:, c].double()), LP.double()


def label_log_prior(lr_tilt, n_base, eta, log_z):
    """log u / K over the union: 0 on base atoms, log psi = log(1 - eta) - log d on tilt atoms. eta = 0 gives exact
    zeros (the concatenated pool), eta = 1 gives -inf on the tilt atoms (A-b on the base atoms)."""
    if eta == 1:
        tilt = torch.full_like(lr_tilt, -math.inf)
    else:
        tilt = math.log1p(-eta) + est.mixture_log_prior(lr_tilt, 0.0, eta, log_z)
    return torch.cat([torch.zeros(n_base, dtype=lr_tilt.dtype), tilt])


def union_moments(L, lp, lr, z, nb):
    """Per query and l in {0, 1}: (U_l, V_l, sum_base u R^l z, sum_tilt u R^l z, ESS of the l-row) with u = exp(L + lp)
    scaled by a common per-query constant per l."""
    out = []
    for l in (0, 1):
        a = L + lp + (lr if l else 0.0)
        a = a - a.max(-1, keepdim=True).values
        w = torch.exp(a)
        wb, wt = w[:, :nb], w[:, nb:]
        out.append((wb.sum(-1), wt.sum(-1), wb @ z[:nb], wt @ z[nb:], w.sum(-1) ** 2 / (w * w).sum(-1)))
    return out


def decompose(mom, ct):
    """(g, share decomposition of g, tau_0, tau_1, cross term) from union_moments."""
    (U0, V0, Sb0, St0, _), (U1, V1, Sb1, St1, _) = mom
    mu00, mu10, mu01, mu11 = Sb0 / U0[:, None], St0 / V0[:, None], Sb1 / U1[:, None], St1 / V1[:, None]
    tau0, tau1 = V0 / (U0 + V0), V1 / (U1 + V1)
    g = ct * ((Sb1 + St1) / (U1 + V1)[:, None] - (Sb0 + St0) / (U0 + V0)[:, None])
    cross = ct * (tau1 - tau0)[:, None] * (mu10 - mu00)
    dec = ct * ((1 - tau1)[:, None] * (mu01 - mu00) + tau1[:, None] * (mu11 - mu10)) + cross
    return g, dec, tau0, tau1, cross


def rel(a, b):
    """max over queries of ||a - b|| / ||b||."""
    return float(((a - b).norm(dim=-1) / b.norm(dim=-1).clamp_min(1e-300)).max())


def row_keys(lp):
    return {tuple(r) for r in lp.tolist()}


def overlap_checks(run, c_traj_lp, sizes, reps):
    """Overlap of the reference set (base_s201 shards 0-4) with each B_r and with the trajectory endpoints, matched on
    the full 10-class log p row (rows that match are compared on z when both are stored), and among the B_r."""
    ref = [torch.load(f'{run}/l2/base_s201_shard{k}.pt', map_location='cpu') for k in range(5)]
    ref_lp = torch.cat([d['logp'] for d in ref])
    ref_z = torch.cat([d['z'].flatten(1) for d in ref])
    ref_keys = {tuple(r): i for i, r in enumerate(ref_lp.tolist())}
    out = {'traj_vs_ref_logp_rows': len(row_keys(c_traj_lp.float()) & set(ref_keys))}
    base = {r: torch.load(f'{run}/l2/base_s{101 + r}_shard0.pt', map_location='cpu') for r in reps}
    for n in sizes:
        idx = {r: subset_index(base[r]['logp'].shape[0], n, 500 + r) for r in reps}
        keys = {r: [tuple(v) for v in base[r]['logp'][idx[r]].tolist()] for r in reps}
        for r in reps:
            hits = [k for k in keys[r] if k in ref_keys]
            same_z = sum(bool(torch.equal(base[r]['z'][idx[r]][keys[r].index(k)].flatten(), ref_z[ref_keys[k]]))
                         for k in hits)
            out[f'B{r}_n{n}_vs_ref'] = {'logp_rows': len(hits), 'same_z': same_z}
            out[f'B{r}_n{n}_vs_traj_logp_rows'] = len(set(keys[r]) & row_keys(c_traj_lp.float()))
        out[f'n{n}_between_B'] = {f'{i}{j}': len(set(keys[i]) & set(keys[j])) for i in reps for j in reps if i < j}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--class', dest='c', type=int, required=True)
    ap.add_argument('--pool', choices=['old', 'new'], required=True)
    ap.add_argument('--run', required=True)
    ap.add_argument('--prev', required=True)
    ap.add_argument('--tiltbest', required=True)
    ap.add_argument('--eta-fit', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--n-query', type=int, default=512)
    ap.add_argument('--n-check', type=int, default=64)
    ap.add_argument('--sizes', default=','.join(map(str, SIZES)))
    ap.add_argument('--reps', default=','.join(map(str, REPS)))
    ap.add_argument('--steps', default='fwd9,traj16,traj19,traj22,traj26,traj30,traj36',
                    help='query steps of this process; the ESS-only steps 26, 30, 36 run at N = 10^4 only')
    ap.add_argument('--skip-overlap', action='store_true')
    args = ap.parse_args()
    torch.set_num_threads(1)
    t0 = time.time()
    c, pool = args.c, args.pool
    sizes = [int(v) for v in args.sizes.split(',')]
    reps = [int(v) for v in args.reps.split(',')]
    fits = json.loads(Path(args.eta_fit).read_text())
    tilt_dir = (args.prev if pool == 'old' else args.tiltbest) + '/tilt'

    tq, R, traj_lp = traj_queries(args.run, args.n_query, c)
    a9, x9 = fwd_queries(args.run)[FWD_STEP]
    queries = {f'traj{i}': tq[i] for i in MAIN_STEPS + ESS_STEPS}
    queries[f'fwd{FWD_STEP}'] = (a9, x9[:args.n_query], None)
    steps = args.steps.split(',')
    main_keys = [k for k in [f'fwd{FWD_STEP}'] + [f'traj{i}' for i in MAIN_STEPS] if k in steps]
    ess_keys = [f'traj{i}' for i in ESS_STEPS if f'traj{i}' in steps]

    parts = [load(f'{args.run}/l2/base_s201_shard{k}.pt', c) for k in range(5)]
    z_ref, lr_ref = torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])
    del parts
    ref = {}
    for key in [k for k in main_keys + ess_keys if k.startswith('traj')]:
        a, x, _ = queries[key]
        L = est.kernel_logits(x, z_ref, a)
        ref[key] = {}
        for name, (lo, hi) in REFS.items():
            if key in [f'traj{i}' for i in ESS_STEPS]:
                g = None
                e0, e1 = ess_vec(L[:, lo:hi]), ess_vec(L[:, lo:hi] + lr_ref[lo:hi])
            else:
                g, w, ws = est.same_pool(L[:, lo:hi], lr_ref[lo:hi], z_ref[lo:hi], a)
                e0, e1 = est.ess(w), est.ess(ws)
            ref[key][name] = {'g': g, 'ess0': e0, 'ess1': e1}
        del L
        print(f'ref {key} done {time.time() - t0:.0f} s', flush=True)
    del z_ref

    out = {'meta': {'args': vars(args), 'class': c, 'pool': pool, 'n_query': args.n_query},
           'R': R, 'abar': {k: queries[k][0] for k in queries},
           'ref_ess': {k: {n: {'ess0': v['ess0'], 'ess1': v['ess1']} for n, v in d.items()} for k, d in ref.items()},
           'fits': {}, 'gram': {}, 'names': {}, 'union': {}, 'ess': {}, 'checks': {}}
    base_all = {r: load(f'{args.run}/l2/base_s{101 + r}_shard0.pt', c) for r in reps}
    for n in sizes:
        pools = {}
        for r in reps:
            zb_all, lb_all = base_all[r]
            idx = subset_index(zb_all.shape[0], n, 500 + r)
            zt, lt = load(f'{tilt_dir}/lidar_c{c}_s{401 + r}_shard{n}.pt', c)
            f = fits[f'c{c}_n{n}_r{r}_{pool}']['mix']
            eta, log_z = f['eta'], f['log_z']
            lr = torch.cat([lb_all[idx], lt])
            z = torch.cat([zb_all[idx], zt])
            bar_log_z = est.bar_log_z(lb_all[idx], lt)
            priors = {'balmix': est.mixture_log_prior(lr, ALPHA, eta, log_z),
                      'label': label_log_prior(lt, n, eta, log_z),
                      'concat': torch.zeros_like(lr),
                      'bar': est.balance_log_prior(lr, ALPHA, bar_log_z)}
            pools[r] = {'z': z, 'lr': lr, 'eta': eta, 'log_z': log_z, 'priors': priors,
                        'bd_prior': est.mixture_log_prior(lt, 0.0, eta, log_z)}
            out['fits'][f'n{n}_r{r}'] = {'eta': eta, 'log_z': log_z, 'bar_log_z': bar_log_z}
        for key in main_keys + (ess_keys if n == SIZES[-1] else []):
            a, x, s = queries[key]
            ct = est.c_t(a)
            vec, names = [], []
            per_rep = {}
            for r in reps:
                P = pools[r]
                z, lr = P['z'], P['lr']
                L = est.kernel_logits(x, z, a)
                Lb, Lt = L[:, :n], L[:, n:]
                if key in [f'traj{i}' for i in ESS_STEPS]:
                    e = {'A': (ess_vec(Lb), ess_vec(Lb + lr[:n])),
                         'Bd': (ess_vec(Lt + P['bd_prior']), ess_vec(Lt + P['bd_prior'] + lr[n:]))}
                    for cfg in ('balmix', 'label'):
                        e[cfg] = (ess_vec(L + P['priors'][cfg]), ess_vec(L + P['priors'][cfg] + lr))
                    out['ess'][f'n{n}_r{r}_{key}'] = {k: (float(v[0].median()), float(v[1].median())) for k, v in e.items()}
                    continue
                g = {}
                g['A'], w, ws = est.same_pool(Lb, lr[:n], z[:n], a)
                ess = {'A': (est.ess(w), est.ess(ws))}
                g['Bc'] = est.same_pool(Lt - lr[n:], lr[n:], z[n:], a)[0]
                g['Bd'], w, ws = est.same_pool(Lt + P['bd_prior'], lr[n:], z[n:], a)
                ess['Bd'] = (est.ess(w), est.ess(ws))
                un = {}
                for cfg in UNION:
                    mom = union_moments(L, P['priors'][cfg], lr, z, n)
                    gu, dec, tau0, tau1, cross = decompose(mom, ct)
                    g[cfg] = gu
                    ess[cfg] = (mom[0][4], mom[1][4])
                    un[cfg] = {'tau0': tau0, 'tau1': tau1, 'cross_norm': cross.norm(dim=-1), 'g_norm': gu.norm(dim=-1)}
                    if key == 'traj19' or r == reps[0]:
                        m = args.n_check
                        direct = est.same_pool(L[:m] + P['priors'][cfg], lr, z, a)[0]
                        ck = out['checks'].setdefault(f'decomp_{cfg}', {})
                        zbar = (ct * (mom[0][2] + mom[0][3])[:m] / (mom[0][0] + mom[0][1])[:m, None]).norm(dim=-1)
                        for name, (u, v) in {'dec_vs_g': (dec[:m], gu[:m]), 'g_vs_direct': (gu[:m], direct)}.items():
                            ck[name] = max(ck.get(name, 0.0), rel(u, v))
                            ck[f'{name}_over_ct_zbar'] = max(ck.get(f'{name}_over_ct_zbar', 0.0),
                                                             float(((u - v).norm(dim=-1) / zbar).max()))
                out['union'][f'n{n}_r{r}_{key}'] = un
                out['ess'][f'n{n}_r{r}_{key}'] = {k: (float(v[0].median()), float(v[1].median())) for k, v in ess.items()}
                if key == 'traj19':
                    m = args.n_check
                    lt = lr[n:]
                    ck = out['checks']
                    g0 = est.same_pool(L[:m] + label_log_prior(lt, n, 0.0, P['log_z']), lr, z, a)[0]
                    gc = est.same_pool(L[:m] + P['priors']['concat'], lr, z, a)[0]
                    ck.setdefault('label_eta0_equal_concat', True)
                    ck['label_eta0_equal_concat'] &= bool(torch.equal(g0, gc))
                    g1 = est.same_pool(L[:m] + label_log_prior(lt, n, 1.0, P['log_z']), lr, z, a)[0]
                    ck['label_eta1_vs_A_maxabs'] = max(ck.get('label_eta1_vs_A_maxabs', 0.0),
                                                       float((g1 - g['A'][:m]).abs().max()))
                    # psi = (1 - eta) / d -> 0 for every atom with R > 0, slowly where R / Z < 1 - eta
                    for e in (1e-3, 1e-6, 1e-9, 1e-12):
                        g1m = est.same_pool(L[:m] + label_log_prior(lt, n, 1 - e, P['log_z']), lr, z, a)[0]
                        ck[f'label_eta1m{e:g}_vs_A_rel'] = max(ck.get(f'label_eta1m{e:g}_vs_A_rel', 0.0),
                                                               rel(g1m, g['A'][:m]))
                    zb, zt_ = z[:n], z[n:]
                    k64 = est.kappa_mix(x[:m], zb, lr[:n], zt_, lt, a, 0.75, P['eta'], 'mixture', P['log_z'])
                    mine = 0.75 * g['A'][:m] + 0.25 * g['Bd'][:m]
                    ck['kappa75mix_vs_bcmix_f64_rel'] = max(ck.get('kappa75mix_vs_bcmix_f64_rel', 0.0), rel(k64, mine))
                    k32 = est.kappa_mix(x[:m].float(), zb.float(), lr[:n].float(), zt_.float(), lt.float(), a, 0.75,
                                        P['eta'], 'mixture', P['log_z'])
                    ck[f'kappa75mix_vs_bcmix_f32_rel_n{n}'] = max(ck.get(f'kappa75mix_vs_bcmix_f32_rel_n{n}', 0.0),
                                                                  rel(k32.double(), mine))
                per_rep[r] = g
                del L, Lb, Lt
            if key in [f'traj{i}' for i in ESS_STEPS]:
                continue
            for cfg in SINGLE + UNION:
                for r in reps:
                    vec.append(per_rep[r][cfg])
                    names.append(f'{cfg}_{r}')
            if s is not None:
                vec.append(s)
                names.append('S')
                for name in REFS:
                    vec.append(ref[key][name]['g'])
                    names.append(name)
            V = torch.stack(vec, 1)
            out['gram'][f'n{n}_{key}'] = torch.bmm(V, V.transpose(1, 2))
            out['names'][f'n{n}_{key}'] = names
            print(f'c{c} {pool} n{n} {key} done {time.time() - t0:.0f} s, maxrss '
                  f'{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20:.2f} GB', flush=True)
    if not args.skip_overlap:
        out['checks']['overlap'] = overlap_checks(args.run, traj_lp, sizes, reps)
    out['meta']['seconds'] = time.time() - t0
    out['meta']['maxrss_gb'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, args.out)
    print(json.dumps({k: v for k, v in out['checks'].items() if k != 'overlap'}))
    print(json.dumps(out['checks'].get('overlap', {})))
    print(f'saved {args.out} in {out["meta"]["seconds"]:.0f} s')


if __name__ == '__main__':
    main()
