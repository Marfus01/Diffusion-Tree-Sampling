"""Seed proximity and coverage of the tilt pools (S1-zdiag item 2), CPU, from the features of zdiag_seed_feats.py.

Per class c, N in {50, 10^3} and replicate r:
  B_r     the N-subset of base pool r that guided the tilt pool (generate.subset_index, seed 500 + r); library rows
          r * 10^4 + subset_index(10^4, N, 500 + r).
  B'_r    N_COPIES independent base sets of size N with the same lambda r-bin counts as B_r, drawn uniformly without
          replacement within each bin from the library minus B_r; bin edges are library quantiles of lambda r at BIN_Q.
  null    N_NULL draws of 2N library atoms without replacement with probability proportional to R from the library
          minus B_r and all B'_r copies; the first N (X_m) replace the tilt pool, the second N (Y_m) are the pi*_0
          reference of the k-NN precision/recall. Weighted draws without replacement flatten the R weights slightly;
          they keep X_m free of duplicates, which the k-NN radii need.
  B_r, B'_r and the null draws come from one generator seeded by (SEED, c, N, r) and are shared by the old and new pool
  and by all feature spaces.
For a tilt pool q_r (equal masses) with q+_r = softmax(lambda r) over its atoms, and d(z, B) = min_b |phi(z) - phi(b)|:
  A       sum_i w_i a_i,  a_i = mean_k d(z_i, B'_k) - d(z_i, B_r)  (w = q+ weights; A_unw with equal weights, i.e. q_r);
          A_rel = A / sum_i w_i mean_k d(z_i, B'_k); ci = 2.5/97.5% of A over N_BOOT resamplings of the atoms
          (weights renormalised).
  occupancy  p_j = q+ mass whose nearest atom of B_r is j; neff = 1 / sum_j p_j^2; neff_bp is the same q+ through the
          partition of each B'_k (mean over k), the control with identical weights; the null X_m with equal weights.
  coverage   k-NN manifolds (Kynkaenniemi et al. 2019, k = K_PR): prec_w = q+ mass inside the manifold of Y_m,
          prec = equal-weight fraction, rec = fraction of Y_m inside the manifold of the N tilt atoms; the null replaces
          the tilt atoms by X_m. Means over the N_NULL references.
Feature spaces: cnx (held-out ConvNeXt-tiny pooled feature), inc (Inception pool3), pix (RMS pixel distance after the
uint8 round trip, images in [-1, 1]); the guidance ResNet-18, which built the pools, is not used.
Checks: half: B_r split by a seeded permutation into a seed half S and a held-out half H; H with q+ weights replaces the
tilt pool and S, with its own matched copies (from the library minus B_r), replaces B_r; its null draws n/2 atoms
proportional to R from the library minus B_r and the copies of S. H is independent of S, so A should fall in the null
range and neff should match neff_bp. The null A is not zero in general: it is conditional on the realised B_r and
B'_r, and the tilt-pool A is read against the null of the same (class, N, r). feats: FID->pi* and held-out accuracy of the old and new pools and the target accuracy
recomputed from the stored features, against smcpool_pooleval's pooleval.json.
Output: <out> JSON with one row per (feature, class, N, r, pool), the half-split rows and the feature checks.
Usage: python zdiag_seed.py --run <S1-run root> --prev <S1-e2e root> --tiltbest <S1-tiltbest root> --feats <feats.npz>
       --pooleval <pooleval.json> --out <json> [--threads k]
"""
import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np
import torch

from e2e_plan import CLASSES, REPS
from generate import subset_index
from smcpool_fit import pool_file
from smcpool_pooleval import to_u8
from zdiag_seed_feats import POOLS, SIZES, library_paths

SEED = 20261204
BIN_Q = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.998, 0.999]
N_COPIES, N_NULL, N_BOOT, K_PR = 5, 20, 1000, 3
SPACES = ('cnx', 'inc', 'pix')


def matched_copy(idx, bins, avail, rng):
    """Library rows with the bin counts of idx, uniformly without replacement among rows where avail is True."""
    out = []
    for b, n_b in zip(*np.unique(bins[idx], return_counts=True)):
        cand = np.flatnonzero(avail & (bins == b))
        out.append(rng.choice(cand, n_b, replace=False))
    return np.concatenate(out)


def cdist(a, b):
    """Euclidean distances [len(a), len(b)] of float32 rows through one matmul."""
    d2 = (a * a).sum(1)[:, None] + (b * b).sum(1)[None] - 2 * a @ b.T
    return np.sqrt(np.maximum(d2, 0))


def nearest(a, b):
    d = cdist(a, b)
    j = d.argmin(1)
    return d[np.arange(len(a)), j], j


def neff(j, w, n):
    p = np.bincount(j, weights=w, minlength=n)
    return float(1 / (p * p).sum())


def kth_radius(f):
    d = cdist(f, f)
    np.fill_diagonal(d, np.inf)
    return np.partition(d, K_PR - 1, 1)[:, K_PR - 1]


def proximity(z, w, f_b, f_bp, rng=None):
    """A, its bootstrap interval (with rng) and the occupancy of the weighted atoms z against B (features f_b) and
    copies f_bp."""
    d_b, j_b = nearest(z, f_b)
    near_bp = [nearest(z, f) for f in f_bp]
    d_bp = np.mean([d for d, _ in near_bp], 0)
    a = d_bp - d_b
    out = {}
    if rng is not None:
        idx = rng.integers(len(z), size=(N_BOOT, len(z)))
        boot = (w[idx] * a[idx]).sum(1) / w[idx].sum(1)
        out['ci'] = [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))]
    return {**out, 'A': float(w @ a), 'A_unw': float(a.mean()), 'A_rel': float(w @ a / (w @ d_bp)),
            'd_b': float(w @ d_b), 'd_bp': float(w @ d_bp),
            'neff': neff(j_b, w, len(f_b)), 'neff_bp': float(np.mean([neff(j, w, len(f_b)) for _, j in near_bp])),
            'neff_unw': neff(j_b, np.full(len(z), 1 / len(z)), len(f_b))}


def null_summary(null):
    a = [q['A'] for q in null]
    return {'A': [float(np.mean(a)), float(np.quantile(a, 0.025)), float(np.quantile(a, 0.975))],
            'A_rel': float(np.mean([q['A_rel'] for q in null])), 'neff': float(np.mean([q['neff'] for q in null])),
            'neff_bp': float(np.mean([q['neff_bp'] for q in null]))}


def coverage(g, w, y, r_g, r_y):
    """(weighted precision, precision, recall) of the generated atoms g (weights w, k-NN radii r_g) against the
    reference y (radii r_y)."""
    d = cdist(g, y)
    in_y = (d <= r_y[None]).any(1)
    in_g = (d <= r_g[:, None]).any(0)
    return float(w @ in_y), float(in_y.mean()), float(in_g.mean())


def frechet(mu1, cov1, mu2, cov2):
    from pytorch_fid.fid_score import calculate_frechet_distance
    return float(calculate_frechet_distance(mu1, cov1, mu2, cov2))


def feature_checks(feats, logp, pools_logit, pools_inc, pooleval):
    rows = {(x['class'], x['rep'], x['pool_n'], x['pool']): x for x in json.loads(Path(pooleval).read_text())}
    inc = feats['lib_inc'].astype(np.float64)
    pred = feats['lib_logit'].argmax(1)
    out = []
    for c in CLASSES:
        w = torch.softmax(torch.from_numpy(logp[:, c]), 0).numpy()
        mu = w @ inc
        cov = ((inc - mu) * w[:, None]).T @ (inc - mu)
        tgt_acc = float(w @ (pred == c))
        for r in REPS:
            for n in SIZES:
                for pool in POOLS:
                    f = pools_inc[pool, c, r, n].astype(np.float64)
                    mp = f.mean(0)
                    cp = np.cov(f, rowvar=False)
                    ref = rows[c, r, n, pool]
                    out.append({'class': c, 'rep': r, 'pool_n': n, 'pool': pool,
                                'fid_target': frechet(mu, cov, mp, cp), 'fid_target_ref': ref['fid_target'],
                                'heldout_acc': float((pools_logit[pool, c, r, n].argmax(1) == c).mean()),
                                'heldout_acc_ref': ref['heldout_acc'], 'target_acc': tgt_acc,
                                'target_acc_ref': ref['target_acc']})
                    print(json.dumps(out[-1]), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--prev', required=True)
    ap.add_argument('--tiltbest', required=True)
    ap.add_argument('--feats', required=True)
    ap.add_argument('--pooleval', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--threads', type=int, default=16)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    t0 = time.time()
    parts = [torch.load(p, map_location='cpu') for p in library_paths(args.run)]
    logp = torch.cat([p['logp'] for p in parts]).double().numpy()
    lib_pix = to_u8(torch.cat([p['z'] for p in parts])).flatten(1).numpy()
    del parts
    n_lib = len(logp)
    npz = np.load(args.feats)
    feats = {k: npz[f'lib_{k}'] for k in ('inc', 'cnx', 'logit')}
    pools, pools_pix = {}, {}
    for c in CLASSES:
        for r in REPS:
            for n in SIZES:
                for pool in POOLS:
                    d = torch.load(pool_file(None, args.prev, args.tiltbest, c, r, n, pool), map_location='cpu')
                    pools_pix[pool, c, r, n] = (to_u8(d['z']).flatten(1).numpy(), d['logp'][:, c].double().numpy())
                    for k in ('inc', 'cnx', 'logit'):
                        pools[k, pool, c, r, n] = npz[f'pool_{pool}_c{c}_r{r}_n{n}_{k}']

    def lib_feat(space, idx):
        if space == 'pix':
            return lib_pix[idx].astype(np.float32) / 127.5 - 1
        return feats[space][idx]

    def pool_feat(space, pool, c, r, n):
        if space == 'pix':
            return pools_pix[pool, c, r, n][0].astype(np.float32) / 127.5 - 1
        return pools[space, pool, c, r, n]

    scale = {'cnx': 1.0, 'inc': 1.0, 'pix': np.float32(1 / np.sqrt(lib_pix.shape[1]))}
    rows, half_rows, setup = [], [], []
    for c in CLASSES:
        lr = logp[:, c]
        edges = np.quantile(lr, BIN_Q)
        bins = np.searchsorted(edges, lr, side='right')
        for n in SIZES:
            for r in REPS:
                rng = np.random.default_rng([SEED, c, n, r])
                b = r * 10_000 + subset_index(10_000, n, 500 + r).numpy()
                not_b = np.ones(n_lib, bool)
                not_b[b] = False
                bp = [matched_copy(b, bins, not_b, rng) for _ in range(N_COPIES)]
                for x in bp:
                    assert len(x) == n and not_b[x].all() and (np.bincount(bins[x], minlength=len(BIN_Q) + 1)
                                                               == np.bincount(bins[b], minlength=len(BIN_Q) + 1)).all()
                avail = not_b.copy()
                avail[np.concatenate(bp)] = False
                cand = np.flatnonzero(avail)
                p = torch.softmax(torch.from_numpy(lr[cand]), 0).numpy()
                draws = [rng.choice(cand, 2 * n, replace=False, p=p) for _ in range(N_NULL)]
                perm = rng.permutation(n)
                s_idx, h_idx = b[perm[:n // 2]], b[perm[n // 2:]]
                sp = [matched_copy(s_idx, bins, not_b, rng) for _ in range(N_COPIES)]
                avail_h = not_b.copy()
                avail_h[np.concatenate(sp)] = False
                cand_h = np.flatnonzero(avail_h)
                p_h = torch.softmax(torch.from_numpy(lr[cand_h]), 0).numpy()
                draws_h = [rng.choice(cand_h, len(h_idx), replace=False, p=p_h) for _ in range(N_NULL)]
                setup.append({'class': c, 'pool_n': n, 'rep': r, 'B': b.tolist(), 'bin_counts': np.bincount(
                    bins[b], minlength=len(BIN_Q) + 1).tolist(), 'overlap_bp_pairs': [len(np.intersect1d(bp[i], bp[j]))
                                                                                       for i in range(N_COPIES) for j in range(i + 1, N_COPIES)]})
                for space in SPACES:
                    sc = scale[space]
                    f_b = lib_feat(space, b) * sc
                    f_bp = [lib_feat(space, x) * sc for x in bp]
                    nulls = [(lib_feat(space, x[:n]) * sc, lib_feat(space, x[n:]) * sc) for x in draws]
                    w_eq = np.full(n, 1 / n)
                    r_y = [kth_radius(ym) for _, ym in nulls]
                    null = [proximity(xm, w_eq, f_b, f_bp) for xm, _ in nulls]
                    null_cov = [coverage(xm, w_eq, ym, kth_radius(xm), ry) for (xm, ym), ry in zip(nulls, r_y)]
                    null_sum = {**null_summary(null), 'prec': float(np.mean([q[1] for q in null_cov])),
                                'rec': float(np.mean([q[2] for q in null_cov]))}
                    for pool in POOLS:
                        z = pool_feat(space, pool, c, r, n) * sc
                        w = torch.softmax(torch.from_numpy(pools_pix[pool, c, r, n][1]), 0).numpy()
                        prox = proximity(z, w, f_b, f_bp, rng)
                        r_z = kth_radius(z)
                        cov = np.array([coverage(z, w, ym, r_z, ry) for (_, ym), ry in zip(nulls, r_y)]).mean(0)
                        rows.append({'space': space, 'class': c, 'pool_n': n, 'rep': r, 'pool': pool,
                                     'ess_qplus': float(1 / (w * w).sum()), **prox,
                                     'prec_w': float(cov[0]), 'prec': float(cov[1]), 'rec': float(cov[2]),
                                     'null': null_sum})
                        print(json.dumps({k: v for k, v in rows[-1].items() if k != 'ci'}), flush=True)
                    f_s = lib_feat(space, s_idx) * sc
                    f_sp = [lib_feat(space, x) * sc for x in sp]
                    zh = lib_feat(space, h_idx) * sc
                    wh = torch.softmax(torch.from_numpy(lr[h_idx]), 0).numpy()
                    w_h = np.full(len(h_idx), 1 / len(h_idx))
                    null_h = [proximity(lib_feat(space, x) * sc, w_h, f_s, f_sp) for x in draws_h]
                    half_rows.append({'space': space, 'class': c, 'pool_n': n, 'rep': r,
                                      'ess_qplus': float(1 / (wh * wh).sum()), **proximity(zh, wh, f_s, f_sp, rng),
                                      'null': null_summary(null_h)})
                print(json.dumps({'class': c, 'pool_n': n, 'rep': r, 'seconds': time.time() - t0}), flush=True)
    checks = feature_checks(feats, logp, {k[1:]: v for k, v in pools.items() if k[0] == 'logit'},
                            {k[1:]: v for k, v in pools.items() if k[0] == 'inc'}, args.pooleval)
    meta = {'seed': SEED, 'bin_q': BIN_Q, 'n_copies': N_COPIES, 'n_null': N_NULL, 'n_boot': N_BOOT, 'k_pr': K_PR,
            'seconds': time.time() - t0, 'peak_rss_gb': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'meta': meta, 'rows': rows, 'half': half_rows, 'feature_checks': checks,
                               'setup': setup}, indent=1))
    print(json.dumps(meta), flush=True)


if __name__ == '__main__':
    main()
