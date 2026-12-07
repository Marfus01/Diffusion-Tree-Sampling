"""Stage 0 of lookahead 降方差_实验计划 (§3.1): the pilot techniques on the landscape.py base-chain states, against the
64-rollout MC value of that run.

States: the S trajectories of landscape.py replayed from its generator 'traj' (checked on the stored clipped Tweedie
log psi), at t in --ts (state j = n - t), a_i = 1. Truth: M_i = mean of the stored 64 rollouts' R = p(c | x_0),
also E[R^2]. Pilots: from each state, 8 pilots of L steps to j' = min(j + L, n - 1) for L in --Ls, with the noise
  indep     independent per pilot;
  crn       pilot k of every state of the (class, t) uses the same noise xi_k;
  anti      pilot 2m+1 of a state uses minus the noise of pilot 2m;
  crn_anti  both;
readings l_ik = log psi_j'(Z_ik). For n in (2, 4, 8) the first n pilots: H = mean_k exp(l), RMS = (mean_k exp(2l))^(1/2);
alloc: the first 2 pilots of every state, then S (n - 2) further pilots by systematic resampling of H0 CV (capped at 8
per state, the rest spread uniformly over states below the cap).
Per (class, t, L, noise, n, estimator):
  spearman      rank correlation with M;
  cvar          E_bin Var(M | quintile of the estimate) / Var(M);
  sel_loss      -sum_i M_i log alpha_i, alpha ∝ estimate (selection loss of the design doc §5.1), and its difference
                to the Tweedie selection on the same states; defensive alpha in (0.1, 0.3) on the mean estimate;
  nsm           normalised second moment of the t' = 0 weights after selecting by b, (sum b)(sum E[R^2] / b) / (sum M)^2,
                for b = H, RMS, Tweedie and the oracle sqrt(E[R^2]);
  pilot_corr    median over state pairs of the correlation of their n readings (centred over k).
Center of stage 1: L* = argmax_L of the mean Spearman of the independent mean estimate with n = 4 over classes and t
(ties within 0.01 to the smaller L), n* = 4; written to center.json.
Usage: python lavr_offline.py <L2 model args> --src <landscape run dir> --out <dir>
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

import rollback_diag  # noqa: F401
from image_models import Classifier, TFGDiffusion, use_tf32
from landscape import Base, generators, trajectories
from wave1 import Model, block, systematic_rows

NOISES = ('indep', 'crn', 'anti', 'crn_anti')
NS = (2, 4, 8)
NP = 8
ALPHAS = (0.1, 0.3)


def noise_fn(kind, S, d, gen, dev):
    def f(i, s):
        if kind == 'indep':
            return torch.randn((s.numel(), d), generator=gen, device=dev)
        if kind == 'anti':
            e = torch.randn((S, NP // 2, 1, d), generator=gen, device=dev)
            return torch.cat([e, -e], 2).reshape(S * NP, d)[s]
        if kind == 'crn':
            e = torch.randn((1, NP, d), generator=gen, device=dev)
            return e.expand(S, NP, d).reshape(S * NP, d)[s]
        e = torch.randn((1, NP // 2, 1, d), generator=gen, device=dev)
        e = torch.cat([e, -e], 2).reshape(1, NP, d)
        return e.expand(S, NP, d).reshape(S * NP, d)[s]
    return f


def cvar(est, m):
    q = np.quantile(est, [0.2, 0.4, 0.6, 0.8])
    b = np.searchsorted(q, est)
    tot = m.var()
    return float(sum((b == k).mean() * m[b == k].var() for k in range(5) if (b == k).sum() > 1) / tot) if tot > 0 else None


def sel_loss(logb, m):
    la = logb - np.logaddexp.reduce(logb)
    return float(-(m * la).sum())


def nsm(logb, m, m2):
    b = np.exp(logb - logb.max())
    return float(b.sum() * (m2 / b).sum() / m.sum() ** 2)


def lme(x, axis):
    return np.logaddexp.reduce(x, axis=axis) - math.log(x.shape[axis])


def alloc_readings(l8, n, rng_u):
    """Per state the readings of the alloc scheme with total S n pilots from the 8 stored independent pilots."""
    S = l8.shape[0]
    l2 = l8[:, :2]
    cv = math.sqrt(2) * np.abs(np.tanh((l2[:, 0] - l2[:, 1]) / 2))
    h0 = lme(l2, 1)
    with np.errstate(divide='ignore'):
        lq = h0 + np.log(cv)
    extra = S * (n - 2)
    cnt = np.full(S, 2)
    if extra:
        if not np.isfinite(lq).any():
            lq = np.zeros(S)
        w = np.exp(lq - lq[np.isfinite(lq)].max())
        w[~np.isfinite(lq)] = 0
        cdf = np.cumsum(w) / w.sum()
        u = (np.arange(extra) + rng_u) / extra
        idx = np.minimum(np.searchsorted(cdf, u), S - 1)
        add = np.bincount(idx, minlength=S)
        cnt = np.minimum(cnt + add, NP)
        left = S * n - cnt.sum()
        while left > 0:
            room = np.nonzero(cnt < NP)[0]
            take = room[:left]
            cnt[take] += 1
            left = S * n - cnt.sum()
    h = np.array([lme(l8[i, :cnt[i]], 0) for i in range(S)])
    rms = np.array([lme(2 * l8[i, :cnt[i]], 0) / 2 for i in range(S)])
    return h, rms, cnt


def pilot_corr(l):
    c = l - l.mean(1, keepdims=True)
    c = c / np.maximum(np.linalg.norm(c, axis=1, keepdims=True), 1e-12)
    g = c @ c.T
    return float(np.median(g[~np.eye(len(g), dtype=bool)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='cifar10')
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--tfg', required=True)
    ap.add_argument('--steps', type=int, required=True)
    ap.add_argument('--clf-kind', required=True)
    ap.add_argument('--clf-path', default=None)
    ap.add_argument('--preprocess', default='unit')
    ap.add_argument('--src', required=True)
    ap.add_argument('--classes', default='1,3')
    ap.add_argument('--ts', default='29,19,9')
    ap.add_argument('--Ls', default='1,4,10')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    use_tf32()
    dev = 'cuda'
    diff = TFGDiffusion(args.model, args.ckpt, args.tfg, args.steps, dev)
    clf = Classifier(args.model, args.clf_kind, args.clf_path, args.tfg, args.preprocess, dev)
    n = diff.n_steps
    ts = [int(t) for t in args.ts.split(',')]
    Ls = [int(v) for v in args.Ls.split(',')]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, raw, info = [], {}, {'args': vars(args), 'replay': {}, 'seconds': {}}
    for c in [int(v) for v in args.classes.split(',')]:
        t0 = time.time()
        old = np.load(Path(args.src) / f'landscape_c{c}.npz')
        src_ts = old['ts'].tolist()
        base = Base(diff, clf, c, 2048)
        S = old['mc'].shape[1]
        keep = trajectories(base, S, [n - t for t in ts], generators(args.seed, c, dev)['traj'])
        model = Model(diff, clf, c, 1.0, [1.0] * n, batch=2048)
        gen = torch.Generator(dev).manual_seed(args.seed * 7_001 + c)
        for t in ts:
            j = n - t
            xj, mu, eps, x0c = keep[j]
            tw = base.logp(x0c).cpu().numpy()
            ti = src_ts.index(t)
            info['replay'][f'c{c}_t{t}'] = float(np.abs(tw - old['tweedie'][ti]).max())
            R = np.exp(old['mc'][ti])
            m, m2 = R.mean(1), (R ** 2).mean(1)
            for L in Ls:
                jp = min(j + L, n - 1)
                for nk in NOISES:
                    _, _, lz = block(model, mu.repeat_interleave(NP, 0), torch.full((S * NP,), j, device=dev,
                                     dtype=torch.long), jp, noise_fn(nk, S, mu.shape[1], gen, dev))
                    l8 = lz.view(S, NP).cpu().numpy()
                    raw[f'c{c}_t{t}_L{L}_{nk}'] = l8
                    for nn in NS:
                        l = l8[:, :nn]
                        h, rms = lme(l, 1), lme(2 * l, 1) / 2
                        ests = {'mean': h, 'rms': rms}
                        if nk == 'indep' and nn >= 4:
                            ah, arms, cnt = alloc_readings(l8, nn, 0.5)
                            ests['alloc'] = ah
                            ests['alloc_rms'] = arms
                        if nk == 'indep':
                            for al in ALPHAS:
                                hb = np.logaddexp.reduce(h) - math.log(S)
                                ests[f'def{al}'] = np.logaddexp(math.log(al) + hb, math.log1p(-al) + h)
                        for name, e in ests.items():
                            rows.append({'cls': c, 't': t, 'L': L, 'Lp': jp - j, 'noise': nk, 'n': nn, 'est': name,
                                         'spearman': float(spearmanr(e, m)[0]), 'cvar': cvar(e, m),
                                         'sel_loss': sel_loss(e, m), 'sel_loss_minus_tweedie': sel_loss(e, m) - sel_loss(tw, m),
                                         'nsm': nsm(e, m, m2), 'pilot_corr': pilot_corr(l) if name == 'mean' else None})
            for name, e in {'tweedie': tw, 'oracle_m': np.log(m), 'oracle_rms': np.log(m2) / 2}.items():
                rows.append({'cls': c, 't': t, 'L': 0, 'Lp': 0, 'noise': '-', 'n': 0, 'est': name,
                             'spearman': float(spearmanr(e, m)[0]), 'cvar': cvar(e, m), 'sel_loss': sel_loss(e, m),
                             'sel_loss_minus_tweedie': sel_loss(e, m) - sel_loss(tw, m), 'nsm': nsm(e, m, m2),
                             'pilot_corr': None})
            print(json.dumps({'class': c, 't': t, 'replay': info['replay'][f'c{c}_t{t}'], 'passes': model.nfe}), flush=True)
        info['seconds'][c] = time.time() - t0
        info[f'nfe_c{c}'] = model.nfe
    sp = {}
    for L in Ls:
        v = [r['spearman'] for r in rows if r['L'] == L and r['noise'] == 'indep' and r['n'] == 4 and r['est'] == 'mean']
        sp[L] = float(np.mean(v))
    best = max(sp.values())
    L_star = min(L for L in Ls if sp[L] >= best - 0.01)
    center = {'L': L_star, 'n': 4, 'mean_spearman_indep_n4': sp, 'rule': 'argmax_L mean Spearman (indep, mean, n=4) '
              'over classes and t, ties within 0.01 to the smaller L; n = 4'}
    (out / 'center.json').write_text(json.dumps(center, indent=1))
    (out / 'offline_rows.json').write_text(json.dumps(rows, indent=1))
    (out / 'offline_info.json').write_text(json.dumps(info, indent=1))
    np.savez_compressed(out / 'offline_readings.npz', **raw)
    print(json.dumps({'center': center}), flush=True)


if __name__ == '__main__':
    main()
