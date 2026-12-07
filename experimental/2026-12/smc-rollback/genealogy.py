"""Genealogy of an SMC population and the kernel weight that a parent gives to other parents' pilots (resampling 前的
lookahead 估值 §3.3 and §4 item 3), by the split age of the two parents.

Chain, potential and resampling as wave1.py config 'base' with one run of K particles: states j = 0..n-1 (n = 50,
t = n - j), FK-SMC (beta = 1) or FK + DAS tempering (schedule_diag.das_beta, rho = wave1_plan.GROUPS['das']),
lambda = 1, systematic resampling when ESS < K/2 at states 1..n-2. An event at state m has ancestors A_m [K]: slot k
after the event holds the state of slot A_m[k] before it.
At a capture time s (state j_s = n - s) the population is taken before any resampling at j_s: x_s^i, mu(x_s^i), the
normalised log-weights accumulated since the last event and log psi_s(x_s^i) = beta_s lambda log p(c | x0c(x_s^i)). The split state of parents i != i' is the last event state
m < j_s at which their lineages enter the same pre-event slot; split time u = n - m, split age k = u - s = j_s - m,
k = -1 when they have no common ancestor (distinct prior draws). The forward recursion M <- M[A][:, A],
M[A_k == A_k'] = m gives it; a backward trace of the lineages checks it, as do symmetry and the age j_s - m* of the
pairs that are copies at the last event m*.
Pilots: from every captured particle one base continuation (landscape.Base.walk from the cached mu(x_s^i)), read at
t' in {s - L : L in --short} and, for s in --long-from, also at t' in --long. Kernel at (s, t'):
  log q_ij = log N(x_s^i; a Z_j, (1 - a^2) I) up to a term in x_s^i only, a^2 = abar_s / abar_t' (estimators.kernel_logits),
stored as rel_ij = log q_ij - log q_ii = -Delta_ij, so w_ij = softmax_j(rel_ij).
Reference: per (class, seed) K independent base trajectories (landscape.trajectories; seeds disjoint from the SMC
runs, whose generators are wave1_plan.seed_key + 0, 2, 7919), their states at the same s,
pilots and kernels the same way within that pool.
Output per (sampler g, class c, seed r): gen_<g>_c<c>_seed<r>.npz with s<s>_age (int16 [K, K], diagonal 0),
s<s>_d2 (float32 ||x_s^i - x_s^j||^2), s<s>_logw (float64 [K]) and s<s>_<t'>_rel (float32 [K, K]); ref_c<c>_seed<r>.npz
with s<s>_d2 and s<s>_<t'>_rel; gen_<g>_c<c>_seed<r>.json with the events, the per-s checks, passes and timings.
Usage: python genealogy.py <L2 model args> --out <dir> [--samplers fk,das --classes 1,3 --seeds 0,1,2]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import rollback_diag  # noqa: F401  (puts d1-soft-value on sys.path)
import wave1_plan as plan
from estimators import kernel_logits
from image_models import Classifier, TFGDiffusion, use_tf32
from landscape import Base, trajectories
from schedule_diag import das_beta
from wave1 import Model, ess_rows, systematic_rows


def smc(model, K, key, capture):
    """One run up to max(capture); returns ({j: captured population}, {m: A_m}, events)."""
    diff = model.diff
    n, dev = diff.n_steps, diff.device
    gen = torch.Generator(dev).manual_seed(key)
    rgen = torch.Generator().manual_seed(key + 7_919)
    x = diff.prior(K, gen).flatten(1)
    mu, _ = model.eval(x, 0, potential=False)
    lr = torch.zeros(K, dtype=torch.float64, device=dev)
    lw = torch.zeros_like(lr)
    M = np.full((K, K), -1, dtype=np.int64)
    cap, anc, events = {}, {}, []
    for i in range(max(capture)):
        j = i + 1
        x = mu + diff.sigma(i) * torch.randn(x.shape, generator=gen, device=dev)
        mu, lr_new = model.eval(x, j)
        lw = lw + lr_new - lr
        lr = lr_new
        if j in capture:
            cap[j] = {'x': x.clone(), 'mu': mu.clone(), 'logw': torch.log_softmax(lw, 0).cpu().numpy(),
                      'logpsi': lr.cpu().numpy(), 'M': M.copy()}
        if 1 <= j <= n - 2:
            e = float(ess_rows(lw[None])[0])
            if e < 0.5 * K:
                idx = systematic_rows(lw[None], K, rgen)[0]
                x, mu, lr = x[idx], mu[idx], lr[idx]
                lw = torch.zeros_like(lw)
                a = idx.cpu().numpy()
                anc[j] = a
                M = M[a][:, a]
                M[a[:, None] == a[None, :]] = j
                events.append({'j': j, 't': n - j, 'ess_before': e, 'n_parents': int(np.unique(a).size)})
    return cap, anc, events


def backward_split(anc, j_s, K):
    """Split state [K, K] from tracing every lineage back from j_s (-1: none)."""
    S = np.full((K, K), -1, dtype=np.int64)
    cur = np.arange(K)
    for m in range(j_s - 1, 0, -1):
        if m in anc:
            cur = anc[m][cur]
            S[(cur[:, None] == cur[None, :]) & (S < 0)] = m
    return S


def checks(M, anc, j_s, K, n):
    """Symmetry, agreement with the backward trace, and age == (last event time - s) for the copies of its event."""
    off = ~np.eye(K, dtype=bool)
    out = {'symmetric': bool((M == M.T).all()), 'backward_agrees': bool((M == backward_split(anc, j_s, K))[off].all())}
    before = [m for m in anc if m < j_s]
    if before:
        m = max(before)
        cp = (anc[m][:, None] == anc[m][None, :]) & off
        age = np.where(M >= 0, j_s - M, -1)
        out |= {'last_event_t': n - m, 'n_copy_pairs': int(cp.sum() // 2),
                'copy_age_ok': bool((age[cp] == (n - m) - (n - j_s)).all())}
    return out


def kernels(base, x, mu, j_s, tps, gen):
    """{t': rel [K, K] float32}, one pilot per row of x read at every t'."""
    diff, n = base.diff, base.diff.n_steps
    ends = base.walk(mu, j_s, [n - tp for tp in tps], gen)
    out = {}
    for tp in tps:
        lg = kernel_logits(x.double(), ends[n - tp][0].double(), diff.abar[j_s] / diff.abar[n - tp])
        out[tp] = (lg - lg.diagonal()[:, None]).float().cpu().numpy()
    return out


def sq_dist(x):
    x = x.double()
    sq = (x * x).sum(1)
    return (sq[:, None] + sq[None, :] - 2 * x @ x.T).float().cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='cifar10')
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--tfg', required=True)
    ap.add_argument('--steps', type=int, required=True)
    ap.add_argument('--clf-kind', required=True)
    ap.add_argument('--clf-path', default=None)
    ap.add_argument('--preprocess', default='unit')
    ap.add_argument('--lam', type=float, default=1.0)
    ap.add_argument('--samplers', default='fk,das')
    ap.add_argument('--classes', default='1,3')
    ap.add_argument('--seeds', default='0,1,2')
    ap.add_argument('--K', type=int, default=128)
    ap.add_argument('--ss', default='39,34,29,24,19,14,9')
    ap.add_argument('--short', default='1,4,8')
    ap.add_argument('--long', default='29,19,9')
    ap.add_argument('--long-from', default='39')
    ap.add_argument('--batch', type=int, default=2048)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    use_tf32()
    dev = 'cuda'
    diff = TFGDiffusion(args.model, args.ckpt, args.tfg, args.steps, dev)
    clf = Classifier(args.model, args.clf_kind, args.clf_path, args.tfg, args.preprocess, dev)
    n, K = diff.n_steps, args.K
    ss = [int(s) for s in args.ss.split(',')]
    short = [int(L) for L in args.short.split(',')]
    long_, long_from = [int(t) for t in args.long.split(',')], {int(s) for s in args.long_from.split(',')}
    tps = {s: [s - L for L in short] + ([t for t in long_ if t < s] if s in long_from else []) for s in ss}
    js = [n - s for s in ss]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for c in (int(v) for v in args.classes.split(',')):
        base = Base(diff, clf, c, args.batch)
        for r in (int(v) for v in args.seeds.split(',')):
            t0 = time.time()
            key = r * 1_000_003 + K * 101 + c * 7 + 11
            keep = trajectories(base, K, js, torch.Generator(dev).manual_seed(key))
            pgen = torch.Generator(dev).manual_seed(key + 2)
            rec = {}
            for s, j in zip(ss, js):
                x, mu = keep[j][0], keep[j][1]
                rec[f's{s}_d2'] = sq_dist(x)
                for tp, rel in kernels(base, x, mu, j, tps[s], pgen).items():
                    rec[f's{s}_{tp}_rel'] = rel
            np.savez_compressed(out / f'ref_c{c}_seed{r}.npz', **rec)
            print(json.dumps({'ref': c, 'seed': r, 'seconds': round(time.time() - t0, 1)}), flush=True)
            for g in args.samplers.split(','):
                t0, p0 = time.time(), base.passes
                model = Model(diff, clf, c, args.lam, das_beta(n, plan.GROUPS[g]), args.batch)
                key = plan.seed_key({'seed': r, 'K': K, 'cls': c, 'group': g})
                cap, anc, events = smc(model, K, key, set(js))
                pgen = torch.Generator(dev).manual_seed(key + 2)
                rec, per_s = {}, []
                for s, j in zip(ss, js):
                    p = cap[j]
                    M = p['M']
                    age = np.where(M >= 0, j - M, -1).astype(np.int16)
                    np.fill_diagonal(age, 0)
                    rec[f's{s}_age'] = age
                    rec[f's{s}_d2'] = sq_dist(p['x'])
                    rec[f's{s}_logw'] = p['logw']
                    for tp, rel in kernels(base, p['x'], p['mu'], j, tps[s], pgen).items():
                        rec[f's{s}_{tp}_rel'] = rel
                    off = age[~np.eye(K, dtype=bool)]
                    ck = checks(M, anc, j, K, n)
                    per_s.append({'s': s, 'j': j, 'tps': tps[s], 'pop_ess': float(1 / np.exp(2 * p['logw']).sum()),
                                  'n_events_before': sum(m < j for m in anc),
                                  'age_counts': {int(k): int(v) // 2 for k, v in zip(*np.unique(off, return_counts=True))}}
                                 | ck)
                info = {'sampler': g, 'class': c, 'seed': r, 'K': K, 'key': key, 'events': events, 'per_s': per_s,
                        'nfe_chain': model.nfe, 'pilot_passes': base.passes - p0, 'seconds': time.time() - t0}
                np.savez_compressed(out / f'gen_{g}_c{c}_seed{r}.npz', **rec)
                (out / f'gen_{g}_c{c}_seed{r}.json').write_text(json.dumps(info, indent=1))
                ok = all(q['symmetric'] and q['backward_agrees'] and q.get('copy_age_ok', True) for q in per_s)
                print(json.dumps({'sampler': g, 'class': c, 'seed': r, 'n_events': len(events), 'checks_ok': ok,
                                  'first_event_t': events[0]['t'] if events else None,
                                  'seconds': round(info['seconds'], 1)}), flush=True)


if __name__ == '__main__':
    main()
