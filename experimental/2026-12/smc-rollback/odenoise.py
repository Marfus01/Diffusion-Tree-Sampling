"""ODE endpoint plus forward noise as a cheap lookahead (ODE 终点加噪估值的离线检验), at the states of budget.py.

Chain, states and generators as landscape.py / budget.py: state j (j = 0 is x_T, t = n - j), cached
(mu, eps, x0c) of X[j]; psi_j(x) = p(c | x0c(x, j)) with x0c the Tweedie mean clipped to [-1, 1]. One job is one
class and a list of seeds; per seed the S states at index j of the S base trajectories from generator 'traj' of
landscape.generators(seed, c), replayed to every t in --ts. Per (seed, c, t), every state gets
  tweedie  log psi_t (no pass); must equal budget.py's stored value exactly, else the job stops (the truth M and
           the stochastic pilots of the time-profile run belong to these states only if it does).
  z_m      deterministic clipped DDIM (eta = 0) from X[j] to the terminal time with m denoiser evaluations at the grid
           states i_0 = j < ... < i_{m-1} = n - 1, i_k = j + round(k (n - 1 - j) / (m - 1)) (cheap_lookahead.grid),
           z_m = x0c(X[i_{m-1}]); m = 1: z_1 = x0c(X[j]), the clipped Tweedie mean at t. The evaluation at j is
           cached, so z_m costs m - 1 passes. rz_m = log p(c | z_m); rz_1 equals tweedie (checked).
  ons      forward noise around z_m to the state j_s = n - s of target time s, then one pass there:
           x_s^(f) = sqrt(abar[j_s]) z_m + sqrt(1 - abar[j_s]) eps_f, reading log psi_{j_s}(x_s^(f)), f = 1..F.
           abar[j] is the cumulative alpha of grid state j (TFGDiffusion.abar), the same forward kernel as
           landscape.py's LiDAR term. Targets: s = t - k for k in --ks with s >= 1, and every s in --fixed-s below
           t. The F noises eps_f [S, F, d] are drawn once per (seed, c, t) from generator key + 600 + t
           (key = seed * 100_003 + 1_000 * c; budget.py uses key + 0..5, + 300 + k, + 400 + t, + 500 + t) and shared
           by every m and s, so configurations are compared under common noise. Cost F passes per (m, s).
Output: odenoise_c<c>.npz with seeds, ts, js, ms, ss_all (sorted union of targets), tweedie [P, T, S],
rz [P, T, M, S], ons [P, T, M, Sa, S, F] (log p(c | .) untempered; NaN where s is not a target of t);
odenoise_c<c>.json with the replay checks, grids, targets, passes and seconds.
Usage: python odenoise.py <L2 model args> --target c --seeds 0,1,2,3 --budget <time-profile run> --out <dir>
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

import landscape
from cheap_lookahead import ddim_path, grid
from image_models import Classifier, TFGDiffusion, use_tf32


def targets(t, ks, fixed):
    return sorted({t - k for k in ks if t - k >= 1} | {s for s in fixed if 1 <= s < t}, reverse=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='cifar10')
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--tfg', required=True)
    ap.add_argument('--steps', type=int, required=True)
    ap.add_argument('--clf-kind', required=True)
    ap.add_argument('--clf-path', default=None)
    ap.add_argument('--preprocess', default='unit')
    ap.add_argument('--target', type=int, required=True)
    ap.add_argument('--seeds', default='0,1,2,3')
    ap.add_argument('--budget', required=True, help='budget.py run directory (stored Tweedie readings)')
    ap.add_argument('--ts', default='29,25,21,17,13,9')
    ap.add_argument('--ms', default='1,2,4,8')
    ap.add_argument('--ks', default='1,2,4,8,16')
    ap.add_argument('--fixed-s', default='5,1')
    ap.add_argument('--noises', type=int, default=16)
    ap.add_argument('--n-states', type=int, default=128)
    ap.add_argument('--batch', type=int, default=2048)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    use_tf32()
    dev = 'cuda'
    diff = TFGDiffusion(args.model, args.ckpt, args.tfg, args.steps, dev)
    clf = Classifier(args.model, args.clf_kind, args.clf_path, args.tfg, args.preprocess, dev)
    base = landscape.Base(diff, clf, args.target, args.batch)
    n, S, c, F = diff.n_steps, args.n_states, args.target, args.noises
    seeds = [int(s) for s in args.seeds.split(',')]
    ts = [int(t) for t in args.ts.split(',')]
    ms = [int(m) for m in args.ms.split(',')]
    ks = [int(k) for k in args.ks.split(',')]
    fixed = [int(s) for s in args.fixed_s.split(',')]
    js = [n - t for t in ts]
    assert all(1 < t < n for t in ts)
    tg = {t: targets(t, ks, fixed) for t in ts}
    ss_all = sorted({s for v in tg.values() for s in v}, reverse=True)
    P, T, M, Sa = len(seeds), len(ts), len(ms), len(ss_all)
    rec = {'tweedie': np.full((P, T, S), np.nan), 'rz': np.full((P, T, M, S), np.nan),
           'ons': np.full((P, T, M, Sa, S, F), np.nan, dtype=np.float32)}
    info = {'args': vars(args), 'ts': ts, 'js': js, 'ms': ms, 'targets': tg, 'ss_all': ss_all,
            'grids': {m: {t: (grid(j, n, m) if m > 1 else [j]) for t, j in zip(ts, js)} for m in ms},
            'abar_target': {s: diff.abar[n - s] for s in ss_all}, 'replay': {}, 'per_t': []}
    t_all = time.time()
    for pi, seed in enumerate(seeds):
        key = seed * 100_003 + 1_000 * c
        stored = np.load(Path(args.budget) / f'budget_c{c}_s{seed}.npz')
        st_ts = [int(t) for t in stored['ts']]
        keep = landscape.trajectories(base, S, js, landscape.generators(seed, c, dev)['traj'])
        for ti, (t, j) in enumerate(zip(ts, js)):
            t1, p1 = time.time(), base.passes
            xj, _, eps, x0c = keep[j]
            tw = base.logp(x0c)
            rec['tweedie'][pi, ti] = tw.cpu().numpy()
            d = float(np.abs(rec['tweedie'][pi, ti] - stored['tweedie'][st_ts.index(t)]).max())
            info['replay'][f's{seed}_t{t}'] = d
            if d != 0.0:
                raise RuntimeError(f'replay differs from budget.py at seed {seed}, t={t}: {d}')
            g = torch.Generator(dev).manual_seed(key + 600 + t)
            noise = torch.randn((S * F, base.diff.d), generator=g, device=dev)
            row = {'seed': seed, 't': t, 'j': j, 'passes': {}}
            for mi, m in enumerate(ms):
                p0 = base.passes
                z = x0c if m == 1 else ddim_path(base, xj, eps, grid(j, n, m), 0.0, None)
                rz = base.logp(z)
                rec['rz'][pi, ti, mi] = rz.cpu().numpy()
                if m == 1 and not torch.equal(rz, tw):
                    raise RuntimeError('r(z_1) differs from the Tweedie reading')
                row['passes'][f'z{m}'] = (base.passes - p0) / S
                zr = z.repeat_interleave(F, 0)
                for s in tg[t]:
                    js_ = n - s
                    a = diff.abar[js_]
                    xs = math.sqrt(a) * zr + math.sqrt(1 - a) * noise
                    p0 = base.passes
                    _, _, x0s = base.mean(xs, js_)
                    rec['ons'][pi, ti, mi, ss_all.index(s)] = base.logp(x0s).view(S, F).cpu().numpy()
                    row['passes'][f'm{m}_s{s}'] = (base.passes - p0) / S
            torch.cuda.synchronize()
            row['seconds'] = round(time.time() - t1, 1)
            row['passes_total'] = base.passes - p1
            row['mean_rz'] = [float(np.exp(rec['rz'][pi, ti, mi]).mean()) for mi in range(M)]
            info['per_t'].append(row)
            print(json.dumps({'class': c, 'seed': seed, 't': t, 'seconds': row['seconds'],
                              'passes_total': row['passes_total'], 'replay': d, 'mean_rz': row['mean_rz']}),
                  flush=True)
    info['seconds'] = time.time() - t_all
    info['passes'] = base.passes
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f'odenoise_c{c}.npz', **rec, seeds=np.array(seeds), ts=np.array(ts), js=np.array(js),
                        ms=np.array(ms), ss_all=np.array(ss_all))
    (out / f'odenoise_c{c}.json').write_text(json.dumps(info, indent=1))
    print(json.dumps({'class': c, 'seconds': round(info['seconds'], 1), 'passes': base.passes}), flush=True)


if __name__ == '__main__':
    main()
