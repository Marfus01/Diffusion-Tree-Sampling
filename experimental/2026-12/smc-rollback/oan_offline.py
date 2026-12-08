"""Forward noise against the bridge at the settings of oan.py (ODE 终点加噪全节点打分的修正与 bridge 变体, part A), on the
states of odenoise.py (populations 0-3 of the time-profile run, replayed).

Per (class c, seed, t) the S states X[j] (j = n - t) of odenoise.py with cached eps and x0c; s' = oan.settings(t)[1],
j_s = n - s', n = 16 noises e_f, the very tensor odenoise.py drew at this (seed, c, t) (generator key + 600 + t), so
both estimators and the stored readings share them. For m in (1, 8): z_1 = x0c, z_8 the clipped deterministic DDIM over
cheap_lookahead.grid(j, n, 8) (as odenoise.py);
  fwd     x^(f) = sqrt(abar_s) z + sqrt(1 - abar_s) e_f; must equal odenoise.py's stored readings (float32) exactly
  bridge  x^(f) = c_z z + c_x X[j] + sqrt(v) e_f with the coefficients of oan.py (q(x_s' | x_t, x_0 = z))
  half    the bridge with z = z_1, s' = floor(t / 2) and N_HALF noises from generator key + 700 + t
  mj      for (M, N) in MJ: N trajectories of M bridge jumps to s' = floor(t / 2) ('mid') or to the last grid state
          ('end', reading log p(c | x0c(x_{n-1})) = log R(x_0)), noise from generator key + 800 + 10 M + t (mid) and
          key + 900 + 10 M + t (end)
readings log p(c | x0c(x^(f), j_s)), untempered.
Output: oan_offline_c<c>.npz with seeds, ts, ss, ms, fwd and bridge [P, T, M, S, F], half [P, T, S, N_HALF],
mj<M>_mid and mj<M>_end [P, T, S, N];
oan_offline_c<c>.json with the replay checks (the job stops when the Tweedie or forward readings differ from odenoise.py).
  pb      (--pb-only, written to oan_offline_pb_c<c>.npz as pb<k> [P, T, S, N] for (k, N) in PB) N trajectories of k base
          steps to s = t - k, then one bridge jump to floor(t / 2) anchored at clip(x0_hat(x_s)); noise from generator
          key + 1300 + 10 k + t
Usage: python oan_offline.py <L2 model args> --target c --odenoise <odenoise run> --out <dir> [--pb-only]
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

import landscape
from cheap_lookahead import ddim_path, grid
from image_models import Classifier, TFGDiffusion, use_tf32
from oan import bridge_coef, settings

MS = (1, 8)
N_HALF = 23
MJ = ((2, 12), (3, 8), (4, 6))
PB = ((1, 11), (2, 7), (4, 4))


def pilot_bridge(base, xj, mu0, j, jl, k, N, gen):
    """[S, N] log p(c | x0c(U, jl)): N trajectories of k base steps from X[j] (cached mu0) to x_s, then one bridge jump
    to jl anchored at clip(x0_hat(x_s)) (oan.OASampler.pilot_bridge; k + 1 passes per trajectory)."""
    diff = base.diff
    mu = mu0.repeat_interleave(N, 0)
    for i in range(j, j + k):
        x = mu + diff.sigma(i) * torch.randn(mu.shape, generator=gen, device=mu.device)
        mu, eps, x0c = base.mean(x, i + 1)
    c_z, c_x, var = bridge_coef(diff.abar[j + k], diff.abar[jl])
    u = c_z * x0c + c_x * x + math.sqrt(var) * torch.randn(x.shape, generator=gen, device=x.device)
    _, _, x0u = base.mean(u, jl)
    return base.logp(x0u).view(-1, N)


def multi_jump(base, xj, eps, j, js, M, N, gen):
    """[S, N] log p(c | x0c) at the end of N trajectories per state from X[j] in M bridge jumps (oan.OASampler.multi_jump)
    over i_k = j + round(k (js - j) / M); the reading is at x_js (js = n - 1: log R(x_0) of the trajectory)."""
    diff = base.diff
    pts = [j + round(k * (js - j) / M) for k in range(M + 1)]
    x, e = xj.repeat_interleave(N, 0), eps.repeat_interleave(N, 0)
    for u, v in zip(pts[:-1], pts[1:]):
        c_z, c_x, var = bridge_coef(diff.abar[u], diff.abar[v])
        x = c_z * diff.x0_hat(x, e, u).clamp(-1, 1) + c_x * x + math.sqrt(var) * torch.randn(
            x.shape, generator=gen, device=x.device)
        if v != js:
            _, e, _ = base.mean(x, v)
    _, _, x0 = base.mean(x, js)
    return base.logp(x0).view(-1, N)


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
    ap.add_argument('--odenoise', required=True)
    ap.add_argument('--batch', type=int, default=2048)
    ap.add_argument('--out', required=True)
    ap.add_argument('--pb-only', action='store_true')
    args = ap.parse_args()
    use_tf32()
    dev = 'cuda'
    diff = TFGDiffusion(args.model, args.ckpt, args.tfg, args.steps, dev)
    clf = Classifier(args.model, args.clf_kind, args.clf_path, args.tfg, args.preprocess, dev)
    base = landscape.Base(diff, clf, args.target, args.batch)
    c, n = args.target, diff.n_steps
    od = np.load(Path(args.odenoise) / f'odenoise_c{c}.npz')
    oinfo = json.loads((Path(args.odenoise) / f'odenoise_c{c}.json').read_text())
    S, F = int(oinfo['args']['n_states']), int(oinfo['args']['noises'])
    seeds, ts = [int(s) for s in od['seeds']], [int(t) for t in od['ts']]
    o_ms, o_ss = [int(m) for m in od['ms']], [int(s) for s in od['ss_all']]
    js = [n - t for t in ts]
    ss = [settings(t)[1] for t in ts]
    rec = {k: np.full((len(seeds), len(ts), len(MS), S, F), np.nan, dtype=np.float32) for k in ('fwd', 'bridge')}
    rec['half'] = np.full((len(seeds), len(ts), S, N_HALF), np.nan, dtype=np.float32)
    for M, N in MJ:
        for w in ('mid', 'end'):
            rec[f'mj{M}_{w}'] = np.full((len(seeds), len(ts), S, N), np.nan, dtype=np.float32)
    pbr = {f'pb{k}': np.full((len(seeds), len(ts), S, N), np.nan, dtype=np.float32) for k, N in PB}
    info = {'ts': ts, 'ss': ss, 'ms': list(MS), 'replay_fwd_maxdiff': {}, 'replay_tweedie_maxdiff': {}, 'coef': {}}
    for pi, seed in enumerate(seeds):
        key = seed * 100_003 + 1_000 * c
        keep = landscape.trajectories(base, S, js, landscape.generators(seed, c, dev)['traj'])
        for ti, (t, j, s) in enumerate(zip(ts, js, ss)):
            xj, _, eps, x0c = keep[j]
            d = float(np.abs(base.logp(x0c).cpu().numpy() - od['tweedie'][pi, ti]).max())
            info['replay_tweedie_maxdiff'][f's{seed}_t{t}'] = d
            if d != 0.0:
                raise RuntimeError(f'Tweedie replay differs from odenoise.py at seed {seed}, t={t}: {d}')
            if args.pb_only:
                for k, N in PB:
                    assert n - t // 2 - j - 1 >= k
                    gp = torch.Generator(dev).manual_seed(key + 1300 + 10 * k + t)
                    pbr[f'pb{k}'][pi, ti] = pilot_bridge(base, xj, keep[j][1], j, n - t // 2, k, N, gp).cpu().numpy()
                print(json.dumps({'class': c, 'seed': seed, 't': t, 'pb': True}), flush=True)
                continue
            g = torch.Generator(dev).manual_seed(key + 600 + t)
            noise = torch.randn((S * F, diff.d), generator=g, device=dev)
            js_ = n - s
            a_s, a_t = diff.abar[js_], diff.abar[j]
            c_z, c_x, v = bridge_coef(a_t, a_s)
            info['coef'][f't{t}'] = {'s': s, 'abar_t': a_t, 'abar_s': a_s, 'c_z': c_z, 'c_x': c_x, 'v': v,
                                     'fwd_c_z': math.sqrt(a_s), 'fwd_v': 1 - a_s}
            xr = xj.repeat_interleave(F, 0)
            for mi, m in enumerate(MS):
                z = x0c if m == 1 else ddim_path(base, xj, eps, grid(j, n, m), 0.0, None)
                zr = z.repeat_interleave(F, 0)
                xs = math.sqrt(a_s) * zr + math.sqrt(1 - a_s) * noise
                _, _, x0s = base.mean(xs, js_)
                rec['fwd'][pi, ti, mi] = base.logp(x0s).view(S, F).cpu().numpy()
                stored = od['ons'][pi, ti, o_ms.index(m), o_ss.index(s)]
                d = float(np.abs(rec['fwd'][pi, ti, mi] - stored).max())
                info['replay_fwd_maxdiff'][f's{seed}_t{t}_m{m}'] = d
                if d != 0.0:
                    raise RuntimeError(f'forward readings differ from odenoise.py at seed {seed}, t={t}, m={m}: {d}')
                xb = c_z * zr + c_x * xr + math.sqrt(v) * noise
                _, _, x0b = base.mean(xb, js_)
                rec['bridge'][pi, ti, mi] = base.logp(x0b).view(S, F).cpu().numpy()
            jh = n - t // 2
            hz, hx, hv = bridge_coef(a_t, diff.abar[jh])
            gh = torch.Generator(dev).manual_seed(key + 700 + t)
            nh = torch.randn((S * N_HALF, diff.d), generator=gh, device=dev)
            xh = hz * x0c.repeat_interleave(N_HALF, 0) + hx * xj.repeat_interleave(N_HALF, 0) + math.sqrt(hv) * nh
            _, _, x0h = base.mean(xh, jh)
            rec['half'][pi, ti] = base.logp(x0h).view(S, N_HALF).cpu().numpy()
            for M, N in MJ:
                for w, js_end, off in (('mid', jh, 800), ('end', n - 1, 900)):
                    gm = torch.Generator(dev).manual_seed(key + off + 10 * M + t)
                    rec[f'mj{M}_{w}'][pi, ti] = multi_jump(base, xj, eps, j, js_end, M, N, gm).cpu().numpy()
            print(json.dumps({'class': c, 'seed': seed, 't': t, 's': s,
                              'replay': [info['replay_fwd_maxdiff'][f's{seed}_t{t}_m{m}'] for m in MS]}), flush=True)
    info['passes'] = base.passes
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.pb_only:
        np.savez_compressed(out / f'oan_offline_pb_c{c}.npz', **pbr, seeds=np.array(seeds), ts=np.array(ts))
        (out / f'oan_offline_pb_c{c}.json').write_text(json.dumps(info, indent=1))
        return
    np.savez_compressed(out / f'oan_offline_c{c}.npz', **rec, seeds=np.array(seeds), ts=np.array(ts),
                        ss=np.array(ss), ms=np.array(MS))
    (out / f'oan_offline_c{c}.json').write_text(json.dumps(info, indent=1))


if __name__ == '__main__':
    main()
