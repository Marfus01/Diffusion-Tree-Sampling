"""MGPS-implied midpoint estimators of M_t (MGPS 中点估值的离线检验), on the states of odenoise.py (populations 0-3 of
the time-profile run, replayed).

Per (class c, seed, t) the S states X[j] (j = n - t) with cached eps and x0c, and the previous state X[j - 1] of the
same base trajectory (time t + 1). s = floor(t / 2), j_s = n - s, psi_s(u) = p(c | clip(x0_hat(u, j_s))) untempered.
B_{s|t} = q(x_s | x_0 = z_t, x_t) = N(b, v I) with z_t = x0c(X[j]) and (c_z, c_x, v) = oan.bridge_coef(abar[j],
abar[j_s]). Per node, every estimator is repeated R times with independent noise (variance diagnostic):
  self    mean of psi_s over N_SELF samples of B_{s|t}; repetition 0 draws the noise of oan_offline.py's 'half' (generator
          key + 700 + t), so it reproduces that estimator, repetitions r >= 1 use key + 1000 + 10 r + t
  parent  mean of psi_s over N_SELF samples of q(x_s | x_0 = z_{t+1}, x_t), z_{t+1} = x0c(X[j - 1]) (key + 1100 + 10 r + t)
  vi      q_phi = N(mu, diag sigma^2) started at B_{s|t} (mu = b, sigma^2 = v); J Adam steps (lr LR) on
          -ELBO = -(log psi_s(mu + sigma e) - KL(q_phi || B_{s|t})), one reparameterized sample per step, the gradient
          through the U-Net at j_s, the clip and the classifier; then n fresh U ~ q_phi:
            vi_is    log((1/n) sum psi_s(U) B(U) / q_phi(U))          (density ratio in float64 log space)
            vi_elbo  (1/n) sum log psi_s(U) - KL(q_phi || B)
          noise from key + 1200 + 100 J + 10 r + t. Budget per node J (1 + c_vjp) + n <= BUDGET forward-call
          equivalents, 1 + c_vjp the measured time of one forward + VJP through the U-Net and the classifier over one
          forward pass (measured in the first class's job, passed to the second with --cvjp so both share the plans).
          (J, n): J0 = the largest J with J (1 + c_vjp) <= BUDGET / 2, and J in (2, 4, 8); n = BUDGET - ceil(J (1 + c_vjp)),
          configurations with n < 1 are skipped (recorded in the json).
Output: mgps_offline_c<c>.npz with seeds, ts, Js, ns, self and parent [P, T, R, S, N_SELF] (log psi_s), vi_is, vi_elbo,
vi_kl [P, T, len(Js), R, S]; mgps_offline_c<c>.json with c_vjp, the (J, n) list, the replay checks and timings.
Usage: python mgps_offline.py <L2 model args> --target c --odenoise <odenoise run> --half <oan_offline run> --out <dir>
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

import landscape
from image_models import Classifier, TFGDiffusion, use_tf32
from oan import bridge_coef

N_SELF = 23
BUDGET = 23
LR = 0.03
J_GRID = (2, 4, 8)


def logpsi(diff, clf, c, u, i):
    """log p(c | clip(x0_hat(u, i))) [B] float32, differentiable in u [B, d]."""
    x = u.view(-1, *diff.shape)
    x0c = diff.x0_hat(x, diff.eps(x, i), i).clamp(-1, 1)
    return clf.logp(x0c)[:, c]


@torch.no_grad()
def readings(diff, clf, c, u, i, batch=2048):
    return torch.cat([logpsi(diff, clf, c, u[k:k + batch], i) for k in range(0, u.shape[0], batch)]).double()


def measure_cvjp(diff, clf, c, u, i, reps=10):
    """Time of one forward + VJP (w.r.t. the input) over one forward, on the rows u."""
    def fwd():
        with torch.no_grad():
            logpsi(diff, clf, c, u, i)

    def vjp():
        x = u.clone().requires_grad_(True)
        logpsi(diff, clf, c, x, i).sum().backward()
        for p in diff.unet.parameters():
            p.grad = None

    out = {}
    for name, fn in (('fwd', fwd), ('vjp', vjp)):
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(reps):
            fn()
        torch.cuda.synchronize()
        out[name] = (time.time() - t0) / reps
    return out['vjp'] / out['fwd'] - 1, out


def fit(diff, clf, c, b, v, i, J, gen):
    """(mu, log sigma) after J Adam steps on -ELBO; b [S, d] the bridge mean, v its variance."""
    d = b.shape[1]
    mu = b.clone().requires_grad_(True)
    ls = torch.full_like(b, 0.5 * math.log(v)).requires_grad_(True)
    opt = torch.optim.Adam([mu, ls], lr=LR)
    for _ in range(J):
        e = torch.randn(b.shape, generator=gen, device=b.device)
        lp = logpsi(diff, clf, c, mu + ls.exp() * e, i)
        kl = 0.5 * ((((mu - b) ** 2).sum(1) + (2 * ls).exp().sum(1)) / v - d + d * math.log(v) - 2 * ls.sum(1))
        opt.zero_grad()
        (kl - lp).sum().backward()
        opt.step()
        for p in diff.unet.parameters():
            p.grad = None
    return mu.detach(), ls.detach()


def gauss_kl(mu, ls, b, v):
    mu, ls, b = mu.double(), ls.double(), b.double()
    d = mu.shape[1]
    return 0.5 * ((((mu - b) ** 2).sum(1) + (2 * ls).exp().sum(1)) / v - d + d * math.log(v) - 2 * ls.sum(1))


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
    ap.add_argument('--half', required=True, help='oan_offline.py run (estimator 1 must reproduce its half readings)')
    ap.add_argument('--reps', type=int, default=4)
    ap.add_argument('--cvjp', type=float, default=None, help='c_vjp to use instead of the value measured here')
    ap.add_argument('--batch', type=int, default=2048)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    use_tf32()
    dev = 'cuda'
    diff = TFGDiffusion(args.model, args.ckpt, args.tfg, args.steps, dev)
    clf = Classifier(args.model, args.clf_kind, args.clf_path, args.tfg, args.preprocess, dev)
    base = landscape.Base(diff, clf, args.target, args.batch)
    c, n, R = args.target, diff.n_steps, args.reps
    od = np.load(Path(args.odenoise) / f'odenoise_c{c}.npz')
    half = np.load(Path(args.half) / f'oan_offline_c{c}.npz')['half']
    S = od['tweedie'].shape[-1]
    seeds, ts = [int(s) for s in od['seeds']], [int(t) for t in od['ts']]
    js = [n - t for t in ts]
    d = diff.d
    info = {'replay_tweedie_maxdiff': {}, 'self_vs_half_maxdiff': {}, 'seconds': {}}

    keep0 = landscape.trajectories(base, S, [n - 17], landscape.generators(seeds[0], c, dev)['traj'])
    xm, _, _, zm = keep0[n - 17]
    a_t, a_s = diff.abar[n - 17], diff.abar[n - 8]
    cz, cx, v0 = bridge_coef(a_t, a_s)
    c_meas, tm = measure_cvjp(diff, clf, c, cz * zm + cx * xm, n - 8)
    c_vjp = c_meas if args.cvjp is None else args.cvjp
    info.update({'c_vjp': c_vjp, 'c_vjp_measured_here': c_meas, 'timing_s': tm})
    J0 = max(1, int((BUDGET / 2) // (1 + c_vjp)))
    plans, skipped = [], []
    for J in sorted({J0, *J_GRID}):
        nJ = BUDGET - math.ceil(J * (1 + c_vjp))
        (plans if nJ >= 1 else skipped).append((J, nJ))
    info.update({'J0': J0, 'plans': plans, 'skipped': skipped})
    print(json.dumps({'class': c, 'c_vjp': c_vjp, 'plans': plans, 'skipped': skipped}), flush=True)
    P, T, L = len(seeds), len(ts), len(plans)
    rec = {k: np.full((P, T, R, S, N_SELF), np.nan, dtype=np.float32) for k in ('self', 'parent')}
    rec.update({k: np.full((P, T, L, R, S), np.nan) for k in ('vi_is', 'vi_elbo', 'vi_kl', 'vi_logw_sd')})
    for pi, seed in enumerate(seeds):
        key = seed * 100_003 + 1_000 * c
        keep = landscape.trajectories(base, S, sorted(set(js) | {j - 1 for j in js}),
                                      landscape.generators(seed, c, dev)['traj'])
        for ti, (t, j) in enumerate(zip(ts, js)):
            t0 = time.time()
            xj, _, eps, z = keep[j]
            zp = keep[j - 1][3]
            dd = float(np.abs(base.logp(z).cpu().numpy() - od['tweedie'][pi, ti]).max())
            info['replay_tweedie_maxdiff'][f's{seed}_t{t}'] = dd
            if dd != 0.0:
                raise RuntimeError(f'Tweedie replay differs from odenoise.py at seed {seed}, t={t}: {dd}')
            jh = n - t // 2
            cz, cx, v = bridge_coef(diff.abar[j], diff.abar[jh])
            b, bp = cz * z + cx * xj, cz * zp + cx * xj
            for r in range(R):
                g = torch.Generator(dev).manual_seed(key + (700 if r == 0 else 1000 + 10 * r) + t)
                nz = torch.randn((S * N_SELF, d), generator=g, device=dev)
                # the expression of oan_offline.py's half estimator, so repetition 0 reproduces it bit for bit
                u = cz * z.repeat_interleave(N_SELF, 0) + cx * xj.repeat_interleave(N_SELF, 0) + math.sqrt(v) * nz
                _, _, x0u = base.mean(u, jh)
                rec['self'][pi, ti, r] = base.logp(x0u).view(S, N_SELF).cpu().numpy()
                g = torch.Generator(dev).manual_seed(key + 1100 + 10 * r + t)
                nz = torch.randn((S * N_SELF, d), generator=g, device=dev)
                u = bp.repeat_interleave(N_SELF, 0) + math.sqrt(v) * nz
                rec['parent'][pi, ti, r] = readings(diff, clf, c, u, jh).view(S, N_SELF).cpu().numpy()
            info['self_vs_half_maxdiff'][f's{seed}_t{t}'] = float(np.abs(rec['self'][pi, ti, 0] - half[pi, ti]).max())
            for li, (J, nJ) in enumerate(plans):
                for r in range(R):
                    g = torch.Generator(dev).manual_seed(key + 1200 + 100 * J + 10 * r + t)
                    mu, ls = fit(diff, clf, c, b, v, jh, J, g)
                    e = torch.randn((S, nJ, d), generator=g, device=dev)
                    sig = ls.exp()
                    u = (mu[:, None] + sig[:, None] * e).reshape(S * nJ, d)
                    lp = readings(diff, clf, c, u, jh).view(S, nJ)
                    ud = mu.double()[:, None] + sig.double()[:, None] * e.double()
                    log_b = -0.5 * ((ud - b.double()[:, None]) ** 2).sum(-1) / v - 0.5 * d * math.log(v)
                    log_q = (-0.5 * e.double() ** 2 - ls.double()[:, None]).sum(-1)
                    lw = log_b - log_q
                    kl = gauss_kl(mu, ls, b, v)
                    rec['vi_is'][pi, ti, li, r] = (torch.logsumexp(lp + lw, 1) - math.log(nJ)).cpu().numpy()
                    rec['vi_elbo'][pi, ti, li, r] = (lp.mean(1) - kl).cpu().numpy()
                    rec['vi_kl'][pi, ti, li, r] = kl.cpu().numpy()
                    rec['vi_logw_sd'][pi, ti, li, r] = lw.std(1).cpu().numpy() if nJ > 1 else np.zeros(S)
            torch.cuda.synchronize()
            info['seconds'][f's{seed}_t{t}'] = round(time.time() - t0, 1)
            print(json.dumps({'class': c, 'seed': seed, 't': t, 'seconds': info['seconds'][f's{seed}_t{t}'],
                              'self_vs_half': info['self_vs_half_maxdiff'][f's{seed}_t{t}'],
                              'kl_mean': [float(rec['vi_kl'][pi, ti, li].mean()) for li in range(L)]}), flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f'mgps_offline_c{c}.npz', **rec, seeds=np.array(seeds), ts=np.array(ts),
                        Js=np.array([p[0] for p in plans]), ns=np.array([p[1] for p in plans]))
    (out / f'mgps_offline_c{c}.json').write_text(json.dumps(info, indent=1))


if __name__ == '__main__':
    main()
