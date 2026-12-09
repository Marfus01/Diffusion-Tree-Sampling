"""Readout rules, budget allocations and estimators of M_t (中点 bridge 估值的超参与同预算比较), shared by the offline
driver (bt_offline.py), the end-to-end sampler (btn.py) and the analysis (bt_select.py, bt_summary.py).

Times: t = n - j for the grid state j (n = 50); time 0 is x_0 with abar = 1. abar_s > abar_t for s < t.
z_t = clip(x0_hat(x_t)) (the main chain's cached Tweedie mean), eps^c(z) = (x_t - sqrt(abar_t) z) / sqrt(1 - abar_t).

Readout rules s(t) (RULES, in the fixed tie order):
  r<rho>  s = max(1, min(t - 1, floor(rho t)))       rho in 0.5, 0.4, 0.6, 0.3, 0.7, 0.2, 0.1 (floor in integers)
  a<s0>   s = min(t - 1, s0)                          s0 in 8, 4, 12
  x<x>    s = max(1, t - x)                           x in 4, 8, 2, 16
  old     s = t - 8 (t >= 21), max(1, t - 4) (t <= 20)
Allocations at budget B (extra U-Net passes per node per event), d_t = t - s, D_B the positive divisors of B:
  oj        one-jump bridge from z_t, n = B
  ode m     m_t = min(m, t), endpoint z^(m_t) of the clipped deterministic DDIM over cheap_lookahead.grid(j, n, m_t)
            (m_t - 1 passes), n_t = B + 1 - m_t one-jump draws from it
  mj J      J_t = max{q in D_B: q <= min(J, d_t)}, n_t = B / J_t trajectories of J_t jumps over the times
            t - round(k d_t / J_t), each jump re-predicting z at its state (J_t passes per trajectory)
  pb k      k_t = max{q in D_B: q <= min(k + 1, d_t)} - 1, n_t = B / (k_t + 1) trajectories of k_t base steps, then one
            jump to s anchored at that state's clipped x0 prediction ((k_t + 1) passes per trajectory)
  ch        one-step children y = mu(x_t) + sigma_t e, N = B, reading psi_{t-1}
  J_t = 1 and k_t = 0 are the one-jump bridge from z_t (same kernel, same readings). At eta = 1 a jump of one grid
  step from a state's own clipped prediction is the base step, so a multi-jump path whose jumps before the last are
  all one step long is the pilot path with k = J_t - 1 (same kernel); likewise the point-endpoint variants at u = 0 are
  the eta = 1 bridge from the same endpoint.
Jump kernel (DDIM-eta, eta shared by every jump; pilot base steps keep the base kernel): from x at time t_a with
endpoint z to time t_b < t_a, var = eta^2 v(t_b, t_a), v(s, t) = (1 - abar_s)(1 - abar_t / abar_s) / (1 - abar_t),
  U = sqrt(abar_b) z + sqrt(1 - abar_b - var) eps^c(z) + sqrt(var) xi;
at eta = 1 it is the forward bridge q(x_s | x_t, x_0 = z).
Variants on an oj / ode endpoint z (same n_t and cost):
  fwd     U = sqrt(abar_s) z + sqrt(1 - abar_s) xi
  ptraw   u = max(0, 2 s - t), x_u = sqrt(abar_u) z + sqrt(1 - abar_u) eps^c(z), U ~ q(x_s | x_u, x_t) (variance omega(u))
  ptcor   U = sqrt(abar_s) z + sqrt(1 - abar_s - omega(u)) eps^c(z) + sqrt(omega(u)) xi (DDIM-eta(u; t, s))
  taycap, tayln   Taylor closed forms on the Gaussian jump kernel N(b, var I) of the config (b its mean): a = log psi_s(b),
          g = grad_u log psi_s(u) at b, sigma = sqrt(var) |g|; capped log(e^{a + sigma^2/2} Phi(-(a + sigma^2)/sigma)
          + Phi(a / sigma)), log-normal a + sigma^2/2 (both a at sigma = 0). m_t forward passes and one backward pass.
          On ch: b = mu(x_t), var = sigma_t^2, reading psi_{t-1} (one forward, one backward).
Readings are untempered log p(c | x0c(U, s)) (lambda = 1); the estimate is log M = log mean exp(readings), the score
log H = beta_t log M.
Noise: noise(f, step) gives the standard normal [N, d] of trajectory f at its step; draws are trajectory-major, so a
computation with fewer trajectories reproduces the first columns of a larger one.
"""
import math
import zlib

import numpy as np
import torch

from cheap_lookahead import ddim_path, grid

N_STEPS = 50
RHOS = (5, 4, 6, 3, 7, 2, 1)                 # tenths, tie order
ABS = (8, 4, 12)
REL = (4, 8, 2, 16)
RULES = tuple(f'r0.{r}' for r in RHOS) + tuple(f'a{s}' for s in ABS) + tuple(f'x{x}' for x in REL) + ('old',)
RULE_RANK = {r: i for i, r in enumerate(RULES)}
BUDGETS = (1, 4, 8, 12)
ALLOCS = {
    1: (('oj', None),),
    4: (('oj', None), ('ode', 2), ('ode', 3), ('mj', 2), ('mj', 4), ('pb', 1), ('pb', 3)),
    8: (('oj', None), ('ode', 2), ('ode', 4), ('ode', 8), ('mj', 2), ('mj', 4), ('mj', 8), ('pb', 1), ('pb', 3)),
    12: (('oj', None), ('ode', 2), ('ode', 4), ('ode', 8), ('mj', 2), ('mj', 3), ('mj', 4), ('pb', 1), ('pb', 2),
         ('pb', 3)),
}
FAM_RANK = {'oj': 0, 'ode': 1, 'mj': 2, 'pb': 3}
ETAS = (1.0, 0.7, 0.5, 0.3)
ETA_RANK = {e: i for i, e in enumerate(ETAS)}
TAYLOR = ('taycap', 'tayln')


def rule_s(rule, t):
    if rule.startswith('r0.'):
        return max(1, min(t - 1, int(rule[3:]) * t // 10))
    if rule.startswith('a'):
        return min(t - 1, int(rule[1:]))
    if rule.startswith('x'):
        return max(1, t - int(rule[1:]))
    if rule == 'old':
        return t - 8 if t >= 21 else max(1, t - 4)
    raise ValueError(rule)


def divisors(B):
    return [q for q in range(1, B + 1) if B % q == 0]


def cfg_name(c):
    """Short name of a config dict {B, fam, p, rule, eta, var}."""
    a = c['fam'] + ('' if c.get('p') is None else str(c['p']))
    parts = [f"B{c['B']}", a]
    if c.get('rule'):
        parts.append(c['rule'])
    if c['fam'] != 'ch':
        parts.append(f"e{c.get('eta', 1.0):g}")
    if c.get('var'):
        parts.append(c['var'])
    return '-'.join(parts)


def tie_key(c):
    """Fixed tie order of complete configs: allocation family, its parameter, readout rule, eta."""
    return (FAM_RANK[c['fam']], c.get('p') or 0, RULE_RANK.get(c.get('rule'), 99), ETA_RANK.get(c.get('eta', 1.0), 9))


def effective(c, t):
    """Kernel of config c at an event at time t: (kernel dict, n_t, forward passes, backward passes) per node.
    The kernel dict identifies the readings (two configs with equal kernels at t share them)."""
    B, fam, var = c['B'], c['fam'], c.get('var')
    eta = float(c.get('eta', 1.0))
    if fam == 'ch':
        if var in TAYLOR:
            return {'kind': 'taych'}, 1, 1, 1
        assert var is None
        return {'kind': 'ch'}, B, B, 0
    s = rule_s(c['rule'], t)
    assert 1 <= s <= t - 1, (c, t, s)
    d = t - s
    if fam == 'oj':
        m_t, n = 1, B
    elif fam == 'ode':
        m_t = min(c['p'], t)
        n = B + 1 - m_t
    elif fam == 'mj':
        J = max(q for q in divisors(B) if q <= min(c['p'], d))
        n = B // J
        if J > 1:
            assert var is None and J * n == B and J <= d
            lengths = [a - b for a, b in zip(jump_times(t, s, J)[:-1], jump_times(t, s, J)[1:])]
            if eta == 1.0 and all(v == 1 for v in lengths[:-1]):
                return {'kind': 'pb', 'k': J - 1, 's': s, 'eta': eta}, n, B, 0
            return {'kind': 'mj', 'J': J, 's': s, 'eta': eta}, n, B, 0
        m_t = 1
    elif fam == 'pb':
        k = max(q for q in divisors(B) if q <= min(c['p'] + 1, d)) - 1
        n = B // (k + 1)
        if k > 0:
            assert var is None and (k + 1) * n == B and k < d
            return {'kind': 'pb', 'k': k, 's': s, 'eta': eta}, n, B, 0
        m_t = 1
    else:
        raise ValueError(c)
    assert n >= 1 and (m_t - 1) + n == B, (c, t, m_t, n)
    if var is None:
        return {'kind': 'oj', 'm': m_t, 's': s, 'eta': eta}, n, B, 0
    if var == 'fwd':
        return {'kind': 'fwd', 'm': m_t, 's': s}, n, B, 0
    if var in ('ptraw', 'ptcor'):
        u = max(0, 2 * s - t)
        if u == 0:
            return {'kind': 'oj', 'm': m_t, 's': s, 'eta': 1.0}, n, B, 0
        return {'kind': var, 'm': m_t, 's': s, 'u': u}, n, B, 0
    if var in TAYLOR:
        return {'kind': 'tay', 'm': m_t, 's': s, 'eta': eta}, 1, m_t, 1
    raise ValueError(var)


def kernel_key(k, rep=0):
    keys = [k['kind']] + [f'{f}={k[f]:g}' if isinstance(k[f], float) else f'{f}={k[f]}'
                          for f in ('m', 'J', 'k', 's', 'u', 'eta') if f in k]
    return ';'.join(keys + [f'r={rep}'])


def noise_key(k, rep=0):
    """Key of the noise of kernel k: the jump-type kernels (oj at any eta, fwd, ptraw, ptcor) from one endpoint to one
    readout time share their standard normal draws, so their comparisons are paired; other kernels use their own key."""
    if k['kind'] in ('oj', 'fwd', 'ptraw', 'ptcor'):
        return f"jump;m={k['m']};s={k['s']};r={rep}"
    return kernel_key(k, rep)


def check_all(extra=()):
    """Every (B, rule, allocation) and the variant configs in extra at t = 2..49: integer n_t >= 1, exact budget,
    jump times strictly decreasing, pilot steps ending before s. Raises on any violation; returns the count."""
    cnt = 0
    cfgs = [{'B': B, 'fam': f, 'p': p, 'rule': r, 'eta': 1.0} for B in BUDGETS for f, p in ALLOCS[B] for r in RULES]
    cfgs += [{'B': B, 'fam': 'ch'} for B in BUDGETS] + list(extra)
    for c in cfgs:
        for t in range(2, N_STEPS):
            k, n, fw, bw = effective(c, t)
            assert isinstance(n, int) and n >= 1
            if c.get('var') not in TAYLOR:
                assert fw == c['B'] and bw == 0, (c, t)
                if k['kind'] == 'oj':
                    assert (k['m'] - 1) + n == c['B']
                    if k['m'] > 1:
                        g = grid(N_STEPS - t, N_STEPS, k['m'])
                        assert all(b > a for a, b in zip(g[:-1], g[1:])) and g[-1] == N_STEPS - 1
                elif k['kind'] == 'mj':
                    ts = jump_times(t, k['s'], k['J'])
                    assert all(b < a for a, b in zip(ts[:-1], ts[1:])) and ts[-1] == k['s'] and k['J'] * n == c['B']
                elif k['kind'] == 'pb':
                    assert t - k['k'] > k['s'] and (k['k'] + 1) * n == c['B']
            cnt += 1
    return cnt


def jump_times(t, s, J):
    d = t - s
    return [t - round(i * d / J) for i in range(J + 1)]


# ---------------------------------------------------------------------------------------------------------- torch


class Net:
    """U-Net and classifier passes with counters. counter: an object with .nfe and .clf_calls (wave1.Model) that is
    also incremented, so end-to-end NFE includes every score pass."""

    def __init__(self, diff, clf, target, batch=2048, counter=None):
        self.diff, self.clf, self.target, self.batch, self.counter = diff, clf, target, batch, counter
        self.fwd = 0
        self.bwd = 0

    def _count(self, rows, clf):
        self.fwd += rows
        if self.counter is not None:
            self.counter.nfe += rows
            if clf:
                self.counter.clf_calls += rows

    @torch.no_grad()
    def mean(self, x, j):
        """(mu, eps, x0c) [N, d] at grid state j."""
        out = [self.diff.mean(x[c:c + self.batch].view(-1, *self.diff.shape), j)
               for c in range(0, x.shape[0], self.batch)]
        self._count(x.shape[0], False)
        return tuple(torch.cat([o[k].flatten(1) for o in out]) for k in range(3))

    @torch.no_grad()
    def read(self, x, j):
        """Untempered log p(c | x0c(x, j)) [N] float64."""
        lps = []
        for c in range(0, x.shape[0], self.batch):
            _, _, x0c = self.diff.mean(x[c:c + self.batch].view(-1, *self.diff.shape), j)
            lps.append(self.clf.logp(x0c.float())[:, self.target].double())
        self._count(x.shape[0], True)
        return torch.cat(lps)

    def read_grad(self, x, j):
        """(log p(c | x0c(x, j)) [N] float64, its gradient in x [N, d]) through the U-Net, the clip and the classifier."""
        lps, gs = [], []
        for c in range(0, x.shape[0], self.batch):
            u = x[c:c + self.batch].detach().clone().requires_grad_(True)
            xx = u.view(-1, *self.diff.shape)
            x0c = self.diff.x0_hat(xx, self.diff.eps(xx, j), j).clamp(-1, 1)
            lp = self.clf.logp(x0c.float())[:, self.target]
            g, = torch.autograd.grad(lp.sum(), u)
            for p in self.diff.unet.parameters():
                p.grad = None
            lps.append(lp.detach().double())
            gs.append(g.detach())
        self._count(x.shape[0], True)
        self.bwd += x.shape[0]
        return torch.cat(lps), torch.cat(gs)


def abar_time(diff, time):
    return 1.0 if time == 0 else diff.abar[diff.n_steps - time]


def v_st(a_s, a_t):
    return (1 - a_s) * (1 - a_t / a_s) / (1 - a_t)


def omega(a_u, a_s, a_t):
    return (1 - a_s / a_u) * (1 - a_t / a_s) / (1 - a_t / a_u)


def eps_c(x, z, a_t):
    return (x - math.sqrt(a_t) * z) / math.sqrt(1 - a_t)


def endpoint(net, x, eps, j, m):
    """z^(m) [N, d]: the clipped Tweedie mean (m = 1) or the clipped deterministic DDIM over grid(j, n, m)."""
    if m == 1:
        return net.diff.x0_hat(x, eps, j).clamp(-1, 1)
    return ddim_path(net, x, eps, grid(j, net.diff.n_steps, m), 0.0, None)


def jump(z, x, a_t, a_s, var, xi):
    """DDIM step with variance var from x (abar a_t) with endpoint z to abar a_s; rows of z, x match xi (None: the
    kernel mean)."""
    out = math.sqrt(a_s) * z + math.sqrt(max(1 - a_s - var, 0.0)) * eps_c(x, z, a_t)
    return out + math.sqrt(var) * xi if (var > 0 and xi is not None) else out


def stack_noise(noise, n, step):
    """[n N, d] trajectory-major noise of step `step` for trajectories 0..n-1."""
    return torch.cat([noise(f, step) for f in range(n)])


def log_phi(x):
    return torch.special.log_ndtr(x)


def taylor(a, sig2):
    """(capped, log-normal) log M from a = log psi(b) and sigma^2, float64 [N]."""
    sig = sig2.sqrt()
    ln = a + 0.5 * sig2
    safe = torch.where(sig > 0, sig, torch.ones_like(sig))
    cap = torch.logaddexp(ln + log_phi(-(a + sig2) / safe), log_phi(a / safe))
    return torch.where(sig > 0, cap, a), torch.where(sig > 0, ln, a)


def readings(net, k, n, x, eps, mu, j, noise, z_cache=None):
    """Readings of kernel k for the N nodes x [N, d] at state j (cached eps, mu): [N, n] float64 (log p values);
    for 'tay' / 'taych' [N, 4]: capped log M, log-normal log M, a, sigma^2 / 2. z_cache: {m: z^(m)} reused and filled
    for the endpoints (the endpoint passes are spent once per node however many kernels use it)."""
    diff = net.diff
    nS = diff.n_steps
    N = x.shape[0]
    t = nS - j
    kind = k['kind']
    if kind in ('ch', 'taych'):
        if kind == 'ch':
            y = mu.repeat(n, 1) + diff.sigma(j) * stack_noise(noise, n, 0)
            return net.read(y, j + 1).view(n, N).T
        a, g = net.read_grad(mu, j + 1)
        sig2 = (diff.sigma(j) ** 2) * g.double().pow(2).sum(1)
        cap, ln = taylor(a, sig2)
        return torch.stack([cap, ln, a, 0.5 * sig2], 1)
    s = k['s']
    js = nS - s
    a_t, a_s = diff.abar[j], diff.abar[js]
    assert a_t < a_s
    if kind == 'mj':
        J = k['J']
        times = jump_times(t, s, J)
        xs, e = x.repeat(n, 1), eps.repeat(n, 1)
        for step, (ta, tb) in enumerate(zip(times[:-1], times[1:])):
            ja, jb = nS - ta, nS - tb
            za = diff.x0_hat(xs, e, ja).clamp(-1, 1)
            aa, ab = diff.abar[ja], diff.abar[jb]
            xs = jump(za, xs, aa, ab, k['eta'] ** 2 * v_st(ab, aa), stack_noise(noise, n, step))
            if jb != js:
                _, e, _ = net.mean(xs, jb)
        return net.read(xs, js).view(n, N).T
    if kind == 'pb':
        kk = k['k']
        m_ = mu.repeat(n, 1)
        for step in range(kk):
            xs = m_ + diff.sigma(j + step) * stack_noise(noise, n, step)
            m_, e, zc = net.mean(xs, j + step + 1)
        jk = j + kk
        aa = diff.abar[jk]
        u = jump(zc, xs, aa, a_s, k['eta'] ** 2 * v_st(a_s, aa), stack_noise(noise, n, kk))
        return net.read(u, js).view(n, N).T
    m = k['m']
    if z_cache is not None and m in z_cache:
        z = z_cache[m]
    else:
        z = endpoint(net, x, eps, j, m)
        if z_cache is not None:
            z_cache[m] = z
    if kind == 'tay':
        var = k['eta'] ** 2 * v_st(a_s, a_t)
        b = jump(z, x, a_t, a_s, var, None)
        a, g = net.read_grad(b, js)
        sig2 = var * g.double().pow(2).sum(1)
        cap, ln = taylor(a, sig2)
        return torch.stack([cap, ln, a, 0.5 * sig2], 1)
    zr, xr = z.repeat(n, 1), x.repeat(n, 1)
    xi = stack_noise(noise, n, 0)
    if kind == 'oj':
        U = jump(zr, xr, a_t, a_s, k['eta'] ** 2 * v_st(a_s, a_t), xi)
    elif kind == 'fwd':
        U = math.sqrt(a_s) * zr + math.sqrt(1 - a_s) * xi
    elif kind in ('ptraw', 'ptcor'):
        a_u = abar_time(diff, k['u'])
        w = omega(a_u, a_s, a_t)
        if kind == 'ptcor':
            U = jump(zr, xr, a_t, a_s, w, xi)
        else:
            xu = math.sqrt(a_u) * zr + math.sqrt(1 - a_u) * eps_c(xr, zr, a_t)
            cu = math.sqrt(a_s / a_u) / (1 - a_s / a_u)
            ct = math.sqrt(a_t / a_s) / (1 - a_t / a_s)
            U = w * (cu * xu + ct * xr) + math.sqrt(w) * xi
    else:
        raise ValueError(kind)
    return net.read(U, js).view(n, N).T


def lme(r, dim=-1):
    return torch.logsumexp(r, dim) - math.log(r.shape[dim])


def seed_of(*parts):
    """63-bit seed from integers and strings (strings through crc32)."""
    ints = [p if isinstance(p, int) else zlib.crc32(str(p).encode()) for p in parts]
    return int(np.random.SeedSequence(ints).generate_state(1, np.uint64)[0] >> np.uint64(1))


class TrajNoise:
    """noise(f, step): trajectory f has its own generator seeded from (key..., f); its steps are consecutive draws."""

    def __init__(self, N, d, dev, *key):
        self.N, self.d, self.dev, self.key = N, d, dev, key
        self.gens = {}

    def __call__(self, f, step):
        g = self.gens.get(f)
        if g is None:
            g = self.gens[f] = [torch.Generator(self.dev).manual_seed(seed_of(*self.key, f)), 0]
        assert g[1] == step, (f, step, g[1])
        g[1] += 1
        return torch.randn((self.N, self.d), generator=g[0], device=self.dev)
