"""All-node scores at the ESS events of FK + DAS with per-run random streams (ODE 终点加噪全节点打分的修正与 bridge
变体). Chain, potential, ESS trigger and output as orr.ORSampler; every config, including base, kp<m> and the rescue
tiers, runs under the stream scheme below.

Random streams. The initial noise and the main-chain step noise come from the sampler's generator as before (the step
noise of all P slots is drawn at every step, lavr.LASampler.run). Every run q has three generators of its own, seeded
from numpy SeedSequence([seed_key, q, purpose]) (seed_key encodes the seed, the class and K): the systematic offsets of
its events and its terminal draws (purpose 0, CPU), the rescue pilots and regenerated blocks (1) and the score noise (2).
The score passes of an event are evaluated run by run (each U-Net and classifier call holds the rows of one run and has
a shape fixed by the config), so a change in one run leaves the other runs of the set unchanged.

Notation at an event of a run at state j (t = n - j): W_i the normalized weights, psi_t(x_i) = p(c | x0c(x_i, j))^lambda,
the plug-in potential psi_t^beta_t, a_i = W_i / psi_t(x_i)^beta_t.

All-node score events (spec kind 'allscore'), at events with t in [T_LO, T_HI]; every other event is the plain
resampling by W. Every node of the run is scored:
  ode     (m, s', n) = settings(t): (min(8, t), t - 8, 16) at t >= 21 and (min(8, t), t - 4, 16) at t <= 20; '-half'
          configs s' = floor(t / 2), '-n<n>' configs n. z = x0c at the end of the clipped deterministic DDIM (eta = 0) from x_i over
          cheap_lookahead.grid(j, n, m), started from the main-chain U-Net output eps(x_i) kept at state j (m - 1
          passes); m = 1 ('-m1' configs): z = clip(x0_hat(x_i, eps(x_i))), the main chain's Tweedie mean, no pass.
          n states at j_s = n_steps - s' from N(c_z z + c_x x_i, v I) with e_f from the run's score stream:
            fwd     c_z = sqrt(abar_s), c_x = 0, v = 1 - abar_s                      (q(x_s' | x_0 = z))
            bridge  c_z = sqrt(abar_s) (1 - abar_t / abar_s) / (1 - abar_t),
                    c_x = sqrt(abar_t / abar_s) (1 - abar_s) / (1 - abar_t),
                    v = (1 - abar_s) (1 - abar_t / abar_s) / (1 - abar_t)            (q(x_s' | x_t = x_i, x_0 = z))
          with abar_t = abar[j] < abar_s = abar[j_s] (TFGDiffusion.abar, the cumulative alpha of the grid state).
          At s' = t - 1 with z = x0c(x_i) the bridge is the base step N(mu(x_i), sigma_j^2 I) itself (oan_check.py).
          Readings lambda log p(c | x0c(x^(f), j_s)) (n passes).
  mj      ('all-mj<M>n<N>') N independent trajectories from x_i to s' = floor(t / 2) in M jumps over the grid states
          i_k = j + round(k (j_s - j) / M), k = 0..M; a jump u -> v draws x_v from the bridge with z = clip(x0_hat(x_u))
          (the DDIM eta = 1 skip step; the first jump uses the main chain's eps(x_i), every later state one pass);
          readings lambda log p(c | x0c(x_s', j_s)) of the N endpoints (M N passes). M = 1 is the bridge with
          z = x0c(x_i), s' = floor(t / 2).
  pb      ('all-pb<k>n<N>') N independent trajectories of k_t = min(k, t - floor(t / 2) - 1) base steps from x_i (the first
          from the cached mu(x_i)) to x_s, s = t - k_t, then one bridge jump to l = floor(t / 2) anchored at
          z = clip(x0_hat(x_s)): U ~ q(x_l | x_0 = z, x_s); readings lambda log p(c | x0c(U, j_l)) ((k_t + 1) N passes).
  ch      N one-step base children y = mu(x_i) + sigma_j e from the cached mu(x_i); readings lambda log p(c | x0c(y, j + 1))
          (N passes).
  temper  't' (F1): log H_i = beta_t log((1/n) sum_f exp(reading_f)), the untempered mean raised to the power of the
          event time, on the scale of the plug-in psi_t^beta_t. 'sprime' ('-oldtemp' config): log H_i = log mean_f
          exp(beta_{s'} reading_f).
  select  b_i = a_i H_i, H_i lowered by water-filling until K b_i / sum_j b_j <= CAP (rr.cap_scores, every node
          eligible); systematic draw by b; the selected parent stays at j, log w = log a_i + beta_t log psi_t(x_i) -
          log b_i; the main loop continues from it with its own noise and the ESS check resumes at j + 1.
Verification variants (oan_check.py only), config '<cfg>@noscore' (the score range is empty: must equal base) and
'<cfg>@perturb0' (run 0's score stream reseeded: the other runs must be unchanged).
NFE counts every U-Net pass; the score passes of an event are 'nfe_score' (m - 1 + n per node for ode, N for ch, M N
for mj, (k_t + 1) N for pb).
"""
import math

import numpy as np
import torch

from cheap_lookahead import ddim_path, grid
from lavr import spearman_rows
from orr import ORSampler, _Passes, parse as orr_parse, summary as orr_summary
from rr import CAP, cap_scores
from wave1 import LABEL_T, N_EVAL, systematic_rows

T_HI, T_LO = 29, 7


def settings(t, half=False, n=16):
    """(m, s', n) of the ODE estimators at an event at time t; half: s' = floor(t / 2)."""
    return min(8, t), t // 2 if half else t - (8 if t >= 21 else 4), n


def parse(cfg):
    if not cfg.startswith('all-'):
        return orr_parse(cfg)
    name, _, test = cfg[4:].partition('@')
    if test not in ('', 'noscore', 'perturb0'):
        raise ValueError(cfg)
    spec = {'kind': 'allscore', 'cap': CAP, 'test': test or None, 'temper': 't', 'm1': False}
    if name.startswith('ch'):
        spec.update({'est': 'ch', 'N': int(name[2:])})
        return spec
    if name.startswith('mj') or name.startswith('pb'):
        a, N = name[2:].split('n')
        spec.update({'est': name[:2], 'M' if name.startswith('mj') else 'k': int(a), 'N': int(N)})
        return spec
    parts = name.split('-')
    nf = [p for p in parts[1:] if p.startswith('n')]
    if parts[0] not in ('fwd', 'bridge') or not set(parts[1:]) - set(nf) <= {'m1', 'oldtemp', 'half'} or len(nf) > 1:
        raise ValueError(cfg)
    spec.update({'est': 'ode', 'noise': parts[0], 'm1': 'm1' in parts, 'half': 'half' in parts,
                 'n': int(nf[0][1:]) if nf else 16, 'temper': 'sprime' if 'oldtemp' in parts else 't'})
    return spec


def bridge_coef(a_t, a_s):
    """(c_z, c_x, v) of q(x_s' | x_t, x_0 = z) = N(c_z z + c_x x_t, v I), abar_t < abar_s."""
    return (math.sqrt(a_s) * (1 - a_t / a_s) / (1 - a_t), math.sqrt(a_t / a_s) * (1 - a_s) / (1 - a_t),
            (1 - a_s) * (1 - a_t / a_s) / (1 - a_t))


def stream_seed(seed_key, q, purpose):
    return int(np.random.SeedSequence([seed_key, q, purpose]).generate_state(1, np.uint64)[0] >> np.uint64(1))


class OASampler(ORSampler):
    """R independent runs of K particles, one config spec (module docstring)."""

    def __init__(self, model, spec, R, K, seed_key, k_draw, pilot_bf16=False):
        super().__init__(model, spec, R, K, seed_key, k_draw, pilot_bf16=pilot_bf16)
        self.keep_eps = spec['kind'] == 'allscore' and spec['est'] in ('ode', 'mj')
        self.sel_gens = [torch.Generator().manual_seed(stream_seed(seed_key, q, 0)) for q in range(R)]
        self.pil_gens = [torch.Generator(self.dev).manual_seed(stream_seed(seed_key, q, 1)) for q in range(R)]
        self.sco_gens = [torch.Generator(self.dev).manual_seed(stream_seed(seed_key, q, 2)) for q in range(R)]
        if spec.get('test') == 'perturb0':
            self.sco_gens[0].manual_seed(stream_seed(seed_key, 0, 99))
        self.rgen = self.uniforms
        self.ev_rows = None

    # ---- per-run streams ----

    def uniforms(self, r):
        """[r, 1] float64 offsets of a systematic draw over the rows of the current event, each from its run's stream."""
        assert self.ev_rows is not None and len(self.ev_rows) == r
        return torch.cat([torch.rand((1, 1), generator=self.sel_gens[q], dtype=torch.float64) for q in self.ev_rows])

    def per_run_randn(self, gens, owner):
        """Standard normal rows [B, d] for rows owned by the runs owner [B] (non-decreasing): each run's rows are
        consecutive draws from its own generator."""
        runs, cnt = torch.unique_consecutive(owner, return_counts=True)
        return torch.cat([torch.randn((int(c), self.d), generator=gens[int(q)], device=self.dev)
                          for q, c in zip(runs.tolist(), cnt.tolist())])

    def pilot_noise_of(self, owner):
        return lambda i, s: self.per_run_randn(self.pil_gens, owner[s])

    def event(self, j, rows, ess_before):
        self.ev_rows = rows.tolist()
        try:
            sp = self.spec
            if sp['kind'] != 'allscore':
                return super().event(j, rows, ess_before)
            if T_LO <= self.n - j <= T_HI and sp['test'] != 'noscore':
                return self.allscore_event(j, rows, ess_before)
            return self.plain(j, rows, ess_before)
        finally:
            self.ev_rows = None

    def finish(self):
        """wave1.Sampler.finish with each run's K terminal draws from its own stream."""
        R, K, dev = self.R, self.K, self.dev
        lw = self.lw.view(R, K)
        w = torch.softmax(lw, 1)
        ess = 1.0 / (w * w).sum(1)
        n_fam = {}
        for u, lab in self.labels.items():
            vals = []
            for q in range(R):
                _, inv = torch.unique(lab[q * K:(q + 1) * K], return_inverse=True)
                a = torch.zeros(K, dtype=w.dtype, device=dev).index_add_(0, inv, w[q])
                vals.append(float(1 / (a * a).sum()))
            n_fam[u] = vals
        wc = w.cpu()
        draws = torch.cat([torch.multinomial(wc[q], self.k_draw, replacement=True, generator=self.sel_gens[q]) + q * K
                           for q in range(R)])[:N_EVAL]
        return {'x0': self.mu, 'lr': self.lr, 'log_w': lw, 'ess': ess.tolist(), 'n_fam': n_fam, 'draws': draws,
                'n_resample': self.n_res.tolist(), 'events': self.events}

    # ---- scores ----

    def readings(self, g, j):
        """[K, n] (ode) or [K, N] (ch) readings of the K slots g of one run at an event at state j (see docstring)."""
        sp, n, diff = self.spec, self.n, self.diff
        owner = torch.full((g.numel(),), int(g[0]) // self.K, device=self.dev, dtype=torch.long)
        if sp['est'] == 'ch':
            N = sp['N']
            y = self.mu[g].repeat_interleave(N, 0) + diff.sigma(j) * self.per_run_randn(self.sco_gens,
                                                                                         owner.repeat_interleave(N))
            _, lr = self.m.eval(y, j + 1, temper=False)
            return lr.view(-1, N)
        t = n - j
        if sp['est'] == 'mj':
            return self.multi_jump(g, owner, j)
        if sp['est'] == 'pb':
            return self.pilot_bridge(g, owner, j)
        m, s_t, F = settings(t, sp['half'], sp['n'])
        js = n - s_t
        x, eps = self.x[g], self.eps[g]
        if sp['m1']:
            z = diff.x0_hat(x, eps, j).clamp(-1, 1)
        else:
            z = ddim_path(_Passes(self.m), x, eps, grid(j, n, m), 0.0, None)
        e = self.per_run_randn(self.sco_gens, owner.repeat_interleave(F))
        a_s, a_t = diff.abar[js], diff.abar[j]
        assert a_t < a_s
        c_z, c_x, v = (math.sqrt(a_s), 0.0, 1 - a_s) if sp['noise'] == 'fwd' else bridge_coef(a_t, a_s)
        xs = c_z * z.repeat_interleave(F, 0) + math.sqrt(v) * e
        if c_x:
            xs = xs + c_x * x.repeat_interleave(F, 0)
        _, lr = self.m.eval(xs, js, temper=sp['temper'] == 'sprime')
        return lr.view(-1, F)

    def multi_jump(self, g, owner, j):
        sp, n, diff = self.spec, self.n, self.diff
        M, N = sp['M'], sp['N']
        js = n - (n - j) // 2
        pts = [j + round(k * (js - j) / M) for k in range(M + 1)]
        x, eps = self.x[g].repeat_interleave(N, 0), self.eps[g].repeat_interleave(N, 0)
        own = owner.repeat_interleave(N)
        for u, v in zip(pts[:-1], pts[1:]):
            c_z, c_x, var = bridge_coef(diff.abar[u], diff.abar[v])
            x = c_z * diff.x0_hat(x, eps, u).clamp(-1, 1) + c_x * x + math.sqrt(var) * self.per_run_randn(self.sco_gens, own)
            if v != js:
                _, eps, _ = _Passes(self.m).mean(x, v)
        _, lr = self.m.eval(x, js, temper=False)
        return lr.view(-1, N)

    def pilot_bridge(self, g, owner, j):
        sp, n, diff = self.spec, self.n, self.diff
        t, N = n - j, sp['N']
        jl = n - t // 2
        k = min(sp['k'], jl - j - 1)
        own = owner.repeat_interleave(N)
        mu = self.mu[g].repeat_interleave(N, 0)
        for i in range(j, j + k):
            x = mu + diff.sigma(i) * self.per_run_randn(self.sco_gens, own)
            mu, eps, _ = _Passes(self.m).mean(x, i + 1)
        c_z, c_x, var = bridge_coef(diff.abar[j + k], diff.abar[jl])
        u = c_z * diff.x0_hat(x, eps, j + k).clamp(-1, 1) + c_x * x + math.sqrt(var) * self.per_run_randn(self.sco_gens, own)
        _, lr = self.m.eval(u, jl, temper=False)
        return lr.view(-1, N)

    def allscore_event(self, j, rows, ess_before):
        K, sp, dev = self.K, self.spec, self.dev
        r = rows.numel()
        sel = self.slots(rows)
        nfe0, clf0 = self.m.nfe, self.m.clf_calls
        offs = (torch.arange(r, device=dev) * K)[:, None]
        lwn = torch.log_softmax(self.lw[sel].view(r, K), 1)
        lr_s = self.lr[sel].view(r, K)
        la = lwn - lr_s
        rd = torch.cat([self.readings(sel[q * K:(q + 1) * K], j) for q in range(r)])
        log_m = torch.logsumexp(rd, 1) - math.log(rd.shape[1])
        log_h = (self.m.beta[j] * log_m if sp['temper'] == 't' else log_m).view(r, K)
        nfe_sc = self.m.nfe - nfe0
        log_b, capped = cap_scores(la + log_h, torch.ones((r, K), dtype=torch.bool, device=dev), sp['cap'], K)
        p_b = torch.softmax(log_b, 1)
        tv = 0.5 * (p_b - lwn.exp()).abs().sum(1)
        low = lwn.exp() * K < 1
        rho = spearman_rows(log_h, lr_s)
        loc = systematic_rows(log_b, K, self.rgen)
        pl = (loc + offs).flatten()
        idx = sel[pl]
        new_lw = la.flatten()[pl] + lr_s.flatten()[pl] - log_b.flatten()[pl]
        self.take(sel, idx)
        self.lw[sel] = new_lw
        w = torch.softmax(new_lw.view(r, K), 1)
        ev = {'state': j, 'runs': r, 'ess_before': float(ess_before.mean()), 'score': True, 'scored_frac': 1.0,
              'nfe_score': nfe_sc, 'nfe_moves': nfe_sc, 'clf_moves': self.m.clf_calls - clf0,
              'capped': float(capped.double().sum(1).mean()), 'tv_sel': float(tv.mean()),
              'scored_slots': float(K), 'low_slots': float(low.flatten()[pl].view(r, K).double().sum(1).mean()),
              'log_h_minus_psi': float((log_h - lr_s).mean()),
              'n_parents': float(torch.tensor([torch.unique(v).numel() for v in loc]).double().mean()),
              'ess_after_frac': float((1 / (w * w).sum(1) / K).mean())}
        ok = torch.isfinite(rho)
        if ok.any():
            ev['rho_h_psi'] = float(rho[ok].mean())
            ev['rho_h_psi_runs'] = int(ok.sum())
        self.xl[sel], self.ml[sel], self.lrl[sel], self.lwl[sel] = self.x[sel], self.mu[sel], self.lr[sel], self.lw[sel]
        self.last[rows] = j
        self.n_res[rows] += 1
        self.events.append(ev)


summary = orr_summary
assert LABEL_T and all(not T_LO <= u <= T_HI for u in LABEL_T)  # no label state inside the score range
