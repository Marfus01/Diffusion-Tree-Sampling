"""ODE-endpoint-plus-noise scores and one-step-children scores at the ESS events of FK + DAS, and the ESS-skip control
(ODE 终点加噪救回的端到端检验). Chain, potential, ESS trigger and output as lavr.LASampler; every log psi is the tempered
beta_j lambda log p(c | x0c) of wave1.Model.

Notation at an event of a run at state j (t = n - j): W_i the normalized weights, psi_i = psi_j(x_i), a_i = W_i / psi_i.

Score events (spec kind 'score', config '<est>-<who>_<est args>[+r0.5]'), at events with t in [T_LO, T_HI]:
  who      'k': one systematic draw by W (rgen) gives the plug-in killed set D = {o_i = 0}; the nodes of D are scored.
           'a': every node is scored.
  est      'ode' (args m<m>o<k>n<F> with s' = t - k, or m<m>f<s>n<F> with fixed s' = s): z_m is the clipped
           deterministic DDIM (eta = 0) from x_i to the terminal time over cheap_lookahead.grid(j, n, m), started from
           the main-chain U-Net output eps(x_i) kept at state j (cheap_lookahead.ddim_path, as odenoise.py; m - 1
           passes); x^(f) = sqrt(abar[j_s]) z_m + sqrt(1 - abar[j_s]) e_f at the state j_s = n - s', f = 1..F, and
           H_i = mean_f psi_{j_s}(x^(f)) with the tempered potential of state j_s (F passes). Cost m - 1 + F passes.
           'ch' (args N<N>): N one-step base children y = mu(x_i) + sigma_j e from the cached mu(x_i), H_i = mean of
           the tempered psi_{j+1}(y) (N passes).
           The noises e come from the sampler's own generator ogen, used by nothing else, so the scores are
           independent of the main chain, of the selection uniforms and of the pilots and regenerated blocks.
  select   H_i = psi_i for nodes not scored; b_i = a_i H_i, with the cap: H_i of scored nodes lowered until
           K b_i / sum_j b_j <= CAP (rr.cap_scores). A fresh systematic draw by b; the selected parent stays at j
           (lavr 'stay'): log w = log a_i + log psi_i - log b_i, the main loop continues from it with its own noise and
           the ESS check resumes at j + 1.
  +r0.5    events with t in [7, T_LO - 1] are the rescue events of rr.py's 0.5 tier (uncapped, regeneration
           continuation that skips the ESS check for its k steps); with '+r0.5' only.
  Every other event is the plain resampling by W.
ESS-skip control (kind 'skip', config 'skip0.5'): at events with t in a segment of rr.TIERS['0.5'] the plain
  resampling by W, after which the ESS is not checked up to state min(j + k, n - 1), k of the segment, as after the
  rescue's regeneration; no pilots, the main loop propagates the run with its own noise.
Other configs (base, kp, lavr, rr configs) run as rr.RRSampler.
NFE counts every U-Net pass; the score passes of an event are 'nfe_score'.
"""
import math

import torch

from cheap_lookahead import ddim_path, grid
from lavr import LASampler, spearman_rows
from rr import CAP, TIERS, RRSampler, cap_scores, parse as rr_parse, summary as rr_summary
from wave1 import block, systematic_rows

T_HI, T_LO = 29, 21
OGEN_OFFSET = 104_729


def parse(cfg):
    if cfg.startswith(('ode-', 'ch-')):
        est, rest = cfg.split('-', 1)
        rest, _, extra = rest.partition('+')
        who, args = rest.split('_', 1)
        if who not in ('k', 'a') or extra not in ('', 'r0.5'):
            raise ValueError(cfg)
        spec = {'kind': 'score', 'est': est, 'who': who, 'cap': CAP, 'rescue': extra == 'r0.5'}
        if est == 'ode':
            m, rest2 = args[1:].split('o') if 'o' in args else args[1:].split('f')
            s, F = rest2.split('n')
            spec.update({'m': int(m), 'F': int(F), 's_off': int(s) if 'o' in args else None,
                         's_fix': int(s) if 'f' in args else None})
        else:
            if not args.startswith('N'):
                raise ValueError(cfg)
            spec['N'] = int(args[1:])
        return spec
    if cfg == 'skip0.5':
        return {'kind': 'skip', 'tier': '0.5'}
    return rr_parse(cfg)


class _Passes:
    """cheap_lookahead.ddim_path's base: microbatched diff.mean counted in the model's NFE."""

    def __init__(self, model):
        self.m, self.diff = model, model.diff

    @torch.no_grad()
    def mean(self, x, i):
        b = self.m.batch
        out = [self.diff.mean(x[c:c + b].view(-1, *self.diff.shape), i) for c in range(0, x.shape[0], b)]
        self.m.nfe += x.shape[0]
        return tuple(torch.cat([o[k].flatten(1) for o in out]) for k in range(3))


class ORSampler(RRSampler):
    """R independent runs of K particles, one config spec (module docstring)."""

    def __init__(self, model, spec, R, K, seed_key, k_draw, pilot_bf16=False):
        super().__init__(model, spec, R, K, seed_key, k_draw, pilot_bf16=pilot_bf16)
        self.ogen = torch.Generator(self.dev).manual_seed(seed_key + OGEN_OFFSET)
        self.keep_eps = spec['kind'] == 'score' and spec['est'] == 'ode'
        self.eps = None

    def main_eval(self, s, j):
        if not self.keep_eps:
            return super().main_eval(s, j)
        mu, lr = self.m.eval(self.x[s], j, keep_eps=True)
        if self.eps is None:
            self.eps = torch.empty_like(self.x)
        self.eps[s] = self.m.eps_last
        return mu, lr

    def plain(self, j, rows, ess_before):
        spec = self.spec
        self.spec = {'kind': 'base'}
        try:
            LASampler.event(self, j, rows, ess_before)
        finally:
            self.spec = spec
        self.events[-1]['plain'] = True

    def event(self, j, rows, ess_before):
        sp, t = self.spec, self.n - j
        if sp['kind'] == 'score':
            if T_LO <= t <= T_HI:
                return self.score_event(j, rows, ess_before)
            seg = next((g for g in TIERS['0.5'] if g[1] <= t <= g[0]), None) if sp['rescue'] and t < T_LO else None
            if seg is None:
                return self.plain(j, rows, ess_before)
            self.spec = {'kind': 'rescue', 'tier': '0.5', 'cap': None}
            try:
                return self.rescue_event(j, rows, ess_before, seg)
            finally:
                self.spec = sp
        if sp['kind'] == 'skip':
            seg = next((g for g in TIERS[sp['tier']] if g[1] <= t <= g[0]), None)
            self.plain(j, rows, ess_before)
            if seg is not None:
                jp = min(j + seg[3], self.n - 1)
                self.skip[rows] = jp
                self.events[-1].update({'plain': False, 'skip_to': jp, 'k': jp - j})
            return None
        return super().event(j, rows, ess_before)

    # ---- scores ----

    def ode_scores(self, g, j):
        sp, n, F = self.spec, self.n, self.spec['F']
        t = n - j
        s_t = sp['s_fix'] if sp['s_fix'] is not None else t - sp['s_off']
        js = n - s_t
        if not j < js <= n - 1:
            raise ValueError(f'target time {s_t} not below t = {t}')
        x, eps = self.x[g], self.eps[g]
        if sp['m'] == 1:
            z = self.diff.x0_hat(x, eps, j).clamp(-1, 1)
        else:
            z = ddim_path(_Passes(self.m), x, eps, grid(j, n, sp['m']), 0.0, None)
        a = self.diff.abar[js]
        e = torch.randn((g.numel() * F, self.d), generator=self.ogen, device=self.dev)
        xs = math.sqrt(a) * z.repeat_interleave(F, 0) + math.sqrt(1 - a) * e
        _, lr = self.m.eval(xs, js)
        return torch.logsumexp(lr.view(-1, F), 1) - math.log(F)

    def child_scores(self, g, j):
        N = self.spec['N']
        par = g.repeat_interleave(N)
        _, _, lr = block(self.m, self.mu[par], torch.full((par.numel(),), j, device=self.dev, dtype=torch.long), j + 1,
                         lambda i, s: torch.randn((s.numel(), self.d), generator=self.ogen, device=self.dev))
        return torch.logsumexp(lr.view(-1, N), 1) - math.log(N)

    def score_event(self, j, rows, ess_before):
        K, sp, dev = self.K, self.spec, self.dev
        r = rows.numel()
        sel = self.slots(rows)
        nfe0, clf0 = self.m.nfe, self.m.clf_calls
        offs = (torch.arange(r, device=dev) * K)[:, None]
        lwn = torch.log_softmax(self.lw[sel].view(r, K), 1)
        lr_s = self.lr[sel].view(r, K)
        la = lwn - lr_s
        if sp['who'] == 'k':
            loc1 = systematic_rows(lwn, K, self.rgen)
            dead = torch.zeros((r, K), dtype=torch.long, device=dev).scatter_add_(1, loc1, torch.ones_like(loc1)) == 0
            scored = dead
        else:
            dead = None
            scored = torch.ones((r, K), dtype=torch.bool, device=dev)
        sidx = scored.flatten().nonzero().squeeze(1)
        log_h = lr_s.flatten().clone()
        if sidx.numel():
            g = sel[sidx]
            log_h[sidx] = self.ode_scores(g, j) if sp['est'] == 'ode' else self.child_scores(g, j)
        nfe_sc = self.m.nfe - nfe0
        log_h = log_h.view(r, K)
        log_b = la + log_h
        capped = torch.zeros_like(scored)
        if sp['cap'] is not None:
            log_b, capped = cap_scores(log_b, scored, sp['cap'], K)
        p_b = torch.softmax(log_b, 1)
        tv = 0.5 * (p_b - lwn.exp()).abs().sum(1)
        low = lwn.exp() * K < 1
        rho = torch.full((r,), float('nan'), dtype=torch.float64, device=dev)
        for q in range(r):
            m = scored[q]
            if int(m.sum()) >= 3:
                rho[q] = spearman_rows(log_h[q, m][None], lr_s[q, m][None])[0]
        loc = systematic_rows(log_b, K, self.rgen)
        pl = (loc + offs).flatten()
        idx = sel[pl]
        new_lw = la.flatten()[pl] + lr_s.flatten()[pl] - log_b.flatten()[pl]
        self.take(sel, idx)
        self.lw[sel] = new_lw
        w = torch.softmax(new_lw.view(r, K), 1)
        sc_sel = scored.flatten()[pl].view(r, K)
        ev = {'state': j, 'runs': r, 'ess_before': float(ess_before.mean()), 'score': True,
              'scored_frac': float(scored.double().mean()), 'nfe_score': nfe_sc, 'nfe_moves': nfe_sc,
              'clf_moves': self.m.clf_calls - clf0, 'capped': float(capped.double().sum(1).mean()),
              'tv_sel': float(tv.mean()),
              'scored_slots': float(sc_sel.double().sum(1).mean()),
              'low_slots': float(low.flatten()[pl].view(r, K).double().sum(1).mean()),
              'log_h_minus_psi': float((log_h - lr_s)[scored].mean()) if sidx.numel() else 0.0,
              'n_parents': float(torch.tensor([torch.unique(v).numel() for v in loc]).double().mean()),
              'ess_after_frac': float((1 / (w * w).sum(1) / K).mean())}
        if dead is not None:
            ev['dead_frac'] = float(dead.double().mean())
            ev['rescued_slots'] = ev['scored_slots']
            ev['rescued_distinct'] = float(torch.tensor(
                [torch.unique(loc[q][sc_sel[q]]).numel() for q in range(r)], dtype=torch.float64).mean())
        ok = torch.isfinite(rho)
        if ok.any():
            ev['rho_h_psi'] = float(rho[ok].mean())
            ev['rho_h_psi_runs'] = int(ok.sum())
        self.xl[sel], self.ml[sel], self.lrl[sel], self.lwl[sel] = self.x[sel], self.mu[sel], self.lr[sel], self.lw[sel]
        self.last[rows] = j
        self.n_res[rows] += 1
        self.events.append(ev)


def summary(events):
    """rr.summary plus run-weighted means of the score and skip diagnostics."""
    out = rr_summary(events)
    if not events:
        return out
    for key in ('scored_frac', 'scored_slots', 'low_slots', 'log_h_minus_psi'):
        ks = [(float(e[key]), e['runs']) for e in events if key in e]
        if ks:
            out[key] = sum(v * q for v, q in ks) / sum(q for _, q in ks)
    out['nfe_score'] = sum(e.get('nfe_score', 0) for e in events)
    out['n_skip_events'] = sum(e['runs'] for e in events if 'skip_to' in e)
    return out
