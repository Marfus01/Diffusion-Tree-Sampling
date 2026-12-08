"""Temporal reuse (scheme 2), deferred resampling and rescue of killed nodes at the ESS events of the lookahead chain
(lavr.py; 时间复用与被删节点救回的端到端检验). FK + DAS: every log psi below is the tempered beta_j lambda log p(c | x0c)
returned by wave1.Model, with psi = R(x_0) at the last state.

Notation at an event of a run at state j0 (t = n - j0): W_i the normalized weights, psi_i = psi_j0(x_i), a_i = W_i / psi_i.

Reuse windows (spec kind 'reuse', config 'rr-<pi>[+pil]_k<k>'):
  stage 1  pi = 'w': systematic counts o_i by W (the plug-in resampling); pi = 'u': o_i = 1 for every i (deferred
           resampling). Slot c of parent i gets log w = log(W_i / o_i); the main loop then propagates the K slots with
           the usual increments, so after tau steps w_c = v_c = a_i psi_{j0+tau}(c) / o_i. The killed parents
           D = {o_i = 0} keep (mu(x_i), log psi_i, log W_i, labels) as lazy candidates.
  window   ends at j_end = min(j0 + k, n - 2) (no window when j_end = j0: plain resampling). Inside it the ESS of the
           increments psi_j(c) / psi_j0(parent) (the weights of standard FK + DAS resampled at j0) is checked at every
           state; stage 2 runs at the first state where it falls below K / 2, else at j_end. No other resampling.
  stage 2  at state j (tau = j - j0 >= 1): candidates are the K slots with mass v_c and the lazy parents with score
             'plug' (default)  b_i = c_hat W_i,  c_hat = sum_c v_c / sum_{o_i > 0} W_i;
             '+pil' at events with t in PILOT_T: b_i = a_i H_i, H_i the mean of N_PIL pilots psi_{j_end}(Z) over
                    j_end - j0 base steps from x_i drawn at stage 1 (independent of the slots and of the catch-up).
           K systematic draws by mass from the union (slots first, then lazy parents in index order). A drawn slot gets
           r = 1; every drawn occurrence of a lazy parent gets its own fresh tau-step base path X and
           r = a_i psi_j(X) / b_i. New log w = log r (the factor S / K, S the total mass, is common to the run).
Rescue (kind 'rescue', config 'resc<tier>[cap]'): at events with t in a tier segment (TIERS: t range, n pilots,
  k steps, prescreen phi), one systematic draw by W gives the plug-in killed set D (o_i = 0); the ceil(phi |D|) nodes of
  D with the largest W get n pilots of k base steps each (k capped at n - 1 - j0), H_i = mean of the tempered
  psi_{j0+k}(Z); every other node keeps H_i = psi_i. With 'cap', H_i of piloted nodes is lowered until
  K a_i H_i / sum_j a_j H_j <= CAP (water-filling within the run). A fresh systematic draw by a_i H_i selects the
  parents; regeneration continuation as lavr la-regen: each selected parent walks k new base steps to j0 + k,
  log w = log a_i + log psi_{j0+k}(z) - log(a_i H_i), the run moves to j0 + k and its ESS is next checked after it.
  Outside the segments the event is the plain resampling by W.
Other configs (base, kp<m>, lavr configs) run as lavr.LASampler; base and kp are bit-identical to it.
NFE counts every U-Net pass (main chain, pilots, catch-up paths, regenerated blocks). With pilot_bf16 only the pilot
passes run under bf16 autocast; catch-up paths and regenerated blocks enter the chain and keep the default precision.
Labels for N_fam(u) at state n - u (lavr convention): a catch-up occurrence gets a new label for a label state inside
(j0, j), its lazy parent's label for an earlier one, and one new label per lazy parent when the label state is j0.
"""
import math

import torch

from lavr import LASampler, parse as la_parse, seg_lse, summary as la_summary
from wave1 import LABEL_T, block, ess_rows, systematic_rows

# (t_hi, t_lo, n, k, phi): segment-level smoothing of the net-rescued-mass schedules of lookahead 预算的时刻刻画 §3
TIERS = {
    '0.8': ((29, 13, 16, 8, 1.0), (12, 7, 16, 4, 1.0)),
    '0.5': ((29, 13, 8, 4, 1.0), (12, 7, 8, 2, 0.5)),
}
CAP = 2.0
PILOT_T = (29, 7)
N_PIL = 16


def parse(cfg):
    if cfg.startswith('rr-'):
        head, k = cfg[3:].split('_k')
        pi, _, lazy = head.partition('+')
        if pi not in ('w', 'u') or lazy not in ('', 'pil') or (lazy and pi != 'w'):
            raise ValueError(cfg)
        return {'kind': 'reuse', 'pi': pi, 'k': int(k), 'lazy': 'pilot' if lazy else 'plug'}
    if cfg.startswith('resc'):
        cap = cfg.endswith('cap')
        tier = cfg[4:-3] if cap else cfg[4:]
        if tier not in TIERS:
            raise ValueError(cfg)
        return {'kind': 'rescue', 'tier': tier, 'cap': CAP if cap else None}
    return la_parse(cfg)


def cap_scores(log_b, capped_ok, c, K):
    """Water-filling per row of log_b [r, K]: entries with capped_ok are lowered to the share c / K of the row total
    whenever their share would exceed it; the others are unchanged. Returns (log_b, capped mask)."""
    b = (log_b - log_b.max(1, keepdim=True).values).exp()
    capped = torch.zeros_like(capped_ok)
    lim = c / K
    for _ in range(K):
        m = capped.double().sum(1, keepdim=True)
        ok = m * lim < 1
        tot = torch.where(capped, torch.zeros_like(b), b).sum(1, keepdim=True) / (1 - m * lim).clamp(min=1e-12)
        new = capped_ok & ~capped & (b > lim * tot) & ok
        if not new.any():
            break
        capped |= new
    m = capped.double().sum(1, keepdim=True)
    tot = torch.where(capped, torch.zeros_like(b), b).sum(1, keepdim=True) / (1 - m * lim).clamp(min=1e-12)
    b = torch.where(capped, (lim * tot).expand_as(b), b)
    return b.log() + log_b.max(1, keepdim=True).values, capped


class RRSampler(LASampler):
    """R independent runs of K particles, one config spec (module docstring)."""

    def slots(self, rows):
        return (rows[:, None] * self.K + torch.arange(self.K, device=self.dev)).flatten()

    def pilot_noise_of(self, owner):
        """noise(i, s) of the rescue pilots and regenerated blocks whose rows belong to the runs owner [B] (sorted);
        here all runs share pgen."""
        return lambda i, s: torch.randn((s.numel(), self.d), generator=self.pgen, device=self.dev)

    def run(self):
        if self.spec['kind'] != 'reuse':
            return super().run()
        diff, n, K, R, P, dev = self.diff, self.n, self.K, self.R, self.P, self.dev
        x = diff.prior(P, self.gen).flatten(1)
        self.d = x.shape[1]
        mu, _ = self.m.eval(x, 0, potential=False)
        self.x, self.mu = x, mu
        self.lr = torch.zeros(P, dtype=torch.float64, device=dev)
        self.lw = torch.zeros_like(self.lr)
        self.lr0 = torch.zeros_like(self.lr)
        self.par0 = torch.zeros(P, dtype=torch.long, device=dev)
        self.xl, self.ml, self.lrl, self.lwl = x.clone(), mu.clone(), self.lr.clone(), self.lw.clone()
        self.last = torch.zeros(R, dtype=torch.long, device=dev)
        self.labels = {u: torch.full((P,), -1, dtype=torch.long, device=dev) for u in LABEL_T}
        self.E = None
        self.n_res = torch.zeros(R, dtype=torch.long, device=dev)
        self.pos = torch.zeros(R, dtype=torch.long, device=dev)
        self.skip = torch.zeros(R, dtype=torch.long, device=dev)
        self.win = torch.full((R,), -1, dtype=torch.long, device=dev)
        self.wst = {}
        ar = torch.arange(K, device=dev)
        for i in range(n - 1):
            j = i + 1
            act = (self.pos == i).nonzero().squeeze(1)
            s = (act[:, None] * K + ar).flatten()
            eps = torch.randn((s.numel(), self.d), generator=self.gen, device=dev)
            self.x[s] = self.mu[s] + diff.sigma(i) * eps
            self.mu[s], lr_new = self.m.eval(self.x[s], j)
            self.lw[s] += lr_new - self.lr[s]
            self.lr[s] = lr_new
            self.pos[act] = j
            if 1 <= j <= n - 2:
                inw = self.win[act] >= 0
                wrows = act[inw]
                if wrows.numel():
                    sw = self.slots(wrows)
                    e_inc = ess_rows((self.lr[sw] - self.lr0[sw]).view(-1, K))
                    stop = (self.win[wrows] == j) | (e_inc < 0.5 * K)
                    if stop.any():
                        self.stage2(j, wrows[stop], e_inc[stop])
                orows = act[~inw]
                if orows.numel():
                    e = ess_rows(self.lw.view(R, K)[orows])
                    trig = e < 0.5 * K
                    if trig.any():
                        self.event(j, orows[trig], e[trig])
            if (n - j) in LABEL_T:
                sa = (act[:, None] * K + ar).flatten()
                self.labels[n - j][sa] = self.label_new(sa, sa.numel())
        assert bool((self.pos == n - 1).all()) and bool((self.win < 0).all())
        return self.finish()

    def event(self, j, rows, ess_before):
        sp = self.spec
        if sp['kind'] == 'reuse':
            if min(j + sp['k'], self.n - 2) > j:
                return self.stage1(j, rows, ess_before)
        elif sp['kind'] == 'rescue':
            seg = next((g for g in TIERS[sp['tier']] if g[1] <= self.n - j <= g[0]), None)
            if seg is not None:
                return self.rescue_event(j, rows, ess_before, seg)
        else:
            return super().event(j, rows, ess_before)
        spec = self.spec
        self.spec = {'kind': 'base'}
        try:
            super().event(j, rows, ess_before)
        finally:
            self.spec = spec
        self.events[-1]['plain'] = True

    # ---- reuse windows ----

    def stage1(self, j, rows, ess_before):
        K, sp, dev = self.K, self.spec, self.dev
        r = rows.numel()
        sel = self.slots(rows)
        jend = min(j + sp['k'], self.n - 2)
        lwn = torch.log_softmax(self.lw[sel].view(r, K), 1)
        lr_s = self.lr[sel].view(r, K)
        if sp['pi'] == 'w':
            loc = systematic_rows(lwn, K, self.rgen)
        else:
            loc = torch.arange(K, device=dev).expand(r, K)
        cnt = torch.zeros((r, K), dtype=torch.long, device=dev).scatter_add_(1, loc, torch.ones_like(loc))
        dead = cnt == 0
        pilots = sp['lazy'] == 'pilot' and PILOT_T[1] <= self.n - j <= PILOT_T[0]
        log_h = None
        nfe_pil = 0
        if pilots and dead.any():
            didx = dead.flatten().nonzero().squeeze(1)
            par = didx.repeat_interleave(N_PIL)
            seg = torch.arange(didx.numel(), device=dev).repeat_interleave(N_PIL)
            _, _, lrz = block(self.m, self.mu[sel][par], torch.full((par.numel(),), j, device=dev, dtype=torch.long),
                              jend, lambda i, s: torch.randn((s.numel(), self.d), generator=self.pgen, device=dev),
                              bf16=self.pilot_bf16)
            log_h = torch.full((r * K,), float('nan'), dtype=torch.float64, device=dev)
            log_h[didx] = seg_lse(lrz, seg, didx.numel()) - math.log(N_PIL)
            log_h = log_h.view(r, K)
            nfe_pil = par.numel() * (jend - j)
        for q, row in enumerate(rows.tolist()):
            dq = dead[q].nonzero().squeeze(1)
            gi = row * K + dq
            self.wst[row] = {
                'j0': j, 'jend': jend, 'ess_before': float(ess_before[q]), 'dead': dq,
                'mu': self.mu[gi].clone(), 'lr': lr_s[q, dq].clone(), 'lw': lwn[q, dq].clone(),
                'log_wu': float(torch.logsumexp(lwn[q][~dead[q]], 0)),
                'log_h': None if log_h is None else log_h[q, dq].clone(),
                'lab': {u: lab[gi].clone() for u, lab in self.labels.items()},
                'nfe_pil': nfe_pil * int(dq.numel()) // max(int(dead.sum()), 1)}
        idx = sel[(loc + (torch.arange(r, device=dev) * K)[:, None]).flatten()]
        new_lw = (lwn.gather(1, loc) - cnt.gather(1, loc).double().log()).flatten()
        lr0 = lr_s.gather(1, loc).flatten()
        self.take(sel, idx)
        self.lw[sel] = new_lw
        self.lr0[sel] = lr0
        self.par0[sel] = loc.flatten()
        self.win[rows] = jend
        self.last[rows] = j
        self.n_res[rows] += 1

    def stage2(self, j, rows, e_inc):
        K, dev, n_st = self.K, self.dev, self.n
        r = rows.numel()
        sel = self.slots(rows)
        lv = self.lw[sel].view(r, K)
        src = torch.empty(r * K, dtype=torch.long, device=dev)
        lazy_slot, lazy_mu, lazy_l, lazy_la, lazy_lb, lazy_row = [], [], [], [], [], []
        evs = []
        for q, row in enumerate(rows.tolist()):
            st = self.wst.pop(row)
            j0, dq = st['j0'], st['dead']
            nd = int(dq.numel())
            log_v = torch.logsumexp(lv[q], 0)
            log_c = float(log_v) - st['log_wu']
            la_d = st['lw'] - st['lr']
            if st['log_h'] is not None:
                log_b = la_d + st['log_h']
            else:
                log_b = log_c + st['lw']
            cand = torch.cat([lv[q], log_b])
            loc = systematic_rows(cand[None], K, self.rgen)[0]
            is_lazy = loc >= K
            ps = torch.arange(K, device=dev)
            src[q * K:(q + 1) * K] = row * K + torch.where(is_lazy, ps, loc)
            li = is_lazy.nonzero().squeeze(1)
            if li.numel():
                di = loc[li] - K
                lazy_slot.append(row * K + li)
                lazy_mu.append(st['mu'][di])
                lazy_l.append(torch.full((li.numel(),), j0, dtype=torch.long, device=dev))
                lazy_la.append(la_d[di])
                lazy_lb.append(log_b[di])
                lazy_row.append((q, j0, di, st['lab']))
            par_child = self.par0[row * K + loc[~is_lazy]]
            n_par = int(torch.unique(par_child).numel()) + int(torch.unique(loc[li]).numel())
            ev = {'state': j0, 'stop': j, 'tau': j - j0, 'early': j < st['jend'], 'runs': 1,
                  'ess_before': st['ess_before'], 'ess_inc_stop': float(e_inc[q]), 'dead_frac': nd / K,
                  'killed_mass': float(st['lw'].exp().sum()) if nd else 0.0, 'log_c': log_c,
                  'lazy_mass': float((torch.logsumexp(log_b, 0) - torch.logsumexp(cand, 0)).exp()) if nd else 0.0,
                  'lazy_slots': int(li.numel()), 'lazy_distinct': int(torch.unique(loc[li]).numel()),
                  'n_parents': float(n_par), 'nfe_moves': st['nfe_pil'] + int(li.numel()) * (j - j0),
                  'nfe_pilots': st['nfe_pil'], 'pilots': st['log_h'] is not None}
            evs.append(ev)
        self.take(sel, src)
        self.lw[sel] = 0.0
        if lazy_slot:
            ls = torch.cat(lazy_slot)
            y, mu_j, lr_j = block(self.m, torch.cat(lazy_mu), torch.cat(lazy_l), j,
                                  lambda i, s: torch.randn((s.numel(), self.d), generator=self.pgen, device=dev))
            self.x[ls], self.mu[ls], self.lr[ls] = y, mu_j, lr_j
            log_r = torch.cat(lazy_la) + lr_j - torch.cat(lazy_lb)
            self.lw[ls] = log_r
            off = 0
            for sl, (q, j0, di, lab0) in zip(lazy_slot, lazy_row):
                m = sl.numel()
                evs[q]['lazy_log_r_mean'] = float(log_r[off:off + m].mean())
                for u, lab in self.labels.items():
                    st_u = n_st - u
                    if j0 < st_u < j:
                        lab[sl] = self.label_new(sl, m)
                    elif st_u == j0:
                        ud, inv = torch.unique(di, return_inverse=True)
                        lab[sl] = self.label_new(sl, ud.numel())[inv]
                    else:
                        lab[sl] = lab0[u][di]
                off += m
        w = torch.softmax(self.lw[sel].view(r, K), 1)
        ess_after = 1 / (w * w).sum(1) / K
        for q, ev in enumerate(evs):
            ev['ess_after_frac'] = float(ess_after[q])
            self.events.append(ev)
        self.xl[sel], self.ml[sel], self.lrl[sel], self.lwl[sel] = self.x[sel], self.mu[sel], self.lr[sel], self.lw[sel]
        self.win[rows] = -1

    # ---- rescue ----

    def rescue_event(self, j, rows, ess_before, seg):
        K, sp, dev, n_st = self.K, self.spec, self.dev, self.n
        _, _, n_p, k_p, phi = seg
        r = rows.numel()
        sel = self.slots(rows)
        nfe0, clf0 = self.m.nfe, self.m.clf_calls
        offs = (torch.arange(r, device=dev) * K)[:, None]
        jp = min(j + k_p, n_st - 1)
        lwn = torch.log_softmax(self.lw[sel].view(r, K), 1)
        lr_s = self.lr[sel].view(r, K)
        la = lwn - lr_s
        loc1 = systematic_rows(lwn, K, self.rgen)
        dead = torch.zeros((r, K), dtype=torch.long, device=dev).scatter_add_(1, loc1, torch.ones_like(loc1)) == 0
        if phi < 1:
            keep = torch.zeros_like(dead)
            for q in range(r):
                dq = dead[q].nonzero().squeeze(1)
                m = math.ceil(phi * dq.numel())
                if m:
                    keep[q, dq[lwn[q, dq].argsort(descending=True)[:m]]] = True
            piloted = keep
        else:
            piloted = dead
        pidx = piloted.flatten().nonzero().squeeze(1)
        log_h = lr_s.flatten().clone()
        if pidx.numel():
            par = pidx.repeat_interleave(n_p)
            segid = torch.arange(pidx.numel(), device=dev).repeat_interleave(n_p)
            _, _, lrz = block(self.m, self.mu[sel][par], torch.full((par.numel(),), j, device=dev, dtype=torch.long),
                              jp, self.pilot_noise_of(rows[par // K]), bf16=self.pilot_bf16)
            log_h[pidx] = seg_lse(lrz, segid, pidx.numel()) - math.log(n_p)
        nfe_pil = self.m.nfe - nfe0
        log_b = la + log_h.view(r, K)
        capped = torch.zeros_like(piloted)
        if sp['cap'] is not None:
            log_b, capped = cap_scores(log_b, piloted, sp['cap'], K)
        p_b = torch.softmax(log_b, 1)
        tv = 0.5 * (p_b - lwn.exp()).abs().sum(1)
        loc = systematic_rows(log_b, K, self.rgen)
        pl = (loc + offs).flatten()
        idx = sel[pl]
        at_j = [u for u in LABEL_T if n_st - u == j]
        inside = [u for u in LABEL_T if j < n_st - u <= jp]
        old_lab = {u: lab[idx].clone() for u, lab in self.labels.items()}
        new_x, new_mu, new_lr = block(self.m, self.mu[sel][pl], torch.full((r * K,), j, device=dev, dtype=torch.long),
                                      jp, self.pilot_noise_of(rows.repeat_interleave(K)))
        new_lw = la.flatten()[pl] + new_lr - log_b.flatten()[pl]
        for u in self.labels:
            if u in at_j or u in inside:
                self.labels[u][sel] = self.label_new(sel, r * K)
            else:
                self.labels[u][sel] = old_lab[u]
        for a, v in ((self.x, new_x), (self.mu, new_mu), (self.lr, new_lr), (self.lw, new_lw)):
            a[sel] = v
        self.pos[rows] = jp
        self.skip[rows] = jp
        resc = piloted.flatten()[pl].view(r, K)
        w = torch.softmax(self.lw[sel].view(r, K), 1)
        ev = {'state': j, 'runs': r, 'ess_before': float(ess_before.mean()), 'jump_to': jp, 'n': n_p, 'k': jp - j,
              'phi': phi, 'dead_frac': float(dead.double().mean()), 'piloted_frac': float(piloted.double().mean()),
              'nfe_pilots': nfe_pil, 'rescued_slots': float(resc.double().sum(1).mean()),
              'rescued_distinct': float(torch.tensor([torch.unique(loc[q][resc[q]]).numel() for q in range(r)],
                                                     dtype=torch.float64).mean()),
              'capped': float(capped.double().sum(1).mean()), 'tv_sel': float(tv.mean()),
              'n_parents': float(torch.tensor([torch.unique(v).numel() for v in loc]).double().mean()),
              'nfe_moves': self.m.nfe - nfe0, 'clf_moves': self.m.clf_calls - clf0,
              'ess_after_frac': float((1 / (w * w).sum(1) / K).mean())}
        self.xl[sel], self.ml[sel], self.lrl[sel], self.lwl[sel] = self.x[sel], self.mu[sel], self.lr[sel], self.lw[sel]
        self.last[rows] = j
        self.n_res[rows] += 1
        self.events.append(ev)


def summary(events):
    """lavr.summary plus run-weighted means of the reuse and rescue diagnostics."""
    out = la_summary(events)
    if not events:
        return out
    for key in ('tau', 'early', 'dead_frac', 'killed_mass', 'lazy_mass', 'lazy_slots', 'lazy_distinct', 'log_c',
                'lazy_log_r_mean', 'ess_inc_stop', 'piloted_frac', 'rescued_slots', 'rescued_distinct', 'capped',
                'plain'):
        ks = [(float(e[key]), e['runs']) for e in events if key in e]
        if ks:
            out[key] = sum(v * q for v, q in ks) / sum(q for _, q in ks)
    out['nfe_pilots'] = sum(e.get('nfe_pilots', 0) for e in events)
    out['nfe_catchup'] = sum(e['nfe_moves'] - e.get('nfe_pilots', 0) for e in events if 'tau' in e)
    return out
