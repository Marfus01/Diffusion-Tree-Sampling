"""Lookahead events with variance-reduced pilots (lookahead 降方差_实验计划 §2) on the wave-1 chain (wave1.py).

Chain, potential, ESS trigger and output as wave1.Sampler. The runs of a set keep their own position: a run that has
an event at state j jumps to j' = min(j + L, n - 1) and is not propagated by the main loop until the loop reaches j';
its ESS is not checked at states <= j' (the L steps of the event). The main loop draws the step noise of all P slots at
every step and uses the rows of the active runs (all runs are active at every step unless some run jumps). At an event, log a_i = log W_i - log psi_j(x_i).

Event kinds (spec['kind']):
  base     systematic resampling by W (wave-1 baseline; with K_run = m K particles the particle-count curve).
  defplug  b_i = a_i (alpha psibar + (1 - alpha) psi_j(x_i)), psibar = sum a psi / sum a; systematic by b,
           log w = log a + log psi - log b; no pilots, no jump.
  la       n pilots per parent, Z_ik = F_L(x_i, xi_ik) from the cached mu(x_i) (L passes each, the last with the
           potential), psi_ik = psi_j'(Z_ik), H_i = mean_k psi_ik. Score S_i = H_i ('mean') or
           (mean_k psi_ik^2)^(1/2) ('rms'); with alpha > 0, S_i <- alpha Sbar + (1 - alpha) S_i, Sbar = sum a S / sum a.
           b_i = a_i S_i, systematic resampling of the parents by b.
             reuse: in each selected parent one pilot k ~ psi_ik / sum_l psi_il becomes the particle at j',
                    log w = log a + log H - log b (0 for the mean score without alpha).
             regen: a new block from the selected parent with fresh independent noise to j',
                    log w = log a + log psi_j'(z) - log b.
             stay:  the selected parent stays at j and the main loop continues from it with its own noise (no
                    jump, the ESS check resumes at j + 1), log w = log a + log psi_j(x) - log b. With L >= n - 1 - j
                    the pilots run to x_0 and H_i is the mean of n rollouts of R(x_0) = exp(lambda r(x_0)).
           noise: 'indep'; 'anti' (pilot 2m+1 of a parent uses minus the noise of pilot 2m at every step);
           'crn' (pilot k of every parent of a run uses the same noise xi_k); 'crn_anti' (both).
           alloc: 2 independent pilots per parent first, CV_i = sqrt(2) |tanh((l_i1 - l_i2) / 2)|; the remaining
           K (n - 2) pilots of a run go to the parents by systematic resampling of a_i H0_i CV_i (uniform when all are
           0); H_i, S_i over all pilots of the parent. Reuse needs independent parents and fixed pilot counts, so
           crn and alloc run with regen only.
           flat<T> (stay only): at events with t = n - j >= T no pilots are drawn and S_i = 1, so b_i = a_i and
           log w = log psi_j(x).
           Diagnostics of an event, means over its runs: the total variation between the selection probabilities
           b / sum b and W / sum W ('tv_sel'); with pilots also the Spearman (mid-ranks) of H with psi_j ('rho_h_psi')
           and of the means of the first and second halves of the pilots ('rho_halves', n even, no alloc), over the
           runs where both rows are non-constant (count in '<key>_runs').
NFE counts every U-Net pass (main chain, pilots, regenerated blocks); classifier calls at every potential.
Pilot U-Net passes run under bf16 autocast when the sampler is built with pilot_bf16 (classifier in fp32; not with
reuse, whose pilots enter the chain); the main chain and regenerated blocks always run in the default precision.
Labels for N_fam(u) at state n - u: assigned to a run's slots when the run reaches that state by a main step; a jump
whose block (j, j'] contains it labels reuse slots by the pilot they took (copies of one pilot share it) and regen
slots each with a new label.
"""
import math

import torch

from wave1 import LABEL_T, N_EVAL, Sampler, block, ess_rows, systematic_rows


def lme(x, dim):
    return torch.logsumexp(x, dim) - math.log(x.shape[dim])


def parse(cfg):
    """Spec of a config name: 'base', 'kp<m>', 'kpA', 'defplug<alpha>', '<techs>-<cont>_L<L>n<n>' with techs 'la' or
    '+'-joined from def<alpha>, anti, rms, crn, alloc."""
    if cfg == 'base' or cfg.startswith('kp'):
        return {'kind': 'base'}
    if cfg.startswith('defplug'):
        return {'kind': 'defplug', 'alpha': float(cfg[len('defplug'):])}
    head, ln = cfg.split('_L')
    L, n = (int(v) for v in ln.split('n'))
    techs, cont = head.rsplit('-', 1)
    spec = {'kind': 'la', 'L': L, 'n': n, 'cont': cont, 'noise': 'indep', 'score': 'mean', 'alpha': 0.0,
            'alloc': False, 'flat_t': None}
    if cont not in ('reuse', 'regen', 'stay'):
        raise ValueError(cfg)
    for t in techs.split('+'):
        if t == 'la':
            continue
        if t.startswith('def'):
            spec['alpha'] = float(t[3:])
        elif t == 'anti':
            spec['noise'] = 'crn_anti' if spec['noise'] == 'crn' else 'anti'
        elif t == 'crn':
            spec['noise'] = 'crn_anti' if spec['noise'] == 'anti' else 'crn'
        elif t == 'rms':
            spec['score'] = 'rms'
        elif t == 'alloc':
            spec['alloc'] = True
        elif t.startswith('flat'):
            spec['flat_t'] = int(t[4:])
        else:
            raise ValueError(cfg)
    if spec['cont'] == 'reuse' and (spec['alloc'] or 'crn' in spec['noise']):
        raise ValueError(f'{cfg}: reuse needs independent parents and fixed pilot counts')
    if 'anti' in spec['noise'] and n % 2:
        raise ValueError(f'{cfg}: antithetic pilots need an even n')
    if spec['alloc'] and (n < 4 or spec['noise'] != 'indep'):
        raise ValueError(f'{cfg}: alloc needs n >= 4 and independent pilots')
    if spec['score'] == 'rms' and n < 2:
        raise ValueError(f'{cfg}: rms needs n >= 2')
    if spec['flat_t'] is not None and cont != 'stay':
        raise ValueError(f'{cfg}: flat needs the stay continuation')
    return spec


def avg_ranks(x):
    """Ranks of every row of x [r, k], ties given their mean rank."""
    s, idx = x.sort(1)
    pos = torch.arange(x.shape[1], dtype=torch.float64, device=x.device).expand(x.shape[0], -1)
    new = torch.ones_like(s, dtype=torch.bool)
    new[:, 1:] = s[:, 1:] != s[:, :-1]
    gid = new.long().cumsum(1) - 1
    tot = torch.zeros_like(pos).scatter_add_(1, gid, pos)
    cnt = torch.zeros_like(pos).scatter_add_(1, gid, torch.ones_like(pos))
    return torch.empty_like(pos).scatter_(1, idx, tot.gather(1, gid) / cnt.gather(1, gid))


def spearman_rows(a, b):
    """Spearman correlation of every row of a and b [r, k] with mid-ranks for ties; nan for a constant row."""
    ra, rb = avg_ranks(a), avg_ranks(b)
    ra = ra - ra.mean(1, keepdim=True)
    rb = rb - rb.mean(1, keepdim=True)
    den = ra.norm(dim=1) * rb.norm(dim=1)
    return torch.where(den > 0, (ra * rb).sum(1) / den.clamp(min=1e-300), torch.full_like(den, float('nan')))


def nanmean_item(v, ev, key):
    """ev[key] = mean of the finite entries of v and ev[key + '_runs'] = their count; nothing when none is finite."""
    ok = torch.isfinite(v)
    if ok.any():
        ev[key] = float(v[ok].mean())
        ev[key + '_runs'] = int(ok.sum())


def seg_lse(vals, seg, m):
    """log sum exp of vals [N] over segments seg [N] (long in [0, m)); -inf for empty segments."""
    mx = torch.full((m,), float('-inf'), dtype=vals.dtype, device=vals.device).scatter_reduce(0, seg, vals, 'amax')
    safe = torch.where(torch.isfinite(mx), mx, torch.zeros_like(mx))
    s = torch.zeros(m, dtype=vals.dtype, device=vals.device).index_add_(0, seg, (vals - safe[seg]).exp())
    return safe + s.log()


class LASampler(Sampler):
    """R independent runs of K particles, one config spec (see module docstring)."""

    def __init__(self, model, spec, R, K, seed_key, k_draw, pilot_bf16=False):
        if pilot_bf16 and spec.get('cont') == 'reuse':
            raise ValueError('bf16 pilots would enter the main chain through reuse')
        super().__init__(model, 'base', R, K, seed_key, k_draw)
        self.spec = spec
        self.pilot_bf16 = pilot_bf16

    def label_new(self, sel, k):
        """k new labels (int64) starting at next_label."""
        out = torch.arange(self.next_label, self.next_label + k, device=self.dev)
        self.next_label += k
        return out

    def run(self):
        diff, n, K, R, P, dev = self.diff, self.n, self.K, self.R, self.P, self.dev
        x = diff.prior(P, self.gen).flatten(1)
        self.d = x.shape[1]
        mu, _ = self.m.eval(x, 0, potential=False)
        self.x, self.mu = x, mu
        self.lr = torch.zeros(P, dtype=torch.float64, device=dev)
        self.lw = torch.zeros_like(self.lr)
        self.xl, self.ml, self.lrl, self.lwl = x.clone(), mu.clone(), self.lr.clone(), self.lw.clone()
        self.last = torch.zeros(R, dtype=torch.long, device=dev)
        self.labels = {u: torch.full((P,), -1, dtype=torch.long, device=dev) for u in LABEL_T}
        self.E = None
        self.n_res = torch.zeros(R, dtype=torch.long, device=dev)
        self.pos = torch.zeros(R, dtype=torch.long, device=dev)
        self.skip = torch.zeros(R, dtype=torch.long, device=dev)
        ar = torch.arange(K, device=dev)
        for i in range(n - 1):
            j = i + 1
            # the step noise of every slot is drawn whether or not its run is active, so a slot's main-chain noise at
            # step i does not depend on the other runs' jumps
            eps = torch.randn((P, self.d), generator=self.gen, device=dev)
            act = (self.pos == i).nonzero().squeeze(1)
            if act.numel() == 0:
                continue
            s = (act[:, None] * K + ar).flatten()
            self.x[s] = self.mu[s] + diff.sigma(i) * eps[s]
            self.mu[s], lr_new = self.main_eval(s, j)
            self.lw[s] += lr_new - self.lr[s]
            self.lr[s] = lr_new
            self.pos[act] = j
            if 1 <= j <= n - 2:
                e = ess_rows(self.lw.view(R, K)[act])
                trig = (e < 0.5 * K) & (self.skip[act] < j)
                rows = act[trig]
                if rows.numel():
                    self.event(j, rows, e[trig])
            if (n - j) in LABEL_T:
                # runs at state j now (those that jumped past j were labelled in their event)
                at = act[self.pos[act] == j]
                if at.numel():
                    sa = (at[:, None] * K + ar).flatten()
                    self.labels[n - j][sa] = self.label_new(sa, sa.numel())
        assert bool((self.pos == n - 1).all())
        return self.finish()

    def main_eval(self, s, j):
        """Main-chain pass of the slots s at state j: (mu, log psi_j)."""
        return self.m.eval(self.x[s], j)

    def event(self, j, rows, ess_before):
        K, sp, dev = self.K, self.spec, self.dev
        r = rows.numel()
        sel = (rows[:, None] * K + torch.arange(K, device=dev)).flatten()
        nfe0, clf0 = self.m.nfe, self.m.clf_calls
        ev = {'state': j, 'runs': r, 'ess_before': float(ess_before.mean())}
        log_a = self.lw[sel] - self.lr[sel]
        offs = (torch.arange(r, device=dev) * K)[:, None]
        if sp['kind'] == 'base':
            idx = self.resample(rows, sel)
        elif sp['kind'] == 'defplug':
            al = sp['alpha']
            la = log_a.view(r, K)
            lbar = torch.logsumexp(la + self.lr[sel].view(r, K), 1, keepdim=True) - torch.logsumexp(la, 1, keepdim=True)
            ls = self.lr[sel].view(r, K)
            ldef = torch.logaddexp(math.log(al) + lbar, math.log1p(-al) + ls) if al > 0 else ls
            log_b = la + ldef
            loc = systematic_rows(log_b, K, self.rgen)
            idx_l = (loc + offs).flatten()
            new_lw = (ls - ldef).flatten()[idx_l]
            idx = sel[idx_l]
            self.take(sel, idx)
            self.lw[sel] = new_lw
            if al > 0:
                ev['floor_frac'] = float(((math.log1p(-al) + ls) < (math.log(al) + lbar + math.log(0.1))).double().mean())
        elif sp['flat_t'] is not None and self.n - j >= sp['flat_t']:
            idx = self.flat_event(j, rows, sel, log_a, ev)
        else:
            idx = self.la_event(j, rows, sel, log_a, ev)
        ev['n_parents'] = float(torch.tensor([torch.unique(v).numel() for v in idx.view(r, K)]).double().mean())
        ev['nfe_moves'] = self.m.nfe - nfe0
        ev['clf_moves'] = self.m.clf_calls - clf0
        w = torch.softmax(self.lw[sel].view(r, K), 1)
        ev['ess_after_frac'] = float((1 / (w * w).sum(1) / K).mean())
        self.xl[sel], self.ml[sel], self.lrl[sel], self.lwl[sel] = self.x[sel], self.mu[sel], self.lr[sel], self.lw[sel]
        self.last[rows] = j
        self.n_res[rows] += 1
        self.events.append(ev)

    def flat_event(self, j, rows, sel, log_a, ev):
        """S_i = 1: systematic resampling by a_i, log w = log psi_j; the runs stay at j."""
        K, dev, n_st = self.K, self.dev, self.n
        r = rows.numel()
        offs = (torch.arange(r, device=dev) * K)[:, None]
        p_w = torch.softmax(self.lw[sel].view(r, K), 1)
        ev['tv_sel'] = float(0.5 * (torch.softmax(log_a.view(r, K), 1) - p_w).abs().sum(1).mean())
        loc = systematic_rows(log_a.view(r, K), K, self.rgen)
        pl = (loc + offs).flatten()
        idx = sel[pl]
        lr_par = self.lr[sel][pl]
        self.take(sel, idx)
        self.lw[sel] = lr_par
        for u in LABEL_T:
            if n_st - u == j:
                self.labels[u][sel] = self.label_new(sel, sel.numel())
        ev.update({'jump_to': j, 'pilots': 0, 'flat': True})
        return idx

    def pilot_noise(self, r, n_par, n):
        """noise(i, s) for blocks of r runs x n_par parents x n pilots (rows parent-major, pilot k fastest)."""
        kind, d, g, dev = self.spec['noise'], self.d, self.pgen, self.dev
        K = n_par

        def noise(i, s):
            if kind == 'indep':
                return torch.randn((s.numel(), d), generator=g, device=dev)
            if kind == 'anti':
                e = torch.randn((r * K, n // 2, 1, d), generator=g, device=dev)
                return torch.cat([e, -e], 2).reshape(r * K * n, d)[s]
            if kind == 'crn':
                e = torch.randn((r, 1, n, d), generator=g, device=dev)
                return e.expand(r, K, n, d).reshape(r * K * n, d)[s]
            e = torch.randn((r, 1, n // 2, 1, d), generator=g, device=dev)
            e = torch.cat([e, -e], 3).reshape(r, 1, n, d)
            return e.expand(r, K, n, d).reshape(r * K * n, d)[s]
        return noise

    def la_event(self, j, rows, sel, log_a, ev):
        K, sp, dev, n_st = self.K, self.spec, self.dev, self.n
        r = rows.numel()
        n = sp['n']
        jp = min(j + sp['L'], n_st - 1)
        jc = j if sp['cont'] == 'stay' else jp
        bf = self.pilot_bf16
        rK = r * K
        offs = (torch.arange(r, device=dev) * K)[:, None]
        mu_sel = self.mu[sel]
        if not sp['alloc']:
            par = torch.arange(rK, device=dev).repeat_interleave(n)
            z, muz, lrz = block(self.m, mu_sel[par], torch.full((rK * n,), j, device=dev, dtype=torch.long), jp,
                                self.pilot_noise(r, K, n), bf16=bf)
            cnt = torch.full((rK,), n, device=dev, dtype=torch.long)
        else:
            par0 = torch.arange(rK, device=dev).repeat_interleave(2)
            z0, muz0, lr0 = block(self.m, mu_sel[par0], torch.full((rK * 2,), j, device=dev, dtype=torch.long), jp,
                                  lambda i, s: torch.randn((s.numel(), self.d), generator=self.pgen, device=dev),
                                  bf16=bf)
            l2 = lr0.view(rK, 2)
            cv = math.sqrt(2) * torch.tanh((l2[:, 0] - l2[:, 1]).abs() / 2)
            lq = (log_a + lme(l2, 1) + cv.log()).view(r, K)
            allz = ~torch.isfinite(lq).any(1)
            lq[allz] = 0.0
            m_extra = K * (n - 2)
            loc = systematic_rows(lq, m_extra, self.rgen)
            par1 = (loc + offs).flatten().sort().values
            z1, muz1, lr1 = block(self.m, mu_sel[par1], torch.full((par1.numel(),), j, device=dev, dtype=torch.long),
                                  jp, lambda i, s: torch.randn((s.numel(), self.d), generator=self.pgen, device=dev),
                                  bf16=bf)
            par = torch.cat([par0, par1])
            z, muz, lrz = torch.cat([z0, z1]), torch.cat([muz0, muz1]), torch.cat([lr0, lr1])
            cnt = torch.bincount(par, minlength=rK)
            ev.update({'alloc_zero_extra': float((cnt == 2).double().mean()), 'alloc_max': int(cnt.max()),
                       'alloc_cv_zero': float((cv == 0).double().mean()), 'alloc_all_zero_runs': int(allz.sum())})
        log_cnt = cnt.double().log()
        log_h = seg_lse(lrz, par, rK) - log_cnt
        log_s = (seg_lse(2 * lrz, par, rK) - log_cnt) / 2 if sp['score'] == 'rms' else log_h
        if sp['alpha'] > 0:
            al = sp['alpha']
            la = log_a.view(r, K)
            ls = log_s.view(r, K)
            lbar = torch.logsumexp(la + ls, 1, keepdim=True) - torch.logsumexp(la, 1, keepdim=True)
            ldef = torch.logaddexp(math.log(al) + lbar, math.log1p(-al) + ls)
            ev['floor_frac'] = float(((math.log1p(-al) + ls) < (math.log(al) + lbar + math.log(0.1))).double().mean())
            log_s = ldef.flatten()
        log_b = log_a + log_s
        if n >= 2 and not sp['alloc']:
            lz = lrz.view(r, K, n)
            c = lz - lz.mean(2, keepdim=True)
            c = c / c.norm(dim=2, keepdim=True).clamp(min=1e-12)
            g = c @ c.transpose(1, 2)
            off = ~torch.eye(K, dtype=torch.bool, device=dev)
            ev['pilot_corr_median'] = float(torch.stack([gq[off].float().median() for gq in g]).mean())
            if n % 2 == 0:
                h1 = lme(lz[:, :, :n // 2], 2)
                h2 = lme(lz[:, :, n // 2:], 2)
                nanmean_item(spearman_rows(h1, h2), ev, 'rho_halves')
        nanmean_item(spearman_rows(log_h.view(r, K), self.lr[sel].view(r, K)), ev, 'rho_h_psi')
        p_b = torch.softmax(log_b.view(r, K), 1)
        p_w = torch.softmax(self.lw[sel].view(r, K), 1)
        ev['tv_sel'] = float(0.5 * (p_b - p_w).abs().sum(1).mean())
        loc = systematic_rows(log_b.view(r, K), K, self.rgen)
        pl = (loc + offs).flatten()
        idx = sel[pl]
        # label states: at j itself every slot gets a new label after the selection (wave-1 convention); inside
        # (j, j'] reuse slots are labelled by their pilot, regen slots each anew
        at_j = [u for u in LABEL_T if n_st - u == j]
        inside = [u for u in LABEL_T if j < n_st - u <= jc]
        old_lab = {u: lab[idx].clone() for u, lab in self.labels.items()}
        if sp['cont'] == 'reuse':
            start = pl * n
            lp = lrz.view(rK, n)[pl]
            k = torch.multinomial(torch.softmax(lp, 1).float(), 1, generator=self.pgen).squeeze(1)
            pick = start + k
            new_x, new_mu, new_lr = z[pick], muz[pick], lrz[pick]
            new_lw = (log_a + log_h - log_b)[pl]
            base_lab = self.next_label
            self.next_label += rK * n
            pilot_lab = base_lab + pick
        elif sp['cont'] == 'stay':
            new_x, new_mu, new_lr = self.x[sel][pl], self.mu[sel][pl], self.lr[sel][pl]
            new_lw = log_a[pl] + new_lr - log_b[pl]
            pilot_lab = None
        else:
            new_x, new_mu, new_lr = block(self.m, mu_sel[pl], torch.full((rK,), j, device=dev, dtype=torch.long), jp,
                                          lambda i, s: torch.randn((s.numel(), self.d), generator=self.pgen,
                                                                   device=dev))
            new_lw = log_a[pl] + new_lr - log_b[pl]
            pilot_lab = None
        for u in self.labels:
            if u in at_j or (u in inside and pilot_lab is None):
                self.labels[u][sel] = self.label_new(sel, rK)
            elif u in inside:
                self.labels[u][sel] = pilot_lab
            else:
                self.labels[u][sel] = old_lab[u]
        self.x[sel], self.mu[sel], self.lr[sel], self.lw[sel] = new_x, new_mu, new_lr, new_lw
        self.pos[rows] = jc
        self.skip[rows] = jc
        ev.update({'jump_to': jc, 'pilots': int(lrz.numel()),
                   'cv2_after': float((K / (1 / (torch.softmax(new_lw.view(r, K), 1) ** 2).sum(1)) - 1).mean())})
        return idx


def summary(events):
    """Per set: event counts and run-weighted means of the event diagnostics."""
    out = {'n_event_groups': len(events)}
    if not events:
        return out
    tw = sum(e['runs'] for e in events)
    for key in ('ess_before', 'ess_after_frac', 'n_parents', 'cv2_after', 'pilot_corr_median', 'floor_frac',
                'alloc_zero_extra', 'alloc_cv_zero', 'rho_h_psi', 'rho_halves', 'tv_sel'):
        ks = [(e[key], e.get(key + '_runs', e['runs'])) for e in events if key in e]
        if ks:
            out[key] = sum(v * q for v, q in ks) / sum(q for _, q in ks)
            out[key + '_runs'] = sum(q for _, q in ks)
    out['nfe_moves'] = sum(e['nfe_moves'] for e in events)
    out['run_events'] = tw
    out['first_state'] = min(e['state'] for e in events)
    return out
