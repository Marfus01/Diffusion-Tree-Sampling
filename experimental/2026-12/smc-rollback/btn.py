"""Bridge scores at every ESS event of FK + DAS (中点 bridge 估值的超参与同预算比较). Chain, potential, ESS trigger,
per-run random streams and output as oan.OASampler; base and kp<m> configs run as there.

Config names 'bt-<bt_lib.cfg_name>[-stop][@noscore|@perturb0]', e.g. bt-B12-ode4-r0.5-e0.7, bt-B4-ch, bt-B4-oj-r0.5-e1-taycap,
bt-B4-ch-taycap. At every ESS event (t = 2..49, from the first event on) every node of the run is scored with the
config's kernel at that t (bt_lib.effective, bt_lib.readings; noise from the run's score stream, trajectory after
trajectory):
  estimate  log M_i = log mean_f exp(reading_f) (Taylor: the closed form), log H_i = beta_t log M_i;
  select    a_i = W_i / psi_t(x_i)^beta_t, b_i = a_i H_i, systematic draw by b (the run's selection stream), no share
            cap; the selected parent stays at j with log w = log W_A - log b_A (= log a + beta_t log psi_t - log b),
            normalised, and the main loop continues from it with its own noise.
  NFE       the score passes of every event are checked: B per node for Monte Carlo configs; Taylor m_t forward and
            one backward per node (backward passes counted in 'bwd_score').
Stopping rule ('-stop', exploratory): while a run is enabled, its readings are split into the first floor(n_t / 2) and
the remaining ceil(n_t / 2) trajectories; p_full, p_1, p_2 are the selection probabilities from all readings and
from each half (a_i kept, mean before tempering), p_plug = W; S = TV(p_plug, p_full),
N_full = sqrt(n_1 n_2) / n_t TV(p_1, p_2). When S <= KAPPA N_full the event still selects by p_full and every later
event of the run is the plain resampling by W (no readings). Until a run's first stop the scored and the stopping
configs draw the same numbers.
Verification variants as oan.py: '@noscore' (every event plain; must equal base), '@perturb0' (run 0's score stream
reseeded; the other runs must be unchanged).
"""
import math

import torch

import bt_lib as L
from lavr import spearman_rows
from oan import OASampler
from wave1 import systematic_rows

KAPPA = 1.0


def parse_name(name):
    """bt_lib config dict of a name 'B12-ode4-r0.5-e0.7[-var]'."""
    parts = name.split('-')
    c = {'B': int(parts[0][1:])}
    est = parts[1]
    fam = next(f for f in ('ode', 'oj', 'mj', 'pb', 'ch') if est.startswith(f))
    c['fam'] = fam
    c['p'] = int(est[len(fam):]) if est[len(fam):] else None
    rest = parts[2:]
    if fam != 'ch':
        c['rule'] = rest.pop(0)
        assert c['rule'] in L.RULES, name
        assert rest[0].startswith('e'), name
        c['eta'] = float(rest.pop(0)[1:])
    c['var'] = rest.pop(0) if rest else None
    assert not rest and L.cfg_name(c) == name, (name, L.cfg_name(c))
    return c


def parse(cfg):
    if not cfg.startswith('bt-'):
        import oan
        return oan.parse(cfg)
    name, _, test = cfg[3:].partition('@')
    if test not in ('', 'noscore', 'perturb0'):
        raise ValueError(cfg)
    stop = name.endswith('-stop')
    if stop:
        name = name[:-len('-stop')]
    c = parse_name(name)
    if stop and (c['fam'] == 'ch' or c.get('var') in L.TAYLOR):
        raise ValueError(f'{cfg}: the stopping rule needs Monte Carlo readings')
    return {'kind': 'bt', 'cfg': c, 'stop': stop, 'test': test or None}


def tv(p, q):
    return 0.5 * (p - q).abs().sum(-1)


def stop_stats(lwn, la, rd, beta):
    """(S [r], N_full [r], n_1) of the stopping rule: lwn [r, K] normalised log W, la [r, K] log a, rd [r, K, n]
    readings; halves = the first floor(n / 2) and the remaining trajectories."""
    n = rd.shape[-1]
    n1 = n // 2
    p_full = torch.softmax(la + beta * L.lme(rd), 1)
    p1 = torch.softmax(la + beta * L.lme(rd[..., :n1]), 1)
    p2 = torch.softmax(la + beta * L.lme(rd[..., n1:]), 1)
    return tv(lwn.exp(), p_full), math.sqrt(n1 * (n - n1)) / n * tv(p1, p2), n1


class BTSampler(OASampler):
    """R independent runs of K particles, one config spec (module docstring)."""

    def __init__(self, model, spec, R, K, seed_key, k_draw, pilot_bf16=False):
        super().__init__(model, spec, R, K, seed_key, k_draw, pilot_bf16=pilot_bf16)
        if spec['kind'] == 'bt':
            self.keep_eps = True
            self.net = L.Net(model.diff, model.clf, model.target, model.batch, counter=model)
            self.enabled = [True] * R
            self.stop_at = [None] * R
            self.probes = [0] * R
            self.run_ev = [[] for _ in range(R)]

    def event(self, j, rows, ess_before):
        sp = self.spec
        if sp['kind'] != 'bt':
            return super().event(j, rows, ess_before)
        on = [q for q in rows.tolist() if self.enabled[q] and sp['test'] != 'noscore']
        off = [q for q in rows.tolist() if q not in on]
        for sub, fn in ((off, self.plain_rows), (on, self.bt_event)):
            if sub:
                idx = [rows.tolist().index(q) for q in sub]
                self.ev_rows = sub
                try:
                    fn(j, rows[idx], ess_before[idx])
                finally:
                    self.ev_rows = None

    def plain_rows(self, j, rows, ess_before):
        for q in rows.tolist():
            self.run_ev[q].append((self.n - j, 0))
        self.plain(j, rows, ess_before)
        if self.spec['stop']:
            self.events[-1]['stopped'] = True

    def noise_of(self, q):
        gen, d, dev, K = self.sco_gens[q], self.d, self.dev, self.K
        return lambda f, step: torch.randn((K, d), generator=gen, device=dev)

    def bt_event(self, j, rows, ess_before):
        K, sp, dev, n_st = self.K, self.spec, self.dev, self.n
        t = n_st - j
        r = rows.numel()
        sel = self.slots(rows)
        nfe0, clf0, bwd0 = self.m.nfe, self.m.clf_calls, self.net.bwd
        offs = (torch.arange(r, device=dev) * K)[:, None]
        lwn = torch.log_softmax(self.lw[sel].view(r, K), 1)
        lr_s = self.lr[sel].view(r, K)
        la = lwn - lr_s
        kern, n_t, fw, bw = L.effective(sp['cfg'], t)
        rds = []
        for i, q in enumerate(rows.tolist()):
            self.probes[q] += 1
            self.run_ev[q].append((t, 1))
            g = sel[i * K:(i + 1) * K]
            rds.append(L.readings(self.net, kern, n_t, self.x[g], self.eps[g], self.mu[g], j, self.noise_of(q)))
        rd = torch.stack(rds)                                         # [r, K, n_t] (Taylor: [r, K, 4])
        taylor = kern['kind'] in ('tay', 'taych')
        if taylor:
            log_m = rd[..., 0 if sp['cfg']['var'] == 'taycap' else 1]
        else:
            log_m = L.lme(rd)
        beta = self.m.beta[j]
        log_h = beta * log_m
        nfe_sc = self.m.nfe - nfe0
        bwd_sc = self.net.bwd - bwd0
        if (nfe_sc, bwd_sc) != (fw * K * r, bw * K * r):
            raise RuntimeError(f'score passes {nfe_sc}, {bwd_sc} at t={t}, expected {fw * K * r}, {bw * K * r}')
        log_b = la + log_h
        p_b = torch.softmax(log_b, 1)
        p_w = lwn.exp()
        ev = {'state': j, 'runs': r, 'ess_before': float(ess_before.mean()), 'score': True, 'n_t': n_t,
              'kernel': L.kernel_key(kern), 'nfe_score': nfe_sc, 'nfe_moves': nfe_sc, 'bwd_score': bwd_sc,
              'clf_moves': self.m.clf_calls - clf0, 'tv_sel': float(tv(p_b, p_w).mean()),
              'log_h_minus_psi': float((log_h - lr_s).mean())}
        if sp['stop']:
            S, Nf, n1 = stop_stats(lwn, la, rd, beta)
            assert n1 >= 1
            trig = S <= KAPPA * Nf
            for i, q in enumerate(rows.tolist()):
                if bool(trig[i]):
                    self.enabled[q] = False
                    self.stop_at[q] = t
            ev.update({'stop_S': float(S.mean()), 'stop_N': float(Nf.mean()), 'stop_trig': int(trig.sum()),
                       'stop_split': [n1, n_t - n1]})
        rho = spearman_rows(log_h, lr_s)
        loc = systematic_rows(log_b, K, self.rgen)
        pl = (loc + offs).flatten()
        idx = sel[pl]
        new_lw = la.flatten()[pl] + lr_s.flatten()[pl] - log_b.flatten()[pl]
        self.take(sel, idx)
        self.lw[sel] = new_lw
        w = torch.softmax(new_lw.view(r, K), 1)
        ev.update({'n_parents': float(torch.tensor([torch.unique(v).numel() for v in loc]).double().mean()),
                   'ess_after_frac': float((1 / (w * w).sum(1) / K).mean())})
        ok = torch.isfinite(rho)
        if ok.any():
            ev['rho_h_psi'] = float(rho[ok].mean())
            ev['rho_h_psi_runs'] = int(ok.sum())
        self.xl[sel], self.ml[sel], self.lrl[sel], self.lwl[sel] = self.x[sel], self.mu[sel], self.lr[sel], self.lw[sel]
        self.last[rows] = j
        self.n_res[rows] += 1
        self.events.append(ev)

    def finish(self):
        out = super().finish()
        if self.spec['kind'] == 'bt':
            out['stop_at'] = self.stop_at
            out['probes'] = self.probes
            out['run_events'] = self.run_ev
            out['bwd'] = self.net.bwd
        return out


def summary(events):
    """Event counts, run-weighted means of the diagnostics, score passes."""
    out = {'n_event_groups': len(events)}
    if not events:
        return out
    tw = sum(e['runs'] for e in events)
    for key in ('ess_before', 'ess_after_frac', 'n_parents', 'tv_sel', 'log_h_minus_psi', 'rho_h_psi'):
        ks = [(e[key], e.get(key + '_runs', e['runs'])) for e in events if key in e]
        if ks:
            out[key] = sum(v * q for v, q in ks) / sum(q for _, q in ks)
    out['run_events'] = tw
    out['score_run_events'] = sum(e['runs'] for e in events if e.get('score'))
    out['nfe_score'] = sum(e.get('nfe_score', 0) for e in events)
    out['bwd_score'] = sum(e.get('bwd_score', 0) for e in events)
    out['first_state'] = min(e['state'] for e in events)
    return out
