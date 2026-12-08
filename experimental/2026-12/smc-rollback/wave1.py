"""Wave 1 of the rollback moves (实验计划 §2–§4): FK-SMC and FK + DAS tempering, each with the rollback moves and the
particle-count controls aligned in NFE, sampled and evaluated per evaluation set.

Chain (as schedule_diag.py): states j = 0..n-1 (n = 50, j = 0 is x_T); step i maps X[i] to X[i+1] ~ N(mu(X[i], i),
sigma_i^2 I); the last step has sigma = 0 and x_0 = mu(X[n-1]) = x0c(X[n-1]). Potential log psi_j = beta_t lambda
log p(c | x0c(X[j])) at j >= 1 (t = n - j; beta = 1 for FK-SMC, schedule_diag.das_beta for FK + DAS tempering, both 1
at j = n-1, so psi_{n-1} = R(x_0)), psi = 1 at x_T. Within each run, systematic resampling when its ESS < K/2 at
states 1..n-2; the terminal weights are kept. The kept state of an event at j is the run's previous resampling state l
(x_T before the first); the pool of the event is the run's population at l after the move at l (states, cached
mu(X[l]), log psi_l, log-weights W_l).

A block is X'[l+1..j] drawn from the base kernel starting at the cached mu(X[l]): j - l U-Net passes, the last one
giving mu(X'[j]) and log psi_j(X'[j]). Configs, per event at j:
  base        resampling only.  kp / kpp / kppp: base with K', K'', K''' particles per run (wave1_plan.aligned_K).
  restart     resample; X[j] noised to the level of l, x'_l ~ N(c X[j], (1 - c^2) I), c^2 = abar[l] / abar[j], then
              the base kernel from x'_l back to j (j - l + 1 passes, mu(x'_l) is not cached); weights unchanged
              (Liu et al. 2023, no correction).
  multichild  before resampling, a sibling block from each particle's X[l] with log-weight
              log w - log psi_j(x_j) + log psi_j(z_j); systematic resampling of the 2K back to K.
  is          resample; a new block for every slot from its X[l]; log w = log psi_j(z_j) - log psi_j(x_j).
  mh          resample; a new block, accepted with min(1, psi_j(z_j) / psi_j(x_j)); weights stay equal.
  seqmh       resample; every slot draws an ancestor from the pool with b ∝ W_l / psi_l and a block from it, accepted
              with min(1, psi_j(z_j) / psi_j(x_j)) (independence MH on (ancestor, block)).
  pcn         resample; the step noises e_i = (X[i+1] - mu(X[i])) / sigma_i of the block (i = l..j-1) become
              sqrt(1 - beta^2) e_i + beta xi with beta^2 = 1 - abar[l] / abar[j], accepted with min(1, rho).
  look        a lookahead block per particle, H = (psi_j(x_j) + psi_j(y_j)) / 2; resampling by W_l H / psi_l; a new
              block per slot with log w = log psi_j(z_j) - log H (2 (j - l) passes per slot).
  rej         ancestors from the pool with b ∝ W_l / psi_l, blocks accepted with probability psi_j(z_j) <= 1 until K
              are accepted; equal weights. Attempts per run and event are capped at CAP_FACTOR K / A_hat, A_hat the
              zero-NFE estimate sum_i b_i psi_j(x_j^i) of the acceptance rate (rollback_diag.rejection_acceptance);
              slots still empty at the cap are filled by systematic resampling of the current particles and the
              event is recorded as capped.
NFE counts every U-Net pass (main chain, every block including rejected and lookahead ones); classifier calls are
counted apart (main chain states 1..n-1 and the end of every block).
Labels for N_fam(u) (u = 40, 5) are given at state n - u; a slot whose block (l, j] contains n - u gets a new label.
Output of a set: R = ceil(1000 / K) independent runs of the config batched together; each run draws K samples (K the
level, also for kp/kpp/kppp) by multinomial resampling of its terminal weights, the first 1000 of the concatenation
form the evaluation set (metrics: wave1_eval.py).
"""
import math

import torch

LABEL_T = (40, 5)
CAP_FACTOR = 50
REJ_CHUNK = 8192
N_EVAL = 1000


class Model:
    """U-Net mean and tempered potential with NFE and classifier-call counters."""

    def __init__(self, diff, clf, target, lam, beta, batch=2048):
        self.diff, self.clf, self.target, self.lam, self.beta, self.batch = diff, clf, target, lam, beta, batch
        self.shape = diff.shape
        self.nfe = 0
        self.clf_calls = 0

    @torch.no_grad()
    def eval(self, x, i, potential=True, bf16=False, keep_eps=False, temper=True):
        """(mu [B, d], beta_i lambda log p(c | x0c) [B] float64 or None) at state i; x [B, d]. bf16: the U-Net pass
        under bf16 autocast, mu and x0c returned in float32, the classifier in float32. keep_eps: the U-Net output
        eps [B, d] of the call is left in self.eps_last. temper=False: the untempered lambda log p(c | x0c)."""
        if x.shape[0] == 0:
            if keep_eps:
                self.eps_last = x.clone()
            return x.clone(), (torch.zeros(0, dtype=torch.float64, device=x.device) if potential else None)
        mus, lrs, epss = [], [], []
        for c in range(0, x.shape[0], self.batch):
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=bf16):
                mu, eps, x0c = self.diff.mean(x[c:c + self.batch].view(-1, *self.shape), i)
            mu, x0c = mu.float(), x0c.float()
            mus.append(mu.flatten(1))
            if keep_eps:
                epss.append(eps.float().flatten(1))
            if potential:
                lrs.append(self.clf.logp(x0c)[:, self.target].double())
        self.nfe += x.shape[0]
        if keep_eps:
            self.eps_last = torch.cat(epss)
        if not potential:
            return torch.cat(mus), None
        self.clf_calls += x.shape[0]
        return torch.cat(mus), (self.beta[i] * self.lam if temper else self.lam) * torch.cat(lrs)


def block(model, mu_l, l, j, noise, bf16=False):
    """New states X'[l+1..j] from the cached mu(X[l]) [P, d] with l [P] (long, all < j); noise(i, sel) gives the
    standard normal step noise of step i for the slots sel. Returns (x'_j, mu(x'_j), log psi_j(x'_j)); bf16 as
    Model.eval."""
    diff = model.diff
    y = torch.empty_like(mu_l)
    mu = mu_l.clone()
    for i in range(int(l.min()), j):
        sel = (l <= i).nonzero().squeeze(1)
        y[sel] = mu[sel] + diff.sigma(i) * noise(i, sel)
        if i + 1 < j:
            mu[sel], _ = model.eval(y[sel], i + 1, potential=False, bf16=bf16)
    mu_j, lr_j = model.eval(y, j, bf16=bf16)
    return y, mu_j, lr_j


def systematic_rows(log_w, m, gen):
    """Systematic resampling of every row of log_w [r, k] to m indices in [0, k); one uniform per row, from the CPU
    generator gen, or gen(r) -> [r, 1] float64 CPU uniforms (one stream per row)."""
    w = torch.softmax(log_w, 1)
    cdf = torch.cumsum(w, 1)
    cdf = cdf / cdf[:, -1:]
    if callable(gen):
        u0 = gen(w.shape[0]).to(w.device)
    else:
        u0 = torch.rand((w.shape[0], 1), generator=gen, dtype=torch.float64).to(w.device)
    u = (torch.arange(m, dtype=torch.float64, device=w.device) + u0) / m
    return torch.searchsorted(cdf, u.contiguous()).clamp(max=w.shape[1] - 1)


def ess_rows(log_w):
    w = torch.softmax(log_w, 1)
    return 1.0 / (w * w).sum(1)


def rms(a, b):
    return ((a - b).double().pow(2).mean(1)).sqrt()


class Sampler:
    """R independent runs of K particles of one config, batched as P = R K slots (slot = run K + index)."""

    def __init__(self, model, config, R, K, seed_key, k_draw):
        self.m, self.cfg, self.R, self.K, self.k_draw = model, config, R, K, k_draw
        self.diff = model.diff
        self.n = self.diff.n_steps
        self.P = R * K
        self.dev = self.diff.device
        self.gen = torch.Generator(self.dev).manual_seed(seed_key)
        self.pgen = torch.Generator(self.dev).manual_seed(seed_key + 1)
        self.rgen = torch.Generator().manual_seed(seed_key + 7_919)
        self.events = []
        self.next_label = 0

    def randn(self, rows):
        return torch.randn((rows, self.d), generator=self.pgen, device=self.dev)

    def fresh(self, sel, l_sel, j):
        """New labels for the slots sel whose regenerated block (l, j] contains a label state."""
        for u, lab in self.labels.items():
            mask = l_sel < self.n - u
            k = int(mask.sum())
            if k:
                lab[sel[mask]] = torch.arange(self.next_label, self.next_label + k, device=self.dev)
                self.next_label += k

    def take(self, sel, idx):
        """Slots sel take the state of slots idx (global indices)."""
        for a in (self.x, self.mu, self.lr, self.lw, self.xl, self.ml, self.lrl, self.lwl):
            a[sel] = a[idx]
        for lab in self.labels.values():
            lab[sel] = lab[idx]
        if self.E is not None:
            self.E[:, sel] = self.E[:, idx]

    def resample(self, rows, sel):
        r, K = rows.numel(), self.K
        loc = systematic_rows(self.lw[sel].view(r, K), K, self.rgen)
        idx = (loc + (rows * K)[:, None]).flatten()
        self.take(sel, idx)
        self.lw[sel] = 0.0
        return idx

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
        self.labels = {}
        self.E = torch.zeros((n - 1, P, self.d), device=dev) if self.cfg == 'pcn' else None
        self.n_res = torch.zeros(R, dtype=torch.long, device=dev)
        for i in range(n - 1):
            j = i + 1
            eps = torch.randn(self.x.shape, generator=self.gen, device=dev)
            if self.E is not None:
                self.E[i] = eps
            self.x = self.mu + diff.sigma(i) * eps
            self.mu, lr_new = self.m.eval(self.x, j)
            self.lw += lr_new - self.lr
            self.lr = lr_new
            if 1 <= j <= n - 2:
                e = ess_rows(self.lw.view(R, K))
                rows = (e < 0.5 * K).nonzero().squeeze(1)
                if rows.numel():
                    self.event(j, rows, e[rows])
            if (n - j) in LABEL_T:
                self.labels[n - j] = torch.arange(self.next_label, self.next_label + P, device=dev)
                self.next_label += P
        return self.finish()

    def event(self, j, rows, ess_before):
        K, cfg = self.K, self.cfg
        sel = (rows[:, None] * K + torch.arange(K, device=self.dev)).flatten()
        l_sel = self.last[rows].repeat_interleave(K)
        r = rows.numel()
        nfe0 = self.m.nfe
        ev = {'state': j, 'runs': r, 'gap': float((j - self.last[rows]).double().mean()),
              'ess_before': float(ess_before.mean())}
        if cfg in ('base', 'kp', 'kpp', 'kppp'):
            idx = self.resample(rows, sel)
        elif cfg == 'restart':
            idx = self.resample(rows, sel)
            ab = torch.tensor(self.diff.abar, device=self.dev, dtype=torch.float64)
            c2 = (ab[l_sel] / ab[j]).float()[:, None]
            xs = c2.sqrt() * self.x[sel] + (1 - c2).sqrt() * self.randn(sel.numel())
            mu_s = torch.empty_like(xs)
            for lv in torch.unique(l_sel).tolist():
                g = (l_sel == lv).nonzero().squeeze(1)
                mu_s[g], _ = self.m.eval(xs[g], lv, potential=False)
            z, muz, lrz = block(self.m, mu_s, l_sel, j, lambda i, s: self.randn(s.numel()))
            ev['disp'] = float(rms(z, self.x[sel]).mean())
            self.x[sel], self.mu[sel], self.lr[sel] = z, muz, lrz
        elif cfg == 'multichild':
            z, muz, lrz = block(self.m, self.ml[sel], l_sel, j, lambda i, s: self.randn(s.numel()))
            lwz = self.lw[sel] - self.lr[sel] + lrz
            loc = systematic_rows(torch.cat([self.lw[sel].view(r, K), lwz.view(r, K)], 1), K, self.rgen)
            sib = (loc >= K).flatten()
            local = (torch.where(loc >= K, loc - K, loc) + torch.arange(r, device=self.dev)[:, None] * K).flatten()
            idx = sel[local]
            new_x = torch.where(sib[:, None], z[local], self.x[idx])
            new_mu = torch.where(sib[:, None], muz[local], self.mu[idx])
            new_lr = torch.where(sib, lrz[local], self.lr[idx])
            for lab in self.labels.values():
                lab[sel] = lab[idx]
            self.x[sel], self.mu[sel], self.lr[sel] = new_x, new_mu, new_lr
            self.lw[sel] = 0.0
            self.fresh(sel[sib], l_sel[sib], j)
            ev['sibling_frac'] = float(sib.double().mean())
        elif cfg in ('is', 'mh', 'pcn'):
            idx = self.resample(rows, sel)
            if cfg == 'pcn':
                ab = torch.tensor(self.diff.abar, device=self.dev, dtype=torch.float64)
                beta = (1 - ab[l_sel] / ab[j]).clamp(min=0).sqrt().float()[:, None]
                a = (1 - beta ** 2).sqrt()
                e_new = {}

                def noise(i, s):
                    v = a[s] * self.E[i][sel[s]] + beta[s] * self.randn(s.numel())
                    e_new[i] = (s, v)
                    return v
            else:
                def noise(i, s):
                    return self.randn(s.numel())
            z, muz, lrz = block(self.m, self.ml[sel], l_sel, j, noise)
            log_rho = lrz - self.lr[sel]
            d = rms(z, self.x[sel])
            a_mh = log_rho.clamp(max=0).exp()
            ev.update({'mean_a': float(a_mh.mean()), 'disp': float(d.mean()), 'disp_aw': float((a_mh * d).mean())})
            if cfg == 'is':
                self.lw[sel] = log_rho
                self.x[sel], self.mu[sel], self.lr[sel] = z, muz, lrz
                self.fresh(sel, l_sel, j)
                ev['is_ess_frac'] = float((ess_rows(log_rho.view(r, K)) / K).mean())
            else:
                acc = torch.rand(log_rho.shape, generator=self.pgen, device=self.dev, dtype=torch.float64).log() < log_rho
                s_acc = sel[acc]
                self.x[s_acc], self.mu[s_acc], self.lr[s_acc] = z[acc], muz[acc], lrz[acc]
                if cfg == 'pcn':
                    for i, (s, v) in e_new.items():
                        keep = acc[s]
                        self.E[i][sel[s[keep]]] = v[keep]
                self.fresh(s_acc, l_sel[acc], j)
                ev['accept'] = float(acc.double().mean())
        elif cfg == 'seqmh':
            pool_ml = self.ml[sel].clone()
            pool_lab = {u: lab[sel].clone() for u, lab in self.labels.items()}
            bprob = torch.softmax((self.lwl[sel] - self.lrl[sel]).view(r, K), 1)
            idx = self.resample(rows, sel)
            b = torch.multinomial(bprob, K, replacement=True, generator=self.pgen)
            b = (b + torch.arange(r, device=self.dev)[:, None] * K).flatten()
            z, muz, lrz = block(self.m, pool_ml[b], l_sel, j, lambda i, s: self.randn(s.numel()))
            log_rho = lrz - self.lr[sel]
            d = rms(z, self.x[sel])
            a_mh = log_rho.clamp(max=0).exp()
            acc = torch.rand(log_rho.shape, generator=self.pgen, device=self.dev, dtype=torch.float64).log() < log_rho
            s_acc = sel[acc]
            self.x[s_acc], self.mu[s_acc], self.lr[s_acc] = z[acc], muz[acc], lrz[acc]
            for u, lab in self.labels.items():
                lab[s_acc] = pool_lab[u][b[acc]]
            self.fresh(s_acc, l_sel[acc], j)
            ev.update({'mean_a': float(a_mh.mean()), 'disp': float(d.mean()), 'disp_aw': float((a_mh * d).mean()),
                       'accept': float(acc.double().mean()),
                       'other_ancestor_frac': float((sel[b[acc]] != idx[acc]).double().mean()) if acc.any() else 0.0})
        elif cfg == 'look':
            y, _, lry = block(self.m, self.ml[sel], l_sel, j, lambda i, s: self.randn(s.numel()))
            log_h = torch.logaddexp(self.lr[sel], lry) - math.log(2)
            loc = systematic_rows((self.lwl[sel] - self.lrl[sel] + log_h).view(r, K), K, self.rgen)
            idx = (loc + (rows * K)[:, None]).flatten()
            h_full = torch.zeros_like(self.lr)
            h_full[sel] = log_h
            self.take(sel, idx)
            log_h = h_full[idx]
            z, muz, lrz = block(self.m, self.ml[sel], l_sel, j, lambda i, s: self.randn(s.numel()))
            d = rms(z, self.x[sel])
            self.x[sel], self.mu[sel], self.lr[sel] = z, muz, lrz
            self.lw[sel] = lrz - log_h
            self.fresh(sel, l_sel, j)
            ev.update({'disp': float(d.mean()), 'is_ess_frac': float((ess_rows(self.lw[sel].view(r, K)) / K).mean())})
        elif cfg == 'rej':
            idx = self.rejection(j, rows, sel, l_sel, ev)
        else:
            raise ValueError(cfg)
        ev['n_parents'] = float(torch.tensor([torch.unique(v).numel() for v in idx.view(r, K)]).double().mean())
        ev['nfe_moves'] = self.m.nfe - nfe0
        self.xl[sel], self.ml[sel], self.lrl[sel], self.lwl[sel] = self.x[sel], self.mu[sel], self.lr[sel], self.lw[sel]
        self.last[rows] = j
        self.n_res[rows] += 1
        self.events.append(ev)

    def rejection(self, j, rows, sel, l_sel, ev):
        """K accepted blocks per run; returns the global source slot of every new slot (its pool ancestor, or the
        current particle that filled it at the cap)."""
        K, r, dev = self.K, rows.numel(), self.dev
        bprob = torch.softmax((self.lwl[sel] - self.lrl[sel]).view(r, K), 1)
        a_hat = (bprob * self.lr[sel].view(r, K).exp()).sum(1).clamp(min=1e-6)
        cap = torch.ceil(CAP_FACTOR * K / a_hat).long()
        pool_ml = self.ml[sel].clone()
        new_x = torch.empty((r, K, self.d), device=dev)
        new_mu = torch.empty_like(new_x)
        new_lr = torch.empty((r, K), dtype=torch.float64, device=dev)
        src = torch.full((r, K), -1, dtype=torch.long, device=dev)
        got = torch.zeros(r, dtype=torch.long, device=dev)
        att = torch.zeros(r, dtype=torch.long, device=dev)
        acc_n = torch.zeros(r, dtype=torch.long, device=dev)
        a_est = a_hat.clone()
        while True:
            act = ((got < K) & (att < cap)).nonzero().squeeze(1)
            if act.numel() == 0:
                break
            need = (K - got[act]).double()
            m = torch.minimum(torch.ceil(1.2 * need / a_est[act]) + 4, (cap[act] - att[act]).double())
            if m.sum() > REJ_CHUNK:
                m = torch.clamp(torch.floor(m * REJ_CHUNK / m.sum()), min=1)
            m = m.long()
            prow = act.repeat_interleave(m)
            draws = torch.cat([torch.multinomial(bprob[q], int(mq), replacement=True, generator=self.pgen)
                               for q, mq in zip(act.tolist(), m.tolist())])
            pslot = prow * K + draws
            z, muz, lrz = block(self.m, pool_ml[pslot], l_sel[pslot], j, lambda i, s: self.randn(s.numel()))
            acc = torch.rand(lrz.shape, generator=self.pgen, device=dev, dtype=torch.float64).log() < lrz
            att.index_add_(0, act, m)
            ai = acc.nonzero().squeeze(1)
            ar = prow[ai]
            acc_n.index_add_(0, ar, torch.ones_like(ar))
            pos = got[ar] + torch.arange(ar.numel(), device=dev) - torch.searchsorted(ar, ar)
            ok = pos < K
            ai, ar, pos = ai[ok], ar[ok], pos[ok]
            new_x[ar, pos], new_mu[ar, pos], new_lr[ar, pos] = z[ai], muz[ai], lrz[ai]
            src[ar, pos] = sel[pslot[ai]]
            got.index_add_(0, ar, torch.ones_like(ar))
            a_est = (acc_n.double() + 10 * a_hat) / (att.double() + 10)
        short = (got < K).nonzero().squeeze(1).tolist()
        filled = torch.zeros((r, K), dtype=torch.bool, device=dev)
        for q in short:
            g = int(got[q])
            loc = systematic_rows(self.lw[sel].view(r, K)[q:q + 1], K - g, self.rgen)[0]
            src[q, g:] = sel[q * K + loc]
            filled[q, g:] = True
        src, filled = src.flatten(), filled.flatten()
        new_x, new_mu, new_lr = new_x.view(r * K, -1), new_mu.view(r * K, -1), new_lr.flatten()
        new_x[filled], new_mu[filled], new_lr[filled] = self.x[src[filled]], self.mu[src[filled]], self.lr[src[filled]]
        for lab in self.labels.values():
            lab[sel] = lab[src]
        self.x[sel], self.mu[sel], self.lr[sel] = new_x, new_mu, new_lr
        self.lw[sel] = 0.0
        self.fresh(sel[~filled], l_sel[~filled], j)
        ev.update({'attempts': int(att.sum()), 'accepted': int(got.sum()) - int(filled.sum()),
                   'accepted_raw': int(acc_n.sum()), 'a_hat': float(a_hat.mean()), 'capped_runs': len(short),
                   'filled': int(filled.sum()), 'block_len': float((j - l_sel).double().mean()),
                   'cap_mean': float(cap.double().mean())})
        return src

    def finish(self):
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
        cg = torch.Generator().manual_seed(int(torch.randint(0, 2 ** 62, (), generator=self.rgen)))
        draws = torch.multinomial(w.cpu(), self.k_draw, replacement=True, generator=cg)
        draws = (draws + torch.arange(R)[:, None] * K).flatten()[:N_EVAL]
        return {'x0': self.mu, 'lr': self.lr, 'log_w': lw, 'ess': ess.tolist(), 'n_fam': n_fam, 'draws': draws,
                'n_resample': self.n_res.tolist(), 'events': self.events}
