"""Resampling schedules of FK on the CIFAR-10 base chain, with and without DAS tempering: rollback diagnostics,
endpoints, and per-step increment statistics.

Potential at state j (remaining steps t = n - j): log psi_j = beta_t lambda log p(c | x0c(x_j)), psi = 1 at x_T, with
  beta_t = 1                                   (no tempering)
  beta_t = min{1, 2^{(n - t) / (rho n)} - 1}   (DAS, rho = ln 2 / (T ln(1 + gamma)); gamma = 0.008, T = 100 gives
                                                rho = 0.870; beta = 1 from t <= 6 at n = 50, so the terminal weight
                                                at x_1 is R(x_0) with x_0 = x0c(x_1) as in rollback_diag.py)
Resampling (systematic): adaptive when ESS < K/2 at states 1..n-2, or at the fixed remaining steps --times.
The moves are measured on the resampled population and never applied (rollback_diag.propose): the block after the
previous resampling state s (or x_T) regenerated from the base kernel (anc_last) and the noise-space pCN of the
same block with beta_pcn^2 = 1 - abar[s] / abar[j], s the kept state. Before each resampling, the zero-NFE
acceptance of the rejection version (rollback_diag.rejection_acceptance).
Endpoints: x_0, log-weights, lambda log p(c | x_0), ancestor labels at t = 40 and 5 for
N_fam(u) = 1 / sum_a A_{u,a}^2, A_{u,a} the terminal mass of the descendants of the ancestor a labelled at t = u.
--stepwise: one run of K particles without resampling; per state j, the increment log psi_j - log psi_{j-1} from
equal weights (its sd over the particles and ESS/K) for beta = 1 and for DAS, the Pearson correlation of
lambda log p(c | x0c) between consecutive states, its mean and sd, and the classifier accuracy of x0c(x_j).
Usage: python schedule_diag.py <L2 model args> --target c --K 1000 --seed 0 [--times 40,30,20,10] [--das-rho 0.87]
       --out <dir> [--stepwise]
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch

from rollback_diag import Chain, propose, rejection_acceptance, rms, summarise, wquant
from rollback_diag import Classifier, TFGDiffusion, use_tf32  # noqa: F401
from smc_pool import ess, systematic_resample

LABEL_T = (40, 5)


def das_beta(n, rho):
    return [1.0 if rho <= 0 else min(1.0, 2 ** ((n - t) / (rho * n)) - 1) for t in (n - j for j in range(n))]


class TChain(Chain):
    """Chain whose eval returns the tempered potential beta_t lambda log p; full() also returns the untempered value
    and whether x0c is classified as the target."""

    def __init__(self, diff, clf, target, lam, beta, batch=1280):
        super().__init__(diff, clf, target, lam, batch)
        self.beta = beta

    @torch.no_grad()
    def full(self, x, i):
        mus, lrs, hit = [], [], []
        for c in range(0, x.shape[0], self.batch):
            mu, _, x0c = self.diff.mean(x[c:c + self.batch].view(-1, *self.shape), i)
            lp = self.clf.logp(x0c)
            mus.append(mu.flatten(1))
            lrs.append(self.lam * lp[:, self.target].double())
            hit.append(lp.argmax(-1) == self.target)
        return torch.cat(mus), torch.cat(lrs), torch.cat(hit)

    def eval(self, x, i):
        mu, lr, _ = self.full(x, i)
        return mu, self.beta[i] * lr


def n_fam(anc, log_w):
    m = torch.softmax(log_w, 0)
    a = torch.zeros(anc.shape[0], dtype=m.dtype, device=m.device).index_add_(0, anc.long(), m)
    return float(1 / (a * a).sum())


def run(chain, K, seed, fixed, moves=True):
    diff, n, dev = chain.diff, chain.diff.n_steps, chain.diff.device
    gen = torch.Generator(dev).manual_seed(seed * 100_003 + K)
    pgen = torch.Generator(dev).manual_seed(seed * 100_003 + K + 1)
    rgen = torch.Generator().manual_seed(seed * 100_003 + K + 7_919)
    x = diff.prior(K, gen).flatten(1)
    X = torch.empty((n, K, x.shape[1]), device=dev)
    M = torch.empty_like(X)
    X[0] = x
    M[0], _ = chain.eval(x, 0)
    LR = torch.zeros((n, K), dtype=torch.float64, device=dev)
    log_w = torch.zeros(K, dtype=torch.float64, device=dev)
    last, events, anc = 0, [], {}
    for i in range(n - 1):
        j = i + 1
        X[j] = M[i] + diff.sigma(i) * torch.randn(x.shape, generator=gen, device=dev)
        M[j], LR[j] = chain.eval(X[j], j)
        log_w += LR[j] - LR[i]
        e = ess(log_w)
        if 1 <= j <= n - 2 and ((n - j) in fixed if fixed else e < 0.5 * K):
            prc = rejection_acceptance(LR[last], LR[j], j - last)
            idx = systematic_resample(torch.softmax(log_w, 0), rgen)
            X[:j + 1], M[:j + 1], LR[:j + 1] = X[:j + 1][:, idx], M[:j + 1][:, idx], LR[:j + 1][:, idx]
            anc = {u: a[idx] for u, a in anc.items()}
            log_w = torch.zeros_like(log_w)
            torch.randperm(K, generator=rgen)
            ev = {'state': j, 't': n - j, 'ess_before': e, 'gap': j - last, 'n_parents': int(torch.unique(idx).numel()),
                  'rejection': prc, 'moves': {}}
            k = j - last - 1
            beta_pcn = math.sqrt(1 - diff.abar[last] / diff.abar[j])
            for name, kind, beta in (('anc_last', 'anc', 1.0), ('pcn_last', 'pcn', beta_pcn)) if moves else ():
                log_rho, b, dpsi, xs_new, xj_new = propose(chain, X, M, j, k, LR[j], kind, pgen, beta)
                ev['moves'][name] = summarise(log_rho, b, dpsi, X[j - k], xs_new, X[j], xj_new, k + 1, pgen)
            ev['beta_pcn'] = beta_pcn
            events.append(ev)
            print(json.dumps({'t': n - j, 'ess_before': round(e, 1), 'gap': j - last, 'A': round(prc['A_split'], 4),
                              **{m: round(v['mh_accept'], 4) for m, v in ev['moves'].items()}}), flush=True)
            last = j
        if (n - j) in LABEL_T:
            anc[n - j] = torch.arange(K, device=dev)
    end = {'z': M[n - 1].view(-1, *diff.shape).half().cpu(), 'log_w': log_w.cpu(), 'lr': LR[n - 1].cpu(),
           'n_fam': {u: n_fam(a, log_w) for u, a in anc.items()}, 'ess_final': ess(log_w), 'n_resample': len(events)}
    return events, end


def stepwise(chain, K, seed, beta_das):
    diff, n, dev = chain.diff, chain.diff.n_steps, chain.diff.device
    gen = torch.Generator(dev).manual_seed(seed * 100_003 + K)
    x = diff.prior(K, gen).flatten(1)
    mu, _, _ = chain.full(x, 0)
    prev = torch.zeros(K, dtype=torch.float64, device=dev)
    rows = []
    for i in range(n - 1):
        j = i + 1
        x = mu + diff.sigma(i) * torch.randn(x.shape, generator=gen, device=dev)
        mu, lr, hit = chain.full(x, j)
        row = {'state': j, 't': n - j, 'lr_mean': float(lr.mean()), 'lr_sd': float(lr.std()), 'acc_x0c': float(hit.double().mean()),
               'corr_prev': float(torch.corrcoef(torch.stack([prev, lr]))[0, 1]) if j >= 2 else None,
               'beta_das': beta_das[j]}
        for name, inc in (('plain', lr - prev), ('das', beta_das[j] * lr - beta_das[i] * prev)):
            row[f'incr_sd_{name}'] = float(inc.std())
            row[f'step_ess_frac_{name}'] = ess(inc) / K
        rows.append(row)
        prev = lr
    return rows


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
    ap.add_argument('--lam', type=float, default=1.0)
    ap.add_argument('--K', type=int, required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--times', default='', help='fixed resampling at these remaining steps; adaptive when empty')
    ap.add_argument('--das-rho', type=float, default=0.0, help='DAS tempering with this rho; none when 0')
    ap.add_argument('--das-rho-stepwise', type=float, default=0.8699)
    ap.add_argument('--stepwise', action='store_true')
    ap.add_argument('--no-moves', action='store_true', help='main chain and endpoints only (same chain: moves draw from their own generator)')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    use_tf32()
    dev = 'cuda'
    diff = TFGDiffusion(args.model, args.ckpt, args.tfg, args.steps, dev)
    clf = Classifier(args.model, args.clf_kind, args.clf_path, args.tfg, args.preprocess, dev)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if args.stepwise:
        chain = TChain(diff, clf, args.target, args.lam, [1.0] * diff.n_steps)
        rows = stepwise(chain, args.K, args.seed, das_beta(diff.n_steps, args.das_rho_stepwise))
        (out / f'stepwise_c{args.target}_K{args.K}_r{args.seed}.json').write_text(
            json.dumps({'args': vars(args), 'seconds': time.time() - t0, 'rows': rows}, indent=1))
        return
    beta = das_beta(diff.n_steps, args.das_rho)
    chain = TChain(diff, clf, args.target, args.lam, beta)
    fixed = {int(t) for t in args.times.split(',') if t}
    events, end = run(chain, args.K, args.seed, fixed, moves=not args.no_moves)
    tag = f"c{args.target}_r{args.seed}_" if args.seed else f"c{args.target}_"
    tag += f"{'fix' + args.times.replace(',', '-') if fixed else 'adapt'}_{'das' if args.das_rho > 0 else 'plain'}"
    end['meta'] = {'args': vars(args), 'beta': beta, 'ts': diff.ts}
    torch.save(end, out / f'end_{tag}.pt')
    summ = {k: end[k] for k in ('n_fam', 'ess_final', 'n_resample')}
    (out / f'diag_{tag}.json').write_text(json.dumps({'args': vars(args), 'beta': beta, 'seconds': time.time() - t0,
                                                      'end': summ, 'events': events}, indent=1))
    print(json.dumps(summ), flush=True)


if __name__ == '__main__':
    main()
