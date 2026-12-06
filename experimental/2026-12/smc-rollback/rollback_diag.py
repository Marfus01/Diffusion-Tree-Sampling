"""Rollback moves after FK resampling on the CIFAR-10 base chain: MH acceptance and log-weight diagnostics.

FK with the base proposal and the plug-in potential log psi(x, i) = lambda r(x0c(x, i)) at code steps i >= 1
(psi = 1 at x_T, i = 0). Step i maps state X[i] (noise level abar[i], i = 0 noisiest) to X[i+1] ~ N(mu(X[i], i),
sigma_i^2 I); the last step has sigma = 0 and x_0 = x0c(X[n-1]), so its increment is 1 and the terminal weight is
R(x_0). Systematic resampling when ESS < K/2 at states 1..n-2, as smc_pool.py. The main chain is plain FK: the
moves below are measured on the resampled population and never applied.

At a resampling at state j, every slot proposes a new block X'[j-k..j] keeping X[0..j-k-1] (k+1 new states, k+1
U-Net passes counting the potential at X'[j]); with s = j-k, mu_s1 = mu(X[s-1], s-1), sig = sigma_{s-1},
c^2 = abar[s] / abar[j], tau2 = 1 - c^2, the first new state is drawn from
  anc    p_theta(. | X[s-1]) = N(mu_s1, sig^2 I)                      log rho = dlog psi
  noise  q(. | X[j]) = N(c X[j], tau2 I)                              log rho = B_noise + dlog psi,
         B_noise = log p(x'_s | X[s-1]) - log p(x_s | X[s-1]) + log q(x_s | x'_j) - log q(x'_s | x_j)
  two    r(. | X[s-1], X[j]) ∝ N(mu_s1, sig^2) N(c X[j], tau2)         log rho = B_two + dlog psi,
         B_two = log g(x_s; x'_j) - log g(x'_s; x_j) + log Z(x_j) - log Z(x'_j),
         g(x; y) = N(x; c y, tau2 I), Z(y) = N(c y; mu_s1, (sig^2 + tau2) I)
  pcn    the step noises e_i = (X[i+1] - mu(X[i], i)) / sigma_i of the block (i = s-1..j-1) moved to
         sqrt(1 - beta^2) e_i + beta xi; the path is a bijection of the noises given X[s-1], their base law is
         N(0, I) and the move is reversible for it, so                log rho = dlog psi;
         beta fixed in advance, 'fwd' meaning beta^2 = 1 - abar[s] / abar[j] (the variance of q above)
and the rest of the block from the base kernel (pcn: from its moved noises); dlog psi = log psi(x'_j) - log psi(x_j).
anc_last is anc with the block starting after the previous resampling state (or x_T), keeping that state: the move
of 方向梳理 §3.4. Per (event, move): MH acceptance mean min(1, rho), also in log and as the count of one MH draw per
slot; quantiles of log rho, B and dlog psi; IS ESS of rho over the slots; RMS pixel distances |x'_j - x_j| (also
weighted by min(1, rho)) and |x'_s - x_s|; as scale, the RMS distance between slots of different parents. Before
each resampling, the acceptance rate of the rejection version (PRC from the previous resampling state) at zero NFE,
see rejection_acceptance.
Usage: python rollback_diag.py <L2 model args> --target c --K 1000 --seed 0 --depths 1,2,5 [--pcn-betas fwd] --out <dir>
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / '2026-11' / 'd1-soft-value'))
from image_models import Classifier, TFGDiffusion, use_tf32  # noqa: E402
from smc_pool import ess, systematic_resample  # noqa: E402

QS = (0.05, 0.25, 0.5, 0.75, 0.95)


class Chain:
    def __init__(self, diff, clf, target, lam, batch=1280):
        self.diff, self.clf, self.target, self.lam, self.batch = diff, clf, target, lam, batch
        self.shape = diff.shape

    @torch.no_grad()
    def eval(self, x, i):
        """(mu(x, i) [B, d], lambda r(x0c(x, i)) [B] float64) from one U-Net pass per microbatch."""
        mus, lrs = [], []
        for c in range(0, x.shape[0], self.batch):
            mu, _, x0c = self.diff.mean(x[c:c + self.batch].view(-1, *self.shape), i)
            mus.append(mu.flatten(1))
            lrs.append(self.lam * self.clf.logp(x0c)[:, self.target].double())
        return torch.cat(mus), torch.cat(lrs)


def sqn(v):
    return (v.double() ** 2).sum(-1)


def rms(a, b):
    return (sqn(a - b) / a.shape[1]).sqrt()


def wquant(v):
    v = v[torch.isfinite(v)]
    return {str(q): float(torch.quantile(v, q)) for q in QS} | {'mean': float(v.mean()), 'sd': float(v.std())}


def propose(chain, X, M, j, k, lr_j, kind, gen, beta=1.0):
    """New block X'[j-k..j] for every slot; returns (log rho, B, dlog psi, x'_s, x'_j)."""
    diff, s = chain.diff, j - k
    mu1, sig = M[s - 1], diff.sigma(s - 1)
    xs, xj = X[s], X[j]
    c2 = diff.abar[s] / diff.abar[j]
    c, tau2 = math.sqrt(c2), 1 - c2
    if kind == 'pcn':
        a = math.sqrt(1 - beta ** 2)
        eps = lambda i: (X[i + 1] - M[i]) / diff.sigma(i)
        noise = lambda i: a * eps(i) + beta * torch.randn(xs.shape, generator=gen, device=xs.device)
    else:
        noise = lambda i: torch.randn(xs.shape, generator=gen, device=xs.device)
    z = noise(s - 1)
    if kind in ('anc', 'pcn'):
        xs_new = mu1 + sig * z
    elif kind == 'noise':
        xs_new = c * xj + math.sqrt(tau2) * z
    else:
        prec = 1 / sig ** 2 + 1 / tau2
        xs_new = (mu1 / sig ** 2 + c * xj / tau2) / prec + z / math.sqrt(prec)
    y = xs_new
    for i in range(s, j):
        mu, _ = chain.eval(y, i)
        y = mu + diff.sigma(i) * noise(i)
    _, lr_new = chain.eval(y, j)
    dpsi = lr_new - lr_j
    if kind in ('anc', 'pcn'):
        b = torch.zeros_like(dpsi)
    elif kind == 'noise':
        b = (-(sqn(xs_new - mu1) - sqn(xs - mu1)) / (2 * sig ** 2)
             - (sqn(xs - c * y) - sqn(xs_new - c * xj)) / (2 * tau2))
    else:
        b = (-(sqn(xs - c * y) - sqn(xs_new - c * xj)) / (2 * tau2)
             - (sqn(c * xj - mu1) - sqn(c * y - mu1)) / (2 * (sig ** 2 + tau2)))
    return b + dpsi, b, dpsi, xs_new, y


def summarise(log_rho, b, dpsi, xs_old, xs_new, xj_old, xj_new, k_new, gen):
    log_a = log_rho.clamp(max=0)
    a = torch.exp(log_a)
    u = torch.rand(log_rho.shape, generator=gen, device=log_rho.device, dtype=torch.float64)
    w = torch.softmax(log_rho, 0)
    d_j = rms(xj_new, xj_old)
    return {'new_states': k_new, 'nfe_per_slot': k_new, 'mh_accept': float(a.mean()),
            'log_mh_accept': float(torch.logsumexp(log_a, 0) - math.log(log_rho.shape[0])),
            'mh_accepted': int((u.log() < log_rho).sum()), 'is_ess_frac': float(1 / (w * w).sum() / log_rho.shape[0]),
            'log_rho': wquant(log_rho), 'boundary': wquant(b), 'dlog_psi': wquant(dpsi),
            'rms_xj': wquant(d_j), 'rms_xj_accept_weighted': float((a * d_j).mean()), 'rms_xs': wquant(rms(xs_new, xs_old))}


def rejection_acceptance(lr_s, lr_j, cost):
    """Single-sample unbiased estimates of the PRC acceptance rate from the checkpoint s (方向梳理 §3.3).

    The population at s is equally weighted (s is the previous resampling state or x_T) and slot i at j is the one
    descendant of slot i at s, so psi_j(x_j^i) estimates H_{s,j}(x_s^i) once per parent:
      split  parents b_i ∝ 1 / psi_s(x_s^i), child accepted with psi_j <= 1:  A = sum_i b_i psi_j(x_j^i);
      std    parents uniform, child accepted with (psi_j / psi_s) min_l psi_s(x_s^l):
             A = mean_i psi_j(x_j^i) / psi_s(x_s^i) * min_l psi_s(x_s^l).
    Expected U-Net passes per equally weighted output: cost / A with cost = j - s (mu at x_s cached)."""
    b = torch.softmax(-lr_s, 0)
    a_split = float((b * lr_j.exp()).sum())
    a_std = float((lr_j - lr_s + lr_s.min()).exp().mean())
    return {'A_split': a_split, 'A_std': a_std, 'cost_block': cost,
            'nfe_per_sample_split': cost / a_split, 'nfe_per_sample_std': cost / a_std}


def run(chain, K, depths, seed, keep_raw, betas=()):
    diff, n, dev = chain.diff, chain.diff.n_steps, chain.diff.device
    gen = torch.Generator(dev).manual_seed(seed * 100_003 + K)
    pgen = torch.Generator(dev).manual_seed(seed * 100_003 + K + 1)
    rgen = torch.Generator().manual_seed(seed * 100_003 + K + 7_919)
    x = diff.prior(K, gen).flatten(1)
    X = torch.empty((n, K, x.shape[1]), device=dev)
    M = torch.empty_like(X)
    X[0] = x
    mu, _ = chain.eval(x, 0)
    M[0] = mu
    lr = torch.zeros(K, dtype=torch.float64, device=dev)
    LR = torch.zeros((n, K), dtype=torch.float64, device=dev)
    log_w = torch.zeros_like(lr)
    last, events, raw = 0, [], []
    for i in range(n - 1):
        j = i + 1
        X[j] = M[i] + diff.sigma(i) * torch.randn(x.shape, generator=gen, device=dev)
        M[j], lr_new = chain.eval(X[j], j)
        log_w += lr_new - lr
        lr = LR[j] = lr_new
        e = ess(log_w)
        if not (1 <= j <= n - 2 and e < 0.5 * K):
            continue
        prc = rejection_acceptance(LR[last], LR[j], j - last)
        idx = systematic_resample(torch.softmax(log_w, 0), rgen)
        X[:j + 1], M[:j + 1], LR[:j + 1] = X[:j + 1][:, idx], M[:j + 1][:, idx], LR[:j + 1][:, idx]
        lr = LR[j]
        log_w = torch.zeros_like(log_w)
        perm = torch.randperm(K, generator=rgen).to(dev)
        other = idx[perm] != idx
        ev = {'state': j, 't': n - j, 'timestep': diff.ts[j], 'abar': diff.abar[j], 'ess_before': e,
              'n_parents': int(torch.unique(idx).numel()), 'prev_resample_state': last, 'rejection': prc,
              'rms_between_parents': wquant(rms(X[j], X[j][perm])[other]), 'moves': {}}
        moves = [('anc_last', 'anc', j - last - 1)] if j - last - 1 >= 0 else []
        moves = [(n_, kd, k, 1.0) for n_, kd, k in moves]
        moves += [(f'{kind}_k{k}', kind, k, 1.0) for k in depths if j - k - 1 >= 0 for kind in ('anc', 'noise', 'two')]
        fwd = lambda k: math.sqrt(1 - diff.abar[j - k] / diff.abar[j])
        moves += [(f'pcn{b}_k{k}', 'pcn', k, fwd(k) if b == 'fwd' else float(b))
                  for k in depths if j - k - 1 >= 0 for b in betas]
        t0 = time.time()
        for name, kind, k, beta in moves:
            log_rho, b, dpsi, xs_new, xj_new = propose(chain, X, M, j, k, lr, kind, pgen, beta)
            ev['moves'][name] = summarise(log_rho, b, dpsi, X[j - k], xs_new, X[j], xj_new, k + 1, pgen)
            if keep_raw:
                raw.append({'state': j, 'move': name, 'log_rho': log_rho.cpu(), 'boundary': b.cpu(), 'dlog_psi': dpsi.cpu()})
        ev['seconds_moves'] = time.time() - t0
        events.append(ev)
        print(json.dumps({'state': j, 't': n - j, 'ess_before': e, 'n_parents': ev['n_parents'],
                          'A_split': round(prc['A_split'], 4), 'A_std': round(prc['A_std'], 4),
                          **{m: round(v['mh_accept'], 4) for m, v in ev['moves'].items()}}), flush=True)
        last = j
    return events, raw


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
    ap.add_argument('--depths', default='1,2,5')
    ap.add_argument('--pcn-betas', default='', help="comma-separated beta of the pcn move, numbers or 'fwd' (none by default)")
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    use_tf32()
    dev = 'cuda'
    diff = TFGDiffusion(args.model, args.ckpt, args.tfg, args.steps, dev)
    clf = Classifier(args.model, args.clf_kind, args.clf_path, args.tfg, args.preprocess, dev)
    chain = Chain(diff, clf, args.target, args.lam)
    t0 = time.time()
    events, raw = run(chain, args.K, [int(k) for k in args.depths.split(',')], args.seed, keep_raw=True,
                      betas=[b for b in args.pcn_betas.split(',') if b])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f'c{args.target}_K{args.K}_r{args.seed}'
    (out / f'diag_{tag}.json').write_text(json.dumps({'args': vars(args), 'ts': diff.ts, 'seconds': time.time() - t0,
                                                      'events': events}, indent=1))
    torch.save(raw, out / f'raw_{tag}.pt')


if __name__ == '__main__':
    main()
