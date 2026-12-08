"""Shares, killed set, pilot rescue and second moment of one population, shared by budget_summary.py and
budget_smc_summary.py. Every function takes log scores and multiplicities m [Bt, S] of the S nodes (a row of ones
for the sample itself, other rows a resample of the trajectories), so point estimates and bootstrap replicates
come from the same code.

For a population with plug-in log score lw [S], ideal log score lq [S] and K offspring slots:
  p_i = w_i / sum_j m_j w_j, kappa_i = max(0, 1 - K p_i) (probability of no offspring under systematic resampling
  with a uniform offset), killed: kappa_i > 0, q_i = e^{lq_i} / sum_j m_j e^{lq_j}, true rescue T_i: killed and
  K q_i >= 1. Counts are kappa-weighted (expectation over the offset) and multiplicity-weighted.
Pilot log scores lH [R, S], one row per disjoint pilot subset: p^ normalised over the whole population, pilot
rescue P_i: killed and K p^_i >= 1. Prescreen phi: killed nodes in descending lw until their kappa reaches
phi sum kappa, the crossing node included; only those can be rescued.
"""
import numpy as np
from scipy.special import logsumexp

# columns of rescue_sums
COLS = ('kill', 'T', 'P', 'PT', 'qT', 'qPT', 'FM', 'sel')


def shares(lx, m):
    """Per-copy shares e^{lx} / sum_j m_j e^{lx_j}: lx [S] -> [Bt, S], lx [R, S] -> [Bt, R, S]."""
    e = np.exp(lx - lx.max(-1, keepdims=True))
    if e.ndim == 1:
        return e[None] / (m @ e)[:, None]
    return e[None] / np.einsum('bs,rs->br', m, e)[:, :, None]


def killed_truth(lw, lq, K, m):
    p, q = shares(lw, m), shares(lq, m)
    kap = np.maximum(0.0, 1.0 - K * p)
    kil = kap > 0
    return p, q, kap, kil, kil & (K * q >= 1)


def rescue_sums(lw, lq, lH, K, m, phis):
    """{phi: [Bt, len(COLS)]} sums over the population of kappa (kill), kappa 1[T], kappa P (P averaged over the
    pilot subsets), kappa P T, kappa q T, kappa q P T, FM = kappa (p^ - q) 1[P and not T] (averaged over subsets)
    and kappa 1[selected] (prescreen cost in nodes)."""
    p, q, kap, kil, T = killed_truth(lw, lq, K, m)
    ph = shares(lH, m)                                   # [Bt, R, S]
    P = kil[:, None] & (K * ph >= 1)
    mk = m * kap
    wT = mk * T
    order = np.argsort(-lw, kind='stable')
    before = (np.cumsum(mk[:, order], 1) - mk[:, order])[:, np.argsort(order)]   # kappa mass ahead of node i
    tot = mk.sum(1, keepdims=True)
    out = {}
    for phi in phis:
        v = phi * tot
        with np.errstate(invalid='ignore', divide='ignore'):
            ncopy = np.where(kil & (v > before), np.ceil((v - before) / np.where(kil, kap, 1.0)), 0.0)
        # copies of node i are consecutive in the order; copy c has kappa mass before_i + c kappa_i ahead of it and
        # is selected while that is below phi * sum kappa
        sw = np.minimum(m, ncopy)
        Ps = P * (sw > 0)[:, None]
        Pm = Ps.mean(1)
        FM = (kap[:, None] * sw[:, None] * (ph - q[:, None]) * (Ps & ~T[:, None])).sum(-1).mean(1)
        swk = sw * kap
        out[phi] = np.stack([mk.sum(1), wT.sum(1), (swk * Pm).sum(1), (swk * T * Pm).sum(1), (wT * q).sum(1),
                             (swk * T * q * Pm).sum(1), FM, swk.sum(1)], 1)
    return out


def halves_sums(lw, lq_a, lq_b, K, m):
    """Sums as rescue_sums (phi = 1) with the pilot replaced by the shares of rollout half a and the truth by half b:
    the killed set is the plug-in one."""
    p, qb, kap, kil, T = killed_truth(lw, lq_b, K, m)
    qa = shares(lq_a, m)
    P = kil & (K * qa >= 1)
    mk = m * kap
    wT = mk * T
    FM = (mk * (qa - qb) * (P & ~T)).sum(1)
    return np.stack([mk.sum(1), wT.sum(1), (mk * P).sum(1), (wT * P).sum(1), (wT * qb).sum(1), (wT * qb * P).sum(1),
                     FM, mk.sum(1)], 1)


def metrics(s):
    """Pooled precision, recall, mass recall MR and net rescued mass NRM from summed COLS (last axis)."""
    d = dict(zip(COLS, np.moveaxis(np.asarray(s, dtype=float), -1, 0)))
    with np.errstate(invalid='ignore', divide='ignore'):
        return {'prec': d['PT'] / d['P'], 'rec': d['PT'] / d['T'], 'MR': d['qPT'] / d['qT'],
                'NRM': (d['qPT'] - d['FM']) / d['qT'], 'P': d['P'], 'T': d['T'], 'kill': d['kill'], 'sel': d['sel']}


def log_second_moment(lb, lq, lS, m):
    """log m(b) - log m* [Bt] for lb [S], [Bt, R] for lb [R, S]: m(b) = (sum b)(sum S/b) / (sum M)^2 with
    M = e^{lq}, S = e^{lS} (the selection of a node with probability b_i / sum b, then a walk to x_0 with terminal
    weight proportional to R / b_i), m* = (sum S^(1/2))^2 / (sum M)^2 its minimum over b (Cauchy-Schwarz)."""
    with np.errstate(divide='ignore'):
        lm = np.log(m)                                   # [Bt, S], -inf for multiplicity 0
    lstar = 2 * logsumexp(lm + 0.5 * lS[None], 1)
    if lb.ndim == 1:
        return logsumexp(lm + lb[None], 1) + logsumexp(lm + (lS - lb)[None], 1) - lstar
    a = logsumexp(lm[:, None] + lb[None], -1)
    b = logsumexp(lm[:, None] + (lS[None] - lb)[None], -1)
    return a + b - lstar[:, None]


def boot_mult(S, n_boot, rng):
    """[1 + n_boot, S] multiplicities: the sample, then resamples of the S trajectories with replacement."""
    cnt = np.zeros((n_boot, S))
    draw = rng.integers(0, S, size=(n_boot, S))
    np.add.at(cnt, (np.repeat(np.arange(n_boot), S), draw.ravel()), 1.0)
    return np.concatenate([np.ones((1, S)), cnt])


def subset_means(lv, n):
    """log of the mean of e^{lv} over the F / n disjoint index subsets of size n: lv [S, F] -> [F / n, S]."""
    S, F = lv.shape
    R = F // n
    return (logsumexp(lv[:, :R * n].reshape(S, R, n), -1) - np.log(n)).T
