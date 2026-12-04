"""Pool estimators of g = grad_x log M_t(x) from t = 0 particles and their rewards (方向1 大纲 §4–§6).

Every pool estimator is the same-pool form of 大纲 §4 第 3 条,

    g_hat(x) = c_t (zbar_{uR} - zbar_u),   u_j = K_t(x | z_j) exp(log_prior_j),

zbar_u the u-weighted mean of the pool, c_t = sqrt(abar) / (1 - abar). The estimators differ only
in the pool and in log_prior: A–b (LiDAR) is the base pool with log_prior = 0, B–c the tilt pool
with log_prior = -log R, the BAR mixture (大纲 §6) the union of both with
log_prior = -log(alpha + (1 - alpha) R / Z_hat), and the concatenated pool the union with
log_prior = 0 (no source correction). All of them are slices of one kernel-logit matrix over the
union, computed once per batch of queries.

Shapes: queries x [Q, d], pools z [N, d] (base rows first), log_r [N] = log R(z) = lambda r(z).
Works on any device and dtype; the BAR fixed point is always solved in float64.
"""
import math
from dataclasses import dataclass

import torch


def c_t(abar):
    return math.sqrt(abar) / (1.0 - abar)


def kernel_logits(x, z, abar, z_sq=None):
    """log K_t(x | z) up to terms that do not depend on z, [Q, n]."""
    z_sq = (z * z).sum(-1) if z_sq is None else z_sq
    return (math.sqrt(abar) * (x @ z.T) - 0.5 * abar * z_sq) / (1.0 - abar)


def same_pool(logits, log_r, z, abar):
    """c_t (zbar_{uR} - zbar_u) for u = exp(logits); returns (g [Q, d], w [Q, n], w_star [Q, n]).

    For constant log_r the two softmax inputs differ by a constant, so w_star == w and g == 0
    exactly (实验设定 §5.3 的零检验)."""
    w = torch.softmax(logits, -1)
    w_star = torch.softmax(logits + log_r, -1)
    return c_t(abar) * ((w_star - w) @ z), w, w_star


def pool_gradient(x, z, log_r, abar, log_prior=None):
    """Same-pool estimator on a single pool with an optional per-particle log prior weight."""
    logits = kernel_logits(x, z, abar)
    return same_pool(logits if log_prior is None else logits + log_prior, log_r, z, abar)


def bar_log_z(log_r_base, log_r_tilt, tol=1e-12, max_iter=100_000):
    """log Z_hat from the BAR fixed point Z = (1/N) sum_j R_j / (alpha + (1 - alpha) R_j / Z) over
    both pools, alpha = N0 / N (大纲 §5 第 3 条). The map L -> L + f(L) has slope in (0, 1), so the
    iteration converges monotonically; slow convergence means the pools barely overlap in reward.
    Solved on the CPU in float64: in float32 the iterate oscillates at the last bits."""
    log_r = torch.cat([log_r_base, log_r_tilt]).detach().to('cpu', torch.float64)
    n0, n = log_r_base.numel(), log_r.numel()
    log_a, log_1ma = math.log(n0 / n), math.log1p(-n0 / n)
    log_z = (torch.logsumexp(log_r[:n0], 0) - math.log(n0)).item()
    for _ in range(max_iter):
        new = (torch.logsumexp(log_r - torch.logaddexp(torch.full_like(log_r, log_a),
                                                       log_1ma + log_r - log_z), 0) - math.log(n)).item()
        if abs(new - log_z) < tol:
            return new
        log_z = new
    raise RuntimeError(f'BAR fixed point did not converge in {max_iter} iterations')


def bar_log_z_mass(log_r, log_mu, alpha, tol=1e-12, max_iter=100_000):
    """log Z_hat from the BAR fixed point with atom masses mu (sum 1) on the union, base rows first,
    Z = sum_j mu_j R_j / (alpha + (1 - alpha) R_j / Z); alpha is the base share of the mass. With
    mu_j = 1 / n and alpha = N0 / n this is bar_log_z. Solved on the CPU in float64 as bar_log_z;
    the iteration starts at the mass-weighted mean of R over the union."""
    log_r = log_r.detach().to('cpu', torch.float64)
    log_mu = log_mu.detach().to('cpu', torch.float64)
    log_a, log_1ma = math.log(alpha), math.log1p(-alpha)
    log_z = torch.logsumexp(log_mu + log_r, 0).item()
    for _ in range(max_iter):
        new = torch.logsumexp(log_mu + log_r - torch.logaddexp(torch.full_like(log_r, log_a),
                                                                log_1ma + log_r - log_z), 0).item()
        if abs(new - log_z) < tol:
            return new
        log_z = new
    raise RuntimeError(f'BAR fixed point did not converge in {max_iter} iterations')


def union_log_mass(n_base, log_mass_tilt, alpha=0.5):
    """log masses of the union measure alpha nu_A + (1 - alpha) nu_B, base rows first: alpha / N0 on each base
    atom and (1 - alpha) m_i on tilt atom i, log_mass_tilt = log m (normalised)."""
    lb = torch.full((n_base,), math.log(alpha / n_base), dtype=log_mass_tilt.dtype, device=log_mass_tilt.device)
    return torch.cat([lb, math.log1p(-alpha) + log_mass_tilt])


def balance_log_prior(log_r, alpha, log_z):
    """log of 1 / (alpha + (1 - alpha) R / Z): the mixture-pool density ratio p_0 / q_mix."""
    return -torch.logaddexp(torch.full_like(log_r, math.log(alpha)), math.log1p(-alpha) + log_r - log_z)


def mixture_log_prior(log_r, alpha, eta, log_z):
    """log p_0 / q_mix for the tilt-pool source q_1 = (1 - eta) p_0 + eta pi*_0:
    -log(alpha' + (1 - alpha') R / Z) with alpha' = 1 - (1 - alpha) eta. Written so that eta = 1 gives
    balance_log_prior(log_r, alpha, log_z) bit for bit (alpha' = alpha + (1 - alpha)(1 - eta) is exact there).
    At eta = 0 the prior is constant and returned as exact zeros, so the kernel logits are those of the
    concatenated pool bit for bit (a computed constant vector can differ in the last bit between the
    vectorised and scalar paths of a CPU kernel)."""
    if eta == 0:
        return torch.zeros_like(log_r)
    log_ap = math.log(alpha + (1 - alpha) * (1 - eta))
    return -torch.logaddexp(torch.full_like(log_r, log_ap), math.log1p(-alpha) + math.log(eta) + log_r - log_z)


def power_log_prior(log_r, alpha, eta, log_z):
    """log p_0 / q_mix for q_1 ∝ p_0 R^eta with normaliser Z_eta = exp(log_z): -log(alpha + (1 - alpha) R^eta / Z_eta).
    eta = 1 is balance_log_prior; at eta = 0 the prior is constant and returned as exact zeros (the
    concatenated pool), as in mixture_log_prior."""
    if eta == 0:
        return torch.zeros_like(log_r)
    return balance_log_prior(eta * log_r, alpha, log_z)


@dataclass
class Pools:
    """A base pool (~p_0) and a tilt pool (~q_hist) stored as one union, base rows first."""
    z: torch.Tensor
    log_r: torch.Tensor
    n_base: int
    z_sq: torch.Tensor
    log_z: float = None          # BAR estimate of log Z

    @classmethod
    def build(cls, z_base, log_r_base, z_tilt, log_r_tilt, solve_bar=True):
        z = torch.cat([z_base, z_tilt])
        return cls(z, torch.cat([log_r_base, log_r_tilt]), z_base.shape[0], (z * z).sum(-1),
                   bar_log_z(log_r_base, log_r_tilt) if solve_bar else None)

    @property
    def alpha(self):
        return self.n_base / self.z.shape[0]

    @property
    def base(self):
        return slice(None, self.n_base)

    @property
    def tilt(self):
        return slice(self.n_base, None)

    def balance_log_prior(self, log_z=None):
        return balance_log_prior(self.log_r, self.alpha, self.log_z if log_z is None else log_z)


def delta_variance(z, w, w_star, abar, max_elems=2 ** 24):
    """Delta-method plug-in of tr Var(g_hat) for a same-pool estimator, [Q]:
    c_t^2 sum_j || w*_j (z_j - zbar*) - w_j (z_j - zbar) ||^2, accumulated over chunks of the pool
    so that at most max_elems entries of the [Q, n, d] residual exist at once."""
    m, m_star = w @ z, w_star @ z
    chunk = max(1, max_elems // (w.shape[0] * z.shape[1]))
    v = torch.zeros(w.shape[0], dtype=z.dtype, device=z.device)
    for i in range(0, z.shape[0], chunk):
        zc = z[i:i + chunk][None]
        res = w_star[:, i:i + chunk, None] * (zc - m_star[:, None]) - w[:, i:i + chunk, None] * (zc - m[:, None])
        v += (res * res).sum((-1, -2))
    return c_t(abar) ** 2 * v


def weighted_average(g_a, var_a, g_b, var_b):
    """kappa g_A + (1 - kappa) g_B with the per-query inverse-variance kappa = V_B / (V_A + V_B)
    (大纲 §5 第 2 条); kappa = 1/2 where both plug-in variances vanish (constant reward)."""
    tot = var_a + var_b
    kappa = torch.where(tot > 0, var_b / torch.where(tot > 0, tot, torch.ones_like(tot)),
                        torch.full_like(tot, 0.5))
    return kappa[:, None] * g_a + (1 - kappa[:, None]) * g_b, kappa


def kappa_mix(x, z_base, log_r_base, z_tilt, log_r_tilt, abar, kappa, eta=1.0, family='power', log_z=None,
              log_mass_tilt=None):
    """kappa g_A + (1 - kappa) g_B with a constant kappa: A–b on the base pool and B–c on the tilt pool,
    each from its own kernel-logit matrix, so g_A is computed exactly as pool_gradient on the base pool.

    g_B treats the tilt pool as drawn from q_1 = p_0 d and reweights each tilt sample by p_0 / q_1 = 1 / d, so its
    two weight sets are w ∝ K / d and w* ∝ K R / d, each self-normalised over the tilt pool.
      family 'power':   q_1 ∝ p_0 R^eta, 1 / d ∝ R^-eta; Z_eta cancels.
      family 'mixture': q_1 = (1 - eta) p_0 + eta pi*_0, d = 1 - eta + eta R / Z with Z = exp(log_z); d is affine
                        in R, so Z does not cancel for 0 < eta < 1 (mixture_log_prior with alpha = 0, i.e.
                        log d = logaddexp(log(1 - eta), log eta + log R - log Z)).
    eta = 1 is B–c bit for bit in both families (prior -1.0 * log R; Z cancels in the mixture family there);
    eta = 0 passes no prior, so g_B is pool_gradient on the tilt pool.
    log_mass_tilt (log m, normalised atom masses of a weighted tilt pool such as SMC endpoints) multiplies both weight
    sets by m; None means equal masses."""
    g_a = pool_gradient(x, z_base, log_r_base, abar)[0]
    if eta == 0:
        prior = None
    elif family == 'power' or eta == 1:
        prior = -eta * log_r_tilt
    elif family == 'mixture':
        prior = mixture_log_prior(log_r_tilt, 0.0, eta, log_z)
    else:
        raise ValueError(family)
    if log_mass_tilt is not None:
        log_mass_tilt = log_mass_tilt.to(log_r_tilt.dtype)
        prior = log_mass_tilt if prior is None else prior + log_mass_tilt
    g_b = pool_gradient(x, z_tilt, log_r_tilt, abar, log_prior=prior)[0]
    return kappa * g_a + (1 - kappa) * g_b


def estimate_all(x, pools: Pools, abar, log_z=None):
    """The five pool estimators at queries x from one kernel-logit matrix over the union.

    Returns (g, aux): g maps lidar (A–b), tilt_mirror (B–c), bar_mixture, weighted_average and
    concatenated to [Q, d]; aux holds the mixture weights w, w_star, the ESS of both and kappa.
    log_z overrides the BAR estimate in the mixture weights."""
    logits = kernel_logits(x, pools.z, abar, pools.z_sq)
    b, t = pools.base, pools.tilt
    z, log_r = pools.z, pools.log_r
    g_a, w_a, ws_a = same_pool(logits[:, b], log_r[b], z[b], abar)
    g_b, w_b, ws_b = same_pool(logits[:, t] - log_r[t], log_r[t], z[t], abar)
    g_mix, w_m, ws_m = same_pool(logits + pools.balance_log_prior(log_z), log_r, z, abar)
    g_cat, _, _ = same_pool(logits, log_r, z, abar)
    g_avg, kappa = weighted_average(g_a, delta_variance(z[b], w_a, ws_a, abar),
                                    g_b, delta_variance(z[t], w_b, ws_b, abar))
    g = {'lidar': g_a, 'tilt_mirror': g_b, 'bar_mixture': g_mix, 'weighted_average': g_avg,
         'concatenated': g_cat}
    return g, {'w': w_m, 'w_star': ws_m, 'ess_mix': ess(w_m), 'ess_mix_star': ess(ws_m), 'kappa': kappa}


def estimate_core(x, pools: Pools, abar, log_z=None):
    """BAR mixture and A–b with their log M_hat (up to a constant shared by all queries at this abar),
    from one kernel-logit matrix: {'g_mix', 'g_lidar', 'log_m_mix', 'log_m_lidar', 'w', 'w_star'}.
    M_hat = sum_j u_j R_j / sum_j u_j (大纲 §6), and g_hat = grad log M_hat exactly."""
    logits = kernel_logits(x, pools.z, abar, pools.z_sq)
    b, z, log_r = pools.base, pools.z, pools.log_r
    lm = logits + pools.balance_log_prior(log_z)
    g_mix, w, w_star = same_pool(lm, log_r, z, abar)
    g_a, _, _ = same_pool(logits[:, b], log_r[b], z[b], abar)
    return {'g_mix': g_mix, 'g_lidar': g_a, 'w': w, 'w_star': w_star,
            'log_m_mix': torch.logsumexp(lm + log_r, -1) - torch.logsumexp(lm, -1),
            'log_m_lidar': torch.logsumexp(logits[:, b] + log_r[b], -1) - torch.logsumexp(logits[:, b], -1)}


def model_score_blend(x0_hat, w, w_star, z, abar, beta):
    """Control-variate form of 推导文档 02「让两项误差相关的做法」第 4 条:
    c_t [(zbar* - x0_hat) - beta (zbar - x0_hat)]; beta = 1 is the pool estimator, beta = 0
    replaces its second term by the model score (x0_hat is the Tweedie mean)."""
    return c_t(abar) * (w_star @ z - beta * (w @ z) - (1 - beta) * x0_hat)


def ess(w):
    """Kish effective sample size of normalised weights, [Q]."""
    return 1.0 / (w * w).sum(-1)


def bar_source_diagnostic(x, abar, pools: Pools, held_out: Pools):
    """First-order source bias of the BAR mixture at each query (大纲 §7 第 2 条), [Q, d]:

        int H d(p_eff - p_0) = (1 - alpha)/alpha E_{q_hist}[(1 - rho) H] - E_{p_0}[rho H],

    with rho = (1 - alpha)(R / Z_hat) / (alpha + (1 - alpha) R / Z_hat). Z_hat and the plug-in
    influence function H (its normalisers E_{p_0}[K R], E_{p_0}[K] and the two posterior means)
    come from `pools` with balance weights; the two expectations are averages over the held-out
    base and tilt pools. Needs no knowledge of q_hist and no NFE."""
    alpha, log_z, n = pools.alpha, pools.log_z, pools.z.shape[0]
    logits = kernel_logits(x, pools.z, abar, pools.z_sq) + pools.balance_log_prior()
    log_ek = torch.logsumexp(logits, -1, keepdim=True) - math.log(n)                  # log E_{p0}[K]
    log_ekr = torch.logsumexp(logits + pools.log_r, -1, keepdim=True) - math.log(n)   # log E_{p0}[K R]
    m = torch.softmax(logits, -1) @ pools.z                                           # E_P[Z]
    m_star = torch.softmax(logits + pools.log_r, -1) @ pools.z                        # E_Q[Z]

    lr_ho = held_out.log_r
    rho = torch.sigmoid(math.log1p(-alpha) + lr_ho - log_z - math.log(alpha))
    b, t = held_out.base, held_out.tilt
    coef = torch.empty_like(lr_ho)
    coef[t] = (1 - alpha) / alpha * (1 - rho[t]) / (held_out.z.shape[0] - held_out.n_base)
    coef[b] = -rho[b] / held_out.n_base
    lk = kernel_logits(x, held_out.z, abar, held_out.z_sq)
    a1 = coef * torch.exp(lk + lr_ho - log_ekr)                                       # [Q, n_ho]
    a2 = coef * torch.exp(lk - log_ek)
    return c_t(abar) * ((a1 @ held_out.z - a1.sum(-1, keepdim=True) * m_star)
                        - (a2 @ held_out.z - a2.sum(-1, keepdim=True) * m))
