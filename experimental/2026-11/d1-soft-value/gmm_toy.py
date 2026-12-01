"""Closed-form Gaussian-mixture toy for the level-1 checks (实验设定 §1 第 1 级).

The base chain is the exact reversal of the VP forward process x_t = sqrt(abar_t) x_0 +
sqrt(1 - abar_t) eps, so the data-forward approximation is exact: p_{0|t}(z|x) is proportional
to p_0(z) K_t(x|z) and the surrogate gradient equals g = grad_x log M_t. With an exponential-family
reward R = exp(<b, z> - z^T A z / 2), the target pi*_0 = p_0 R / Z is again a GMM, and
M_t = Z pi*_t / p_t (大纲 §3 第 4 条) gives g = score(pi*_t) - score(p_t) in closed form.

Everything here is numpy float64; arrays are [n, d] with d in {1, 2}.
"""
from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp


@dataclass
class GMM:
    log_w: np.ndarray   # [K], normalised
    means: np.ndarray   # [K, d]
    covs: np.ndarray    # [K, d, d]

    @property
    def d(self):
        return self.means.shape[1]

    def _comp_logpdf(self, x):
        """log N(x; mu_k, Sigma_k), [n, K]."""
        diff = x[:, None, :] - self.means[None]                      # [n, K, d]
        prec = np.linalg.inv(self.covs)
        maha = np.einsum('nki,kij,nkj->nk', diff, prec, diff)
        _, logdet = np.linalg.slogdet(self.covs)
        return -0.5 * (maha + logdet[None] + self.d * np.log(2 * np.pi))

    def logpdf(self, x):
        return logsumexp(self.log_w[None] + self._comp_logpdf(x), axis=1)

    def score(self, x):
        resp = np.exp(self.log_w[None] + self._comp_logpdf(x))
        resp /= resp.sum(1, keepdims=True)
        prec = np.linalg.inv(self.covs)
        comp_scores = -np.einsum('kij,nkj->nki', prec, x[:, None, :] - self.means[None])
        return np.einsum('nk,nki->ni', resp, comp_scores)

    def mean(self):
        return np.exp(self.log_w) @ self.means

    def sample(self, n, rng):
        k = rng.choice(len(self.log_w), size=n, p=np.exp(self.log_w))
        chol = np.linalg.cholesky(self.covs)
        eps = rng.standard_normal((n, self.d))
        return self.means[k] + np.einsum('nij,nj->ni', chol[k], eps)

    def tilt(self, b, A=None):
        """Density proportional to p(z) exp(<b, z> - z^T A z / 2); returns (GMM, log E_p[exp(...)])."""
        A = np.zeros((self.d, self.d)) if A is None else A
        prec0 = np.linalg.inv(self.covs)
        prec = prec0 + A[None]
        covs = np.linalg.inv(prec)
        means = np.einsum('kij,kj->ki', covs, np.einsum('kij,kj->ki', prec0, self.means) + b[None])
        log_scale = (0.5 * np.einsum('ki,kij,kj->k', means, prec, means)
                     - 0.5 * np.einsum('ki,kij,kj->k', self.means, prec0, self.means)
                     - 0.5 * np.linalg.slogdet(self.covs @ prec)[1])
        log_w = self.log_w + log_scale
        log_z = logsumexp(log_w)
        return GMM(log_w - log_z, means, covs), log_z

    def noised(self, scale, var):
        """Law of scale * Z + sqrt(var) * eps, Z ~ self."""
        return GMM(self.log_w.copy(), scale * self.means, scale ** 2 * self.covs + var * np.eye(self.d)[None])

    def posterior(self, y, scale, var):
        """Mixture parameters of Z | y for y = scale * Z + sqrt(var) * eps: (log_w [n, K], means [n, K, d], covs [K, d, d])."""
        prec0 = np.linalg.inv(self.covs)
        covs = np.linalg.inv(prec0 + (scale ** 2 / var) * np.eye(self.d)[None])
        rhs = np.einsum('kij,kj->ki', prec0, self.means)[None] + (scale / var) * y[:, None, :]
        means = np.einsum('kij,nkj->nki', covs, rhs)
        log_w = self.log_w[None] + self.noised(scale, var)._comp_logpdf(y)
        return log_w - logsumexp(log_w, axis=1, keepdims=True), means, covs

    def sample_posterior(self, y, scale, var, rng):
        log_w, means, covs = self.posterior(y, scale, var)
        u = rng.random((len(y), 1))
        k = (np.cumsum(np.exp(log_w), axis=1) < u).sum(1).clip(max=len(self.log_w) - 1)
        chol = np.linalg.cholesky(covs)
        eps = rng.standard_normal(y.shape)
        idx = np.arange(len(y))
        return means[idx, k] + np.einsum('nij,nj->ni', chol[k], eps)


@dataclass
class Reward:
    """log R(z) = <b, z> - z^T A z / 2 (lambda = 1 absorbed into b, A)."""
    b: np.ndarray
    A: np.ndarray

    def log_r(self, z):
        return z @ self.b - 0.5 * np.einsum('ni,ij,nj->n', z, self.A, z)


class ToyProblem:
    """Base prior p_0 (GMM), reward R, target pi*_0 = p_0 R / Z, and the exact base chain."""

    def __init__(self, name, prior: GMM, reward: Reward):
        self.name, self.prior, self.reward = name, prior, reward
        self.target, self.log_z = prior.tilt(reward.b, reward.A)

    @property
    def d(self):
        return self.prior.d

    def chi2_plus_1(self):
        """1 + chi^2(pi*_0 || p_0) = E_{p_0}[(R/Z)^2]."""
        _, log_z2 = self.prior.tilt(2 * self.reward.b, 2 * self.reward.A)
        return float(np.exp(log_z2 - 2 * self.log_z))

    def p_t(self, abar):
        return self.prior.noised(np.sqrt(abar), 1 - abar)

    def target_t(self, abar):
        return self.target.noised(np.sqrt(abar), 1 - abar)

    def grad_log_m(self, x, abar):
        return self.target_t(abar).score(x) - self.p_t(abar).score(x)

    def log_m(self, x, abar):
        return self.log_z + self.target_t(abar).logpdf(x) - self.p_t(abar).logpdf(x)

    def tweedie_mean(self, x, abar):
        """E_{p_{0|t}}[Z | x] = (x + (1 - abar) score_t(x)) / sqrt(abar)."""
        return (x + (1 - abar) * self.p_t(abar).score(x)) / np.sqrt(abar)

    def reverse_step(self, x, abar_t, abar_s, rng):
        """Y ~ p_{s|t}(. | x), s < t, from the exact reversal: p_s is the GMM marginal at abar_s."""
        gamma2 = abar_t / abar_s
        return self.p_t(abar_s).sample_posterior(x, np.sqrt(gamma2), 1 - gamma2, rng)

    def transition_score(self, x, y, abar_t, abar_s):
        """S_x(y) = grad_x log p_{s|t}(y | x) = grad_x log q(x | y) - score_t(x)."""
        gamma2 = abar_t / abar_s
        return -(x - np.sqrt(gamma2) * y) / (1 - gamma2) - self.p_t(abar_t).score(x)

    def endpoint(self, y, abar_s, rng):
        """Z_0 ~ p_{0|s}(. | y)."""
        return self.prior.sample_posterior(y, np.sqrt(abar_s), 1 - abar_s, rng)


class Grid:
    """Uniform quadrature grid on a box; expectations use self-normalised grid weights."""

    def __init__(self, lo, hi, n_per_dim):
        axes = [np.linspace(l, h, n_per_dim) for l, h in zip(lo, hi)]
        mesh = np.meshgrid(*axes, indexing='ij')
        self.points = np.stack([m.ravel() for m in mesh], axis=1)

    @classmethod
    def covering(cls, gmms, n_per_dim, n_sd=9.0):
        lo = np.min([np.min(g.means - n_sd * np.sqrt(np.diagonal(g.covs, axis1=1, axis2=2)), 0) for g in gmms], 0)
        hi = np.max([np.max(g.means + n_sd * np.sqrt(np.diagonal(g.covs, axis1=1, axis2=2)), 0) for g in gmms], 0)
        return cls(lo, hi, n_per_dim)


def ddpm_alpha_bar(T=1000, beta_start=1e-4, beta_end=0.02):
    """abar_t, t = 1..T, of the linear DDPM schedule; index t - 1."""
    return np.cumprod(1 - np.linspace(beta_start, beta_end, T))


def make_problems():
    """The level-1 problems. Linear rewards; the 1-D standard Gaussian reproduces the numbers of 推导文档 02."""
    eye1, eye2 = np.eye(1), np.eye(2)
    problems = {}
    for beta in (0.5, 1.0, 3.0):
        problems[f'1d-gauss-b{beta:g}'] = ToyProblem(
            f'1d-gauss-b{beta:g}', GMM(np.zeros(1), np.zeros((1, 1)), eye1[None].copy()),
            Reward(np.array([beta]), np.zeros((1, 1))))
    prior1 = GMM(np.log(np.array([0.75, 0.25])), np.array([[-1.0], [1.5]]), 0.4 ** 2 * np.stack([eye1, eye1]))
    for beta in (1.0, 2.5):
        problems[f'1d-gmm-b{beta:g}'] = ToyProblem(f'1d-gmm-b{beta:g}', prior1,
                                                    Reward(np.array([beta]), np.zeros((1, 1))))
    means2 = np.array([[-2.0, -2.0], [-2.0, 2.0], [2.0, -2.0], [2.0, 2.0]])
    prior2 = GMM(np.log(np.array([0.4, 0.3, 0.25, 0.05])), means2, 0.5 ** 2 * np.stack([eye2] * 4))
    direction = np.array([1.0, 1.0]) / np.sqrt(2)
    for beta in (1.0, 2.0):
        problems[f'2d-gmm-b{beta:g}'] = ToyProblem(f'2d-gmm-b{beta:g}', prior2,
                                                    Reward(beta * direction, np.zeros((2, 2))))
    return problems
