"""Checks of the toy closed forms and estimator identities; run from this directory with
`python -m pytest -q test_block1.py`."""
import math

import numpy as np
import pytest
import torch

import estimators as est
from block1 import Quad, T, draw_pools, mismatch_family, population_bar_log_z
from gmm_toy import make_problems

PROBLEMS = make_problems()


@pytest.mark.parametrize('name', ['1d-gmm-b2.5', '2d-gmm-b1'])
@pytest.mark.parametrize('abar', [0.1, 0.9])
def test_quadrature_gradient_matches_closed_form(name, abar):
    prob = PROBLEMS[name]
    quad = Quad(prob)
    x = T(prob.target_t(abar).sample(16, np.random.default_rng(0)))
    g_quad = quad.surrogate_gradient(x, abar, quad.lp0)
    np.testing.assert_allclose(g_quad.numpy(), prob.grad_log_m(x.numpy(), abar), atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize('name', ['1d-gmm-b2.5', '2d-gmm-b2'])
def test_tilt_normaliser_matches_quadrature(name):
    prob = PROBLEMS[name]
    quad = Quad(prob)
    assert torch.logsumexp(quad.lp0 + quad.log_r, 0).item() == pytest.approx(prob.log_z, abs=1e-8)


def test_transition_score_by_finite_differences():
    """S_x(y) = grad_x log p_{s|t}(y|x), with p_{s|t}(y|x) = q(x|y) p_s(y) / p_t(x)."""
    prob = PROBLEMS['2d-gmm-b1']
    at, as_ = 0.3, 0.33
    rng = np.random.default_rng(1)
    x = prob.p_t(at).sample(4, rng)
    y = prob.reverse_step(x, at, as_, rng)
    g2 = at / as_

    def log_p(xx):
        lq = -0.5 * ((xx - np.sqrt(g2) * y) ** 2).sum(-1) / (1 - g2)
        return lq - prob.p_t(at).logpdf(xx)
    h = 1e-5
    fd = np.stack([(log_p(x + h * e) - log_p(x - h * e)) / (2 * h) for e in np.eye(2)], 1)
    np.testing.assert_allclose(prob.transition_score(x, y, at, as_), fd, rtol=1e-5, atol=1e-6)


def test_constant_reward_gives_exact_zero():
    prob = PROBLEMS['2d-gmm-b2']
    rng = np.random.default_rng(2)
    zero = torch.zeros(500, dtype=torch.float64)
    pools = est.Pools.build(T(prob.prior.sample(500, rng)), zero, T(prob.target.sample(500, rng)), zero)
    x = T(prob.target_t(0.5).sample(32, rng))
    g, _ = est.estimate_all(x, pools, 0.5)
    for k, v in g.items():
        assert v.abs().max().item() == 0.0, k


def test_estimate_all_matches_single_pool_forms():
    prob = PROBLEMS['2d-gmm-b1']
    rng = np.random.default_rng(3)
    pools = draw_pools(prob, 300, rng)
    x = T(prob.target_t(0.5).sample(8, rng))
    g, aux = est.estimate_all(x, pools, 0.5)
    b, t = pools.base, pools.tilt
    torch.testing.assert_close(g['lidar'], est.pool_gradient(x, pools.z[b], pools.log_r[b], 0.5)[0])
    torch.testing.assert_close(g['tilt_mirror'], est.pool_gradient(
        x, pools.z[t], pools.log_r[t], 0.5, log_prior=-pools.log_r[t])[0])
    torch.testing.assert_close(g['concatenated'], est.pool_gradient(x, pools.z, pools.log_r, 0.5)[0])
    x0 = T(prob.tweedie_mean(x.numpy(), 0.5))
    torch.testing.assert_close(est.model_score_blend(x0, aux['w'], aux['w_star'], pools.z, 0.5, 1.0),
                               g['bar_mixture'])


def test_bar_recovers_log_z():
    prob = PROBLEMS['2d-gmm-b2']
    pools = draw_pools(prob, 20000, np.random.default_rng(4))
    assert pools.log_z == pytest.approx(prob.log_z, abs=0.05)


def test_bar_float32_inputs():
    """Bounded classifier-probability rewards in float32 (the level-2 case)."""
    g = torch.Generator().manual_seed(5)
    lr_b = -torch.nn.functional.softplus(3 * torch.randn(1000, generator=g) + 2)
    lr_t = lr_b[torch.multinomial(torch.softmax(lr_b, 0), 1000, replacement=True, generator=g)]
    assert est.bar_log_z(lr_b, lr_t) == pytest.approx(est.bar_log_z(lr_b.double(), lr_t.double()), abs=1e-6)


def test_delta_variance_float32_high_dim():
    """d = 3072 in float32 against float64 with the same weights (abar = 0.05 keeps the ESS above 1)."""
    abar = 0.05
    g = torch.Generator().manual_seed(0)
    z = 2 * torch.rand(1000, 3072, generator=g) - 1
    x = torch.randn(32, 3072, generator=g)
    log_r = -10 * torch.rand(1000, generator=g)
    _, w, ws = est.pool_gradient(x, z, log_r, abar)
    z64, w64, ws64 = z.double(), w.double(), ws.double()
    m, ms = w64 @ z64, ws64 @ z64
    direct = (((ws64[..., None] * (z64[None] - ms[:, None]) - w64[..., None] * (z64[None] - m[:, None])) ** 2)
              .sum((-1, -2))) * est.c_t(abar) ** 2
    torch.testing.assert_close(est.delta_variance(z, w, ws, abar).double(), direct, rtol=1e-3, atol=0.0)


def test_bar_identity_on_grid():
    """int H d(p_eff - p_0) = (1-alpha)/alpha E_q[(1-rho) H] - E_p0[rho H] (大纲 §7 第 2 条), exact H."""
    prob = PROBLEMS['2d-gmm-b1']
    q_hist = mismatch_family(prob, 'temper')[1](0.3)
    quad = Quad(prob, extra_gmms=[q_hist])
    alpha, lp0, lq, log_r = 0.5, quad.lp0, quad.log_density(q_hist), quad.log_r
    log_qmix = torch.logaddexp(lp0 + math.log(alpha), lq + math.log(1 - alpha))
    log_z = population_bar_log_z(log_qmix, log_r, alpha)
    p_eff = torch.exp(log_qmix + est.balance_log_prior(log_r, alpha, log_z))
    assert p_eff.sum().item() == pytest.approx(1.0, abs=1e-10)
    rho = torch.sigmoid(math.log1p(-alpha) + log_r - log_z - math.log(alpha))
    p0, q = torch.exp(lp0), torch.exp(lq)
    x = T(prob.target_t(0.5).sample(8, np.random.default_rng(6)))
    H = quad.influence(x, 0.5)
    lhs = ((p_eff - p0)[None, :, None] * H).sum(1)
    rhs = (((1 - alpha) / alpha * q * (1 - rho))[None, :, None] * H).sum(1) - ((p0 * rho)[None, :, None] * H).sum(1)
    torch.testing.assert_close(lhs, rhs, rtol=1e-8, atol=1e-12)
