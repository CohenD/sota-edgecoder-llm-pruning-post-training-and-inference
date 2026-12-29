"""Hidden tests for I2 (exact speculative sampling)."""
import numpy as np
from solution import accept_prob, residual


def test_accept_prob():
    p = np.array([0.5, 0.3, 0.2])
    q = np.array([0.25, 0.6, 0.15])
    assert abs(accept_prob(p, q, 0) - 1.0) < 1e-12
    assert abs(accept_prob(p, q, 1) - 0.5) < 1e-12


def test_residual_normalised_and_nonnegative():
    p = np.array([0.5, 0.3, 0.2])
    q = np.array([0.25, 0.6, 0.15])
    r = residual(p, q)
    assert np.all(r >= 0) and abs(r.sum() - 1) < 1e-12
    assert np.allclose(r, np.array([0.25, 0.0, 0.05]) / 0.30)


def test_output_distribution_equals_target():
    rng = np.random.default_rng(0)
    for _ in range(20):
        p = rng.dirichlet(np.ones(7))
        q = rng.dirichlet(np.ones(7))
        acc = np.array([q[x] * accept_prob(p, q, x) for x in range(7)])
        out = acc + (1 - acc.sum()) * residual(p, q)
        assert np.allclose(out, p, atol=1e-12)
