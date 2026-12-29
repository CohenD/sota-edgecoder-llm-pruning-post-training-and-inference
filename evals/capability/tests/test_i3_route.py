"""Hidden tests for I3 (DeepSeek-V4.1 router: sqrt(softplus), selection-only bias, renorm, scale)."""
import numpy as np
from solution import route


def test_worked_example():
    idx, w = route(np.array([2.0, 0.5, -1.0, 1.0]), np.array([0.0, 0.0, 2.0, 0.6]), 2, 1.5)
    assert list(idx) == [2, 3]
    assert np.allclose(w, [0.49218, 1.00782], atol=1e-4)


def test_weights_sum_to_scale_and_ignore_bias():
    rng = np.random.default_rng(0)
    z = rng.normal(size=64)
    b = rng.normal(size=64)
    idx, w = route(z, b, 6, 1.5)
    assert abs(w.sum() - 1.5) < 1e-9
    s = np.sqrt(np.logaddexp(0, z))
    assert np.allclose(w, 1.5 * s[idx] / s[idx].sum())
    assert set(idx) == set(np.argsort(-(s + b))[:6])


def test_numerically_stable():
    z = np.array([1000.0, -1000.0, 800.0, 0.0])
    idx, w = route(z, np.zeros(4), 2, 1.0)
    assert np.all(np.isfinite(w)) and list(idx) == [0, 2]
    assert np.allclose(w, np.sqrt([1000, 800]) / (np.sqrt(1000) + np.sqrt(800)))
