"""Hidden tests for I1 (Wanda). The candidate solution is importable as `solution`."""
import numpy as np
from solution import wanda_mask


def ref(W, X, s):
    score = np.abs(W) * np.linalg.norm(X, axis=0)[None, :]
    k = int(np.floor(s * W.shape[1]))
    mask = np.ones_like(W, dtype=bool)
    idx = np.argsort(score, axis=1)[:, :k]
    np.put_along_axis(mask, idx, False, axis=1)
    return mask


def test_shape_dtype_and_row_counts():
    rng = np.random.default_rng(0)
    W, X = rng.normal(size=(16, 40)), rng.normal(size=(64, 40))
    m = wanda_mask(W, X, 0.5)
    assert m.shape == W.shape and m.dtype == bool
    assert (m.sum(axis=1) == 20).all()


def test_matches_paper_metric():
    rng = np.random.default_rng(1)
    W = rng.normal(size=(8, 30))
    X = rng.normal(size=(50, 30)) * rng.uniform(0.01, 10, size=30)[None, :]
    assert (wanda_mask(W, X, 0.4) == ref(W, X, 0.4)).all()


def test_activation_norm_not_magnitude_only():
    W = np.array([[1.0, 2.0, 3.0, 4.0]])
    X = np.array([[100.0, 1.0, 1.0, 0.01]])
    m = wanda_mask(W, X, 0.5)
    assert m.tolist() == [[True, False, True, False]]


def test_per_row_not_global():
    W = np.array([[10.0, 20.0], [0.1, 0.2]])
    X = np.ones((3, 2))
    m = wanda_mask(W, X, 0.5)
    assert m.tolist() == [[False, True], [False, True]]
