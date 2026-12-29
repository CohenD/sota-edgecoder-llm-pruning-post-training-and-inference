import numpy as np
import pytest

from edgecoder.routing import allocation as A


def _shares(rng, L=5, E=32, conc=None):
    conc = conc or [0.3, 1.0, 3.0, 0.5, 2.0][:L]
    return np.stack([rng.dirichlet(np.full(E, c)) for c in conc])


def test_coverage_curve_and_concentration():
    s = np.array([[0.5, 0.25, 0.25, 0.0], [0.25, 0.25, 0.25, 0.25]])
    cur = A.coverage_curve(s)
    assert np.allclose(cur[0], [0, 0.5, 0.75, 1.0, 1.0])
    c = A.concentration(s, targets=(0.5, 0.75, 1.0))
    assert list(c["need"][0.5]) == [1, 2]
    assert list(c["need"][0.75]) == [2, 3]
    assert c["gini"][1] == pytest.approx(0.0)
    assert c["gini"][0] > c["gini"][1]
    assert c["eff_n"][1] == pytest.approx(4.0)


def test_uniform_and_budget_checks():
    k = A.allocate_uniform(4, 10)
    assert k.sum() == 10 and list(k) == [3, 3, 2, 2]
    with pytest.raises(ValueError):
        A.allocate_greedy(np.ones((2, 4)), 9)


def test_greedy_maximises_mean_coverage():
    rng = np.random.default_rng(0)
    s = _shares(rng)
    L, E = s.shape
    total = L * 12
    kg = A.allocate_greedy(s, total, k_min=4)
    assert kg.sum() == total and (kg >= 4).all()
    cur = A.coverage_curve(s)
    cov_g = cur[np.arange(L), kg].sum()
    cov_u = cur[np.arange(L), A.allocate_uniform(L, total)].sum()
    assert cov_g >= cov_u - 1e-12
    # exhaustive check against all single-expert moves (local optimality)
    for i in range(L):
        for j in range(L):
            if i != j and kg[i] > 4 and kg[j] < E:
                k2 = kg.copy()
                k2[i] -= 1
                k2[j] += 1
                assert cur[np.arange(L), k2].sum() <= cov_g + 1e-12


def test_equal_coverage_raises_minimum():
    rng = np.random.default_rng(1)
    s = _shares(rng)
    L = s.shape[0]
    total = L * 12
    ke = A.allocate_equal_coverage(s, total, k_min=2)
    assert ke.sum() == total
    cur = A.coverage_curve(s)
    ku = A.allocate_uniform(L, total)
    assert cur[np.arange(L), ke].min() >= cur[np.arange(L), ku].min() - 1e-12
    # concentrated layers (small Dirichlet alpha) need fewer experts
    assert ke[0] < ke[2]


def test_shrink_allocation():
    k = np.array([2, 10, 6, 6])
    assert list(A.shrink_allocation(k, 0.0)) == [6, 6, 6, 6]
    assert list(A.shrink_allocation(k, 1.0)) == [2, 10, 6, 6]
    h = A.shrink_allocation(k, 0.5)
    assert h.sum() == 24 and list(h) == [4, 8, 6, 6]


def test_keep_from_allocation_protect():
    score = np.array([[5.0, 4, 3, 2, 1], [1, 2, 3, 4, 5]])
    k = np.array([2, 3])
    m = A.keep_from_allocation(score, k)
    assert list(m[0]) == [True, True, False, False, False]
    assert list(m[1]) == [False, False, True, True, True]
    prot = np.zeros_like(m)
    prot[0, 4] = True
    m2 = A.keep_from_allocation(score, k, protect=prot)
    assert list(m2[0]) == [True, False, False, False, True]
    assert (m2.sum(1) == k).all()


def test_select_cvar_protects_window_specialist():
    # expert 3 carries 80% of one window and nothing elsewhere; pooled ranking drops it at k = 2
    ws = np.array([[[0.5, 0.5, 0.0, 0.0], [0.5, 0.5, 0.0, 0.0], [0.1, 0.1, 0.0, 0.8]]])  # [L=1, W=3, E=4]
    pooled = A.select_cvar(ws, np.array([2]), q=1.0)
    assert list(pooled[0]) == [True, True, False, False]
    robust = A.select_cvar(ws, np.array([2]), q=0.3)
    assert robust[0, 3] and robust[0].sum() == 2


def test_peak_share_protect():
    ws = np.array([[[0.6, 0.3, 0.1, 0.0], [0.6, 0.3, 0.0, 0.1], [0.5, 0.2, 0.0, 0.3]]])
    keep = np.array([[True, True, False, False]])
    p = A.peak_share_protect(ws, keep, 1)
    assert list(p[0]) == [False, False, False, True]
    p2 = A.peak_share_protect(ws, keep, 1, stat="second")
    assert p2[0, 3]  # second-largest: e3 0.1 vs e2 0.0


def test_token_coverage_and_tail():
    idx = np.array([[0, 1, 2], [2, 3, 1]])
    w = np.array([[0.75, 0.5, 0.25], [0.5, 0.5, 0.5]])
    keep = np.array([True, True, False, False])
    cov, lost = A.token_coverage(idx, w, keep)
    assert np.allclose(cov, [1.25 / 1.5, 0.5 / 1.5])
    assert list(lost) == [1, 2]
    t = A.routing_tail(cov, lost)
    assert t["lost_gt"] == 0.5 and t["cov_lt"] == 0.5
    assert np.allclose(A.jaccard(np.array([[1, 1, 0]], bool), np.array([[1, 0, 1]], bool)), [1 / 3])
