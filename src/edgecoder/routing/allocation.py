"""Layer-adaptive static expert budgets and robust expert-subset selection (method code, no data).

All functions work on per-layer calibration statistics with shape [L, E] (one row per MoE layer) or
per-window statistics with shape [L, W, E]. They return integer per-layer budgets `k` (shape [L]) or
boolean keep-masks (shape [L, E]). Because routed experts in one model usually have the same size,
"equal total expert count" is "equal resident expert bytes"; pass explicit per-layer sizes if not.

Allocation rules (total budget fixed, `k_min <= k[l] <= k_max`):
  * `allocate_uniform`         -- the same k in every layer (the baseline);
  * `allocate_greedy`          -- marginal-gain water-filling: each further expert goes to the layer
                                  whose next-ranked expert has the largest calibration share. With
                                  per-layer descending shares this maximises the *mean* per-layer
                                  calibration coverage for the budget;
  * `allocate_equal_coverage`  -- every layer gets the fewest experts that reach a common coverage
                                  target tau (the largest tau the budget affords), remainder by greedy.
                                  This maximises the *minimum* per-layer coverage (up to integer effects);
  * `shrink_allocation`        -- blend any allocation toward uniform (regularisation against
                                  calibration noise).

Selection within a layer (`keep_from_allocation`) ranks by a score and can force a protected subset
in, at unchanged per-layer size (protected experts displace the lowest-ranked unprotected ones).

Robust selection (`select_cvar`) picks, per layer, the experts that maximise the mean coverage of
the worst q-fraction of calibration windows (CVaR of window coverage), greedily. q = 1 reduces to
ranking by pooled share; small q protects experts that matter to a few windows only.

Evaluation helpers (`token_coverage`, `routing_tail`) score a keep-mask against native top-k
routing (indices and deployed weights) per token, without a forward pass. Coverage is the share of a
token's native routed weight that falls on kept experts; it ignores re-routing to the next-best
expert, so it is a screen, not a fidelity measurement.
"""

from __future__ import annotations

import numpy as np

# ------------------------------------------------------------------ statistics


def layer_shares(mass: np.ndarray) -> np.ndarray:
    """[..., E] nonnegative mass -> shares that sum to 1 over the last axis (zero rows stay zero)."""
    m = np.asarray(mass, dtype=np.float64)
    tot = m.sum(-1, keepdims=True)
    return np.divide(m, tot, out=np.zeros_like(m), where=tot > 0)


def coverage_curve(share: np.ndarray) -> np.ndarray:
    """[L, E] shares -> [L, E + 1] cumulative coverage when keeping the top-k experts (k = 0..E)."""
    s = -np.sort(-np.asarray(share, dtype=np.float64), axis=-1)
    z = np.zeros((*s.shape[:-1], 1))
    return np.concatenate([z, np.cumsum(s, axis=-1)], axis=-1)


def concentration(share: np.ndarray, targets=(0.5, 0.8, 0.9, 0.95, 0.99)) -> dict:
    """Per-layer concentration of a [L, E] share matrix: Gini, effective number (exp entropy) and
    the number of experts needed to reach each coverage target."""
    s = np.sort(np.asarray(share, dtype=np.float64), axis=-1)  # ascending
    E = s.shape[-1]
    idx = np.arange(1, E + 1)
    tot = s.sum(-1)
    gini = np.where(tot > 0, (2 * (idx * s).sum(-1) / (E * np.maximum(tot, 1e-300))) - (E + 1) / E, 0.0)
    p = layer_shares(s)
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -np.where(p > 0, p * np.log(p), 0.0).sum(-1)
    cur = coverage_curve(share)
    need = {t: (cur < t - 1e-12).sum(-1) for t in targets}  # k where curve first reaches t
    return {"gini": gini, "eff_n": np.exp(ent), "need": need}


# ------------------------------------------------------------------ allocation


def allocate_uniform(n_layers: int, total: int) -> np.ndarray:
    """Equal k per layer; any remainder goes to the first layers (deterministic)."""
    base, rem = divmod(int(total), n_layers)
    k = np.full(n_layers, base, dtype=np.int64)
    k[:rem] += 1
    return k


def _check_budget(L: int, total: int, k_min: int, k_max: int) -> None:
    if not (L * k_min <= total <= L * k_max):
        raise ValueError(f"budget {total} infeasible for {L} layers with k in [{k_min}, {k_max}]")


def allocate_greedy(gain: np.ndarray, total: int, k_min: int = 1, k_max: int | None = None) -> np.ndarray:
    """Marginal-gain allocation. gain [L, E]: per-expert calibration value (e.g. share of layer mass).

    Each layer's gains are sorted descending; the experts beyond the floor are filled in global order of
    gain (ties: lower layer first). Exact for concave per-layer curves, which sorted gains always are.
    """
    g = -np.sort(-np.asarray(gain, dtype=np.float64), axis=-1)
    L, E = g.shape
    k_max = E if k_max is None else k_max
    _check_budget(L, total, k_min, k_max)
    k = np.full(L, k_min, dtype=np.int64)
    extra = int(total) - L * k_min
    if extra == 0:
        return k
    cand = g[:, k_min:k_max]  # [L, k_max - k_min]
    flat = cand.reshape(-1)
    layer = np.repeat(np.arange(L), cand.shape[1])
    order = np.lexsort((layer, -flat))[:extra]  # primary: gain desc; secondary: layer asc
    np.add.at(k, layer[order], 1)
    return k


def allocate_equal_coverage(share: np.ndarray, total: int, k_min: int = 1, k_max: int | None = None,
                            iters: int = 60) -> np.ndarray:
    """Fewest experts per layer reaching a common coverage tau; tau is the largest the budget allows.

    Bisection on tau; the left-over budget (integer effects) is distributed by marginal gain.
    """
    s = np.asarray(share, dtype=np.float64)
    L, E = s.shape
    k_max = E if k_max is None else k_max
    _check_budget(L, total, k_min, k_max)
    cur = coverage_curve(s)

    def k_for(tau: float) -> np.ndarray:
        k = (cur < tau - 1e-15).sum(-1)  # first k with cur[k] >= tau
        return np.clip(k, k_min, k_max)

    lo, hi = 0.0, 1.0
    for _ in range(iters):
        mid = (lo + hi) / 2
        if k_for(mid).sum() <= total:
            lo = mid
        else:
            hi = mid
    k = k_for(lo)
    srt = -np.sort(-s, axis=-1)
    while k.sum() < total:  # marginal gain for the remainder
        nxt = np.array([srt[i, k[i]] if k[i] < k_max else -1.0 for i in range(L)])
        k[int(np.argmax(nxt))] += 1
    return k


def shrink_allocation(k: np.ndarray, lam: float, total: int | None = None) -> np.ndarray:
    """k_shrunk = round(lam * k + (1 - lam) * uniform), sum preserved by largest remainder."""
    k = np.asarray(k, dtype=np.float64)
    total = round(float(k.sum())) if total is None else int(total)
    L = len(k)
    target = lam * k + (1 - lam) * (total / L)
    base = np.floor(target).astype(np.int64)
    rem = total - base.sum()
    if rem > 0:
        frac = target - base
        base[np.argsort(-frac, kind="stable")[:rem]] += 1
    return base


# ------------------------------------------------------------------ selection


def keep_from_allocation(score: np.ndarray, k: np.ndarray, protect: np.ndarray | None = None) -> np.ndarray:
    """[L, E] bool mask: per layer the k[l] best experts by score (ties: lower id), protected ones first.

    If a layer has more protected experts than k[l], the best-scored protected ones are kept.
    """
    score = np.asarray(score, dtype=np.float64)
    L, E = score.shape
    out = np.zeros((L, E), dtype=bool)
    ids = np.arange(E)
    for li in range(L):
        if protect is not None:
            order = np.lexsort((ids, -score[li], ~protect[li].astype(bool)))
        else:
            order = np.lexsort((ids, -score[li]))
        out[li, order[: int(k[li])]] = True
    return out


def select_cvar(window_share: np.ndarray, k: np.ndarray, q: float, weights: np.ndarray | None = None) -> np.ndarray:
    """Greedy per-layer selection maximising CVaR_q of calibration-window coverage.

    window_share [L, W, E]: per window, each expert's share of that window's routed mass at layer l.
    weights [W] (optional): window weights for the pooled tie-break and for the CVaR average.
    At each step the expert that most raises the mean coverage of the worst ceil(q * W) windows is added
    (ties broken by pooled share, then lower id). q >= 1 gives the pooled-share ranking.
    """
    ws = np.asarray(window_share, dtype=np.float64)
    L, W, E = ws.shape
    wts = np.ones(W) if weights is None else np.asarray(weights, dtype=np.float64)
    m = max(1, int(np.ceil(q * W)))
    out = np.zeros((L, E), dtype=bool)
    for li in range(L):
        pooled = (wts[:, None] * ws[li]).sum(0)
        if m >= W:
            order = np.lexsort((np.arange(E), -pooled))
            out[li, order[: int(k[li])]] = True
            continue
        cov = np.zeros(W)
        chosen = np.zeros(E, dtype=bool)
        for _ in range(int(k[li])):
            cand = np.flatnonzero(~chosen)
            new = cov[:, None] + ws[li][:, cand]  # [W, C]
            worst = np.partition(new, m - 1, axis=0)[:m]  # worst-m windows after adding each candidate
            val = worst.mean(0)
            best = np.lexsort((cand, -pooled[cand], -np.round(val, 12)))[0]
            e = cand[best]
            chosen[e] = True
            cov += ws[li][:, e]
        out[li] = chosen
    return out


def peak_share_protect(window_share: np.ndarray, keep: np.ndarray, n_protect: np.ndarray | int,
                       stat: str = "max") -> np.ndarray:
    """Experts outside `keep` with the highest per-window peak share ([L, E] bool, n_protect per layer).

    stat = "max" (largest single-window share) or "second" (second-largest, more robust to one noisy window).
    """
    ws = np.asarray(window_share, dtype=np.float64)
    L, W, E = ws.shape
    srt = -np.sort(-ws, axis=1)
    peak = srt[:, 0] if stat == "max" or W < 2 else srt[:, 1]
    n = np.broadcast_to(np.asarray(n_protect), (L,))
    out = np.zeros((L, E), dtype=bool)
    for li in range(L):
        cand = np.flatnonzero(~keep[li])
        if n[li] <= 0 or cand.size == 0:
            continue
        order = cand[np.lexsort((cand, -peak[li, cand]))]
        out[li, order[: int(n[li])]] = True
    return out


def jaccard(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per-layer Jaccard of two [L, E] boolean masks."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    u = (a | b).sum(-1)
    return np.where(u > 0, (a & b).sum(-1) / np.maximum(u, 1), 1.0)


# ------------------------------------------------------------------ evaluation against native routing


def token_coverage(idx: np.ndarray, w: np.ndarray, keep: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """idx, w [..., K] native top-k expert ids and deployed weights; keep [E] bool.

    Returns (coverage [...], lost [...]): the share of each token's native routed weight on kept experts,
    and the number of its native experts that are not kept.
    """
    kept = np.asarray(keep, bool)[np.asarray(idx, dtype=np.int64)]
    wf = np.asarray(w, dtype=np.float64)
    tot = wf.sum(-1)
    cov = np.divide((wf * kept).sum(-1), tot, out=np.ones_like(tot), where=tot > 0)
    lost = (~kept).sum(-1)
    return cov, lost


def routing_tail(cov: np.ndarray, lost: np.ndarray, lost_gt: int = 1, cov_lt: float = 0.75) -> dict:
    """Tail summary over all token-layer entries: share losing more than `lost_gt` experts, share
    keeping less than `cov_lt` of the routed weight, and the 1st/5th percentile of coverage."""
    c, lo = np.asarray(cov).ravel(), np.asarray(lost).ravel()
    return {"lost_gt": float((lo > lost_gt).mean()), "lost_ge1": float((lo >= 1).mean()),
            "cov_lt": float((c < cov_lt).mean()), "p01": float(np.quantile(c, 0.01)),
            "p05": float(np.quantile(c, 0.05)), "mean": float(c.mean())}
