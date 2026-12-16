"""Routing statistics from recorded decisions: frequency, coverage, locality and union growth.

The step-level *union* of experts (distinct experts touched by a group of tokens) is the quantity
that sets memory traffic for batched and speculative MoE decoding; `union_curve` measures it on
real sequences and `fit_locality` converts it into the feasibility model's locality parameter.
"""

from __future__ import annotations

import numpy as np
import torch


def frequency(indices: torch.Tensor, active: torch.Tensor, n_experts: int) -> np.ndarray:
    idx = indices[active].long()
    return torch.bincount(idx, minlength=n_experts).numpy().astype(np.float64)


def weight_mass(indices: torch.Tensor, weights: torch.Tensor, active: torch.Tensor, n_experts: int) -> np.ndarray:
    m = torch.zeros(n_experts, dtype=torch.float64)
    m.index_add_(0, indices[active].long(), weights[active].double())
    return m.numpy()


def experts_for_share(counts: np.ndarray, share: float) -> int:
    c = np.sort(counts)[::-1]
    cum = np.cumsum(c) / c.sum()
    return int(np.searchsorted(cum, share - 1e-12) + 1)


def union_curve(
    indices: torch.Tensor, active: torch.Tensor, seq_len: int, ns: tuple[int, ...] = (1, 2, 3, 4, 6, 8, 16, 32)
) -> dict[int, float]:
    """Mean number of distinct experts over non-overlapping windows of n consecutive tokens."""
    n_tok, k = indices.shape
    seqs = n_tok // seq_len
    idx = indices[: seqs * seq_len].long().view(seqs, seq_len, k)
    act = active[: seqs * seq_len].view(seqs, seq_len, k)
    E = int(indices.max()) + 1
    out = {}
    for n in ns:
        w = seq_len // n
        if w == 0:
            continue
        i = idx[:, : w * n].reshape(seqs * w, n * k)
        a = act[:, : w * n].reshape(seqs * w, n * k)
        onehot = torch.zeros(seqs * w, E + 1, dtype=torch.bool)
        onehot.scatter_(1, torch.where(a, i, torch.full_like(i, E)), True)
        out[n] = float(onehot[:, :E].sum(-1).double().mean())
    return out


def independent_union(counts: np.ndarray, n_tokens: int, n: float) -> float:
    p = np.clip(counts / max(n_tokens, 1), 0, 1)
    return float((1 - (1 - p) ** n).sum())


def fit_locality(curve: dict[int, float], counts: np.ndarray, n_tokens: int) -> dict:
    """Fit rho in t_eff = 1 + (n-1)(1-rho) so the independent-draw union matches the observed curve."""
    grid = np.linspace(0, 1, 201)
    ns = [n for n in curve if n > 1]
    errs = []
    for rho in grid:
        errs.append(sum((independent_union(counts, n_tokens, 1 + (n - 1) * (1 - rho)) - curve[n]) ** 2 for n in ns))
    best = float(grid[int(np.argmin(errs))])
    ratio = {n: curve[n] / independent_union(counts, n_tokens, n) for n in curve}
    return {"rho": best, "observed_over_independent": ratio}


def consecutive_overlap(indices: torch.Tensor, active: torch.Tensor, seq_len: int) -> float:
    """Mean fraction of token t's experts also used by token t-1 (same sequence)."""
    n_tok, k = indices.shape
    seqs = n_tok // seq_len
    idx = indices[: seqs * seq_len].long().view(seqs, seq_len, k)
    act = active[: seqs * seq_len].view(seqs, seq_len, k)
    prev, cur = idx[:, :-1], idx[:, 1:]
    pa, ca = act[:, :-1], act[:, 1:]
    match = ((cur.unsqueeze(-1) == prev.unsqueeze(-2)) & pa.unsqueeze(-2)).any(-1) & ca
    return float(match.sum() / ca.sum())


def js_divergence(a: np.ndarray, b: np.ndarray) -> float:
    p, q = a / a.sum(), b / b.sum()
    m = 0.5 * (p + q)

    def kl(x, y):
        nz = x > 0
        return float((x[nz] * np.log(x[nz] / y[nz])).sum())

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def topm_jaccard(a: np.ndarray, b: np.ndarray, m: int) -> float:
    sa, sb = set(np.argsort(-a)[:m]), set(np.argsort(-b)[:m])
    return len(sa & sb) / len(sa | sb)


def prune_mask(score: np.ndarray, keep: int) -> torch.Tensor:
    mask = torch.zeros(len(score), dtype=torch.bool)
    mask[torch.from_numpy(np.argsort(-score)[:keep].copy())] = True
    return mask


def union_curve_ragged(
    streams: list[tuple[torch.Tensor, torch.Tensor]], ns: tuple[int, ...] = (1, 2, 3, 4, 6, 8, 16, 32)
) -> dict[int, float]:
    """union_curve for variable-length token streams (e.g. generated continuations).

    streams: list of (indices [T, K], active [T, K]) per sequence, in token order. Windows are
    non-overlapping and never cross sequence boundaries; the mean is over all windows.
    """
    out = {}
    for n in ns:
        total, count = 0.0, 0
        for idx, act in streams:
            w = idx.shape[0] // n
            if w == 0:
                continue
            i = idx[: w * n].long().reshape(w, -1)
            a = act[: w * n].reshape(w, -1)
            E = int(idx.max()) + 1
            onehot = torch.zeros(w, E + 1, dtype=torch.bool)
            onehot.scatter_(1, torch.where(a, i, torch.full_like(i, E)), True)
            total += float(onehot[:, :E].sum(-1).double().sum())
            count += w
        if count:
            out[n] = total / count
    return out


def first_token_counts(indices: torch.Tensor, active: torch.Tensor, seq_len: int, n_experts: int) -> np.ndarray:
    """How often each expert is selected at position 0 of each window (attention-sink position)."""
    k = indices.shape[1]
    idx = indices.long().view(-1, seq_len, k)[:, 0]
    act = active.view(-1, seq_len, k)[:, 0]
    return np.bincount(idx[act].numpy(), minlength=n_experts).astype(np.float64)


def protected_prune_mask(score: np.ndarray, keep: int, protect: np.ndarray) -> torch.Tensor:
    """Keep `keep` experts: all protected ones first (highest score first), then the rest by score."""
    order = np.lexsort((-score, ~protect.astype(bool)))  # protected first, then descending score
    mask = torch.zeros(len(score), dtype=torch.bool)
    mask[torch.from_numpy(order[:keep].copy())] = True
    return mask
