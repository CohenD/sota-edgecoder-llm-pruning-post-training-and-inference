"""Static expert expert subsets from calibration data, and per-layer active-expert budgets.

`ExpertObserver` hooks the `experts` module of every MoE block (transformers-5 contract
`experts(hidden, indices, weights)`) and accumulates, per layer and expert, over the tokens routed
to that expert:
  * frequency      -- number of routed tokens (count of selections);
  * mass           -- sum of the deployed routing weights g_j(x);
  * contribution   -- sum of g_j(x) * ||f_j(x)||_2, where f_j is the expert's own output. Divided by
                      the frequency it is the router-weighted mean output norm used by REAP-style
                      criteria (arXiv 2510.13999, Eq. 9). Here g_j is the model's *deployed* weight
                      (after its own scoring, bias-free normalisation and scale), not a softmax proxy;
  * first-position counts (attention-sink experts) when the window length is known;
  * the mean sorted routing-weight profile per layer (for per-layer k budgets).
f_j(x) is obtained by calling the experts module itself with a single-slot routing (index j,
weight 1), so the observer works with every experts implementation (eager, grouped, batched).

Selection helpers return boolean keep-masks with the same number of experts in every layer, so all
criteria are compared at equal resident expert bytes.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from edgecoder.routing.patch import find_moe_blocks


class ExpertObserver:
    def __init__(self, model: nn.Module, n_experts: int, contribution: bool = True, seq_len: int | None = None,
                 top_k: int | None = None):
        self.blocks = find_moe_blocks(model)
        self.E = n_experts
        self.L = len(self.blocks)
        self.contribution = contribution
        self.seq_len = seq_len
        self.freq = np.zeros((self.L, self.E))
        self.mass = np.zeros((self.L, self.E))
        self.contrib = np.zeros((self.L, self.E))
        self.first = np.zeros((self.L, self.E))
        self.n_windows = 0
        K = top_k or int(self.blocks[0][1].gate.top_k)
        self.profile = np.zeros((self.L, K))
        self.n_tokens = np.zeros(self.L)
        self._busy = False
        self._handles = []
        self.active = False

    def __enter__(self):
        for li, (_, block) in enumerate(self.blocks):
            self._handles.append(block.experts.register_forward_hook(self._hook(li)))
        self.active = True
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self.active = False

    def count_windows(self, n: int) -> None:
        self.n_windows += n

    def _hook(self, li: int):
        obs = self

        def hook(module, args, output):
            if obs._busy or not obs.active:
                return
            h, idx, w = args[0], args[1], args[2]
            with torch.no_grad():
                wf = w.float()
                live = wf > 0  # inactive (duplicated) slots carry weight 0
                flat_i, flat_w = idx[live].long(), wf[live]
                obs.freq[li] += torch.bincount(flat_i, minlength=obs.E).cpu().numpy()
                obs.mass[li] += torch.zeros(obs.E, device=w.device).index_add_(0, flat_i, flat_w).cpu().numpy()
                srt = wf.sort(dim=-1, descending=True).values
                srt = srt / (srt.sum(-1, keepdim=True) + 1e-20)
                K = min(srt.shape[1], obs.profile.shape[1])
                obs.profile[li, :K] += srt[:, :K].sum(0).cpu().numpy()
                obs.n_tokens[li] += srt.shape[0]
                if obs.seq_len:
                    first_rows = torch.arange(0, idx.shape[0], obs.seq_len, device=idx.device)
                    fi, fw = idx[first_rows], wf[first_rows]
                    obs.first[li] += torch.bincount(fi[fw > 0].long(), minlength=obs.E).cpu().numpy()
                if obs.contribution:
                    obs._busy = True
                    try:
                        for e in torch.unique(flat_i).tolist():
                            rows, slots = torch.where((idx == e) & live)
                            one_i = torch.full((rows.numel(), 1), e, dtype=idx.dtype, device=idx.device)
                            one_w = torch.ones((rows.numel(), 1), dtype=w.dtype, device=w.device)
                            f = module(h[rows], one_i, one_w).float()
                            obs.contrib[li, e] += float((wf[rows, slots] * f.norm(dim=-1)).sum())
                    finally:
                        obs._busy = False

        return hook

    # ---- scores ---------------------------------------------------------------------------------
    def scores(self, criterion: str) -> np.ndarray:
        if criterion == "frequency":
            return self.freq.copy()
        if criterion == "mass":
            return self.mass.copy()
        if criterion == "contribution":  # router-weighted mean output norm (REAP-style, conditional mean)
            return np.where(self.freq > 0, self.contrib / np.maximum(self.freq, 1), 0.0)
        raise ValueError(f"unknown criterion {criterion!r}")

    def sink_experts(self, share: float = 0.25) -> np.ndarray:
        """[L, E] bool: experts selected at window position 0 in >= `share` of calibration windows."""
        if not self.n_windows:
            return np.zeros((self.L, self.E), dtype=bool)
        return self.first / self.n_windows >= share

    def weight_profile(self) -> np.ndarray:
        """[L, K] mean normalised routing weight of the j-th ranked selected expert."""
        return self.profile / np.maximum(self.n_tokens[:, None], 1)

    def state(self) -> dict:
        return {k: getattr(self, k).tolist() for k in ("freq", "mass", "contrib", "first", "profile", "n_tokens")} | {
            "n_windows": self.n_windows}


def keep_masks(score: np.ndarray, keep: int, protect: np.ndarray | None = None) -> dict[int, torch.Tensor]:
    """Per-layer masks keeping `keep` experts: protected ones first, then by descending score."""
    out = {}
    for li in range(score.shape[0]):
        if protect is not None and protect[li].any():
            order = np.lexsort((-score[li], ~protect[li].astype(bool)))
        else:
            order = np.argsort(-score[li], kind="stable")
        m = torch.zeros(score.shape[1], dtype=torch.bool)
        m[torch.from_numpy(order[:keep].copy())] = True
        out[li] = m
    return out


def random_masks(n_layers: int, n_experts: int, keep: int, seed: int) -> dict[int, torch.Tensor]:
    rng = np.random.default_rng(seed)
    return {li: torch.from_numpy(np.isin(np.arange(n_experts), rng.choice(n_experts, keep, replace=False)))
            for li in range(n_layers)}


def allocate_layer_k(profile: np.ndarray, mean_k: float, k_min: int = 1, k_max: int | None = None) -> list[int]:
    """Non-uniform static k per layer with sum = round(mean_k * L).

    Greedy water-filling on the calibration weight profile: start every layer at k_min, then give
    each further slot to the layer whose next-ranked expert carries the largest mean routing weight.
    With a concave (sorted) profile this maximises the total routed weight kept for the budget.
    """
    L, K = profile.shape
    k_max = k_max or K
    k = [k_min] * L
    for _ in range(round(mean_k * L) - k_min * L):
        gains = [profile[li, k[li]] if k[li] < k_max else -1.0 for li in range(L)]
        best = int(np.argmax(gains))
        if gains[best] < 0:
            break
        k[best] += 1
    return k


def mask_digest(masks: dict[int, torch.Tensor]) -> str:
    import hashlib

    h = hashlib.sha1()
    for li in sorted(masks):
        h.update(masks[li].to(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()[:16]
