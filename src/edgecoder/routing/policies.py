"""Routing policies: decide, per token and layer, which experts run and with what weights.

A policy receives two score matrices for N tokens over E experts:
  sel_scores    -- what expert *selection* ranks by (may include a load-balancing bias)
  weight_scores -- what expert *outputs* are weighted by (unbiased router probabilities)
and the router's native top-k K. It returns padded (indices, weights, active) tensors of width
K_max; inactive slots carry weight 0 and duplicate an active index so every experts kernel
implementation (eager, batched, grouped) computes the correct result.

Weight semantics when fewer than K experts run:
  renorm=True  -> weights renormalized over the experts actually run (output scale preserved)
  renorm=False -> weights keep their normalization over the native top-K set ("drop" semantics)
Both are hypotheses to test; neither is assumed correct.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass
class RoutingDecision:
    indices: torch.Tensor  # [N, K_max] long
    weights: torch.Tensor  # [N, K_max] float (already normalized & scaled)
    active: torch.Tensor  # [N, K_max] bool
    mass_kept: torch.Tensor | None = None  # [N] raw router weight kept / native top-K weight

    @property
    def k_per_token(self) -> torch.Tensor:
        return self.active.sum(-1)


@dataclass
class RouterSemantics:
    """How a router turns selected scores into output weights."""

    native_k: int
    normalize: bool
    route_scale: float = 1.0


@dataclass
class RoutingPolicy:
    renorm: bool = True
    order_by_weight: bool = False
    name: str = "base"

    def k_max(self, native_k: int) -> int:
        return native_k

    def choose_k(self, w_sorted: torch.Tensor, native_k: int) -> torch.Tensor:
        """Number of experts per token, given each token's weight scores sorted descending."""
        raise NotImplementedError

    def __call__(
        self,
        sel_scores: torch.Tensor,
        weight_scores: torch.Tensor,
        sem: RouterSemantics,
        expert_mask: torch.Tensor | None = None,
    ) -> RoutingDecision:
        native = sem.native_k
        K = self.k_max(native)  # output width
        n_cand = max(K, native)  # always score the native top-K set (needed for "drop" semantics)
        if expert_mask is not None:  # pruned experts can never be selected (prune + re-route)
            sel_scores = sel_scores.masked_fill(~expert_mask, float("-inf"))
        top_sel, idx = sel_scores.topk(n_cand, dim=-1, sorted=True)
        w = weight_scores.gather(-1, idx).float()
        if expert_mask is not None:
            w = w.masked_fill(torch.isinf(top_sel), 0.0)
        native_mass = w[:, :native].sum(-1, keepdim=True)  # router's own normalizer (selection order)
        if self.order_by_weight:  # truncate by contribution instead of (biased) selection rank
            w, order = w.sort(dim=-1, descending=True)
            idx = idx.gather(-1, order)
        w, idx = w[:, :K], idx[:, :K]
        k_t = self.choose_k(w, native).clamp(1, K)
        slot = torch.arange(K, device=w.device).expand_as(w)
        active = slot < k_t.unsqueeze(-1)
        mass_kept = (w * active).sum(-1) / (native_mass.squeeze(-1) + 1e-20)
        if sem.normalize:
            ref = (w * active).sum(-1, keepdim=True) if self.renorm else native_mass
            w = w / (ref + 1e-20)
        elif self.renorm:  # unnormalized routers (e.g. OLMoE): preserve the native top-K weight mass
            w = w * native_mass / ((w * active).sum(-1, keepdim=True) + 1e-20)
        w = w * sem.route_scale * active
        idx = torch.where(active, idx, idx[:, :1])  # duplicate top-1 index in inactive slots
        return RoutingDecision(idx, w, active, mass_kept)


@dataclass
class NativeTopK(RoutingPolicy):
    """Reproduces the router's own top-K (identity check)."""

    name: str = "native"

    def choose_k(self, w_sorted, native_k):
        return torch.full(w_sorted.shape[:1], native_k, device=w_sorted.device, dtype=torch.long)


@dataclass
class FixedK(RoutingPolicy):
    """Uniform reduced (or increased) expert budget: the 'Fast/Balanced/Max' modes."""

    k: int = 4
    name: str = "fixed_k"

    def k_max(self, native_k):
        return self.k

    def choose_k(self, w_sorted, native_k):
        return torch.full(w_sorted.shape[:1], self.k, device=w_sorted.device, dtype=torch.long)


@dataclass
class TopP(RoutingPolicy):
    """Adaptive budget: smallest prefix of the native top-K whose normalized weight mass >= p."""

    p: float = 0.8
    k_min: int = 1
    name: str = "top_p"

    def choose_k(self, w_sorted, native_k):
        w = w_sorted[:, :native_k]
        mass = w.cumsum(-1) / (w.sum(-1, keepdim=True) + 1e-20)
        k = (mass < self.p - 1e-9).sum(-1) + 1
        return k.clamp(min=self.k_min)


@dataclass
class RelThreshold(RoutingPolicy):
    """Adaptive budget: keep experts whose weight >= tau * top-1 weight."""

    tau: float = 0.3
    k_min: int = 1
    name: str = "rel_threshold"

    def choose_k(self, w_sorted, native_k):
        w = w_sorted[:, :native_k]
        keep = w >= self.tau * w[:, :1]
        return keep.sum(-1).clamp(min=self.k_min)


@dataclass
class EntropyBudget(RoutingPolicy):
    """Adaptive budget from normalized entropy of the native top-K weights: confident routing
    (low entropy) gets k_min experts, diffuse routing up to native K."""

    k_min: int = 2
    gamma: float = 1.0
    name: str = "entropy"

    def choose_k(self, w_sorted, native_k):
        w = w_sorted[:, :native_k]
        q = w / (w.sum(-1, keepdim=True) + 1e-20)
        h = -(q * (q + 1e-20).log()).sum(-1) / torch.log(torch.tensor(float(native_k)))
        k = self.k_min + torch.round((native_k - self.k_min) * h.clamp(0, 1) ** self.gamma)
        return k.long()


@dataclass
class PolicyConfig:
    """Serializable description of a policy + optional per-layer expert masks."""

    policy: str = "native"
    params: dict = field(default_factory=dict)

    def build(self) -> RoutingPolicy:
        cls = {"native": NativeTopK, "fixed_k": FixedK, "top_p": TopP, "rel_threshold": RelThreshold,
               "entropy": EntropyBudget}[self.policy]
        return cls(**self.params)
