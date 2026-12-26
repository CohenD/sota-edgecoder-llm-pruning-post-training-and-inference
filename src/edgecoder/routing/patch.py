"""Runtime routing control for Hugging Face transformers MoE models (transformers >= 5).

transformers 5 MoE blocks share one contract: `gate(hidden) -> (router_logits, weights, indices)`
and `experts(hidden, indices, weights)`. RoutingController wraps every gate so a RoutingPolicy and
optional per-layer expert masks decide (indices, weights). Policies can be switched at runtime on
the same resident weights -- the mechanism behind runtime-selectable intelligence modes.

Supported router families (verified by tests/test_routing.py identity checks):
  * softmax routers (Qwen2/3-MoE, OLMoE, Mixtral, GraniteMoE, ...)
  * biased non-softmax routers with `e_score_correction_bias` (DeepSeek-V3/V4, GLM-4.x-MoE, ...),
    including group-limited selection and sqrt-softplus scoring.
Hash-routed layers (fixed token->expert tables) are left untouched.
"""

from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import nn

from edgecoder.routing.policies import NativeTopK, RouterSemantics, RoutingPolicy


def _is_moe_block(m: nn.Module) -> bool:
    gate, experts = getattr(m, "gate", None), getattr(m, "experts", None)
    return (
        isinstance(gate, nn.Module)
        and isinstance(experts, nn.Module)
        and hasattr(gate, "top_k")
        and hasattr(gate, "weight")
        and not hasattr(gate, "tid2eid")  # hash router
    )


def find_moe_blocks(model: nn.Module) -> list[tuple[str, nn.Module]]:
    return [(n, m) for n, m in model.named_modules() if _is_moe_block(m)]


def router_scores(gate: nn.Module, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, RouterSemantics]:
    """Recover (selection scores, weight scores, semantics) for a gate from its raw logits."""
    logits = logits.float()
    if hasattr(gate, "e_score_correction_bias"):
        fn = getattr(gate, "score_fn", None) or torch.sigmoid
        w = fn(logits)
        sel = w + gate.e_score_correction_bias.float()
        n_group, topk_group = getattr(gate, "num_group", 1) or 1, getattr(gate, "topk_group", None)
        if n_group > 1 and topk_group and topk_group < n_group:
            E = sel.shape[-1]
            gs = sel.view(-1, n_group, E // n_group).topk(2, dim=-1)[0].sum(-1)
            gidx = gs.topk(topk_group, dim=-1, sorted=False)[1]
            gmask = torch.zeros_like(gs).scatter_(1, gidx, 1.0).bool()
            sel = sel.masked_fill(~gmask.repeat_interleave(E // n_group, dim=-1), float("-inf"))
        sem = RouterSemantics(
            native_k=gate.top_k,
            normalize=bool(getattr(gate, "norm_topk_prob", True)),
            route_scale=float(getattr(gate, "routed_scaling_factor", 1.0)),
        )
        return sel, w, sem
    w = F.softmax(logits, dim=-1)
    sem = RouterSemantics(native_k=gate.top_k, normalize=bool(getattr(gate, "norm_topk_prob", True)))
    return w, w, sem


@dataclass
class RoutingRecord:
    """Per-layer routing decisions accumulated across forward passes (CPU, compact dtypes)."""

    indices: list[torch.Tensor] = field(default_factory=list)  # [N, K] int16
    weights: list[torch.Tensor] = field(default_factory=list)  # [N, K] float16
    active: list[torch.Tensor] = field(default_factory=list)  # [N, K] bool
    full_probs_entropy: list[torch.Tensor] = field(default_factory=list)  # [N] normalized entropy of w over all E
    mass_kept: list[torch.Tensor] = field(default_factory=list)  # [N] fraction of native top-K weight kept

    def cat(self) -> dict[str, torch.Tensor]:
        return {
            "indices": torch.cat(self.indices),
            "weights": torch.cat(self.weights),
            "active": torch.cat(self.active),
            "entropy": torch.cat(self.full_probs_entropy),
            "mass_kept": torch.cat(self.mass_kept) if self.mass_kept else None,
        }


class RoutingController:
    def __init__(
        self,
        model: nn.Module,
        policy: RoutingPolicy | None = None,
        expert_masks: dict[int, torch.Tensor] | None = None,
        record: bool = False,
    ):
        self.model = model
        self.blocks = find_moe_blocks(model)
        if not self.blocks:
            raise ValueError("no transformers-5 style MoE blocks (gate + experts) found")
        self.policy: RoutingPolicy = policy or NativeTopK()
        self.layer_policies: dict[int, RoutingPolicy] = {}  # per-layer overrides of `policy`
        self.expert_masks = expert_masks or {}
        self.recording = record
        self.all_records: dict[str, dict[int, RoutingRecord]] = {}
        self.tag = "default"
        self.records: dict[int, RoutingRecord] = self.all_records.setdefault(self.tag, defaultdict(RoutingRecord))
        self.token_mask: torch.Tensor | None = None  # [B*S] bool: which flattened positions to record
        self._originals: dict[int, object] = {}
        for layer, (_, block) in enumerate(self.blocks):
            self._wrap(layer, block.gate)

    # ---- public API ---------------------------------------------------------------------------
    @property
    def n_layers(self) -> int:
        return len(self.blocks)

    @property
    def n_experts(self) -> int:
        return int(self.blocks[0][1].gate.weight.shape[0])

    def set_policy(self, policy: RoutingPolicy) -> None:
        self.policy = policy

    def set_layer_policies(self, policies: dict[int, RoutingPolicy] | None) -> None:
        """Per-layer policy overrides (e.g. a non-uniform static k per layer); other layers use `policy`."""
        self.layer_policies = policies or {}

    def set_expert_masks(self, masks: dict[int, torch.Tensor] | None) -> None:
        """Per-layer boolean keep-masks: [E] (shared by all tokens) or [B, E] (one row per sequence).

        A [B, E] mask is expanded to the flattened [B*S, E] token rows the router sees, so each
        sequence of a batch can carry its own expert subset (e.g. per-request sets).
        """
        self.expert_masks = masks or {}

    @contextmanager
    def recording_into(self, token_mask: torch.Tensor | None = None):
        self.recording, self.token_mask = True, token_mask
        try:
            yield self
        finally:
            self.recording, self.token_mask = False, None

    def set_tag(self, tag: str) -> None:
        """Route subsequent recordings into a separate store (e.g. one per policy variant)."""
        self.tag = tag
        self.records = self.all_records.setdefault(tag, defaultdict(RoutingRecord))

    def reset_records(self) -> None:
        self.all_records = {}
        self.set_tag(self.tag)

    def remove(self) -> None:
        for layer, (_, block) in enumerate(self.blocks):
            if layer in self._originals:
                block.gate.forward = self._originals[layer]
        self._originals.clear()

    # ---- internals ----------------------------------------------------------------------------
    def _wrap(self, layer: int, gate: nn.Module) -> None:
        original = gate.forward
        self._originals[layer] = original
        controller = self

        def forward(hidden_states, *args, **kwargs):
            out = original(hidden_states, *args, **kwargs)
            logits = out[0]
            sel, w, sem = router_scores(gate, logits)
            mask = controller.expert_masks.get(layer)
            if mask is not None:
                mask = mask.to(sel.device)
                if mask.dim() == 2:  # one expert subset per sequence: expand to token rows
                    mask = mask.repeat_interleave(sel.shape[0] // mask.shape[0], dim=0)
            policy = controller.layer_policies.get(layer, controller.policy)
            dec = policy(sel, w, sem, mask)
            if controller.recording:
                controller._record(layer, dec, w)
            weights = dec.weights.to(out[1].dtype)
            return (logits, weights, dec.indices, *out[3:])

        gate.forward = forward

    def _record(self, layer: int, dec, w: torch.Tensor) -> None:
        keep = self.token_mask
        idx, wt, act, mk = dec.indices, dec.weights, dec.active, dec.mass_kept
        q = w / w.sum(-1, keepdim=True)
        ent = -(q * (q + 1e-20).log()).sum(-1) / torch.log(torch.tensor(float(w.shape[-1])))
        if keep is not None:
            keep = keep.to(idx.device)
            idx, wt, act, ent = idx[keep], wt[keep], act[keep], ent[keep]
            mk = mk[keep] if mk is not None else None
        r = self.records[layer]
        r.indices.append(idx.to(torch.int16).cpu())
        r.weights.append(wt.to(torch.float16).cpu())
        r.active.append(act.cpu())
        r.full_probs_entropy.append(ent.to(torch.float16).cpu())
        if mk is not None:
            r.mass_kept.append(mk.to(torch.float16).cpu())
