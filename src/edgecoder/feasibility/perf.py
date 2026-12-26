"""Roofline-style throughput and memory model for MoE decoding on bandwidth-bound hardware.

Model of one decode *step* (one forward pass of the target model):
  * Dense (non-routed) weights are read once per step, however many tokens the step processes.
  * Routed experts: each processed token selects top_k experts per layer; the step reads the
    *union* of selected experts. Batching sequences or verifying speculative drafts grows the
    union, so MoE speculative decoding and batching are far less "free" than for dense models.
  * KV-side reads scale with context and number of sequences (not with draft length, assuming a
    fused verification kernel).
  * Step time = max(memory time, compute time) + fixed per-step overhead + exposed SSD stalls.

Expert popularity is modelled as a Zipf distribution with exponent `zipf_s` (0 = uniform, the
worst case for union growth) and temporal `locality` in [0, 1] (probability mass of a sequence's
subsequent tokens re-using the same experts). Both are *empirical* quantities that experiment
E001 measures on proxy models; the defaults here are deliberately pessimistic.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from edgecoder.feasibility.specs import HardwareSpec, MoESpec, PrecisionProfile

GiB = 2**30


# ---- routing statistics -------------------------------------------------------------------------

def selection_probs(n_experts: int, top_k: int, zipf_s: float = 0.0) -> np.ndarray:
    """Per-expert marginal probability of being selected by one token (sums to top_k, each <= 1)."""
    w = 1.0 / np.arange(1, n_experts + 1, dtype=float) ** zipf_s
    p = top_k * w / w.sum()
    # water-fill: no expert can be selected with probability > 1
    for _ in range(64):
        over = p > 1.0
        if not over.any():
            break
        excess = (p[over] - 1.0).sum()
        p[over] = 1.0
        under = ~over & (p < 1.0)
        p[under] += excess * p[under] / p[under].sum()
    return p


def effective_tokens(n_seqs: int, tokens_per_seq: int, locality: float) -> float:
    """Independent-draw equivalent of a step's tokens given intra-sequence expert locality."""
    return n_seqs * (1.0 + (tokens_per_seq - 1) * (1.0 - locality))


def expected_union(p: np.ndarray, t_eff: float, mask: np.ndarray | None = None) -> float:
    """Expected number of distinct experts selected by t_eff independent tokens."""
    u = 1.0 - (1.0 - p) ** t_eff
    return float(u[mask].sum() if mask is not None else u.sum())


def expected_acceptance_length(alpha: float, draft_len: int) -> float:
    """Mean accepted draft tokens per step with i.i.d. per-token acceptance alpha (excl. bonus)."""
    return float(sum(alpha**i for i in range(1, draft_len + 1)))


# ---- decode -----------------------------------------------------------------------------------

@dataclass(frozen=True)
class SpecDecode:
    draft_len: int
    alpha: float | None = None  # per-token acceptance probability (geometric model)
    mean_accepted: float | None = None  # or a measured mean accepted drafts per step
    use_internal_draft: bool = True  # cost the model's built-in draft head (DSpark/MTP)
    external_draft_bytes: float = 0.0
    external_draft_flops: float = 0.0

    def accepted(self) -> float:
        if self.mean_accepted is not None:
            return min(self.mean_accepted, self.draft_len)
        if self.alpha is None:
            raise ValueError("SpecDecode needs alpha or mean_accepted")
        return expected_acceptance_length(self.alpha, self.draft_len)


@dataclass
class DecodeResult:
    n_seqs: int
    context: int
    top_k: int
    tokens_processed: int
    tokens_generated_per_seq: float
    union_per_layer: float
    coverage: float  # routing mass served by resident experts
    bytes_dense: float
    bytes_experts: float
    bytes_kv: float
    bytes_draft: float
    bytes_ssd: float
    flops: float
    t_mem_ms: float
    t_compute_ms: float
    t_overhead_ms: float
    t_ssd_ms: float
    t_draft_ms: float
    t_step_ms: float
    regime: str
    tok_s_per_seq: float
    tok_s_aggregate: float

    def as_dict(self) -> dict:
        return asdict(self)


def _dense_bytes(model: MoESpec, prec: PrecisionProfile, skip_droppable: bool = True) -> float:
    return sum(
        c.params * prec.bits_for(c) / 8 * c.per_token_read
        for c in model.components
        if not (skip_droppable and c.droppable)
    )


def _lm_head_bytes(model: MoESpec, prec: PrecisionProfile) -> float:
    return sum(c.params * prec.bits_for(c) / 8 for c in model.components if c.name == "lm_head")


def _draft_cost(model: MoESpec, prec: PrecisionProfile, n_seqs: int, locality: float) -> tuple[float, float]:
    d = model.draft
    if d is None:
        return 0.0, 0.0
    e_bits = prec.draft_expert_bits or d.expert_native_bits
    dn_bits = prec.draft_dense_bits or d.dense_native_bits
    p = selection_probs(d.n_routed, d.top_k)
    union = expected_union(p, effective_tokens(n_seqs, d.block_size, locality))
    bytes_ = (
        d.n_layers * d.dense_params_per_layer * dn_bits / 8
        + d.extra_params * d.extra_native_bits / 8
        + d.n_layers * union * d.expert_params * e_bits / 8
        + (_lm_head_bytes(model, prec) if d.reuses_lm_head else 0.0)
    )
    lm_params = sum(c.params for c in model.components if c.name == "lm_head") if d.reuses_lm_head else 0
    flops = n_seqs * d.block_size * 2 * (
        d.n_layers * (d.dense_params_per_layer + d.top_k * d.expert_params) + d.extra_params + lm_params
    )
    return bytes_, flops


def decode_step(
    model: MoESpec,
    hw: HardwareSpec,
    prec: PrecisionProfile,
    *,
    n_seqs: int = 1,
    context: int = 16384,
    top_k: int | None = None,
    resident_per_layer: int | None = None,
    miss_policy: str = "skip",
    spec: SpecDecode | None = None,
    zipf_s: float = 0.0,
    locality: float = 0.0,
    kv_storage: str = "native",
    engram_on_ssd: bool = False,
    engram_cache_hit: float = 0.0,
) -> DecodeResult:
    """Estimate one decode step. miss_policy: 'skip' (drop non-resident experts; lossy, free) or
    'ssd' (fetch on demand; exact, slow)."""
    k = model.top_k if top_k is None else top_k
    n_res = model.n_routed if resident_per_layer is None else resident_per_layer
    draft_len = spec.draft_len if spec else 0
    tokens_per_seq = 1 + draft_len
    t_total = n_seqs * tokens_per_seq
    t_eff = effective_tokens(n_seqs, tokens_per_seq, locality)

    p = selection_probs(model.n_routed, k, zipf_s)
    resident = np.zeros(model.n_routed, dtype=bool)
    resident[:n_res] = True  # residency chosen by popularity (best case)
    coverage = float(p[resident].sum() / p.sum())
    union_res = expected_union(p, t_eff, resident)
    union_miss = expected_union(p, t_eff, ~resident)

    e_bytes = model.expert_params * prec.expert_bits_for(model) / 8
    bytes_dense = _dense_bytes(model, prec)
    bytes_experts = model.n_layers * union_res * e_bytes
    bytes_kv = n_seqs * model.attention.decode_read_bytes(context, kv_storage)
    flops = t_total * (2 * model.active_params_per_token(k) + model.attention.decode_flops(context))

    t_mem = (bytes_dense + bytes_experts + bytes_kv) / hw.eff_bw
    t_compute = flops / hw.eff_flops
    t_overhead = hw.step_overhead_ms / 1e3

    # on-demand SSD fetches cannot be prefetched without routing prediction: one exposed latency per
    # layer that misses, plus transfer time
    bytes_ssd, t_ssd = 0.0, 0.0
    if miss_policy == "ssd" and n_res < model.n_routed:
        bytes_ssd = model.n_layers * union_miss * e_bytes
        p_layer_miss = 1.0 - float(np.prod((1.0 - p[~resident]) ** t_eff))
        t_ssd = model.n_layers * p_layer_miss * hw.ssd_latency_us / 1e6 + bytes_ssd / (hw.ssd_read_gbps * 1e9)
    elif miss_policy not in ("skip", "ssd"):
        raise ValueError(miss_policy)

    bytes_draft, t_draft = 0.0, 0.0
    if spec is not None:
        if spec.use_internal_draft:
            bytes_draft, d_flops = _draft_cost(model, prec, n_seqs, locality)
        else:
            bytes_draft, d_flops = spec.external_draft_bytes, spec.external_draft_flops
        d_layers = model.draft.n_layers if (spec.use_internal_draft and model.draft) else 1
        t_draft = max(bytes_draft / hw.eff_bw, d_flops / hw.eff_flops) + t_overhead * d_layers / model.n_layers

    t_step = max(t_mem, t_compute) + t_overhead + t_ssd + t_draft

    # Engram rows on SSD: hashes are known from token ids before the forward pass, so lookups can be
    # issued asynchronously; only an IOPS shortfall becomes exposed time.
    if model.engram is not None and engram_on_ssd:
        reads = t_total * model.engram.layers * model.engram.lookups_per_token_per_layer * (1 - engram_cache_hit)
        t_step = max(t_step, reads / hw.ssd_random_iops)

    gen = 1.0 + (spec.accepted() if spec else 0.0)
    regime = "compute" if t_compute > t_mem else "memory"
    return DecodeResult(
        n_seqs=n_seqs,
        context=context,
        top_k=k,
        tokens_processed=t_total,
        tokens_generated_per_seq=gen,
        union_per_layer=union_res + union_miss,
        coverage=coverage,
        bytes_dense=bytes_dense,
        bytes_experts=bytes_experts,
        bytes_kv=bytes_kv,
        bytes_draft=bytes_draft,
        bytes_ssd=bytes_ssd,
        flops=flops,
        t_mem_ms=t_mem * 1e3,
        t_compute_ms=t_compute * 1e3,
        t_overhead_ms=t_overhead * 1e3,
        t_ssd_ms=t_ssd * 1e3,
        t_draft_ms=t_draft * 1e3,
        t_step_ms=t_step * 1e3,
        regime=regime,
        tok_s_per_seq=gen / t_step,
        tok_s_aggregate=n_seqs * gen / t_step,
    )


# ---- prefill ----------------------------------------------------------------------------------

def prefill_time_s(
    model: MoESpec,
    hw: HardwareSpec,
    prec: PrecisionProfile,
    context: int,
    *,
    top_k: int | None = None,
    resident_per_layer: int | None = None,
    chunk: int = 8192,
    engram_on_ssd: bool = False,
    engram_cache_hit: float = 0.0,
) -> dict:
    """Cold prefill of `context` tokens (no prefix cache). Compute-bound for long prompts."""
    k = model.top_k if top_k is None else top_k
    n_res = model.n_routed if resident_per_layer is None else resident_per_layer
    ts = np.linspace(0, context, 65)
    attn = float(np.trapezoid([model.attention.decode_flops(int(t)) for t in ts], ts))
    flops = context * 2 * model.active_params_per_token(k) + attn
    e_bytes = model.expert_params * prec.expert_bits_for(model) / 8
    n_chunks = max(1, int(np.ceil(context / chunk)))
    bytes_ = n_chunks * (_dense_bytes(model, prec) + model.n_layers * n_res * e_bytes)
    t = max(flops / hw.eff_flops, bytes_ / hw.eff_bw) + n_chunks * hw.step_overhead_ms / 1e3
    t_io = 0.0
    if model.engram is not None and engram_on_ssd:
        reads = context * model.engram.layers * model.engram.lookups_per_token_per_layer * (1 - engram_cache_hit)
        t_io = reads / hw.ssd_random_iops
    return {
        "context": context,
        "flops": flops,
        "attn_flops_fraction": attn / flops,
        "t_compute_s": flops / hw.eff_flops,
        "t_mem_s": bytes_ / hw.eff_bw,
        "t_engram_io_s": t_io,
        "t_total_s": max(t, t_io),
        "tok_s": context / max(t, t_io),
    }


# ---- memory -----------------------------------------------------------------------------------

def memory_plan(
    model: MoESpec,
    hw: HardwareSpec,
    prec: PrecisionProfile,
    *,
    resident_per_layer: int | None = None,
    engram_ram_gb: float | None = None,
    n_seqs: int = 1,
    context: int = 16384,
    kv_storage: str = "native",
    include_draft: bool = True,
    runtime_overhead_gb: float = 6.0,
) -> dict:
    """Fast-memory budget. engram_ram_gb=None keeps the full Engram tables resident; a number keeps
    only that many GB (hot-row cache) and puts the rest on SSD."""
    n_res = model.n_routed if resident_per_layer is None else resident_per_layer
    e_bytes = model.expert_params * prec.expert_bits_for(model) / 8
    parts: dict[str, float] = {}
    parts["routed_experts"] = model.n_layers * n_res * e_bytes
    for c in model.components:
        if c.droppable:
            continue
        parts[c.name] = parts.get(c.name, 0.0) + c.params * prec.bits_for(c) / 8
    if model.engram is not None:
        full = model.engram.table_bytes
        parts["engram_tables"] = full if engram_ram_gb is None else min(full, engram_ram_gb * 1e9)
    if include_draft and model.draft is not None:
        d = model.draft
        e_bits = prec.draft_expert_bits or d.expert_native_bits
        dn_bits = prec.draft_dense_bits or d.dense_native_bits
        parts["draft"] = (
            d.n_layers * d.n_routed * d.expert_params * e_bits / 8
            + d.n_layers * d.dense_params_per_layer * dn_bits / 8
            + d.extra_params * d.extra_native_bits / 8
        )
    att = model.attention
    parts["kv_cache"] = n_seqs * (context * att.kv_bytes_per_token(kv_storage) + att.kv_fixed_bytes(kv_storage))
    parts["runtime_overhead"] = runtime_overhead_gb * 1e9
    total = sum(parts.values())
    usable = hw.usable_memory_gb * 1e9
    non_expert = total - parts["routed_experts"]
    max_res = int(max(0.0, (usable - non_expert)) // (model.n_layers * e_bytes))
    return {
        "parts_gib": {k: v / GiB for k, v in parts.items()},
        "total_gib": total / GiB,
        "usable_gib": usable / GiB,
        "fits": total <= usable,
        "headroom_gib": (usable - total) / GiB,
        "max_resident_experts_per_layer": min(max_res, model.n_routed),
        "kv_bytes_per_token": att.kv_bytes_per_token(kv_storage),
    }
