"""Model, precision and hardware specifications for the feasibility model (loaded from YAML)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

CONFIG_DIR = Path(__file__).resolve().parents[3] / "configs"


@dataclass(frozen=True)
class Component:
    """A non-routed weight group.

    per_token_read: fraction of the component's bytes read once per forward *step* (a batched step
    reads dense weights once regardless of how many tokens it processes). 1.0 for matmul weights,
    ~0 for embedding tables (one row per token).
    """

    name: str
    params: float
    native_bits: float
    per_token_read: float = 1.0
    droppable: bool = False  # can be removed for text-only coding use (e.g. vision tower)


@dataclass(frozen=True)
class EngramSpec:
    layers: int
    rows_per_layer: float
    row_bytes: int  # bytes fetched per lookup (row + its scale)
    lookups_per_token_per_layer: int
    proj_params: float  # wkv projection params (dense, counted separately as a Component too)

    @property
    def table_bytes(self) -> float:
        return self.layers * self.rows_per_layer * self.row_bytes


@dataclass(frozen=True)
class AttentionSpec:
    """Compressed/sparse attention (DeepSeek-V4.x style), generalizable to MLA/GQA via fields.

    kv_source_ratios: one entry per layer that *produces* a long-range KV stream; ratio r means
      one latent per r tokens. Consumer layers reuse a source's cache (cross-layer sharing).
    index_scorers: (ratio, max_positions) per indexer that scores the compressed cache each decode
      step; max_positions=None scores all L/ratio positions, an int caps it (candidate pre-filter).
    """

    n_attn_layers: int
    n_heads: int
    head_dim: int
    window: int
    topk_compressed: int
    kv_latent_dim: int
    index_heads: int
    index_dim: int
    kv_source_ratios: tuple[int, ...]
    index_owner_ratios: tuple[int, ...]
    index_scorers: tuple[tuple[int, int | None], ...]
    n_window_caches: int
    kv_bits_native: float = 4.5  # fp4 latent + e4m3 scale per 16
    index_bits_native: float = 4.25  # fp4 key + e8m0 scale per 32
    window_bits_native: float = 8.0

    def kv_bytes_per_token(self, storage: str = "native") -> float:
        lat_bits = self.kv_bits_native if storage == "native" else 16.0
        idx_bits = self.index_bits_native if storage == "native" else 16.0
        lat = sum(1.0 / r for r in self.kv_source_ratios) * self.kv_latent_dim * lat_bits / 8
        idx = sum(1.0 / r for r in self.index_owner_ratios) * self.index_dim * idx_bits / 8
        return lat + idx

    def kv_fixed_bytes(self, storage: str = "native") -> float:
        bits = self.window_bits_native if storage == "native" else 16.0
        return self.n_window_caches * self.window * self.kv_latent_dim * bits / 8

    def decode_read_bytes(self, context: int, storage: str = "native") -> float:
        """KV-side bytes read for one decode token at the given context length."""
        idx_bits = self.index_bits_native if storage == "native" else 16.0
        lat_bits = self.kv_bits_native if storage == "native" else 16.0
        win_bits = self.window_bits_native if storage == "native" else 16.0
        idx = 0.0
        for ratio, cap in self.index_scorers:
            n = context / ratio
            if cap is not None:
                n = min(n, cap)
            idx += n * self.index_dim * idx_bits / 8
        selected = min(self.topk_compressed, context)
        attn = self.n_attn_layers * (
            min(self.window, context) * self.kv_latent_dim * win_bits / 8
            + selected * self.kv_latent_dim * lat_bits / 8
        )
        return idx + attn

    def decode_flops(self, context: int) -> float:
        idx = 0.0
        for ratio, cap in self.index_scorers:
            n = context / ratio
            if cap is not None:
                n = min(n, cap)
            idx += 2.0 * n * self.index_heads * self.index_dim
        positions = min(self.window, context) + min(self.topk_compressed, context)
        attn = self.n_attn_layers * 4.0 * self.n_heads * self.head_dim * positions  # QK^T and AV
        return idx + attn


@dataclass(frozen=True)
class DraftSpec:
    """Speculative draft head that lives inside the checkpoint (e.g. DSpark / MTP)."""

    block_size: int
    n_layers: int
    n_routed: int
    top_k: int
    expert_params: float
    expert_native_bits: float
    dense_params_per_layer: float  # attention + shared expert + router + hc, read per draft step
    dense_native_bits: float
    extra_params: float  # projection / markov heads etc.
    extra_native_bits: float
    reuses_lm_head: bool = True


@dataclass(frozen=True)
class MoESpec:
    name: str
    repo: str
    revision: str
    n_layers: int
    n_routed: int
    top_k: int
    n_shared: int
    expert_params: float
    expert_native_bits: float
    components: tuple[Component, ...]
    attention: AttentionSpec
    engram: EngramSpec | None = None
    draft: DraftSpec | None = None
    notes: str = ""

    @property
    def expert_native_bytes(self) -> float:
        return self.expert_params * self.expert_native_bits / 8

    def active_params_per_token(self, top_k: int | None = None) -> float:
        k = self.top_k if top_k is None else top_k
        dense = sum(c.params * c.per_token_read for c in self.components)
        return dense + self.n_layers * k * self.expert_params

    def total_params(self) -> float:
        tot = sum(c.params for c in self.components) + self.n_layers * self.n_routed * self.expert_params
        if self.engram:
            tot += self.engram.layers * self.engram.rows_per_layer * 256  # table params (dim 256)
        return tot


@dataclass(frozen=True)
class PrecisionProfile:
    """Effective bits per parameter (including quantization scales) by weight group."""

    name: str
    expert_bits: float | None = None  # None => native
    component_bits: dict[str, float] = field(default_factory=dict)
    draft_expert_bits: float | None = None
    draft_dense_bits: float | None = None
    description: str = ""

    def bits_for(self, comp: Component) -> float:
        return self.component_bits.get(comp.name, self.component_bits.get("*", comp.native_bits))

    def expert_bits_for(self, model: MoESpec) -> float:
        return model.expert_native_bits if self.expert_bits is None else self.expert_bits


@dataclass(frozen=True)
class HardwareSpec:
    name: str
    memory_gb: float
    usable_memory_gb: float  # what a runtime can actually allocate to weights+KV (wired limit etc.)
    mem_bw_gbps: float  # peak memory bandwidth, GB/s
    bw_efficiency: float  # achievable fraction for MoE decode (calibrate!)
    peak_tflops_fp16: float
    compute_efficiency: float
    ssd_read_gbps: float
    ssd_random_iops: float
    ssd_latency_us: float
    step_overhead_ms: float  # fixed per forward-step overhead (dispatch/sync); calibrate!
    price_usd: float | None = None
    verified: bool = False
    sources: tuple[str, ...] = ()
    notes: str = ""

    @property
    def eff_bw(self) -> float:  # bytes/s
        return self.mem_bw_gbps * 1e9 * self.bw_efficiency

    @property
    def eff_flops(self) -> float:
        return self.peak_tflops_fp16 * 1e12 * self.compute_efficiency


# ---- YAML loading -----------------------------------------------------------------------------

def _resolve(path_or_name: str | Path, sub: str) -> Path:
    p = Path(path_or_name)
    if p.suffix in (".yaml", ".yml") and p.exists():
        return p
    return CONFIG_DIR / sub / f"{path_or_name}.yaml"


def load_hardware(name: str | Path) -> HardwareSpec:
    d = yaml.safe_load(_resolve(name, "hardware").read_text())
    d["sources"] = tuple(d.get("sources", ()))
    return HardwareSpec(**d)


def load_model(name: str | Path) -> tuple[MoESpec, dict[str, PrecisionProfile]]:
    d = yaml.safe_load(_resolve(name, "models").read_text())
    comps = tuple(Component(**c) for c in d.pop("components"))
    att = d.pop("attention")
    att["kv_source_ratios"] = tuple(att["kv_source_ratios"])
    att["index_owner_ratios"] = tuple(att["index_owner_ratios"])
    att["index_scorers"] = tuple((int(r), (None if c is None else int(c))) for r, c in att["index_scorers"])
    attention = AttentionSpec(**att)
    engram = EngramSpec(**d.pop("engram")) if d.get("engram") else None
    d.pop("engram", None)
    draft = DraftSpec(**d.pop("draft")) if d.get("draft") else None
    d.pop("draft", None)
    profiles = {
        p["name"]: PrecisionProfile(**{**p, "component_bits": p.get("component_bits", {})})
        for p in d.pop("precision_profiles", [])
    }
    model = MoESpec(components=comps, attention=attention, engram=engram, draft=draft, **d)
    return model, profiles
