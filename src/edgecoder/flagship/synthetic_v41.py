"""Tiny synthetic checkpoints with the DeepSeek-V4.1-Flash tensor layout, for runtime and converter tests.

Method code, no weights from any real model. The generated checkpoint reproduces, at toy sizes, the
tensor *names, dtypes and storage formats* of the pinned 1214 checkpoint (header inventory,
``docs/architecture/deepseek_v41_flash_1214.md``):

* FP8 E4M3 linears with one E8M0 scale per 32x32 block (``attn.*``, shared experts, indexer
  ``wq_b``, Engram ``wkv``, DSpark ``main_proj``);
* routed experts as packed MXFP4 (``I8`` [out, in/2]) with one E8M0 scale per 32 along K;
* Engram tables as E4M3 rows with one E8M0 scale per 32, plus BF16 ``q_weight`` / ``k_weight``;
* BF16 router ``gate.weight`` and F32 ``gate.bias`` / ``gate.bias_vl``;
* compressor / indexer tensors only on KV-source and index-source layers, as in 1214;
* DSpark stages ``mtp.0..S-1`` with their own expert id space, ``main_proj``, Markov and
  confidence heads.

The vocabulary must come from a real tokenizer directory (``tokenizer.json`` and
``tokenizer_config.json``) because converters check the pre-tokenizer and build the Engram token map
from it; ``vocab_size`` and ``engram_compressed_vocab_size`` are passed in by the caller.

Router modes (``router``):

* ``random``: distinct random gate rows and biases; exact score ties are practically impossible.
* ``tied``: experts come in groups of ``tie_group`` with *identical* gate rows and identical bias,
  so the k-th/k+1-th boundary of top-k falls inside a tie group on most tokens. This makes exact
  score+bias ties, which any router can hit, frequent enough to test a runtime's tie-breaking rule
  (``docs/methods/v41_expert_pruning_build.md`` §6).

Everything is deterministic in ``seed``.
"""

from __future__ import annotations

import json
import math
import shutil
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# ----------------------------------------------------------------------------- numeric encoders

_E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)


def _e4m3_table() -> np.ndarray:
    """Float value of every finite E4M3 (fn) byte; NaN bytes (0x7f, 0xff) map to nan."""
    out = np.empty(256, dtype=np.float32)
    for b in range(256):
        s = -1.0 if b & 0x80 else 1.0
        e = (b >> 3) & 0xF
        m = b & 0x7
        if e == 0xF and m == 0x7:
            out[b] = np.nan
        elif e == 0:
            out[b] = s * (m / 8.0) * 2.0 ** -6
        else:
            out[b] = s * (1.0 + m / 8.0) * 2.0 ** (e - 7)
    return out


E4M3_VALUES = _e4m3_table()
_E4M3_FINITE = np.nonzero(~np.isnan(E4M3_VALUES))[0].astype(np.uint8)


def encode_e4m3(x: np.ndarray) -> np.ndarray:
    """Round-to-nearest E4M3 bytes (saturating at +-448), by table lookup. Test data only."""
    vals = E4M3_VALUES[_E4M3_FINITE]
    order = np.argsort(vals)
    sv, sb = vals[order], _E4M3_FINITE[order]
    xc = np.clip(x.astype(np.float32), -448.0, 448.0).ravel()
    i = np.clip(np.searchsorted(sv, xc), 1, len(sv) - 1)
    pick = np.where(np.abs(sv[i - 1] - xc) <= np.abs(sv[i] - xc), i - 1, i)
    return sb[pick].reshape(x.shape)


def to_bf16_bytes(x: np.ndarray) -> bytes:
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)  # round to nearest even
    return r.tobytes()


# ----------------------------------------------------------------------------- safetensors writer


def write_safetensors(path: Path, tensors: list[tuple[str, str, list[int], bytes]],
                      metadata: dict | None = None) -> None:
    """Minimal writer: (name, dtype string, shape, raw little-endian bytes), in the given order."""
    h: dict = {"__metadata__": metadata or {"format": "pt"}}
    off = 0
    for name, dt, shape, raw in tensors:
        h[name] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + len(raw)]}
        off += len(raw)
    js = json.dumps(h, separators=(",", ":")).encode()
    js += b" " * ((8 - len(js) % 8) % 8)
    tmp = path.with_suffix(path.suffix + ".partial")
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(js)))
        f.write(js)
        for _, _, _, raw in tensors:
            f.write(raw)
    tmp.replace(path)


# ----------------------------------------------------------------------------- config


@dataclass
class TinyV41Config:
    vocab_size: int = 129280
    engram_compressed_vocab_size: int = 99092
    hidden: int = 64
    n_layers: int = 6
    n_heads: int = 2
    head_dim: int = 64
    rope_dim: int = 16
    q_lora: int = 32
    o_lora: int = 32
    o_groups: int = 2
    moe_inter: int = 64
    n_experts: int = 32
    top_k: int = 6
    idx_heads: int = 2
    idx_dim: int = 32
    idx_topk: int = 8
    sliding_window: int = 16
    hc_mult: int = 4
    compress_ratios: list[int] = field(default_factory=lambda: [0, 0, 2, 2, 1, 1])
    kv_source: list[int] = field(default_factory=lambda: [2, 4])
    index_source: list[int] = field(default_factory=lambda: [2, 4, 5])
    candidate_source: int = 4
    candidate_topk_blocks: int = 4
    candidate_block_size: int = 8
    engram_layers: list[int] = field(default_factory=lambda: [1, 3])
    engram_max_ngram: int = 3
    engram_heads: int = 2
    engram_head_dim: int = 32
    engram_vocab_base: int = 64
    n_mtp: int = 3
    dspark_targets: list[int] = field(default_factory=lambda: [3, 4, 5])
    dspark_experts: int = 8
    dspark_top_k: int = 3
    markov_rank: int = 16
    router: str = "random"        # random | tied
    tie_group: int = 4
    seed: int = 0


def _is_prime(n: int) -> bool:
    if n < 2 or n % 2 == 0:
        return n == 2
    return all(n % d for d in range(3, math.isqrt(n) + 1, 2))


def engram_table_rows(c: TinyV41Config) -> list[int]:
    """Rows per Engram layer = sum of the per-head bucket primes (EngramLayout.from_args)."""
    seen: set[int] = set()
    rows = []
    for _ in c.engram_layers:
        tot = 0
        for _ in range(c.engram_max_ngram - 1):
            cur = c.engram_vocab_base - 1
            for _ in range(c.engram_heads):
                cand = cur + 1
                while not _is_prime(cand) or cand in seen:
                    cand += 1
                cur = cand
                seen.add(cur)
                tot += cur
        rows.append(tot)
    return rows


def hf_config(c: TinyV41Config) -> dict:
    n_all = c.n_layers + c.n_mtp
    tc = {
        "model_type": "deepseek_v41_text", "vocab_size": c.vocab_size, "hidden_size": c.hidden,
        "moe_intermediate_size": c.moe_inter, "num_hidden_layers": c.n_layers,
        "num_attention_heads": c.n_heads, "num_key_value_heads": 1, "head_dim": c.head_dim,
        "qk_rope_head_dim": c.rope_dim, "q_lora_rank": c.q_lora, "o_lora_rank": c.o_lora,
        "o_groups": c.o_groups, "hidden_act": "silu", "swiglu_limit": 10.0, "rms_norm_eps": 1e-20,
        "attention_bias": False, "attention_dropout": 0.0, "initializer_range": 0.02, "use_cache": True,
        "tie_word_embeddings": False, "max_position_embeddings": 1048576, "rope_theta": 10000,
        "rope_scaling": {"rope_type": "yarn", "factor": 16, "beta_fast": 32, "beta_slow": 1,
                         "original_max_position_embeddings": 65536},
        "n_routed_experts": c.n_experts, "n_shared_experts": 1, "num_experts_per_tok": c.top_k,
        "scoring_func": "sqrtsoftplus", "topk_method": "noaux_tc", "norm_topk_prob": True,
        "routed_scaling_factor": 1.5, "sliding_window": c.sliding_window,
        "compress_ratios": list(c.compress_ratios) + [0] * c.n_mtp, "compress_rope_theta": 160000,
        "kv_source_layer_ids": c.kv_source, "index_source_layer_ids": c.index_source,
        "index_n_heads": c.idx_heads, "index_head_dim": c.idx_dim, "index_topk": c.idx_topk,
        "candidate_source_layer_id": c.candidate_source, "candidate_topk_blocks": c.candidate_topk_blocks,
        "candidate_block_size": c.candidate_block_size, "hc_mult": c.hc_mult, "hc_sinkhorn_iters": 20,
        "hc_eps": 1e-6, "engram_layer_ids": c.engram_layers, "engram_num_embeddings": engram_table_rows(c),
        "engram_max_ngram_size": c.engram_max_ngram, "engram_vocab_size": c.engram_vocab_base,
        "engram_n_heads": c.engram_heads, "engram_head_dim": c.engram_head_dim, "engram_pad_token_id": 2,
        "engram_compressed_vocab_size": c.engram_compressed_vocab_size, "num_nextn_predict_layers": c.n_mtp,
        "dspark_block_size": 5, "dspark_noise_token_id": 128799, "dspark_target_layer_ids": c.dspark_targets,
        "dspark_markov_rank": c.markov_rank, "dspark_n_routed_experts": c.dspark_experts,
        "dspark_num_experts_per_tok": c.dspark_top_k,
    }
    assert len(tc["compress_ratios"]) == n_all
    return {
        "architectures": ["DeepseekV41ForCausalLM"], "model_type": "deepseek_v41", "dtype": "bfloat16",
        "bos_token_id": 0, "eos_token_id": 1, "pad_token_id": 2,
        "quantization_config": {"quant_method": "fp8", "activation_scheme": "dynamic",
                                "weight_block_size": [32, 32], "scale_fmt": "ue8m0", "expert_dtype": "fp4"},
        "text_config": tc,
    }


# ----------------------------------------------------------------------------- tensors


class _Gen:
    def __init__(self, seed: int):
        self.rng = np.random.default_rng(seed)
        self.out: list[tuple[str, str, list[int], bytes]] = []

    def add(self, name, dt, shape, raw):
        self.out.append((name, dt, list(shape), raw))

    def fp8_linear(self, name: str, out_f: int, in_f: int, std: float | None = None):
        """FP8 E4M3 weight with one E8M0 scale per 32x32 block; dequantised std ~ 1/sqrt(in_f)."""
        std = std if std is not None else 1.0 / math.sqrt(in_f)
        # mantissa values ~N(0, 8^2) clipped to the E4M3 range, block scale 2^e with 2^e * 8 ~ std
        e = round(math.log2(std / 8.0))
        q = encode_e4m3(self.rng.normal(0.0, 8.0, size=(out_f, in_f)))
        so, si = -(-out_f // 32), -(-in_f // 32)
        sc = np.full((so, si), 127 + e, dtype=np.int64) + self.rng.integers(-1, 2, size=(so, si))
        self.add(f"{name}.weight", "F8_E4M3", (out_f, in_f), q.tobytes())
        self.add(f"{name}.scale", "F8_E8M0", (so, si), sc.astype(np.uint8).tobytes())

    def mxfp4_expert(self, name: str, out_f: int, in_f: int):
        """Packed E2M1 nibbles (low nibble = even element) and one E8M0 scale per 32 along K."""
        nib = self.rng.integers(0, 16, size=(out_f, in_f), dtype=np.uint8)
        packed = (nib[:, 0::2] | (nib[:, 1::2] << 4)).astype(np.uint8)
        e = round(math.log2(1.0 / math.sqrt(in_f) / 3.0))
        sc = np.full((out_f, in_f // 32), 127 + e, dtype=np.int64) + self.rng.integers(-1, 2, size=(out_f, in_f // 32))
        self.add(f"{name}.weight", "I8", (out_f, in_f // 2), packed.tobytes())
        self.add(f"{name}.scale", "F8_E8M0", (out_f, in_f // 32), sc.astype(np.uint8).tobytes())

    def bf16(self, name: str, shape, std: float = 0.02, mean: float = 0.0):
        self.add(name, "BF16", shape, to_bf16_bytes(self.rng.normal(mean, std, size=shape)))

    def f32(self, name: str, arr: np.ndarray):
        self.add(name, "F32", arr.shape, np.ascontiguousarray(arr, dtype=np.float32).tobytes())


def _router(g: _Gen, pre: str, n_exp: int, hidden: int, c: TinyV41Config):
    if c.router == "tied":
        n_grp = -(-n_exp // c.tie_group)
        rows = g.rng.normal(0.0, 1.0 / math.sqrt(hidden), size=(n_grp, hidden))
        bias_g = np.round(g.rng.normal(0.0, 0.05, size=n_grp), 2)
        w = np.repeat(rows, c.tie_group, axis=0)[:n_exp]
        b = np.repeat(bias_g, c.tie_group)[:n_exp]
    else:
        w = g.rng.normal(0.0, 1.0 / math.sqrt(hidden), size=(n_exp, hidden))
        b = g.rng.normal(0.0, 0.05, size=n_exp)
    g.add(f"{pre}.ffn.gate.weight", "BF16", (n_exp, hidden), to_bf16_bytes(w))
    g.f32(f"{pre}.ffn.gate.bias", b.astype(np.float32))
    g.f32(f"{pre}.ffn.gate.bias_vl", (b + 0.01).astype(np.float32))


def _block(g: _Gen, pre: str, c: TinyV41Config, il: int | None, n_exp: int):
    H, hc = c.hidden, c.hc_mult
    mix = (2 + hc) * hc
    g.f32(f"{pre}.attn.attn_sink", g.rng.normal(0.0, 0.5, size=c.n_heads))
    g.bf16(f"{pre}.attn.kv_norm.weight", (c.head_dim,), 0.05, 1.0)
    g.bf16(f"{pre}.attn.q_norm.weight", (c.q_lora,), 0.05, 1.0)
    g.fp8_linear(f"{pre}.attn.wkv", c.head_dim, H)
    g.fp8_linear(f"{pre}.attn.wo_a", c.o_groups * c.o_lora, c.n_heads * c.head_dim // c.o_groups)
    g.fp8_linear(f"{pre}.attn.wo_b", H, c.o_groups * c.o_lora)
    g.fp8_linear(f"{pre}.attn.wq_a", c.q_lora, H)
    g.fp8_linear(f"{pre}.attn.wq_b", c.n_heads * c.head_dim, c.q_lora)
    if il is not None and il in c.kv_source:
        g.bf16(f"{pre}.attn.compressor.norm.weight", (c.head_dim,), 0.05, 1.0)
        if c.compress_ratios[il] > 1:
            g.bf16(f"{pre}.attn.compressor.wgate.weight", (c.head_dim, H), 1.0 / math.sqrt(H))
        g.bf16(f"{pre}.attn.compressor.wkv.weight", (c.head_dim, H), 1.0 / math.sqrt(H))
        g.bf16(f"{pre}.attn.indexer.k_norm.weight", (c.idx_dim,), 0.05, 1.0)
        g.bf16(f"{pre}.attn.indexer.wk.weight", (c.idx_dim, c.head_dim), 1.0 / math.sqrt(c.head_dim))
    if il is not None and il in c.index_source:
        g.bf16(f"{pre}.attn.indexer.weights_proj.weight", (c.idx_heads, H), 1.0 / math.sqrt(H))
        g.fp8_linear(f"{pre}.attn.indexer.wq_b", c.idx_heads * c.idx_dim, c.q_lora)
    g.bf16(f"{pre}.attn_norm.weight", (H,), 0.05, 1.0)
    if il is not None and il in c.engram_layers:
        k = c.engram_layers.index(il)
        rows = engram_table_rows(c)[k]
        D = c.engram_head_dim
        q = encode_e4m3(g.rng.normal(0.0, 8.0, size=(rows, D)))
        sc = np.full((rows, D // 32), 127 - 5, dtype=np.uint8)
        g.add(f"{pre}.engram.embed.weight", "F8_E4M3", (rows, D), q.tobytes())
        g.add(f"{pre}.engram.embed.scale", "F8_E8M0", (rows, D // 32), sc.tobytes())
        g.bf16(f"{pre}.engram.k_weight", (hc, H), 0.1)
        g.bf16(f"{pre}.engram.q_weight", (hc, H), 0.1)
        n_cols = (c.engram_max_ngram - 1) * c.engram_heads
        g.fp8_linear(f"{pre}.engram.wkv", (hc + 1) * H, n_cols * D)
    _router(g, pre, n_exp, H, c)
    for e in range(n_exp):
        g.mxfp4_expert(f"{pre}.ffn.experts.{e}.w1", c.moe_inter, H)
        g.mxfp4_expert(f"{pre}.ffn.experts.{e}.w2", H, c.moe_inter)
        g.mxfp4_expert(f"{pre}.ffn.experts.{e}.w3", c.moe_inter, H)
    g.fp8_linear(f"{pre}.ffn.shared_experts.w1", c.moe_inter, H)
    g.fp8_linear(f"{pre}.ffn.shared_experts.w2", H, c.moe_inter)
    g.fp8_linear(f"{pre}.ffn.shared_experts.w3", c.moe_inter, H)
    g.bf16(f"{pre}.ffn_norm.weight", (H,), 0.05, 1.0)
    for part in ("attn", "ffn"):
        g.f32(f"{pre}.hc_{part}_base", g.rng.normal(0.0, 0.1, size=mix))
        g.f32(f"{pre}.hc_{part}_fn", g.rng.normal(0.0, 0.02, size=(mix, hc * H)))
        g.f32(f"{pre}.hc_{part}_scale", np.abs(g.rng.normal(0.5, 0.1, size=3)))


def build_tiny_v41(out_dir: str | Path, tokenizer_dir: str | Path | None, cfg: TinyV41Config | None = None,
                   n_shards: int = 2) -> Path:
    """Write config.json, tokenizer files, index and ``n_shards`` safetensors shards to ``out_dir``.

    ``tokenizer_dir=None`` skips the tokenizer (enough for builder-level tests; converters need it)."""
    c = cfg or TinyV41Config()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    g = _Gen(c.seed)
    g.bf16("embed.weight", (c.vocab_size, c.hidden), 1.0)
    for il in range(c.n_layers):
        _block(g, f"layers.{il}", c, il, c.n_experts)
    for s in range(c.n_mtp):
        pre = f"mtp.{s}"
        _block(g, pre, c, None, c.dspark_experts)
        if s == 0:
            g.bf16(f"{pre}.main_norm.weight", (c.hidden,), 0.05, 1.0)
            g.fp8_linear(f"{pre}.main_proj", c.hidden, c.hidden * len(c.dspark_targets))
        if s == c.n_mtp - 1:
            g.bf16(f"{pre}.confidence_head.proj.weight", (1, c.hidden + c.markov_rank), 0.05)
            g.bf16(f"{pre}.markov_head.embed.weight", (c.vocab_size, c.markov_rank), 0.05)
            g.bf16(f"{pre}.markov_head.head.weight", (c.vocab_size, c.markov_rank), 0.05)
            g.bf16(f"{pre}.norm.weight", (c.hidden,), 0.05, 1.0)
    g.bf16("norm.weight", (c.hidden,), 0.05, 1.0)
    g.bf16("head.weight", (c.vocab_size, c.hidden), 1.0 / math.sqrt(c.hidden))

    # split into shards in order, roughly equal bytes (the real checkpoint interleaves layers too)
    total = sum(len(t[3]) for t in g.out)
    shards: list[list] = [[] for _ in range(n_shards)]
    acc = 0
    for t in g.out:
        k = min(n_shards - 1, acc * n_shards // max(1, total))
        shards[k].append(t)
        acc += len(t[3])
    weight_map = {}
    for i, ts in enumerate(shards):
        fname = f"model-{i + 1:05d}-of-{n_shards:05d}.safetensors"
        write_safetensors(out / fname, ts)
        weight_map.update({t[0]: fname for t in ts})
    (out / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": total}, "weight_map": weight_map}, indent=1))
    (out / "config.json").write_text(json.dumps(hf_config(c), indent=2))
    if tokenizer_dir is not None:
        for f in ("tokenizer.json", "tokenizer_config.json"):
            shutil.copyfile(Path(tokenizer_dir) / f, out / f)
    return out


def write_keep_file(path: str | Path, keep: dict[int, list[int]], mtp: dict[int, list[int]] | None = None) -> Path:
    """Keep file in the builder's JSON format: {"layers": {"L": [ids]}, "mtp": {...}}."""
    p = Path(path)
    d: dict = {"layers": {str(k): sorted(v) for k, v in keep.items()}}
    if mtp:
        d["mtp"] = {str(k): sorted(v) for k, v in mtp.items()}
    p.write_text(json.dumps(d))
    return p


def mask_router_bias(src_dir: str | Path, out_dir: str | Path, keep: dict[int, list[int]]) -> Path:
    """The *masked* control: a full copy whose removed experts get gate.bias = -inf (never selected).

    Only ``layers.L.ffn.gate.bias`` changes; every other byte is copied. This is the llama.cpp-level
    equivalent of the masking path used in the builder's equivalence runs."""
    src, out = Path(src_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.suffix != ".safetensors":
            if f.is_file():
                shutil.copyfile(f, out / f.name)
            continue
        raw = f.read_bytes()
        (n,) = struct.unpack("<Q", raw[:8])
        h = json.loads(raw[8:8 + n])
        buf = bytearray(raw)
        for name, meta in h.items():
            if name == "__metadata__" or not name.endswith(".ffn.gate.bias") or not name.startswith("layers."):
                continue
            il = int(name.split(".")[1])
            if il not in keep:
                continue
            s, e = meta["data_offsets"]
            b = np.frombuffer(bytes(buf[8 + n + s:8 + n + e]), dtype=np.float32).copy()
            removed = np.setdiff1d(np.arange(b.size), np.asarray(keep[il]))
            b[removed] = -np.inf
            buf[8 + n + s:8 + n + e] = b.tobytes()
        (out / f.name).write_bytes(bytes(buf))
    return out
