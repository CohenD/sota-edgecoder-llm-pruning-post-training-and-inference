# Qwen3-Next (Qwen3-Coder-Next): architecture reference card

Scope: `Qwen/Qwen3-Coder-Next`, an 80B-A3B coding model on the `qwen3_next` architecture:
hybrid Gated DeltaNet + gated full attention, 512-expert MoE with a shared expert. This is the
coding-specialised hybrid-linear-attention Qwen. For the newer general Qwen4 MoE see `qwen4-moe.md`.

Sources verified on 2026-12-16.

| Source | Pin |
|---|---|
| Checkpoint `Qwen/Qwen3-Coder-Next` (license `apache-2.0`) | `a7fbcb5c0e12d62a448eaa0e260346bf5dcc0feb` |
| `config.json`, `model.safetensors.index.json`, `README.md` at that revision | same |
| HF API `?blobs=true` `safetensors.parameters` | same |
| transformers (`TF`) `src/transformers/models/qwen3_next/modeling_qwen3_next.py`, `configuration_qwen3_next.py`, `src/transformers/conversion_mapping.py` | `c80967434387f78418780fc33d63c1873ab99c4a` |

Line numbers refer to `modeling_qwen3_next.py` at TF `c809674` unless another file is named.

## Config

| Field | Value | Source |
|---|---|---|
| Layers | 48 | `num_hidden_layers` |
| Hidden | 2048 | `hidden_size` |
| Layer pattern | `linear_attention` unless `(i+1) % 4 == 0` → 36 GDN + 12 full attention | `full_attention_interval: 4`; `configuration_qwen3_next.py:126-131` |
| Gated DeltaNet | 16 QK heads × 128, 32 V heads × 128, conv kernel 4; `beta = sigmoid(b)`, `g = −exp(A_log)·softplus(a + dt_bias)`, L2-normalised q,k | L663-687, L770-783 |
| Full attention | 16 Q heads, 2 KV heads, head_dim 256, per-head QK RMSNorm, sigmoid output gate from a doubled `q_proj` | L241-256, L270-273, L301 |
| Positional encoding | RoPE, `rope_theta 5e6`, `partial_rotary_factor 0.25` (64 of 256 dims) | config; L107-109 |
| Norm | RMSNorm with `(1 + weight)` (L139); gated RMSNorm on GDN output (L686) | |
| Vocab | 151936, untied | `vocab_size`, `tie_word_embeddings: false` |
| Max context | 262,144 | `max_position_embeddings`; README L44 |
| Shipped dtype | BF16 (HF API: 79,674,391,296 BF16) | |

## MoE

| Property | Value | Code |
|---|---|---|
| Routed experts | 512, all 48 layers MoE (`decoder_sparse_step 1`, `mlp_only_layers []`) | L972-977 |
| Shared experts | 1 × intermediate 512, gated by `sigmoid(Linear(H→1))` | L943-944, L953 |
| Top-k | 10 | `num_experts_per_tok`; L930 |
| Expert FFN | SwiGLU, intermediate 512 | L886-888, L908-910 |
| Router scoring | softmax over 512 logits (fp32) | L928-929 |
| Bias / aux-free balancing | none | L924 |
| Grouped routing | none | |
| Top-k normalisation | yes (`norm_topk_prob: true`) | L931-932 |
| Routed scaling | none | |

Interface: `gate(h) -> (router_logits, router_scores, router_indices)` (L935) and
`experts(h, top_k_index, top_k_weights)` (L890-895). This matches the transformers 5 contract.

Checkpoint layout: per-expert tensors `model.layers.N.mlp.experts.M.{gate,up,down}_proj.weight`
(24,576 of each across 48 layers). transformers merges them at load into 3-D `gate_up_proj`
(`[gate; up]` concatenated on dim 1) and `down_proj` through the `qwen2_moe` converter
(`conversion_mapping.py:1550-1564`; alias `"qwen3_next": "qwen2_moe"` at L73 of that file).

## Parameter count (INFERRED)

H=2048, V=151936, E=512, k=10, I=512.

- Expert = 3·H·I = 3,145,728. Routed experts total = 48·512·3,145,728 = 77.31 B.
- MoE layer = 512·expert + 512·H + 3·H·512 + H.
- GDN layer = 33,718,464 (same projection shapes as Qwen4: H·8192 + H·4096 + 2·H·32 + conv + 4096·H).
- Attention layer = H·8192 + 2·H·512 + 4096·H + norms.
- Total = **79.674 B**. This equals the HF API count of 79,674,391,296 exactly. Excluding embedding
  and `lm_head`: 79.05 B. The model card says "80B in total", "Non-Embedding: 79B" (README L27-28).
- Active per token (incl. `lm_head`, excl. embedding table) = **3.564 B**: dense 2.054 B, routed
  48·10·3.146 M = 1.510 B. The model card says "3B activated" (L27).

## Bytes per token, batch 1 (INFERRED, BF16 = shipped)

| Part | BF16 bytes |
|---|---|
| Dense (GDN, attention, shared experts, routers, `lm_head`) | 4.11 GB |
| Routed (10 × 48 experts) | 3.02 GB |

## KV and recurrent state (INFERRED)

- Full-attention KV: 12 layers × 2 × 2 heads × 256 × 2 B = **24,576 B/token** (BF16). K and V
  are cached in full (L283).
- GDN state per sequence: 36 × 32 × 128 × 128 = 18.9 M elements. Conv state: 36 × 8192 × 3.

## MTP / draft heads

None shipped. The index has no `mtp.*` tensors, and transformers would ignore them anyway
(`_keys_to_ignore_on_load_unexpected = [r"^mtp.*"]`, L1036).

## Pruning notes

- Remove expert `e`: drop row `e` of `mlp.gate.weight [512, 2048]` and the files
  `mlp.experts.e.*` (checkpoint), or slice dim 0 of the fused params (runtime).
- Softmax plus top-k renormalisation (L929-932): removing a row is exactly equivalent to a −inf
  logit. There is nothing else to renormalise.
- The shared expert has its own sigmoid gate and is unaffected.
- With top-10 of 512, per-token routed bytes (3.0 GB) are smaller than dense bytes (4.1 GB).
  Expert pruning saves capacity (memory) more than per-token bandwidth (INFERRED from the
  table above).
