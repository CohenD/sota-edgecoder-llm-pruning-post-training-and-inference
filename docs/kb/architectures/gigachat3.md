# GigaChat 3.1 Lightning (GigaChat3.1-10B-A1.8B-bf16): architecture reference card

Scope: `ai-sage/GigaChat3.1-10B-A1.8B-bf16`, the repository's CPU proxy model. It is a
`deepseek_v3` architecture (MLA without query LoRA, sigmoid router with selection bias, 1 MTP
layer) at 10B-A1.8B. Larger siblings on the Hub (`GigaChat3.5-432B-A28B`, `GigaChat4-37B-A4B`,
`GigaChat4-708B-A41B`) are not pinned here.

Sources verified on 2026-12-16.

| Source | Pin |
|---|---|
| Checkpoint `ai-sage/GigaChat3.1-10B-A1.8B-bf16` (license `mit`) | `189fff27a1dee68473960c3d5bca53e0e07a3191` |
| `config.json`, `model.safetensors.index.json`, `README.md`; HF API `?blobs=true` | same |
| transformers (`TF`) `src/transformers/models/deepseek_v3/modeling_deepseek_v3.py`, `configuration_deepseek_v3.py` | `c80967434387f78418780fc33d63c1873ab99c4a` |

Line numbers refer to `modeling_deepseek_v3.py` unless another file is named.

## Config

| Field | Value | Source |
|---|---|---|
| Layers | 26 (+ MTP layer stored as `model.layers.26`) | `num_hidden_layers`, `num_nextn_predict_layers: 1` |
| Dense vs MoE | layer 0 dense (intermediate 8960), layers 1-25 MoE | `first_k_dense_replace 1`; L480-483 |
| Hidden | 1536 | |
| Attention | MLA, 32 heads, **`q_lora_rank: null` → plain `q_proj` (H → 32·192)**, `kv_lora_rank 512`, `qk_nope 128`, `qk_rope 64`, `v_head_dim 192` | L356-360, L373-383 |
| Positional encoding | RoPE on 64 dims, `rope_theta 1e5`, YaRN `factor 64`, `original_max_position_embeddings 4096`, `mscale 1`, `mscale_all_dim 1`. `rope_interleave` is absent from `config.json`, so the TF default `True` applies (`configuration_deepseek_v3.py:115`; L440-443) | |
| Norm | RMSNorm `weight * x` (L52) | |
| Vocab | 128256, untied | |
| Max context | 262,144 | |
| Shipped dtype | BF16. An FP8 variant is a separate repo (README L23) | |

## MoE

| Property | Value | Code |
|---|---|---|
| Routed experts | 64, SwiGLU, intermediate 1280 | |
| Shared experts | 1 × 1280, ungated | L211-213, L221 |
| Top-k | 4 | L152 |
| Scoring | sigmoid of fp32 logits | L135-136 |
| Selection bias | `e_score_correction_bias`, selection only | L137, L152-153 |
| Grouped routing | `n_group 1`, `topk_group 1` (no-op) | L138-151 |
| Top-k normalisation | yes | L154-156 |
| Routed scaling | **1.0** (`routed_scaling_factor: 1`) | L157 |

Interface: `gate(h) -> (router_logits, topk_weights, topk_indices)` (L158) and `experts(h, idx, w)`.
This matches the transformers 5 contract.

## Parameter count (INFERRED)

H=1536, V=128256, E=64, k=4, I=1280.

- MLA layer = H·32·192 + H·576 + 512 + 512·32·320 + 32·192·H = 25,002,496.
- Expert = 3·H·I = 5,898,240. MoE layer = 64·expert + 64·H + 64 + 3·H·1280.
- Main model = **10.673 B**. MTP layer (MLA + MoE + `eh_proj` + its own `embed_tokens` and
  `shared_head.head`) = 0.807 B. Sum = 11.480 B, which equals the HF API count of 11,479,750,784
  exactly.
- Active (incl. `lm_head`) = 1.628 B. Including the embedding table: 1.825 B. The model card says
  "10B total parameters with 1.8B active parameters" (README L21, L33). Routed active =
  25·4·5.90 M = 0.590 B. Dense = 1.038 B.

## Bytes per token, batch 1 (INFERRED, BF16 = shipped)

Dense 2.08 GB. Routed 1.18 GB.

## KV cache (INFERRED)

transformers caches the MLA latent (L445-447): 26 × (512 + 64) × 2 B = **29,952 B/token**. The
expanded-equivalent (per-head K 192 + V 192) would be 638,976 B/token.

## MTP

`model.layers.26.*`: `eh_proj`, `enorm`, `hnorm`, MLA, MoE, `shared_head.{norm,head}`, and an
`embed_tokens` copy. The model card says the MTP heads were trained during DPO and reports MTP
speed-ups (README L39-41, L73, L93). **transformers' ignore pattern is hard-coded to DeepSeek-V3's
layer index**: `_keys_to_ignore_on_load_unexpected = [r"model\.layers\.61.*"]` (L539). For
this 26-layer model the layer-26 keys are reported as unexpected rather than silently ignored.
They are not loaded either way.

## Pruning notes

- Remove expert `e`: row `e` of `mlp.gate.weight [64, 1536]`, element `e` of
  `mlp.gate.e_score_correction_bias [64]`, and the expert's three projections. The MTP layer has
  its own 64-expert MoE and bias.
- Because the routed scaling is 1.0, the routed outputs sum with weight exactly 1 after
  normalisation (L154-157). The shared expert adds on top, ungated.
- The router math is shared with Kimi K2 (`kimi-k2.md`) and GLM-4.7-Flash (`glm4-moe-lite.md`,
  same algorithm, different module). Routing results from this proxy transfer only as far as those
  semantics match: sigmoid scores, selection-only bias, normalisation, then a scalar scale.
