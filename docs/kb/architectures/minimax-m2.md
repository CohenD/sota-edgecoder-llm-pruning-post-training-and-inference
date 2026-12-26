# MiniMax M2 family (MiniMax-M2.7): architecture reference card

Scope: `MiniMaxAI/MiniMax-M2.7` (`minimax_m2`). It has 62 full-attention GQA layers, a
256-expert sigmoid-routed MoE with selection bias and no shared expert, and FP8 weights. The newer
`MiniMaxAI/MiniMax-M3.1-Flash` (`minimax_m3_vl`, `MiniMaxM3SparseForConditionalGeneration`) is
supported by transformers at the pinned commit (`models/minimax_m3_vl/`,
`auto/modeling_auto.py:1297`). It was not inspected and is not carded.

Sources verified on 2026-12-16.

| Source | Pin |
|---|---|
| Checkpoint `MiniMaxAI/MiniMax-M2.7` (license `other`, link `github.com/MiniMax-AI/MiniMax-M2.7/blob/main/LICENSE`) | `0a6536713b0b03f3be97494e5cf8d22f668a3164` |
| `config.json`, `model.safetensors.index.json`, `README.md` | same |
| HF API `?blobs=true` | same |
| transformers (`TF`) `src/transformers/models/minimax_m2/modeling_minimax_m2.py`, `configuration_minimax_m2.py` | `c80967434387f78418780fc33d63c1873ab99c4a` |

Line numbers refer to `modeling_minimax_m2.py`.

## Config

| Field | Value | Source |
|---|---|---|
| Layers | 62, all full attention (`attn_type_list` all 1), all MoE | config |
| Hidden | 3072 | |
| Attention | GQA 48 Q / 8 KV, head_dim 128. QK-norm is **per layer across the full projection width** (`q_norm` over 48·128, `k_norm` over 8·128; `qk_norm_type: per_layer`) | L292-293, L307-308 |
| Positional encoding | partial RoPE: `rotary_dim 64` of 128, converted to `partial_rotary_factor = rotary_dim/head_dim` (`configuration_minimax_m2.py:96-99`), `rope_theta 5e6`; rotary applied to the first 64 dims (L255-257) | |
| Norm | RMSNorm `weight * x` (L142) | |
| Vocab | 200064, untied | |
| Max context | 204,800 | |
| Shipped dtype | FP8 E4M3, block 128×128 with `weight_scale_inv` for experts and attention projections. Router `gate`, `e_score_correction_bias` and `lm_head` are not converted (`quantization_config.modules_to_not_convert`) | |

## MoE

| Property | Value | Code |
|---|---|---|
| Routed experts | 256, intermediate 1536 (`intermediate_size`) | L73-77 |
| Shared experts | none (`shared_intermediate_size: 0`) | L107-124 |
| Top-k | 8 | L60 |
| Scoring | `sigmoid(logits.float())` | L56-58 |
| Selection bias | `e_score_correction_bias` (a buffer on the MoE block, passed into the router) is added for selection only, and weights are gathered from unbiased sigmoid scores | L59-61, L114, L121 |
| Grouped routing | none | |
| Top-k normalisation | always (not configurable) | L62 |
| Routed scaling | none | |
| Training jitter | `router_jitter_noise` multiplicative input jitter in training only | L118-119 |

Interface: `gate(h, e_score_correction_bias) -> (router_logits, router_scores, top_k_index)`
(L54, L64). The extra bias argument departs from the plain `gate(h)` signature. `experts(h,
top_k_index, top_k_weights)` matches (L80-85).

## Parameter count (INFERRED)

H=3072, V=200064, E=256, k=8, I=1536.

- Attention layer = H·6144 + 2·H·1024 + 6144·H + 6144 + 1024 = 44,047,360. Expert = 3·H·I = 14,155,776.
- Total = 2·V·H + 62·(attn + 256·expert + 256·H + 256 + 2H) + H = **228.690 B**. The HF API total
  of 228,689,764,864 matches exactly.
- Active (incl. `lm_head`) = **10.416 B**: dense 3.395 B, routed 62·8·14.16 M = 7.021 B. The M2.7
  model card does not state parameter counts.

## Bytes per token, batch 1 (INFERRED)

FP8 with an fp32 scale per 128×128 block is 1 + 4/16384 bytes per weight.

| Part | Shipped | BF16 |
|---|---|---|
| Routed | 7.02 GB | 14.04 GB |
| Dense (FP8 attention; BF16 embeddings, `lm_head`, router) | 4.06 GB | 6.79 GB |

## KV cache (INFERRED)

62 × 2 × 8 × 128 × 2 B = **253,952 B/token** (BF16). Every layer is full attention, so this is the
largest per-token KV among the consumer-relevant cards here.

## MTP

The config says `use_mtp: true`, `num_mtp_modules: 3`, `mtp_transformer_layers: 1`. **No MTP
tensors are in the checkpoint index** (only `model.layers.*`, `model.embed_tokens`, `model.norm`,
`lm_head`).

## Pruning notes

- Remove expert `e`: row `e` of `block_sparse_moe.gate.weight [256, 3072]`, element `e` of
  `block_sparse_moe.e_score_correction_bias`, and `experts.e.w{1,2,3}.weight` plus their
  `weight_scale_inv` (checkpoint names use `w1/w2/w3`; TF merges them through the `mixtral`
  converter alias, `conversion_mapping.py:52`).
- Sigmoid scoring with mandatory normalisation (L62). There is no shared expert to absorb lost
  mass. After removal the remaining selected experts always sum to 1.
- No shared expert means every token's FFN output is entirely routed. That is a different
  regime from the shared-expert families when pruning aggressively (structural observation, not a
  measured result).
