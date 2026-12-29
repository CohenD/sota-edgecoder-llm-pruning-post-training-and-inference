# GLM MoE (GLM-4.7-Flash, `glm4_moe_lite`): architecture reference card

Scope: `zai-org/GLM-4.7-Flash`, the consumer-scale (30B-A3B) GLM MoE: MLA attention,
DeepSeek-V3-style sigmoid router with selection bias, 1 MTP layer. The newer, much larger
`zai-org/GLM-5.3-Flash` (`glm5_next`: KDA linear attention + DSA + mHC, 288 experts) is described
in `alternatives.md`.

Sources verified on 2026-12-16.

| Source | Pin |
|---|---|
| Checkpoint `zai-org/GLM-4.7-Flash` (license `mit`) | `7dd20894a642a0aa287e9827cb1a1f7f91386b67` |
| `config.json`, `model.safetensors.index.json`, `README.md` | same |
| HF API `?blobs=true` | same |
| transformers (`TF`) `src/transformers/models/glm4_moe_lite/modeling_glm4_moe_lite.py`, `configuration_glm4_moe_lite.py`; `src/transformers/integrations/latent_attention.py` | `c80967434387f78418780fc33d63c1873ab99c4a` |

Line numbers refer to `modeling_glm4_moe_lite.py` unless another file is named.

## Config

| Field | Value | Source |
|---|---|---|
| Layers | 47 (+1 MTP layer stored as `model.layers.47`) | `num_hidden_layers`, `num_nextn_predict_layers: 1` |
| Hidden | 2048 | |
| Attention | MLA: 20 heads, `q_lora_rank 768`, `kv_lora_rank 512`, `qk_nope 192`, `qk_rope 64`, `v_head_dim 256` | L205-262 |
| Dense vs MoE | layer 0 dense (intermediate 10240), layers 1-46 MoE | `mlp_layer_types` default `["dense"] + ["sparse"]*(L-1)` (`configuration_glm4_moe_lite.py:114-117`); L492 |
| Positional encoding | RoPE on the 64 rope dims, `rope_theta 1e6`, interleaved layout (`rope_interleave` default True, config L109), no scaling | L311-314 |
| Norm | RMSNorm `weight * x` (L402-416) | |
| Vocab | 154880, untied | |
| Max context | 202,752 | `max_position_embeddings` |
| Shipped dtype | BF16 weights, `e_score_correction_bias` F32 (HF API: 31,221,485,568 BF16 + 3,008 F32) | |

## MoE

| Property | Value | Code |
|---|---|---|
| Routed experts | 64 | `n_routed_experts` (mapped to `num_local_experts`, config L74) |
| Shared experts | 1 × 1536 (`moe_intermediate_size × n_shared_experts`), ungated, always added | L472-474, L482 |
| Top-k | 4 | L392 |
| Expert FFN | SwiGLU, intermediate 1536 | L431-433 |
| Router scoring | `sigmoid(logits)` in fp32 (weight held as fp32 param) | L366, L375-376 |
| Selection bias | `scores_for_choice = scores + e_score_correction_bias`; bias used **only for selection**, weights gathered from unbiased `scores` | L377, L392-393 |
| Grouped routing | code present (`n_group 1`, `topk_group 1` → no-op): group score = sum of top-2 per group | L378-391 |
| Top-k normalisation | yes (`norm_topk_prob: true`), `+1e-20` | L394-396 |
| Routed scaling factor | ×1.8 after normalisation | `routed_scaling_factor`; L397 |
| `topk_method` / `scoring_func` keys | `config.json` has `topk_method: noaux_tc` and no `scoring_func`; the TF code hard-codes sigmoid | L376 |

Interface: `gate(h) -> (router_logits, topk_weights, topk_indices)` (L398) and
`experts(h, top_k_index, top_k_weights)` (L435-440). This matches the transformers 5 contract.

## Parameter count (INFERRED)

H=2048, V=154880, E=64, k=4, I=1536.

- MLA layer = H·768 + 768 + 768·20·256 + H·576 + 512 + 512·20·448 + 20·256·H = 21,759,232.
- Expert = 3·H·I = 9,437,184. MoE layer = 64·expert + 64·H + 64 (bias) + 3·H·1536 (shared) = 613.5 M.
- Main model = 2·V·H + 47·(MLA+norms) + dense MLP (3·H·10240) + 46·MoE + norm = **29.943 B**.
- MTP layer 47 (MLA + MoE + `eh_proj [2H→H]` + its own `embed_tokens` and `shared_head.head`
  copies) = 1.278 B. Sum = 31.221 B, which equals the HF API count of 31,221,488,576 exactly.
- Model card: "30B-A3B" (README L27).
- Active per token (incl. `lm_head`) = **3.580 B**: dense 1.843 B, routed 46·4·9.437 M = 1.736 B.

## Bytes per token, batch 1 (INFERRED, BF16 = shipped)

Dense 3.69 GB. Routed 3.47 GB.

## KV cache (INFERRED)

transformers caches the **compressed latent**: `kv_nope [B,1,S,512]` and `k_rot [B,1,S,64]` go
into `cache.update` before expansion (L316-318), and `expand_kv` runs `kv_b_proj` at attention
time (L264-282, `latent_attention.py:137`). That gives 47 × (512+64) × 2 B = **54,144 B/token**
(BF16). An implementation that expands per-head K/V would store 47·20·(256+256)·2 = 962,560
B/token.

## MTP

1 layer (`model.layers.47.*`: `eh_proj`, `enorm`, `hnorm`, full MLA + MoE, `shared_head`).
transformers drops it: `_keys_to_ignore_on_load_unexpected = [r"model\.layers\.47.*"]` (L548).
The model card shows vLLM with `--speculative-config.method mtp` (README L132).

## Pruning notes

- Remove expert `e`: drop row `e` of `mlp.gate.weight [64, 2048]` **and** element `e` of
  `mlp.gate.e_score_correction_bias [64]`, plus the expert's `gate/up/down` tensors.
- Sigmoid scores are per-expert independent. Removing an expert does not change other experts'
  raw scores, but the post-selection normalisation (L394-396) redistributes the weight of whatever
  else is chosen. ×1.8 is applied after normalisation, so the total routed mass per token stays 1.8.
- If `n_group > 1` were used, E must stay divisible by `n_group` (reshape at L379, L388). Here
  `n_group = 1`.
- The shared expert (ungated) carries a fixed share. The MTP layer has its own router plus bias
  and 64 experts.

## Known pitfalls

- `model.safetensors.index.json` reports `"total_size": 31221488576`. That is the **parameter
  count**, not bytes. The 48 safetensors files total 62,444,175,504 bytes (HF API blob sizes),
  consistent with BF16 at 2 B/param.
