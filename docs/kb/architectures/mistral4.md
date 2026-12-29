# Mistral MoE (Mistral-Small-4-119B-2603, `mistral4`; Mixtral for contrast): architecture reference card

Scope: the text decoder of `mistralai/Mistral-Small-4-119B-2603` (`mistral3` wrapper, text
`mistral4`). It has MLA attention and a 128-expert MoE with a shared expert and a **softmax**
router. A short Mixtral-8x7B router section follows for contrast. `mistralai/Mistral-Large-4-1T-A52B`
also exists on the Hub but is not pinned here.

Sources verified on 2026-12-16.

| Source | Pin |
|---|---|
| Checkpoint `mistralai/Mistral-Small-4-119B-2603` (license `apache-2.0`) | `7ecb947bde3885a67436a956c76681660eb32456` |
| `config.json`, `model.safetensors.index.json`, `README.md`; HF API `?blobs=true` | same |
| Checkpoint `mistralai/Mixtral-8x7B-Instruct-v0.1` (`apache-2.0`), `config.json` | `602298b38fe326f77cfaa480a57cd0494aaf3bfb` |
| transformers (`TF`) `src/transformers/models/mistral4/modeling_mistral4.py`, `configuration_mistral4.py`, `models/mixtral/modeling_mixtral.py` | `c80967434387f78418780fc33d63c1873ab99c4a` |

Line numbers refer to `modeling_mistral4.py` unless another file is named.

## Config (text_config)

| Field | Value | Source |
|---|---|---|
| Layers | 36, all MoE (`first_k_dense_replace 0`) | L501; `configuration_mistral4.py:90` |
| Hidden | 4096 | |
| Attention | MLA, 32 heads, `q_lora_rank 1024`, `kv_lora_rank 256`, `qk_nope 64`, `qk_rope 64`, `v_head_dim 128` | L348-425 |
| Positional encoding | YaRN RoPE (`theta 1e4`, `factor 128`, `original_max_position_embeddings 8192`, `beta_fast 32`, `beta_slow 1`, `mscale 1`, `mscale_all_dim 1`), interleaved (`rope_interleave: true`) | L453-457 |
| Long-context query scaling | `q *= 1 + 0.1·log(1 + floor(pos / 8192))` (`llama_4_scaling_beta 0.1`). The divisor is `original_max_position_embeddings` | L343-345, L465-469 |
| Norm | RMSNorm `weight * x` (L65) | |
| Vocab | 131072, untied | |
| Max context | config `max_position_embeddings` 1,048,576. **The model card says 256k** (README L48, L61) | |
| Shipped dtype | FP8 E4M3 with **per-tensor** scales (`weight_block_size: None`, `activation_scheme: static`; tensors `*_scale_inv`, `*_activation_scale`). Vision tower, projector and `lm_head` stay BF16 | `quantization_config` |

## MoE

| Property | Value | Code |
|---|---|---|
| Routed experts | 128, SwiGLU, intermediate 2048 | `n_routed_experts`, `moe_intermediate_size` |
| Shared experts | 1 × 2048, ungated | L220-222, L230 |
| Top-k | 4 | L161 |
| Scoring | **softmax over all 128 logits** (in the input dtype; no fp32 cast) | L147-148 |
| Selection bias | none (no `e_score_correction_bias`) | L139-143 |
| Grouped routing | DeepSeek-style group code with `n_group 1`, `topk_group 1` (no-op). Masked scores are filled with 0.0 rather than −inf | L149-160 |
| Top-k normalisation | yes (`norm_topk_prob: true`) | L163-165 |
| Routed scaling | ×1.0 | L166 |

Interface: `gate(h) -> (router_logits, topk_weights, topk_indices)` (L167) and `experts(h, idx, w)`
(`@use_experts_implementation`, L170). This matches the transformers 5 contract.

## Parameter count (INFERRED)

H=4096, V=131072, E=128, k=4, I=2048.

- MLA layer = H·1024 + 1024 + 1024·32·128 + H·320 + 256 + 256·32·192 + 32·128·H = 28,050,688.
- Expert = 3·H·I = 25,165,824. MoE layer = 128·expert + 128·H + 3·H·I.
- Text total = **118.973 B**. The index `total_parameters` is 119,401,317,952 (incl. vision, so
  ≈ 0.43 B vision, INFERRED). The model card says "119B parameters, with 6.5B activated per token"
  (README L47).
- Active (incl. `lm_head`) = 6.096 B. Including the embedding table: 6.633 B. Routed 36·4·25.17 M = 3.624 B.

## Bytes per token, batch 1 (INFERRED)

| Part | Shipped (FP8 per-tensor; BF16 `lm_head`, router) | BF16 |
|---|---|---|
| Routed | 3.62 GB | 7.25 GB |
| Dense | ≈ 3.03 GB (attention 1.01 B + shared 0.91 B at 1 B; `lm_head` and router 0.56 B at 2 B) | 4.94 GB |

## KV cache (INFERRED)

transformers caches the compressed latent (`cache.update(k_pass, k_rot)` before expansion,
L459-461): 36 × (256 + 64) × 2 B = **23,040 B/token** (BF16).

## MTP / draft

None in this repo. The model card points to a separate EAGLE head,
`mistralai/Mistral-Small-4-119B-2603-eagle` (README L39), which is not inspected here.

## Mixtral-8x7B router (contrast)

Config @ `602298b`: 32 layers, H 4096, 8 experts, top-2, intermediate 14336, no shared expert.
`MixtralTopKRouter` (`modeling_mixtral.py:96-111`): softmax over all 8 logits in fp32 (L107),
top-k (L108), and unconditional renormalisation (L109). It is semantically the same as the
Qwen-style softmax router without a shared expert.

## Pruning notes

- Remove expert `e`: row `e` of `mlp.gate.weight [128, 4096]` and index `e` of the fused
  `mlp.experts.gate_up_proj` / `down_proj`, plus their `_scale_inv` and `_activation_scale`.
  `weight_block_size: None` means no block scaling. There is one `*_scale_inv` tensor per fused
  3-D expert tensor, but its shape (scalar or per-expert vector) was not inspected; that needs a
  safetensors header. If it is per-expert, slice it along with the weights. Re-quantizing a
  pruned or recovered model must recompute the scales.
- Softmax plus renormalisation: dropping a router row is exactly a −inf mask. The 0.0 group-mask
  fill (L160) is harmless while `n_group = 1`.
- The repo ships two copies of the weights. `consolidated-0000x-of-00007.safetensors` (Mistral
  native layout, 7 files, 120.93 GB) and `model-0000x-of-00003.safetensors` (HF layout, 120.92 GB)
  together total 241.85 GB (HF API blob sizes). Download only one layout.
