# MiniCPM5 MoE (MiniCPM5-15B-A2.5B): architecture reference card

Scope: `openbmb/MiniCPM5-15B-A2.5B` (`minicpm5_moe`), one of the repository's proxy models. It
has 28 layers of gated GQA attention and a 160-expert, top-16 MoE with a shared expert,
DeepSeek-style sigmoid router with selection bias, and a large routed scaling factor.

Sources verified on 2026-12-16.

| Source | Pin |
|---|---|
| Checkpoint `openbmb/MiniCPM5-15B-A2.5B` (license `apache-2.0`) | `060a32668a2363f99451509bac436c103e7c5268` |
| `config.json`, `model.safetensors.index.json`, `README.md`; HF API `?blobs=true` | same |
| transformers (`TF`) `src/transformers/models/minicpm5_moe/modeling_minicpm5_moe.py`, `configuration_minicpm5_moe.py`; `src/transformers/conversion_mapping.py` | `c80967434387f78418780fc33d63c1873ab99c4a` |

Line numbers refer to `modeling_minicpm5_moe.py` unless another file is named.

## Config

| Field | Value | Source |
|---|---|---|
| Layers | 28; layer 0 dense (intermediate 8192), layers 1-27 MoE | `first_k_dense_replace 1` → `mlp_layer_types` (`configuration_minicpm5_moe.py:112-114`); L320 |
| Hidden | 2048 | |
| Attention | GQA 32 Q / 2 KV, head_dim 128, **sigmoid output gate**: `q_gate_proj` produces query and gate (2·32·128), `attn_out *= sigmoid(gate)`. No QK-norm tensors in the checkpoint | L262-264, L281-285, L309 |
| Gated attention required | `use_gated_attention: false` checkpoints are rejected | `configuration_minicpm5_moe.py:125-127` |
| Checkpoint key rename | `self_attn.q_proj` → `self_attn.q_gate_proj` | `conversion_mapping.py:2523-2526` |
| Positional encoding | RoPE `theta 5e6`, no scaling (`rope_scaling: null`) | |
| Norm | RMSNorm `weight * x` (L373) | |
| Vocab | 130560, untied | |
| Max context | 524,288 | config; README L190 |
| Shipped dtype | BF16; `e_score_correction_bias` F32 (HF API: 15,002,552,320 BF16 + 4,320 F32 = 27 × 160) | |

The model card (README L177-190) states: 15B total / 2.5B activated, 28 layers, 32 Q / 2 KV heads,
head dim 128, layer 0 dense 8,192, layers 1-27 MoE with 160 routed experts, "16 routed + 1 shared",
expert intermediate 512, context 524,288.

## MoE

| Property | Value | Code |
|---|---|---|
| Routed experts | 160, SwiGLU, intermediate 512 | |
| Shared experts | 1 × 512, ungated | L156-158, L166 |
| Top-k | 16 | L137 |
| Scoring | sigmoid of logits computed in fp32 **with autocast disabled** | L116-121 |
| Selection bias | `e_score_correction_bias`, selection only | L122, L137-138 |
| Grouped routing | `n_group 1`, `topk_group 1` defaults (no-op) | L123-136; config L95-96 |
| Top-k normalisation | yes (`norm_topk_prob` default True, config L97) | L139-141 |
| Routed scaling | **×3.66** | L142 |

Interface: `gate(h) -> (router_logits, topk_weights, topk_indices)` (L143) and `experts(h, idx, w)`.
This matches the transformers 5 contract.

## Parameter count (INFERRED)

H=2048, V=130560, E=160, k=16, I=512.

- Attention layer = H·8192 + 2·H·256 + 4096·H = 26,214,400. Expert = 3·H·I = 3,145,728.
- MoE layer = 160·expert + 160·H + 160 + 3·H·512.
- Total = 2·V·H + 28·(attn + norms) + dense 3·H·8192 + 27·MoE + norm = **15.003 B**. The HF API count
  of 15,002,556,640 matches exactly.
- Active (incl. `lm_head`) = 2.505 B (card: "2.5B activated"). Including the embedding table: 2.772 B.
  Routed active = 27·16·3.15 M = 1.359 B. Dense = 1.146 B.

## Bytes per token, batch 1 (INFERRED, BF16 = shipped)

Dense 2.29 GB. Routed 2.72 GB. Routed bytes exceed dense bytes because of top-16 with
fine-grained experts.

## KV cache (INFERRED)

28 × 2 × 2 × 128 × 2 B = **28,672 B/token** (BF16).

## MTP / draft

No MTP layer in the checkpoint. A separate draft model, `openbmb/MiniCPM5-15B-A2.5B-DSpark`
(GGUF), is referenced by the card for llama.cpp `--spec-type draft-dspark` (README L948). It is
not inspected here. The card also mentions "native prefetch-routing training" that improves
"expert-prefetch prediction accuracy" (README L50). This card makes no claim about how that
works.

## Pruning notes

- Remove expert `e`: row `e` of `mlp.gate.weight [160, 2048]`, element `e` of
  `mlp.gate.e_score_correction_bias`, and `mlp.experts.e.{gate,up,down}_proj.weight` (per-expert
  in the checkpoint; merged at load via the `qwen2_moe` converter that `minicpm5_moe` copies,
  `conversion_mapping.py:2523`).
- Normalise, then ×3.66 (L139-142). With 16 active experts, each selected expert carries on
  average 3.66/16 ≈ 0.23 of the routed mass. Reducing active k keeps the total at 3.66 because
  normalisation runs over whatever is selected (INFERRED from the code order).
