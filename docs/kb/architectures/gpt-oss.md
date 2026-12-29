# gpt-oss (gpt-oss-20b): architecture reference card

Scope: `openai/gpt-oss-20b`. It has 24 layers of alternating sliding/full GQA attention with
learned attention sinks, and a 32-expert MoE with MXFP4 expert weights. `gpt-oss-120b` shares the
code path; it is not pinned here.

Sources verified on 2026-12-16.

| Source | Pin |
|---|---|
| Checkpoint `openai/gpt-oss-20b` (license `apache-2.0`) | `6cee5e81ee83917806bbde320786a8fb61efebee` |
| `config.json`, `model.safetensors.index.json`, `README.md` | same |
| HF API `?blobs=true` | same |
| transformers (`TF`) `src/transformers/models/gpt_oss/modeling_gpt_oss.py`, `configuration_gpt_oss.py` | `c80967434387f78418780fc33d63c1873ab99c4a` |

Line numbers refer to `modeling_gpt_oss.py` unless another file is named.

## Config

| Field | Value | Source |
|---|---|---|
| Layers | 24, `layer_types` alternates `sliding_attention`, `full_attention` (12 each, starting with sliding) | `layer_types` |
| Hidden | 2880 | |
| Attention | GQA 64 Q heads / 8 KV heads, head_dim 64, **biases on q/k/v/o** (`attention_bias: true`), sliding window 128 on sliding layers | L270-283 |
| Attention sinks | one learned logit per head, concatenated to the attention logits, then dropped after softmax | L241-249, L283 |
| Positional encoding | RoPE `theta 150000`, YaRN `factor 32`, `original_max_position_embeddings 4096`, `beta_fast 32`, `beta_slow 1`, `truncate false` | `rope_scaling` |
| Norm | RMSNorm, `(weight * x).to(dtype)` (L61) | |
| Vocab | 201088, untied | |
| Max context | 131,072 | |
| Shipped dtype | MXFP4 for expert weights (`*_blocks` U8 + `*_scales`); BF16 for attention, router, embeddings and `lm_head` (`quantization_config.modules_to_not_convert`) | |

## MoE

| Property | Value | Code |
|---|---|---|
| Routed experts | 32 per layer, all layers MoE | `num_local_experts` |
| Shared experts | none | L132-144 |
| Top-k | 4 | L127 |
| Expert FFN | gated, **with biases**: `gate_up_proj [E, H, 2I]` + bias, `down_proj [E, I, H]` + bias, I = 2880 | L74-77 |
| Activation | gate/up **interleaved** (`[..., ::2]`, `[..., 1::2]`). `gate` clamped ≤ 7, `up` clamped to ±7, `glu = gate·sigmoid(1.702·gate)`, output `(up + 1)·glu` | L81-87; `swiglu_alpha 1.702`, `swiglu_limit 7.0` (`configuration_gpt_oss.py:68-69`) |
| Router | `Linear(H→E)` **with bias** | L122-123, L126 |
| Scoring / selection | top-k on raw logits, then softmax over the k selected logits only | L127-128 |
| Normalisation | implied (softmax over k sums to 1) | L128 |
| Aux-free bias / groups / scaling | none / none / none | |
| Training aux loss | `router_aux_loss_coef 0.9` | config |

Interface: `router(h) -> (router_logits, router_scores, router_indices)` (L129) and
`experts(h, router_indices, routing_weights)` (L89). The module is named `router`, not `gate`, and
the MoE block returns a tuple `(hidden_states, router_scores)` (L144). The experts class uses
`@use_experts_implementation(is_concatenated=False, is_transposed=True, has_bias=True)` (L67).
**The eager loop does not reserve a sentinel slot**: `one_hot(..., num_classes=self.num_experts)`
(L92-93). An index equal to `num_experts` raises an error instead of being skipped.

## Parameter count (INFERRED)

H=2880, V=201088, E=32, k=4, I=2880, 64 heads × 64, 8 KV heads.

- Attention layer = H·4096 + 4096 + 2·(H·512 + 512) + 4096·H + H + 64 (sinks) = 26,550,144.
- Expert = 3·H·I + 2I + H = 24,891,840. Routed weights total = 24·32·3·H·I = 19.110 B.
- Total = 2·V·H + 24·(attn + 32·expert + router + norms) + H = **20.915 B**. The HF API total of
  20,914,757,184 matches exactly.
- Active (incl. `lm_head`, excl. embedding) = **3.608 B**. The model card says "21B parameters with
  3.6B active" (README L26).

## Bytes per token, batch 1 (INFERRED)

MXFP4 = 4-bit elements in blocks of 32 sharing one 8-bit scale, so 4.25 bits/weight. Checkpoint
check: 19.110 B × 4.25/8 = 10.152 GB, plus 3.609 GB BF16 for everything else, gives 13.761 GB.
The index `total_size` is 13,761,264,768 bytes.

| Part | MXFP4 (shipped) | BF16 |
|---|---|---|
| Routed weights (4 × 24 experts) | 1.27 GB | 4.78 GB |
| Dense (attention, router, biases, `lm_head`) | 2.44 GB (BF16) | 2.44 GB |

## KV cache (INFERRED)

Per layer per token: 2 × 8 × 64 × 2 B = 2,048 B. That gives 12 full layers × 2,048 = **24,576
B/token**, growing with context. The 12 sliding layers hold at most 128 tokens each (window 128),
≈ 3.1 MB per sequence in total.

## MTP / draft heads

None in the checkpoint.

## Pruning notes

- Remove expert `e`: row `e` of `mlp.router.weight [32, 2880]` **and** element `e` of
  `mlp.router.bias [32]`. Then slice dim 0 of `gate_up_proj_{blocks,scales,bias}` and
  `down_proj_{blocks,scales,bias}`.
- Renormalisation: the softmax runs over the top-k logits only (L128). Removing a non-selected
  expert therefore changes nothing for that token. Removing a selected one promotes the next logit.
  No global softmax mass is lost.
- Expert biases mean an expert contributes `w·(bias_down + ...)` even for near-zero inputs. The
  bias of a merged or pruned expert must be handled explicitly.
- Gate/up are interleaved, not concatenated. Code that splits `gate_up_proj` in half (as for
  Qwen/DeepSeek) is wrong for gpt-oss.
- Sentinel slot: see the interface note. Use the duplicate-top-1-with-weight-0 convention for
  inactive slots, never index `E`.
