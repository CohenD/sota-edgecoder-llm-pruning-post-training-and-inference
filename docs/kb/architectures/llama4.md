# Llama 4 (Llama-4-Scout-17B-16E): architecture reference card

Scope: the text decoder of Llama 4 Scout (16 experts, top-1 plus a shared expert, iRoPE-style
interleaving of chunked-RoPE and global-NoPE layers). The HF author listing for `meta-llama` on
2026-12-16 showed no newer Llama MoE than Llama 4 (Scout and Maverick). No successor is covered.

Sources verified on 2026-12-16.

| Source | Pin |
|---|---|
| `meta-llama/Llama-4-Scout-17B-16E-Instruct` (gated: config not readable anonymously; license `other`) | `92f3b1597a195b523d8d9e5700e57e4fbb8f20d3` |
| **Mirror used for config, index and card:** `unsloth/Llama-4-Scout-17B-16E-Instruct` (ungated; its config carries `unsloth_fixed: true`, so it may differ from Meta's) | `afd8e498c87bda51c7ea8ec68ea2f7c066e6340b` |
| HF API `?blobs=true` on the mirror | same |
| transformers (`TF`) `src/transformers/models/llama4/modeling_llama4.py`, `configuration_llama4.py` | `c80967434387f78418780fc33d63c1873ab99c4a` |

Line numbers refer to `modeling_llama4.py` unless another file is named. **Caveat:** all config
values come from the mirror. Treat them as UNVERIFIED against Meta's gated original until someone
with access checks them.

## Config (text_config, mirror)

| Field | Value | Source |
|---|---|---|
| Layers | 48, all MoE (`moe_layers` = 0..47, `interleave_moe_layer_step 1`) | L403-407 |
| Hidden | 5120 | |
| Attention | GQA 40 Q / 8 KV heads, head_dim 128 | |
| Layer types | `no_rope_layers` = `[1,1,1,0]×12`. **A value of 1 means the layer uses RoPE** (`self.use_rope = config.no_rope_layers[layer_idx]`, L321). RoPE layers use `chunked_attention` (chunk 8192), and the 12 NoPE layers (every 4th) use full attention (`configuration_llama4.py:187-191`) | |
| QK norm | weightless L2-style RMSNorm on q,k **only in RoPE layers** (`use_qk_norm and use_rope`, L334-335) | |
| NoPE temperature tuning | queries in NoPE layers scaled by `log1p(floor((pos+1)/8192))·0.1 + 1` (`attn_temperature_tuning`, `floor_scale 8192`, `attn_scale 0.1`) | L362-370 |
| RoPE | `theta 5e5`, `rope_type llama3`, `factor 16`, `original_max_position_embeddings 8192` | |
| Norm | RMSNorm `x̂ * weight` (L125-139) | |
| Vocab | 202048, untied | |
| Max context | 10,485,760 (config). The model card table says 10M | README L132 |
| Shipped dtype | BF16 | |

## MoE

| Property | Value | Code |
|---|---|---|
| Routed experts | 16, intermediate 8192 | L58-63 |
| Shared expert | 1 dense SwiGLU of `intermediate_size` 8192, ungated | L167, L175 |
| Top-k | 1 | L153 |
| Scoring | top-k on **raw logits**. Selected logits are scattered into a `-inf` tensor, then `sigmoid` → the selected expert gets `sigmoid(logit)`, the others 0 | L152-155 |
| Where the weight is applied | **on the expert input**: `routed_in = h · score` before the expert FFN (L172-173), not on its output | |
| Normalisation | none (a single sigmoid value, not renormalised to 1) | L155 |
| Bias / groups / scaling | none / none / none | L147 |
| Dense FFN (non-MoE layers) | `intermediate_size_mlp` 16384. Unused in Scout because every layer is MoE | L407 |

**Interface does not match the transformers 5 contract.** `Llama4Router.forward` returns
`(router_scores [T, E], router_logits)` (L156), a dense score matrix with no index tensor.
`Llama4TextExperts.forward(hidden_states)` takes pre-scaled, expert-major inputs
(`view(E, -1, H)` then `bmm`, L79-84). The transformers path therefore computes **all 16 experts
for every token** (`hidden_states.repeat(E, 1)`, L172) and relies on zero scores. This is correct
but performs dense compute in eager mode.

## Parameter count (INFERRED)

H=5120, V=202048, E=16, I=8192.

- Attention layer = H·5120 + 2·H·1024 + 5120·H = 62,914,560. Expert = 3·H·I = 125,829,120.
- MoE layer = 16·expert + E·H + shared (3·H·I) = 2.139 B.
- Text total = 2·V·H + 48·(attn + MoE + norms) + H = **107.770 B**. The HF API total on the mirror
  is 108.642 B, including vision.
- Active (incl. `lm_head`) = 16.138 B. Including the embedding table it is 17.17 B. The model card
  table says "17B (Activated) 109B (Total)" (README L124-128).

## Bytes per token, batch 1 (INFERRED, BF16 = shipped)

Dense (attention, shared expert, routers, `lm_head`): 10.10 B → 20.20 GB. Routed (1 × 48 experts):
6.04 B → 12.08 GB. The shared expert is as large as a routed expert, so 2 of the 3 FFN-sized
matrices read per layer are always the same.

## KV cache (INFERRED)

2 × 8 × 128 × 2 B = 4,096 B per layer per token. The 12 global NoPE layers grow without bound:
12 × 4,096 = **49,152 B/token**. The 36 chunked layers attend within 8192-token chunks. A cache
that keeps only the current chunk is bounded at 36 × 8192 × 4,096 B ≈ 1.2 GB per sequence. Whether
a given runtime trims it depends on the runtime (the mirror config says `cache_implementation:
hybrid`).

## MTP

None in the checkpoint. Meta did not release a draft head in this repo. vLLM has a
`llama4_eagle.py` model file (vLLM @ `2bb0055ea8eb580baa5d77daab5cf565b9c191c7`,
`vllm/model_executor/models/llama4_eagle.py`), but its weights are not part of this checkpoint.

## Pruning notes

- Remove expert `e`: row `e` of `feed_forward.router.weight [16, 5120]` and slice dim 0 of
  `feed_forward.experts.gate_up_proj [16, 5120, 16384]` and `down_proj [16, 8192, 5120]`. Note the
  transposed layout (`[E, in, out]`, L62-63), unlike the Qwen/DeepSeek `[E, out, in]`.
- With top-1 and a sigmoid that is not renormalised, the routed contribution is
  `expert(sigmoid(l_max)·h)`. Removing the argmax expert makes the runner-up's sigmoid the new
  scale. Nothing is renormalised, so the mass is whatever the runner-up's sigmoid is.
- Because the score multiplies the **input** of a SiLU-gated FFN, scaling is not linear in the
  output. Results from "weight on output" routers (all other cards) do not transfer directly to
  experiments that edit routing weights here.
