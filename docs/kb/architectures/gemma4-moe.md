# Gemma 4 MoE (gemma-4-26B-A4B-it): architecture reference card

Scope: the text decoder of `google/gemma-4-26B-A4B-it` (`gemma4`, text `gemma4_text`). It
interleaves sliding-window and global attention, and **every layer runs a dense MLP and a
128-expert MoE in parallel** off the same residual. The vision tower is out of scope.

Sources verified on 2026-12-16.

| Source | Pin |
|---|---|
| Checkpoint `google/gemma-4-26B-A4B-it` (license `apache-2.0`) | `4d7ae4984b7db7de8f8457170b3f1a419ee76d52` |
| `config.json`, `model.safetensors.index.json`, `README.md`; HF API `?blobs=true` | same |
| transformers (`TF`) `src/transformers/models/gemma4/modeling_gemma4.py`, `src/transformers/modeling_rope_utils.py` | `c80967434387f78418780fc33d63c1873ab99c4a` |

Line numbers refer to `modeling_gemma4.py` unless another file is named.

## Config (text_config)

| Field | Value | Source |
|---|---|---|
| Layers | 30. Global (`full_attention`) at 5, 11, 17, 23, 29, sliding elsewhere (25 layers) | `layer_types` |
| Hidden | 2816 | |
| Sliding attention | 16 Q / 8 KV heads, head_dim 256, window 1024, RoPE `theta 1e4` | `head_dim`, `num_key_value_heads`, `sliding_window`, `rope_parameters.sliding_attention` |
| Global attention | 16 Q / 2 KV heads, head_dim 512, **K = V** (`attention_k_eq_v`: no `v_proj`; V is the un-normed, un-roped K projection), proportional RoPE (`rope_type proportional`, `partial_rotary_factor 0.25`, `theta 1e6`) | L1148, L1172-1178, L1211-1219; `modeling_rope_utils.py:194` |
| QKV norms | RMSNorm on q and k per head, scale-free RMSNorm on v; attention `scaling = 1.0` | L1150, L1162-1167 |
| Norm | RMSNorm `x̂ * weight` (weight init 1, L196-214); sandwich norms around attention and FFN | L1333-1336 |
| Embedding | scaled embedding (`Gemma4TextScaledWordEmbedding`, multiplies by `embed_scale`, L1415-1426); **tied** | `tie_word_embeddings: true` |
| Logit soft-cap | `logits = 30·tanh(logits/30)` | L1915-1918 |
| Vocab | 262144 | |
| Max context | 262,144; the model card says 256K (README L39, L76) | |
| Shipped dtype | BF16 | |

## MoE

| Property | Value | Code |
|---|---|---|
| Routed experts | 128, gated GELU-tanh (`gelu_pytorch_tanh`), intermediate 704 | L1254-1259 |
| "Shared expert" | the dense `mlp` (intermediate 2112), computed in parallel and **summed after separate post-norms**: `out = post_ffn_norm(post_ffn_norm_1(mlp(pre_ffn_norm(x))) + post_ffn_norm_2(experts(pre_ffn_norm_2(x))))` | L1381-1399 |
| Router input | the **residual stream** before the FFN pre-norm, normalised by a scale-free RMSNorm, × learned `scale [H]` × H^−0.5 | L1296-1303, L1389-1390 |
| Top-k | 8 (`top_k_experts`) | L1310-1314 |
| Scoring | softmax over 128 (fp32) | L1307 |
| Top-k normalisation | always | L1317 |
| Per-expert scale | weights × `per_expert_scale[idx]` (learned, init 1) after normalisation | L1299, L1320 |
| Bias / groups | none / none | |

Interface: `router(h) -> (router_probabilities, top_k_weights, top_k_index)` (L1322; the first
element is **probabilities**, not logits) and `experts(h, top_k_index, top_k_weights)`
(L1261-1266). The decoder layer owns `router` and `experts` directly; there is no MoE block module
(L1347-1349).

The model card (README L70-80) states: Total 25.2B, Active 3.8B, 30 layers, sliding window 1024,
256K context, vocab 262K, "8 active / 128 total and 1 shared", vision encoder ~550M.

## Parameter count (INFERRED)

H=2816, V=262144, E=128, k=8, I=704, dense I=2112.

- Sliding attention layer = H·4096 + 2·H·2048 + 4096·H + norms = 34,603,520. Global layer =
  H·8192 + H·1024 + 8192·H + norms = 49,021,952.
- Expert = 3·H·I = 5,947,392. Per layer: 128·expert + router (`proj` 128·H, `scale` H,
  `per_expert_scale` 128) + dense MLP 3·H·2112 + 7 norms.
- Text total (tied) = **25.233 B**. The HF API total of 25,805,936,206 includes vision (≈0.57 B,
  INFERRED). Card: 25.2B.
- Active (tied matrix counted once) = **3.823 B** (card: 3.8B): dense 2.395 B, routed 30·8·5.95 M = 1.427 B.

## Bytes per token, batch 1 (INFERRED, BF16 = shipped)

Dense 4.79 GB (including the 0.74 B tied embedding/`lm_head` matrix). Routed 2.85 GB.

## KV cache (INFERRED)

- Global layers: 5 × 2 (K and V are both cached by `cache.update`, L1221-1222, even though V is
  derived from the same projection) × 2 heads × 512 × 2 B = **20,480 B/token**.
- Sliding layers: 25 × 2 × 8 × 256 × 2 B = 204,800 B/token, bounded to the last 1024 tokens
  (≈ 210 MB per sequence).

## MTP / draft

None in this checkpoint. vLLM has `gemma4_mtp.py` and `gemma4_dspark.py` model files (vLLM @
`2bb0055ea8eb580baa5d77daab5cf565b9c191c7`, `vllm/model_executor/models/`). Their weights live
elsewhere and were not inspected.

## Pruning notes

- Remove expert `e`: row `e` of `router.proj.weight [128, 2816]`, element `e` of
  `router.per_expert_scale [128]`, and index `e` of `experts.gate_up_proj` / `experts.down_proj`
  (stored fused in the checkpoint).
- Softmax plus renormalisation, then the per-expert scale: removal equals a −inf mask before the
  scale is applied. `per_expert_scale` makes the routed mass per token `Σ w_i·s_i`, not 1.
- The dense MLP is a full-width parallel path with its own post-norm. The MoE output is post-normed
  separately (`post_feedforward_layernorm_2`) before the sum. Because RMSNorm output scale is
  independent of input magnitude, shrinking the routed output (for example by dropping experts)
  is partly undone by that norm. This is structural INFERRED reasoning, not measured.
- Pitfall: the index metadata says `total_parameters: 26544131376`, which differs from the HF API
  safetensors count (25,805,936,206) and from config arithmetic. Do not use the index field.
