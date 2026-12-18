# Kimi K2 family (Kimi-K2.7-Code): architecture reference card

Scope: the text decoder of `moonshotai/Kimi-K2.7-Code`, the coding-tuned Kimi K2.x (1T total,
DeepSeek-V3 text architecture, native INT4 routed experts). Hardware note: 1 T parameters is far
beyond consumer memory. The card is included because the router and MLA semantics are shared with
DeepSeek-V3 derivatives, including the project proxy GigaChat3.1 (`gigachat3.md`). Kimi's hybrid
linear-attention model (Kimi Linear / KDA) is covered in `alternatives.md`.

Sources verified on 2026-12-16.

| Source | Pin |
|---|---|
| Checkpoint `moonshotai/Kimi-K2.7-Code` (license `other`, `license_name: modified-mit`) | `74797c9c62378b951a1f6fcf5c4631024e9b8bef` |
| `config.json`, `model.safetensors.index.json`, `README.md` | same |
| HF API `?blobs=true` | same |
| transformers (`TF`) `models/kimi_k25/{modeling,configuration}_kimi_k25.py`, `models/deepseek_v3/{modeling,configuration}_deepseek_v3.py` | `c80967434387f78418780fc33d63c1873ab99c4a` |

How transformers runs it: `kimi_k25` wraps a text model built with `AutoModel.from_config(
config.text_config)` (`modeling_kimi_k25.py:572`). A `text_config.model_type` of `kimi_k2` is
rewritten to `deepseek_v3` (`configuration_kimi_k25.py:85-86`). Line numbers below are
`modeling_deepseek_v3.py` at TF `c809674`.

## Config (text_config)

| Field | Value |
|---|---|
| Layers | 61 (layer 0 dense, `first_k_dense_replace 1`; L480-483) |
| Hidden | 7168 |
| Attention | MLA, 64 heads, `q_lora_rank 1536`, `kv_lora_rank 512`, `qk_nope 128`, `qk_rope 64`, `v_head_dim 128` (L337-391) |
| Positional encoding | RoPE on 64 dims, `rope_theta 50000`, YaRN `factor 64`, `original_max_position_embeddings 4096`, `mscale 1.0`, `mscale_all_dim 1.0`; softmax scale adjusted by `yarn_apply_mscale` (L391) |
| Norm | RMSNorm `weight * x` (L38-52) |
| Vocab | 163840, untied (`lm_head` in the wrapper, `modeling_kimi_k25.py:733`) |
| Max context | 262,144 |
| Dense FFN | intermediate 18432 (layer 0 only) |
| Shipped dtype | routed experts INT4 (compressed-tensors `pack-quantized`, symmetric, `group_size 32`). Everything matching `self_attn`, `shared_experts`, dense `mlp.*_proj`, `lm_head`, vision is left unquantized (`quantization_config.ignore`) |

Model card table (README L44-61): 1T total, 32B activated, 61 layers including 1 dense, 384
experts, 8 selected, 1 shared, 160K vocab, 256K context, MLA, vision encoder 400M.

## MoE

| Property | Value | Code |
|---|---|---|
| Routed experts | 384 | L124 (`num_local_experts` ← `n_routed_experts`, `configuration_deepseek_v3.py:79`) |
| Shared experts | 1 × 2048, ungated | L211-213, L221 |
| Top-k | 8 | L152 |
| Expert FFN | SwiGLU, intermediate 2048 | |
| Scoring | `sigmoid` of fp32 logits | L135-136 |
| Selection bias | `e_score_correction_bias` added for selection only; weights from unbiased scores | L137, L152-153 |
| Grouped routing | `n_group 1`, `topk_group 1` (no-op) | L138-151 |
| Top-k normalisation | yes (`norm_topk_prob: true`) | L154-156 |
| Routed scaling | ×2.827 | L157 |
| Config keys not read by TF | `scoring_func`, `topk_method`, `seq_aux`, `aux_loss_alpha` (sigmoid is hard-coded, L136) | |

Interface: `gate(h) -> (router_logits, topk_weights, topk_indices)` (L158) and
`experts(h, idx, w)`. This matches the transformers 5 contract.

## Parameter count (INFERRED)

H=7168, V=163840, E=384, k=8, I=2048.

- MLA layer = 101,124,096. Expert = 3·H·I = 44,040,192.
- Routed experts total = 60·384·44.04 M = **1.01469 T**. The HF API counts exactly 1,014,686,023,680
  "I32" parameters: the packed INT4 tensors, counted unpacked.
- Text total = 1.02641 T. Non-routed = 11.72 B. The HF API BF16 count of 12.19 B adds about 0.47 B
  of vision. It excludes the per-group scales (see bytes below).
- Active per token (incl. `lm_head`) = 31.69 B. Including the embedding table it is 32.86 B (card: "32B").
  Routed active = 60·8·44.04 M = 21.14 B. Dense = 10.55 B.

## Bytes per token, batch 1 (INFERRED)

INT4 with one BF16 scale per 32 weights is 4 + 16/32 = 4.5 bits/weight. That assumes BF16 scales,
which is consistent with the file total below.

| Part | Shipped | BF16 |
|---|---|---|
| Routed (8 × 60) | 11.89 GB | 42.28 GB |
| Dense (unquantized BF16) | 21.10 GB | 21.10 GB |

Checkpoint check: 1.01469 T × 4.5/8 = 570.8 GB, plus non-routed BF16 23.4 GB, plus vision ≈ 595 GB.
The 64 safetensors files total 595,177,988,208 bytes.

## KV cache (INFERRED)

The transformers MLA caches the latent (L445-447): 61 × (512 + 64) × 2 B = **70,272 B/token** (BF16).

## MTP

`num_nextn_predict_layers: 0`. The index has no layer 61, so there is no MTP head in this checkpoint.

## Pruning notes

- Remove expert `e`: row `e` of `mlp.gate.weight [384, 7168]`, element `e` of
  `mlp.gate.e_score_correction_bias`, and the expert's `weight_packed`, `weight_scale` and
  `weight_shape` triplets for gate/up/down.
- The packed INT4 layout means a removed expert is a whole-tensor drop, with no repacking.
  Re-quantizing after recovery training must reproduce `group_size 32` symmetric packing for
  compressed-tensors loaders.
- Normalisation, then ×2.827 (L154-157). The selection bias needs no renormalisation after
  removal, but it was trained for balance over 384 experts. Its values are no longer
  "balanced" after removal; the effect is unmeasured here.
