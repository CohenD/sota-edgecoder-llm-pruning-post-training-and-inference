# Qwen4 MoE (Qwen4-35B-A3B): architecture reference card

Scope: the text decoder of `Qwen/Qwen4-35B-A3B` (hybrid Gated DeltaNet + Qwen Sparse Attention,
256-expert MoE, 4-stream gated hyper-connections, hashed n-gram Per-Layer Embedding, 1 MTP layer).
The vision tower is out of scope.

Sources verified on 2026-12-16.

| Source | Pin |
|---|---|
| Checkpoint `Qwen/Qwen4-35B-A3B` (license `apache-2.0`, model card front matter) | `c93e56b88723044caa5fb44d752795e41f7a0cc8` |
| `config.json`, `model.safetensors.index.json`, `README.md` (model card) at that revision | same |
| HF API `api/models/Qwen/Qwen4-35B-A3B?blobs=true` (`safetensors.parameters`) | same |
| transformers (`TF` below) `src/transformers/models/qwen4_moe/modeling_qwen4_moe.py`, `modular_qwen4_moe.py`; `qwen4_exp/configuration_qwen4_exp.py` | `c80967434387f78418780fc33d63c1873ab99c4a` |

All line numbers below are `modeling_qwen4_moe.py` at TF `c809674` unless another file is named.

## Config (text_config)

| Field | Value | Source key |
|---|---|---|
| Layers | 40 | `num_hidden_layers` |
| Hidden | 2048 | `hidden_size` |
| Layer pattern | 30 `linear_attention` + 10 `full_attention`; full attention at every 4th layer (indices 3, 7, ..., 39) | `layer_types`, `full_attention_interval: 4` |
| Linear attention (Gated DeltaNet) | 16 QK heads × 128, 32 V heads × 128, conv kernel 4, output gate `sigmoid` | `linear_num_key_heads`, `linear_key_head_dim`, `linear_num_value_heads`, `linear_value_head_dim`, `linear_conv_kernel_dim`, `output_gate_type` |
| Full attention ("Qwen Sparse Attention", QSA) | 16 Q heads, 2 KV heads (GQA 8:1), head_dim 256, sigmoid output gate, QK RMSNorm | `num_attention_heads`, `num_key_value_heads`, `head_dim`; L1411-1424, L1486 |
| QSA indexer | 4 query heads + 1 shared key head, dim 128, keys mean-pooled over 4 tokens, budget 2048 tokens | `indexer_n_heads`, `indexer_kv_heads`, `indexer_head_dim`, `indexer_compress_ratio`, `indexer_budget` |
| Positional encoding | interleaved M-RoPE, `mrope_section [11,11,10]`, `rope_theta 1e7`, `partial_rotary_factor 0.25` (64 of 256 dims) | `rope_parameters` |
| Norm | RMSNorm with `(1 + weight)` scaling, weight zero-initialised (L79, L94); grouped variant for hyper-connection streams (L84-88) | |
| Residual | 4 parallel residual streams (`hc_count 4`), low-rank gated mixer rank 256 (`hc_lowrank 256`) | L1491-1519 |
| Vocab | 248320 (embedding and untied `lm_head`) | `vocab_size`, `tie_word_embeddings: false` |
| Max context | 1,048,576 | `max_position_embeddings` |
| Shipped dtype | BF16 (HF API: 56,823,261,808 BF16 + 35 I64 parameters) | `dtype` |

Model card (README L43-L66) states the same layout: "10 × (3 × (Gated DeltaNet → MoE) → 1 × (Qwen
Sparse Attention → MoE))", "Budget: 512 blocks or 2048 tokens".

## MoE

| Property | Value | Code |
|---|---|---|
| Routed experts | 256 per layer, every layer is MoE | `num_experts`; L1530 (`self.mlp = Qwen4MoeTextSparseMoeBlock(config)` unconditionally) |
| Shared experts | 1, intermediate 512, gated by `sigmoid(Linear(H→1))` | L729-730, L739 |
| Top-k | 8 | `num_experts_per_tok`; L716 |
| Expert FFN | SwiGLU, intermediate 512; fused `gate_up_proj [E, 2·512, 2048]`, `down_proj [E, 2048, 512]` | L672-673, L694-696 |
| Router scoring | softmax over all 256 logits, in fp32 | L714-715 |
| Selection | top-k on the softmax probabilities | L716 |
| Bias / aux-loss-free balancing | none (router is a bias-free `weight [E, H]`); `router_aux_loss_coef 0.001` is a training loss | L710 |
| Grouped routing | none | L703-721 |
| Top-k normalisation | yes, divide by sum of selected probabilities (`norm_topk_prob` default `True`, `qwen4_exp/configuration_qwen4_exp.py:158`; not present in `config.json`) | L717-718 |
| Routed scaling factor | none (1.0) | L703-721 |
| Combine | `experts(h) + sigmoid(shared_gate(h)) · shared(h)` | L735-741 |

Interface: `gate(h) -> (router_logits, router_scores, router_indices)` (L721) and
`experts(h, top_k_index, top_k_weights)` (L676-681). This matches the transformers 5 contract. The
eager loop skips index `num_experts` (L684 `num_classes=self.num_experts + 1`, L690). The default
`auto` experts path does not; see README, "transformers 5 MoE interface".

## Non-MoE components that matter for pruning and offload

- **Gated hyper-connections** (`Qwen4MoeTextGatedResidual`, L1491-1519). The hidden state is
  `4 × 2048` wide (L1662 `hidden_states.repeat(1, 1, hc_count)`). Before attention and before the
  MoE, each layer computes per-stream, per-channel sigmoid mixing weights from a rank-256 bottleneck
  (L1510-1515) and collapses the 4 streams into one 2048-vector. The block output is injected
  back into each stream with weight `2·sigmoid(Linear(4H→4)/4)` (L1518, L1564-1565). The final
  `hyper_connection_mixer` collapses the streams before `lm_head` (L1592, L1675). The index has no
  separate `model.language_model.norm` tensor.
- **Per-Layer Embedding (PLE)** at decoder layer 2 (1-indexed; `ple_layer_ids [2]`, L1531-1532).
  It hashes bigrams and trigrams of the token ids (`ngram_size 3`, 8 heads per n-gram order →
  16 heads, L796-799). Each head gets a distinct prime-sized table just above
  `ngram_vocab_size_base = 1e7` (L810-815), and its row is chosen by XOR-multiplicative hashing
  (L884-896). The concatenated 16 × 128 = 2048-dim embedding gates a value per stream with a
  signed-sqrt dot product (L975-980), and a dilated causal depthwise conv (dilation 3, kernel 4) is
  added (L924-939, L986). The n-gram context is kept in the cache's conv state (L857-875).
- **QSA indexer** (L1292-1359). `scores = sum_h ReLU(q_h · k_block) / sqrt(128)` over 4 heads
  (L1356-1357), where each key is the RMS-normed mean of 4 consecutive raw keys (L1345). Selected
  indices become a mask for ordinary attention over the full KV cache (L1454-1467). Unlike DSA
  (arXiv 2512.02556 §2.1 eq. 1), there is no per-head query weight `w_{t,j}`.
- **Gated DeltaNet** (L460-504): projections `in_proj_qkv` (2048→8192), `in_proj_z` (2048→4096),
  `in_proj_a`, `in_proj_b` (2048→32), depthwise conv over 8192 channels, `A_log`, `dt_bias` per V head.

## Parameter count (INFERRED arithmetic; script logic shown)

Notation: H=2048, V=248320, E=256, k=8, I=I_shared=512.

- Expert = 3·H·I = 3,145,728. MoE layer = E·expert + E·H (router) + 3·H·512 (shared) + H (shared
  gate) = 808,978,432.
- GDN layer = H·8192 + H·4096 + 2·H·32 + 8192·4 + 4096·H + 128 + 64 = 33,718,464.
- QSA layer = H·(16·256·2) + 2·H·(2·256) + 4096·H + H·(5·128) + norms = 28,574,464.
- Hyper-connection pair per layer = 2 × (4H + 4H·256 + 256·4H + 4H·4) = 8,470,528.
- Core = 2·V·H + 40·MoE + 30·GDN + 10·QSA + 40·HC-pair + final mixer = **35.017 B**.
- n-gram tables: 16 primes after 10,000,000 sum to 160,003,086 rows, padded to a multiple of 512
  (`make_ngram_vocab_size_divisible_by`) → 160,003,584 × 128 = **20.480 B**. PLE projections
  add 16.8 M + 4.2 M.
- Core + PLE = 55.52 B. HF API total (incl. vision and MTP) = 56.823 B.

Model card (README L43): "35B with 3B activated, plus 20B n-gram embedding and 2B MTP". Core
35.02 B and n-gram 20.48 B match. The MTP layer by itself (one QSA layer + one MoE layer +
`fc_embedding`/`fc_hidden`) is about 0.85 B. Adding a copy-equivalent of embedding plus `lm_head`
(1.02 B) gives about 1.9 B, which would explain "2B" if the card counts shared embeddings. This
reconciliation is INFERRED and the card does not state its convention.

Active per token, excluding the embedding table but including `lm_head`: 3.302 B. Routed part =
40·8·3,145,728 = 1.007 B. Dense part = 2.295 B (GDN 1.01 B, hyper-connections 0.34 B, QSA 0.29 B,
`lm_head` 0.51 B, shared experts plus routers 0.15 B). The 16 n-gram rows per token are 2048 values.

## Bytes per token, batch 1 (INFERRED; weights only, shipped dtype = BF16)

| Part | Params | BF16 bytes |
|---|---|---|
| Dense (always read) | 2.295 B | 4.59 GB |
| Routed (8 experts × 40 layers) | 1.007 B | 2.01 GB |
| n-gram lookup (16 rows × 128) | 2,048 | 4 KB |

Of the 56.8 B stored parameters, 20.5 B (the n-gram tables) are touched at only 2,048 values per
token. That makes them a natural candidate for slow-tier storage. The model card claims the
n-gram embeddings add quality "without extra compute or accelerator memory overhead" (README L32).
Whether that holds for a given runtime is unverified here.

## KV and recurrent state (INFERRED)

- QSA layers cache full K and V (L1451-1452): 10 layers × 2 (K,V) × 2 heads × 256 × 2 B =
  **20,480 B/token** at BF16. The indexer adds a compressed key every 4 tokens: 10 × 128 × 2 B / 4
  = 640 B/token.
- GDN state per sequence, constant in length: 30 layers × 32 heads × 128 × 128 = 15.7 M elements
  (62.9 MB at fp32; config `mamba_ssm_dtype: float32`). The conv state is 30 × 8192 × 3 elements.
- The PLE conv state is (4−1)·3 = 9 positions × 8192 channels, plus the n-gram token context.

## MTP / draft heads

`mtp_num_hidden_layers: 1`, `mtp.layer_types: ['full_attention']`, which transformers maps to
`indexed_attention` (`modular_qwen4_moe.py:97-110`). The checkpoint ships `mtp.*` tensors
(fc_embedding, fc_hidden, pre-fc norms, one layer with indexer, attention and a full 256-expert
MoE). **transformers does not load them**: `_keys_to_ignore_on_load_unexpected = [r"^mtp\."]`
(L999; `modular_qwen4_moe.py:131`). Using the draft head needs another runtime. The model card
lists SGLang, vLLM and TokenSpeed recipes (README L94-98), which were not inspected here.

## Pruning notes (from the code)

- Removing expert `e` in layer `l`: drop row `e` of `mlp.gate.weight [256, 2048]` and slice index
  `e` on dim 0 of `mlp.experts.gate_up_proj [256, 1024, 2048]` and `mlp.experts.down_proj
  [256, 2048, 512]`. Set `num_experts` accordingly. The checkpoint already stores experts fused
  (tensor names `mlp.experts.gate_up_proj`, no per-expert keys).
- Renormalisation: softmax runs over the remaining logits, and the top-k weights are then
  renormalised to sum 1 (L715-718). Dropping a row from the router is therefore exactly
  equivalent to masking its logit to −inf. No bias or scaling factor needs adjustment.
- The shared expert is always on and has its own sigmoid gate (L739). Expert removal does not touch it.
- The MTP layer has its own 256-expert MoE (`mtp.layers.0.mlp.*`). Prune it consistently or
  drop it.
- Activations entering the MoE are the hyper-connection-mixed vector (L1567-1568), not a residual
  stream. Calibration hooks must capture `mlp` input, not `hidden_states` between layers (which
  are 4·H wide).
