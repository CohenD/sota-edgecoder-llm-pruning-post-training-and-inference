# Granite 4 hybrid (granite-4.0-h-tiny, `granitemoehybrid`): architecture reference card

Scope: `ibm-granite/granite-4.0-h-tiny`, a 7B-A1B Mamba-2 / attention hybrid with a 64-expert MoE
plus a shared MLP in every layer, NoPE attention and µP-style multipliers. Newer Granite releases
found on the Hub (`granite-4.1-*`, `granite-4.2-*`) report `model_type: granite`
(`GraniteForCausalLM`, dense). `ibm-granite/granite-4.2-30b` @ `9e668ce1c538387ef24d3644e9b0606647762636`
is dense. The 4.0-H line is therefore the representative hybrid MoE.

Sources verified on 2026-12-16.

| Source | Pin |
|---|---|
| Checkpoint `ibm-granite/granite-4.0-h-tiny` (license `apache-2.0`) | `791e0d3d28c86e106c9b6e0b4cecdee0375b6124` |
| `config.json`, `model.safetensors.index.json`, `README.md` | same |
| HF API `?blobs=true` | same |
| transformers (`TF`) `src/transformers/models/granitemoehybrid/modeling_granitemoehybrid.py` | `c80967434387f78418780fc33d63c1873ab99c4a` |

Line numbers refer to `modeling_granitemoehybrid.py`.

## Config

| Field | Value | Source |
|---|---|---|
| Layers | 40: 36 `mamba` + 4 `attention` (indices 5, 15, 25, 35) | `layer_types` |
| Block | token mixer (Mamba-2 **or** attention), then `block_sparse_moe(x) + shared_mlp(x)`. Both residual adds are scaled by `residual_multiplier 0.22` | L1072-1086, L1123, L1128-1133 |
| Hidden | 1536 | |
| Attention | GQA 12 Q / 4 KV, head_dim 128, softmax scale = `attention_multiplier 0.0078125` (L134) | |
| Positional encoding | **none**: `position_embedding_type: nope` → `rotary_emb = None` (L1183) | |
| Mamba-2 | 48 heads × 64 (inner 3072 = 2·H), `d_state 128`, `n_groups 1`, conv 4, chunk 256 | config, L701 |
| µP multipliers | embeddings × 12 (L1210), logits ÷ 6 (L1395) | `embedding_multiplier`, `logits_scaling` |
| Norm | RMSNorm `weight * x` (L1062) | |
| Vocab | 100352, **tied** embeddings | `tie_word_embeddings: true` |
| Max context | 131,072 | |
| Shipped dtype | BF16 | |

## MoE

| Property | Value | Code |
|---|---|---|
| Routed experts | 64, SwiGLU, intermediate 512 | L972-977 |
| Shared | `shared_mlp`, SwiGLU, `shared_intermediate_size 1024`, ungated, every layer | L872-895, L1080 |
| Top-k | 6 | L961 |
| Scoring / selection | top-k on **raw logits**, then softmax over the k selected logits | L960-962 |
| Normalisation | implied (softmax over k) | |
| Bias / groups / scaling | none / none / none | L957 |
| Aux loss | `router_aux_loss_coef 0.0` | config |

Interface: `router(h) -> (router_logits, top_k_weights, top_k_index)` (L963) and `experts(h,
top_k_index, top_k_weights)` (L979-984). This matches the transformers 5 contract (the module
attribute is `router`). Checkpoint names: `block_sparse_moe.router.layer.weight`,
`block_sparse_moe.input_linear.weight`, `block_sparse_moe.output_linear.weight` (from the index). The
`granitemoehybrid` → `granitemoe` alias (`conversion_mapping.py:114`) renames them to
`router.weight`, `experts.gate_up_proj` and `experts.down_proj` (`conversion_mapping.py:1003-1016`).
This is a rename only: the checkpoint is already fused 3-D.

## Parameter count (INFERRED)

H=1536, V=100352, E=64, k=6, I=512, I_shared=1024.

- Mamba-2 layer = H·(3072 + 3328 + 48) + 3328·4 + 3328 + 3·48 + 3072 + 3072·H = 14,642,576.
- Attention layer = H·1536 + 2·H·512 + 1536·H = 6,291,456.
- Expert = 3·H·I = 2,359,296. Per layer: 64·expert + 64·H (router) + shared 3·H·1024.
- Total (tied embedding counted once) = **6.939 B**. The HF API count of 6,939,037,248 matches exactly.
- Active (incl. tied head) = **1.465 B**: dense 0.899 B, routed 40·6·2.36 M = 0.566 B. The model
  card table says "# Parameters 7B", "# Active parameters 1B" (README L572-582).

## Bytes per token, batch 1 (INFERRED, BF16 = shipped)

Dense 1.80 GB (the tied 100352×1536 matrix is read once as `lm_head`; the embedding row is
negligible). Routed 1.13 GB.

## KV and recurrent state (INFERRED)

- Attention KV: 4 × 2 × 4 × 128 × 2 B = **8,192 B/token** (BF16).
- Mamba-2 state: 36 × 48 × 64 × 128 = 14.2 M elements per sequence. Conv: 36 × 3328 × 3.

## MTP

None.

## Pruning notes

- Remove expert `e`: row `e` of the router weight `[64, 1536]` and index `e` of the fused expert
  tensors. In the checkpoint these are `input_linear` `[64, 1024, 1536]` (gate and up fused) and
  `output_linear`.
- Softmax over the top-k logits only: removing an unselected expert has no effect on that token.
- The shared MLP is a separate always-on SwiGLU (1024) with no gate. At top-6 × 512 its width
  (1024) is a third of the routed width per token.
- `residual_multiplier` scales the **sum** of routed and shared outputs (L1133). Pruning does not
  interact with it.
