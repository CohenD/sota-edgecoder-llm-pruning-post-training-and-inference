# Jamba (AI21-Jamba2-Mini): architecture reference card

Scope: `ai21labs/AI21-Jamba2-Mini` (`jamba`). It is a Mamba-1 / attention hybrid (1 attention
layer per 8) with a 16-expert top-2 MoE on every other layer. This is the original Jamba layout
of arXiv 2403.19887 §2, scaled as 52B total / 12B active.

Sources verified on 2026-12-16.

| Source | Pin |
|---|---|
| Checkpoint `ai21labs/AI21-Jamba2-Mini` (license `apache-2.0`) | `24cbbd23e3df170f254aa601d907cdf416ffd344` |
| `config.json`, `model.safetensors.index.json`, `README.md`; HF API `?blobs=true` | same |
| transformers (`TF`) `src/transformers/models/jamba/modeling_jamba.py`, `configuration_jamba.py` | `c80967434387f78418780fc33d63c1873ab99c4a` |
| Paper: Jamba, arXiv 2403.19887 §2 (Figure 1: `l=8`, `a:m = 1:7`, MoE every `e=2` layers, 16 experts, top-2) | v-latest, read 2026-12-16 |

Line numbers refer to `modeling_jamba.py` unless another file is named.

## Config

| Field | Value | Source |
|---|---|---|
| Layers | 32; attention where `i % 8 == 4` → layers 4, 12, 20, 28. The rest (28) are Mamba-1 | `attn_layer_period 8`, `attn_layer_offset 4`; `configuration_jamba.py:109-112` |
| MoE layers | `i % 2 == 1` → 16 MoE layers; even layers use a dense MLP (14336) | `expert_layer_period 2`, `expert_layer_offset 1`; `configuration_jamba.py:119-125`; L846-853 |
| Hidden | 4096 | |
| Attention | GQA 32 Q / 8 KV, head_dim 128, **no positional encoding**: `apply_rotary_pos_emb` is defined (L91) but no rotary embedding module exists and attention does not call it. Paper §6.5: "Jamba does not Require Explicit Positional Information" | |
| Mamba-1 | inner 2·H = 8192, `d_state 16`, `dt_rank 256`, conv 4, plus RMSNorms on dt, B, C | L644-680 |
| Norm | RMSNorm `weight * x` (L78) | |
| Vocab | 65536, untied | |
| Max context | 262,144 (config); "256K context window" (README L11) | |
| Shipped dtype | BF16 | |

## MoE

| Property | Value | Code |
|---|---|---|
| Routed experts | 16, SwiGLU, intermediate 14336 (same as the dense MLP) | L761-768 |
| Shared experts | none | L815-843 |
| Top-k | 2 | L811 |
| Scoring | softmax over all 16 logits (fp32) | L809-810 |
| Top-k normalisation | **none**: "the selected weights left unnormalized" (docstring L798). Weights are the raw softmax probabilities | L811-812 |
| Bias / groups / scaling | none | |

Interface: `router(h) -> (router_logits, top_k_weights, top_k_index)` (L812) and `experts(h,
top_k_index, top_k_weights)` (L770-775). This matches the transformers 5 contract.

## Parameter count (INFERRED)

H=4096, V=65536, E=16, k=2, I=14336.

- Mamba-1 layer = H·16384 + 8192·4 + 8192 + 8192·(256 + 32) + 256·8192 + 8192 + 8192·16 + 8192 +
  8192·H + 256 + 32 = 105,308,448.
- Attention layer = 41,943,040. Expert = dense MLP = 3·H·I = 176,160,768.
- Total = 2·V·H + 4·attn + 28·Mamba + 16·(16·expert + router) + 16·MLP + norms = **51.570 B**. The
  HF API count of 51,570,323,328 matches exactly.
- Active (incl. `lm_head`) = 11.842 B. Including the embedding table: 12.110 B. The card says "12B
  active parameters (52B total)" (README L9).
- Routed active = 16·2·176.2 M = 5.637 B. Dense = 6.205 B.

## Bytes per token, batch 1 (INFERRED, BF16 = shipped)

Dense 12.41 GB. Routed 11.27 GB. With only 16 large experts, the routed share of per-token bytes
(≈48%) is much higher than in the fine-grained families.

## KV and recurrent state (INFERRED)

- Attention KV: 4 × 2 × 8 × 128 × 2 B = **16,384 B/token** (BF16).
- Mamba-1 SSM state: 28 × 8192 × 16 = 3.67 M elements per sequence. Conv: 28 × 8192 × 3.

## MTP

None.

## Pruning notes

- Remove expert `e`: row `e` of `feed_forward.router.weight [16, 4096]` and index `e` of the
  expert tensors.
- **No top-k renormalisation.** The routed output is `p_i·E_i + p_j·E_j` with `p` the full-softmax
  probabilities. Removing an expert from the softmax raises the probabilities of all remaining
  experts (the softmax denominator shrinks). Masking the expert at selection time only (keeping it
  in the denominator) gives a different result. Pruning experiments must state which one they do.
- Coarse experts (16 × 176 M) make per-expert granularity 10-50× coarser than the fine-grained
  families (Qwen 3.1 M, DeepSeek-V3-style 44 M).
