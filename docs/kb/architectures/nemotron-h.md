# Nemotron-H (NVIDIA-Nemotron-3-Nano-30B-A3B): architecture reference card

Scope: `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16` (`nemotron_h`). It is a Mamba-2 / MoE /
attention hybrid in which **each layer holds exactly one mixer**. The MoE uses non-gated squared-ReLU
experts and a DeepSeek-style sigmoid router. Larger siblings found on the Hub (Nemotron-3-Super-120B-A12B,
Nemotron-3-Ultra-550B-A55B, Nemotron-3.5-Lightning-30B-A3B) are not pinned here.

Sources verified on 2026-12-16.

| Source | Pin |
|---|---|
| Checkpoint `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16` (license `other` / `nvidia-nemotron-open-model-license`) | `bf77c3174f68ad409e1c2aa60daeb46e32d1c606` |
| `config.json`, `model.safetensors.index.json`, `README.md` | same |
| HF API `?blobs=true` | same |
| transformers (`TF`) `src/transformers/models/nemotron_h/modeling_nemotron_h.py`, `configuration_nemotron_h.py` | `c80967434387f78418780fc33d63c1873ab99c4a` |

Line numbers refer to `modeling_nemotron_h.py` unless another file is named.

## Config

| Field | Value | Source |
|---|---|---|
| Layers | 52 blocks. `hybrid_override_pattern` `MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME` → 23 Mamba-2 (`M`), 23 MoE (`E`), 6 attention (`*`) | mapping `{"M": linear_attention, "E": moe, "*": full_attention, "-": mlp}` (`configuration_nemotron_h.py:279-281`, L169-174) |
| Block structure | `x + mixer(RMSNorm(x))` with one mixer per block | L1043-1066 |
| Hidden | 2688 | |
| Attention | GQA 32 Q / 2 KV, head_dim 128, **no positional encoding** (q,k go straight to the cache and attention, L1008-1013) | |
| Mamba-2 | 64 heads × 64 head dim (inner 4096), `ssm_state_size 128`, `n_groups 8`, conv kernel 4, chunk 128; gated RMSNorm in groups of 4096/8 = 512 | L586-649, L56-75 |
| Norm | RMSNorm `weight * x` | L740-760 |
| Vocab | 131072, untied | |
| Max context | 262,144 | |
| Shipped dtype | BF16 (HF API: 31,577,934,400 BF16 + 5,888 F32) | |

The model card (README L89) says: "23 Mamba-2 and MoE layers, along with 6 Attention layers. Each
MoE layer includes 128 experts plus 1 shared expert, with 6 experts activated per token. The model
has 3.5B active parameters and 30B parameters in total."

## MoE

| Property | Value | Code |
|---|---|---|
| Routed experts | 128, intermediate 1856 | L787-798 |
| Expert FFN | **non-gated**: `down(relu²(up(x)))`. Only `up_proj [E, I, H]` and `down_proj [E, H, I]` | L796-798, L815-817; `mlp_hidden_act: relu2`; decorator `has_gate=False` (L776) |
| Shared expert | 1 non-gated MLP, intermediate 3712, ungated | L842, L864 |
| Top-k | 6 | L900 |
| Scoring | sigmoid of fp32 logits | L883-884 |
| Selection bias | `e_score_correction_bias`, selection only | L885, L900-901 |
| Grouped routing | `n_group 1`, `topk_group 1` (no-op) | L886-899 |
| Top-k normalisation | yes (`norm_topk_prob: true`) | L902-904 |
| Routed scaling | ×2.5 | L905 |
| Latent MoE projection | supported (`moe_latent_size`), unused here (`None` → `Identity`) | L845-850 |

Interface: `gate(h) -> (router_logits, topk_weights, topk_indices)` (L906) and `experts(h, idx, w)`
(L802). This matches the transformers 5 contract, but the experts have no gate projection.

## Parameter count (INFERRED)

H=2688, V=131072, E=128, k=6, I=1856, I_shared=3712.

- Mamba-2 layer = H·(4096 + 6144 + 64) + conv (6144·4 + 6144) + 3·64 + 4096 (norm) + 4096·H = 38,742,208,
  where conv_dim = 4096 + 2·8·128 = 6144.
- Attention layer = H·4096 + 2·H·256 + 4096·H = 23,396,352.
- Expert = 2·H·I = 9,977,856. MoE layer = 128·expert + 128·H + 128 + 2·H·3712 = 1.297 B.
- Total = 2·V·H + 23·Mamba + 23·MoE + 6·attn + 52 norms + final norm = 31,577,940,288. The HF API
  count is 31,577,937,344, a residual of 2,944 (= 23 × 128) that this card has not
  resolved. A header-only shape inventory would settle it.
- Active (incl. `lm_head`) = **3.228 B**. Including the embedding table: 3.580 B. The card's "3.5B
  active" matches the embedding-inclusive figure. Routed active = 23·6·9.98 M = 1.377 B.

## Bytes per token, batch 1 (INFERRED, BF16 = shipped)

Dense 1.851 B → 3.70 GB. Routed 1.377 B → 2.75 GB.

## KV and recurrent state (INFERRED)

- Attention KV: 6 layers × 2 × 2 × 128 × 2 B = **6,144 B/token** (BF16).
- Mamba-2 SSM state per sequence: 23 × 64 heads × 64 × 128 = 12.06 M elements. Config
  `mamba_ssm_cache_dtype: float32` → 48.2 MB. Conv state: 23 × 6144 × 3 elements.

## MTP

None in this checkpoint (no `mtp.*` tensors). transformers ignores `mtp.*` keys
(`_keys_to_ignore_on_load_unexpected = [r"mtp.*"]`, L1121), and the config class has
`mtp_layers_block_type` (`configuration_nemotron_h.py:60`) for checkpoints that ship one.

## Pruning notes

- Tensor names use `backbone.layers.N.mixer.*` (not `model.layers.N.mlp.*`). Remove expert `e`:
  row `e` of `mixer.gate.weight [128, 2688]`, element `e` of `mixer.gate.e_score_correction_bias`,
  and `mixer.experts.e.{up,down}_proj.weight`.
- Normalise, then ×2.5 (L902-905). Total routed mass stays 2.5 after removal.
- Expert-merging code that assumes `gate_up_proj` (two matrices concatenated) does not apply: there
  is one up matrix with a squared-ReLU activation.
- Only 23 of 52 blocks are MoE. MoE and Mamba-2 alternate, so per-layer expert statistics have
  no attention or Mamba sublayer in the same block.
