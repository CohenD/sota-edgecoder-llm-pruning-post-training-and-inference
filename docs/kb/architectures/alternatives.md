# Alternatives to softmax-attention MoE: SSMs, linear attention, hybrids, other conditional compute

Scope: the non-standard sequence mixers and conditional-computation designs that appear in open
MoE and hybrid checkpoints as of December 2026. The list covers:

- selective SSMs (Mamba-1, Mamba-2)
- delta-rule linear attention (Gated DeltaNet, Kimi Delta Attention)
- hybrid layer layouts
- hyper-connections
- learned sparse-attention indexers
- hashed n-gram embeddings
- gated attention and attention sinks
- a few other conditional-compute variants

Every item gives the paper (arXiv id + section) and at least one implementation (file:line at a
pinned commit). Facts about individual families are in their cards (see `README.md`). Derivations
are marked INFERRED and show the arithmetic.

Sources verified on 2026-12-16.

## Sources and pins

| Source | Pin |
|---|---|
| transformers (`TF`) `src/transformers/models/...` | `c80967434387f78418780fc33d63c1873ab99c4a` |
| arXiv 2312.00752, *Mamba: Linear-Time Sequence Modeling with Selective State Spaces* | v-latest, fetched 2026-12-16 |
| arXiv 2405.21060, *Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality* (Mamba-2) | same |
| arXiv 2412.06464, *Gated Delta Networks: Improving Mamba2 with Delta Rule* | same |
| arXiv 2510.26692, *Kimi Linear: An Expressive, Efficient Attention Architecture* | same |
| arXiv 2403.19887, *Jamba: A Hybrid Transformer-Mamba Language Model* | same |
| arXiv 2409.19606, *Hyper-Connections* | same |
| arXiv 2512.24880, *mHC: Manifold-Constrained Hyper-Connections* | same |
| arXiv 2512.02556, *DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models* | same |
| arXiv 2601.07372, *Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models* (Engram) | same |
| arXiv 2505.06708, *Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free* | same |
| HF `zai-org/GLM-5.3-Flash` `config.json` | `46a050bec13002ad29ee795c16e61cf4fa3c4a9c` (license `mit`) |
| HF `moonshotai/Kimi-Linear-48B-A3B-Instruct` `config.json` | `e1df551a447157d4658b573f9a695d57658590e9` (license `mit`) |
| HF `moonshotai/Kimi-K3` `config.json` | `0352df43ab9ad7b90c37b473adbcdda2d4a7a66b` (license `other`) |
| Family cards in this directory (Qwen3-Next, Qwen4, Nemotron-H, Granite, Jamba, gpt-oss, Gemma 4, Llama 4) | pins inside each card |

Where a line number is given without a file, it refers to the file named in that subsection.

## 1. Selective state-space models

### Mamba-1 (S6)

- **Paper.** 2312.00752 §3.2 and Algorithm 2. The SSM parameters `B`, `C` and the step size `Δ`
  become functions of the input, which makes the recurrence *selective*.
- **Reference implementation.** `TF models/mamba/modeling_mamba.py:489` (`MambaMixer`).
- **In an MoE hybrid.** Jamba, `TF models/jamba/modeling_jamba.py:644-680`. The mixer sets up
  `mamba_d_state`, `mamba_d_conv`, `mamba_expand · hidden_size` and `mamba_dt_rank` (L644-648).
  For the AI21-Jamba2-Mini values (`d_state 16`, inner 8192, `dt_rank 256`), see `jamba.md`.

### Mamba-2 (SSD)

- **Paper.** 2405.21060 §2.4, "Recurrent (Linear) Form". `A` is restricted to a scalar times the
  identity, and heads use head dimension P (64 or 128). §7.1 makes the parameter projections
  (`A`, `B`, `C`, `X`) parallel, computed at the start of the block.
- **Reference implementation.** `TF models/mamba2/modeling_mamba2.py:575` (`Mamba2Mixer`).
- **In MoE hybrids:**
  - `TF models/nemotron_h/modeling_nemotron_h.py:586-649` (`NemotronHMamba2Mixer`). The docstring
    (L586-590) states that "A, D are input independent" and "∆, B, C are input-dependent".
  - `TF models/granitemoehybrid/modeling_granitemoehybrid.py:701` (`GraniteMoeHybridMambaLayer`).
  - Head, state and group sizes for Nemotron-3-Nano (64 × 64, `d_state 128`, `n_groups 8`) and
    granite-4.0-h-tiny (48 × 64, `d_state 128`, `n_groups 1`) are in their cards.

## 2. Delta-rule linear attention

### Gated DeltaNet (GDN)

- **Paper.** 2412.06464 §3.1, eq. 10:
  `S_t = S_{t-1} (α_t (I − β_t k_t k_tᵀ)) + β_t v_t k_tᵀ`. A scalar gate `α_t` decays the state,
  and the delta-rule term with strength `β_t` overwrites it. §3.4 describes the block: q and k go
  through a linear projection, a short convolution, SiLU and L2 normalisation.
- **Implementation.** `TF models/qwen3_next/modeling_qwen3_next.py`:
  - The conv and projections are built at L663-687 (`in_proj_qkvz`, `in_proj_ba`, one `dt_bias`
    and one `A_log` **per value head**, L679-685).
  - L770-772: `beta = b.sigmoid()`, `g = -A_log.exp() · softplus(a + dt_bias)`. The decay is one
    scalar per head per token.
  - L774-783: the recurrent kernel is called with `use_qk_l2norm_in_kernel=True` at decode
    (`seq_len == 1`).
- **Qwen4 MoE** uses the same mixer (`TF models/qwen4_moe/modeling_qwen4_moe.py:460-504`).

### Kimi Delta Attention (KDA)

- **Paper.** 2510.26692 §3. The scalar gate is replaced by a fine-grained diagonal gate
  `Diag(α_t)`. The abstract describes KDA as extending "Gated DeltaNet with a finer-grained gating
  mechanism".
- **Implementation.** `TF models/kimi_linear/modeling_kimi_linear.py:321-347`
  (`KimiLinearForgetGate`):
  - Low-rank `f_a_proj` (H → head_dim), then `f_b_proj` (head_dim → `num_heads · head_dim`).
  - `dt_bias` has size `qkv_dim = num_heads · head_dim` (L332).
  - The output is `-exp(A_log) · softplus(g)` (L347), so there is one decay value **per channel**,
    while `A_log` stays per head (L333).
- **Reused in GLM-5.3-Flash.** `TF models/glm5_next/modeling_glm5_next.py:678-679`
  (`Glm5NextTextLinearAttention`, docstring "Kimi-style KDA (Kimi Linear Attention) for
  GLM-5.3-Flash").

### Recurrent state size (INFERRED)

- `qwen4_moe` allocates the recurrent state as
  `(batch, num_v_heads, k_head_dim, v_head_dim)` in the value dtype
  (`modeling_qwen4_moe.py:792-796`).
- Per layer, Qwen4-35B-A3B holds 32 × 128 × 128 = 524,288 elements, which is 1 MiB at BF16.
- 30 GDN layers give 30 MiB per sequence, independent of context length. The conv state is
  additional (not computed here).

## 3. Hybrid layer layouts

All layouts below are read from the pinned `config.json`. Counts are INFERRED by counting
config entries.

| Checkpoint | Recurrent mixer | Recurrent : attention layers | Attention layer positions | Positional encoding in attention layers | Source |
|---|---|---|---|---|---|
| ai21labs/AI21-Jamba2-Mini | Mamba-1 | 28 : 4 (1:7 attention:Mamba) | 4, 12, 20, 28 | none (paper 2403.19887 §6.5) | `jamba.md` |
| ibm-granite/granite-4.0-h-tiny | Mamba-2 | 36 : 4 | 5, 15, 25, 35 | none (`position_embedding_type: nope`) | `granite-hybrid.md` |
| nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 | Mamba-2 | 23 Mamba-2 + 23 MoE + 6 attention blocks | `*` in `hybrid_override_pattern` | none | `nemotron-h.md` |
| Qwen/Qwen3-Coder-Next | GDN | 36 : 12 (3:1) | every 4th (`full_attention_interval 4`) | RoPE, `partial_rotary_factor 0.25` | `qwen3-next.md` |
| Qwen/Qwen4-35B-A3B | GDN | 30 : 10 (3:1) | 3, 7, ..., 39 (sparse QSA) | interleaved M-RoPE, `partial_rotary_factor 0.25` | `qwen4-moe.md` |
| moonshotai/Kimi-Linear-48B-A3B-Instruct | KDA | 20 : 7 | `full_attn_layers` [4, 8, 12, 16, 20, 24, 27] (1-indexed; INFERRED from 20 + 7 = 27 = `num_hidden_layers`) | MLA with `mla_use_nope: true` | config |
| zai-org/GLM-5.3-Flash | KDA | 34 : 11 | 3, 7, ..., 43 (0-indexed `layer_types`, type `deepseek_sparse_attention`) | MLA (`kv_lora_rank 512`, `q_lora_rank 1536`) | config |
| moonshotai/Kimi-K3 | KDA (`text_config.model_type: kimi_linear`) | 69 : 24 | every 4th plus layer 93 (`full_attn_layers`) | `mla_use_nope: true` | config |

- **Jamba paper.** 2403.19887 §2 and Fig. 1 define a block of `l = 8` layers with attention:Mamba
  ratio `a:m = 1:7` and MoE every `e = 2` layers (16 experts, top-2).
- **Kimi Linear paper.** §1 uses a 3:1 KDA:full ratio and reports KV-cache reduction "up to 75%"
  (also in the abstract). §4 uses NoPE for its MLA layers. The released 48B config is 20 KDA : 7
  MLA. The seventh MLA layer is the last layer (27), so the ratio is not exactly 3:1.
- **Kimi-K3** (`model_type kimi_k3`) has no modelling code in transformers at TF `c809674`. The
  facts in the table are config-only. Further config values: `num_hidden_layers 93`,
  `num_experts 896`, `num_experts_per_token 16`, 96 KDA heads × 128, `gate_lower_bound -5.0`,
  `use_full_rank_gate: true`. The HF API `safetensors.total` is 2,779,931,837,184.

### Local/global softmax layouts (not recurrent, for comparison)

| Checkpoint | Local layers | Global layers | Source |
|---|---|---|---|
| openai/gpt-oss-20b | 12 sliding, window 128 | 12 full | `gpt-oss.md` |
| google/gemma-4-26B-A4B-it | 25 sliding, window 1024 | 5 global, K = V, head_dim 512 | `gemma4-moe.md` |
| Llama-4-Scout (mirror config) | 36 chunked (8192) with RoPE | 12 NoPE full | `llama4.md` |

## 4. Hyper-connections (multi-stream residuals)

- **Paper (HC).** 2409.19606 §1, Fig. 2, §2. The single residual stream is replaced by `n`
  parallel streams (expansion rate `n`), with learnable connections that read from and write to
  them.
- **Paper (mHC).** 2512.24880 §1 and §4.1-4.2. The residual-mixing matrix is projected onto the
  Birkhoff polytope (doubly stochastic matrices) with Sinkhorn-Knopp.
- **mHC implementation.** `TF models/glm5_next/modeling_glm5_next.py:300-325`:
  - `pre` and `post` are sigmoid gates (`post = 2·sigmoid(...)`, L312-313).
  - `comb = softmax(...)` (L314), then alternates column and row normalisation for
    `hc_sinkhorn_iters` iterations (L318-321).
  - The streams are collapsed with `pre` for the attention or MLP input (L324).
  - GLM-5.3-Flash config: `mhc: true`, `hc_mult 4`, `hc_sinkhorn_iters 20`. Its
    `quantization_config.modules_to_not_convert` keeps `hyper_connection` and the per-layer
    `hc_*` tensors out of FP8.
- **Gated (non-Sinkhorn) variant in Qwen4.**
  `TF models/qwen4_moe/modeling_qwen4_moe.py:1491-1519` (`Qwen4MoeTextGatedResidual`). The input
  mix is `sigmoid(up(silu(down(x)/hc_count)))` averaged over streams (L1510-1514). The block output
  is injected with `2·sigmoid(Linear/hc_count)` (L1518). There is no doubly stochastic
  constraint. Qwen4 config: `hc_count 4`, `hc_lowrank 256` (see `qwen4-moe.md`).
- **Consequence (INFERRED from the code above).** The residual activation is `hc × H` wide
  (Qwen4: 4 × 2048). The MoE input is a learned mix of streams, not a single residual vector.

## 5. Learned sparse-attention indexers

- **Paper (DSA).** 2512.02556 §2.1:
  - eq. 1, a "lightning indexer": `I_{t,s} = Σ_j w_{t,j} · ReLU(q_{t,j} · k_s)`, with per-query,
    per-head weights `w`;
  - eq. 2: each query attends only to its top-k keys by `I`.

| Variant | Key granularity | Head weighting | Implementation |
|---|---|---|---|
| DeepSeek-V3.2 DSA | one indexer key per token | learned `weights_proj` (H → n_heads) | `TF models/deepseek_v32/modeling_deepseek_v32.py:247-336` (`weights_proj` L275, ReLU L334, weights L336) |
| GLM-5.3-Flash indexer | groups of `index_kpool` (4) tokens compressed into one key by a softmax over learned per-token gates plus a positional bias | learned `weights_proj` | `TF models/glm5_next/modeling_glm5_next.py:1005-1102`. The docstring formula is at L1044-1051, the gates at L1072-1080 and ReLU at L1089-1090. Config: `index_topk 2048`, `index_n_heads 32`, `index_head_dim 128` |
| Qwen4 QSA | RMS-normed mean of 4 consecutive raw keys | **none**: plain sum over heads, `/ sqrt(index_head_dim)` | `TF models/qwen4_moe/modeling_qwen4_moe.py:1292-1359` (sum at L1356-1357) |

All three turn the selected indices into a mask over an ordinary KV cache. The cache still holds
every token, so the indexer reduces attention compute but not KV bytes. For Qwen4 see
`qwen4-moe.md` (L1454-1467 there). For the DeepSeek-V3.2 mask construction see
`build_attention_mask_from_topk` (`modeling_deepseek_v32.py:532`).

## 6. Hashed n-gram embeddings (conditional memory)

- **Paper.** 2601.07372 §2.2. Hashed N-gram lookups use K hash heads per n-gram order, with
  prime-sized tables `M_{n,k}`. The lookup output is gated into the hidden state.
- **Implementation (Qwen4 PLE).** `TF models/qwen4_moe/modeling_qwen4_moe.py`:
  - one head set per n-gram order (L796-799);
  - a distinct prime-sized table per head, just above `ngram_vocab_size_base` (L810-815);
  - multiplicative-XOR hashing of the shifted token ids (L884-896).
  - Gating and conv details are in `qwen4-moe.md`.
  - In Qwen4-35B-A3B the n-gram tables are 20.480B parameters (INFERRED arithmetic in the card),
    matching the model card's "plus 20B n-gram embedding".
- **DeepSeek-V4.1 Engram** is documented separately in `docs/kb/deepseek-v41/` and is not
  repeated here.

## 7. Gated attention

- **Paper.** 2505.06708:
  - The abstract reports that "applying a head-specific sigmoid gate after the Scaled Dot-Product
    Attention (SDPA)" consistently improves performance.
  - §2.2, eq. 5 formalises `Y' = Y ⊙ σ(X W_θ)`, with `X` the pre-normalised hidden state. It lists
    the gate positions: G1 is after the SDPA output, and G2-G4 are after the Q/K/V projections. It
    also lists headwise vs elementwise granularity and head-specific vs shared gates.
- **Implementations of an output gate after attention (position G1):**
  - `TF models/qwen3_next/modeling_qwen3_next.py:301`: `attn_output * sigmoid(gate)`, with the gate
    taken from a doubled `q_proj`.
  - `TF models/qwen4_moe/modeling_qwen4_moe.py:1486`.
  - `TF models/minicpm5_moe/modeling_minicpm5_moe.py:309`, comment "key difference".
  - GDN layers in Qwen3-Next and Qwen4 also apply a gated RMSNorm on the output
    (`Qwen3NextRMSNormGated`, `modeling_qwen3_next.py:685`).

## 8. Attention sinks

- **Implementation.** `TF models/gpt_oss/modeling_gpt_oss.py:241-249`. One learned logit per
  head is concatenated to the attention logits. The logits are max-subtracted and softmaxed, then
  the sink column is dropped (`probs[..., :-1]`). The rows therefore sum to less than 1.
- Paper provenance for this exact formulation was not verified in this task (UNVERIFIED).

## 9. Other conditional-computation variants seen in current checkpoints

- **Parallel dense MLP + MoE in the same layer** (Gemma 4).
  `TF models/gemma4/modeling_gemma4.py:1381-1399`. The dense MLP runs on the pre-normed residual.
  The router reads the residual *before* the MLP (L1388-1390). The two branch outputs are summed
  after separate post-norms (L1386, L1394, L1397).
- **Latent-projected MoE** (Nemotron-H code path).
  `TF models/nemotron_h/modeling_nemotron_h.py:845-850`. When `moe_latent_size` is set, tokens are
  projected H → latent before the experts and back after. The Nemotron-3-Nano config has no
  `moe_latent_size` key, so the identity path is used.
- **Top-1 routing with input-side gating** (Llama 4). Sigmoid of the top-1 logit, applied to the
  expert input, plus an always-on shared expert (see `llama4.md`).
- **Dense first layers.** `first_k_dense_replace` is 1 for Kimi-K2.7 and MiniCPM5 and 3 for
  GLM-5.3-Flash (configs). These layers have no router and are untouched by expert pruning.
- **MoE diffusion LM.** `TF models/diffusion_gemma/modeling_diffusion_gemma.py`:
  - a bidirectional decoder (`self.is_causal = False`, L370);
  - a Gemma-4-style router and experts (L504, L542);
  - self-conditioning on soft embeddings from the previous denoising step (L780-804).
  - Other diffusion LMs appeared in the HF listing (LLaDA2, Nemotron-Labs-Diffusion). They were
    not inspected and no pins were recorded.
- **transformers support for checkpoints seen but not carded, at TF `c809674`:**
  - `kimi_k3` (Kimi-K3) has no `models/` directory.
  - `mimo_v2` (MiMo-V2.6-Flash-RL @ `9ab15d2b55a7c40b0886b26ca22ef3b52f1d9f92`) ships repo code
    via `auto_map`. transformers has a different model type, `mimo_v2_flash`
    (`models/mimo_v2_flash/configuration_mimo_v2_flash.py:48`). Compatibility was not checked.
  - `minimax_m3_vl` (MiniMax-M3.1-Flash @ `ce7f4df87d2e05262f5775f373dac4772f134041`) **is**
    present (`models/minimax_m3_vl/`, `auto/modeling_auto.py:1297`) but was not inspected.
  - None of these is described here.
