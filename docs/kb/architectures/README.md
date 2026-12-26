# Architecture reference cards: open MoE and hybrid families (excluding DeepSeek-V4.1)

Scope: one card per leading open MoE or hybrid family as of December 2026. Each card has:

- pinned checkpoint revision and modelling-code commit
- config table
- router and expert code with line citations
- parameter counts (INFERRED arithmetic, checked against the HF API and the model card)
- bytes per token at batch 1
- KV bytes per token
- MTP or draft heads
- notes relevant to expert pruning
- whether the family matches the transformers 5 MoE interface

This page holds the index, a cross-family comparison table, router families grouped by score and
normalisation semantics, and the transformers interface notes. DeepSeek-V4.1 is documented in
`docs/kb/deepseek-v41/`. Non-attention sequence mixers and other conditional-compute designs are
in `alternatives.md`.

Sources verified on 2026-12-16.

## Sources and pins

| Source | Pin |
|---|---|
| transformers (`TF`) | `c80967434387f78418780fc33d63c1873ab99c4a` (main, 2026-12-16) |
| vLLM (used only in the Llama 4 and Gemma 4 cards) | `2bb0055ea8eb580baa5d77daab5cf565b9c191c7` |
| HF checkpoints | one pinned revision per card (table below) |
| arXiv papers | listed in `alternatives.md` and in the cards that cite them |

Line numbers like `L123` refer to the modelling file named in the citation. Unless a card says
otherwise, that file is `TF src/transformers/models/<type>/modeling_<type>.py`.

## Index

| Card | Representative checkpoint @ revision | License | transformers `model_type` |
|---|---|---|---|
| [qwen4-moe.md](qwen4-moe.md) | `Qwen/Qwen4-35B-A3B` @ `c93e56b88723044caa5fb44d752795e41f7a0cc8` | apache-2.0 | `qwen4_moe` (config from `qwen4_exp`) |
| [qwen3-next.md](qwen3-next.md) | `Qwen/Qwen3-Coder-Next` @ `a7fbcb5c0e12d62a448eaa0e260346bf5dcc0feb` | apache-2.0 | `qwen3_next` |
| [glm4-moe-lite.md](glm4-moe-lite.md) | `zai-org/GLM-4.7-Flash` @ `7dd20894a642a0aa287e9827cb1a1f7f91386b67` | mit | `glm4_moe_lite` |
| [kimi-k2.md](kimi-k2.md) | `moonshotai/Kimi-K2.7-Code` @ `74797c9c62378b951a1f6fcf5c4631024e9b8bef` | other | `kimi_k25` wrapper → `deepseek_v3` text |
| [gpt-oss.md](gpt-oss.md) | `openai/gpt-oss-20b` @ `6cee5e81ee83917806bbde320786a8fb61efebee` | apache-2.0 | `gpt_oss` |
| [llama4.md](llama4.md) | `meta-llama/Llama-4-Scout-17B-16E-Instruct` @ `92f3b1597a195b523d8d9e5700e57e4fbb8f20d3` (gated). The config was read from the unsloth mirror @ `afd8e498c87bda51c7ea8ec68ea2f7c066e6340b` | other | `llama4` |
| [minimax-m2.md](minimax-m2.md) | `MiniMaxAI/MiniMax-M2.7` @ `0a6536713b0b03f3be97494e5cf8d22f668a3164` | other | `minimax_m2` |
| [nemotron-h.md](nemotron-h.md) | `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16` @ `bf77c3174f68ad409e1c2aa60daeb46e32d1c606` | other | `nemotron_h` |
| [granite-hybrid.md](granite-hybrid.md) | `ibm-granite/granite-4.0-h-tiny` @ `791e0d3d28c86e106c9b6e0b4cecdee0375b6124` | apache-2.0 | `granitemoehybrid` |
| [mistral4.md](mistral4.md) | `mistralai/Mistral-Small-4-119B-2603` @ `7ecb947bde3885a67436a956c76681660eb32456` (+ Mixtral-8x7B-Instruct-v0.1 @ `602298b38fe326f77cfaa480a57cd0494aaf3bfb` for contrast) | apache-2.0 | `mistral4`, `mixtral` |
| [jamba.md](jamba.md) | `ai21labs/AI21-Jamba2-Mini` @ `24cbbd23e3df170f254aa601d907cdf416ffd344` | apache-2.0 | `jamba` |
| [gemma4-moe.md](gemma4-moe.md) | `google/gemma-4-26B-A4B-it` @ `4d7ae4984b7db7de8f8457170b3f1a419ee76d52` | apache-2.0 | `gemma4` |
| [gigachat3.md](gigachat3.md) (proxy) | `ai-sage/GigaChat3.1-10B-A1.8B-bf16` @ `189fff27a1dee68473960c3d5bca53e0e07a3191` | mit | `deepseek_v3` |
| [minicpm5-moe.md](minicpm5-moe.md) (proxy) | `openbmb/MiniCPM5-15B-A2.5B` @ `060a32668a2363f99451509bac436c103e7c5268` | apache-2.0 | `minicpm5_moe` |
| [alternatives.md](alternatives.md) | SSMs, GDN/KDA, hybrids, hyper-connections, indexers, n-gram memory, gated attention | | |

## Comparison table

Definitions (INFERRED, same convention in every card):

- "Total" is the text-model parameter count. It excludes vision towers and includes MTP layers only
  where stated.
- "Active" is the parameters touched per token at batch 1. It includes `lm_head` and the selected
  routed and shared experts. It excludes the embedding table, because the lookup reads one row.
  Each card also gives the embedding-inclusive figure.
- "KV B/token" is bytes per token of context for the cache transformers keeps, at BF16. For MLA
  that is the latent plus the RoPE key. Bounded sliding or chunked caches are listed separately.

| Family (checkpoint) | Total | Active | Layers | Sequence mixers | Routed / top-k / shared | Router score → norm → scale | Shipped dtype | KV B/token (BF16) |
|---|---|---|---|---|---|---|---|---|
| Qwen4 (35B-A3B) | 35.017 B core + 20.480 B n-gram tables | 3.302 B | 40 | 30 GDN + 10 sparse (QSA) GQA, 4 hyper-connection streams | 256 / 8 / 1 gated | softmax → renorm → 1.0 | BF16 | 20,480 + 640 indexer |
| Qwen3-Next (Coder-Next) | 79.674 B | 3.564 B | 48 | 36 GDN + 12 gated GQA | 512 / 10 / 1 gated | softmax → renorm → 1.0 | BF16 | 24,576 |
| GLM-4.7-Flash | 29.943 B + 1.278 B MTP | 3.580 B | 47 (+1 MTP) | MLA | 64 / 4 / 1 | sigmoid + sel. bias → renorm → 1.8 | BF16 | 54,144 (latent) |
| Kimi-K2.7-Code | 1.0264 T | 31.69 B | 61 (1 dense) | MLA | 384 / 8 / 1 | sigmoid + sel. bias (grouped code) → renorm → 2.827 | routed INT4 g32, rest BF16 | 70,272 (latent) |
| gpt-oss-20b | 20.915 B | 3.608 B | 24 | 12 sliding(128) + 12 full GQA, sinks | 32 / 4 / 0 | top-k on biased logits → softmax over k | experts MXFP4, rest BF16 | 24,576 (full layers) |
| Llama 4 Scout (mirror cfg) | 107.770 B | 16.138 B | 48 | 36 chunked RoPE + 12 NoPE GQA | 16 / 1 / 1 | top-1 on logits → sigmoid (applied to expert input) | BF16 | 49,152 (global layers) |
| MiniMax-M2.7 | 228.690 B | 10.416 B | 62 | full GQA | 256 / 8 / 0 | sigmoid + sel. bias → renorm (always) → 1.0 | FP8 block 128 | 253,952 |
| Nemotron-3-Nano-30B-A3B | 31.578 B | 3.228 B | 52 blocks | 23 Mamba-2 + 6 NoPE GQA (+23 MoE blocks) | 128 / 6 / 1 | sigmoid + sel. bias → renorm → 2.5 | BF16 | 6,144 |
| Granite-4.0-H-Tiny | 6.939 B | 1.465 B | 40 | 36 Mamba-2 + 4 NoPE GQA | 64 / 6 / 1 | top-k on logits → softmax over k | BF16 | 8,192 |
| Mistral-Small-4-119B | 118.973 B | 6.096 B | 36 | MLA | 128 / 4 / 1 | softmax (grouped code) → renorm → 1.0 | FP8 per-tensor | 23,040 (latent) |
| Jamba2-Mini | 51.570 B | 11.842 B | 32 | 28 Mamba-1 + 4 NoPE GQA | 16 / 2 / 0 (MoE every 2nd layer) | softmax → top-k, **no renorm** | BF16 | 16,384 |
| Gemma 4 26B-A4B | 25.233 B | 3.823 B | 30 | 25 sliding(1024) + 5 global (K = V) | 128 / 8 / dense MLP in parallel | softmax → renorm → × per-expert scale | BF16 | 20,480 global + 204,800 sliding (bounded to 1024 tokens) |
| GigaChat3.1-10B-A1.8B (proxy) | 10.673 B + 0.807 B MTP | 1.628 B | 26 (+1 MTP) | MLA (no q-LoRA) | 64 / 4 / 1 | sigmoid + sel. bias → renorm → 1.0 | BF16 | 29,952 (latent) |
| MiniCPM5-15B-A2.5B (proxy) | 15.003 B | 2.505 B | 28 (1 dense) | gated GQA | 160 / 16 / 1 | sigmoid + sel. bias → renorm → 3.66 | BF16 | 28,672 |

The per-row sources (config keys, code lines, HF API counts and model-card lines) are in the
cards. Positional encoding is per card. Granite (`position_embedding_type: nope`), Jamba and
Nemotron attention layers use none.

## Router families

All citations are `TF c809674`. "Selection bias" means a per-expert bias that is added only when
choosing the top-k. The combine weights are gathered from the unbiased scores.

**A. Softmax over all experts, then top-k, then renormalise over k.**

- Qwen4: `qwen4_moe/modeling_qwen4_moe.py:714-718`.
- Qwen3-Next: `qwen3_next/modeling_qwen3_next.py:928-932`.
- Mixtral: `mixtral/modeling_mixtral.py:107-109`.
- Mistral 4 uses the DeepSeek-style group-limited code path with softmax scores (L148) and
  `routed_scaling_factor` 1.0 (L166). See `mistral4.md` for the group settings.
- Gemma 4 (`gemma4/modeling_gemma4.py:1307-1320`) multiplies the renormalised weights by a learned
  `per_expert_scale` (L1320). Its router input is the RMS-normed residual times a learned scale
  (`gemma4-moe.md`).

**B. Softmax over all experts, then top-k, no renormalisation.**

- Jamba: `jamba/modeling_jamba.py:809-812`.
- The weights are raw full-softmax probabilities, so their sum depends on k and on the logits.

**C. Top-k on raw logits, then softmax over the k selected.**

- gpt-oss, router with bias: `gpt_oss/modeling_gpt_oss.py:124-128`.
- Granite hybrid, no bias, fp32 logits: `granitemoehybrid/modeling_granitemoehybrid.py:958-961`.
- The weights always sum to 1 over the selected set.

**D. Sigmoid with selection bias, then renormalise, then routed scale.**

- DeepSeek-V3 code, `deepseek_v3/modeling_deepseek_v3.py:135-158`:
  - sigmoid L136;
  - bias added for selection L137;
  - group mask, then top-k;
  - gather from unbiased scores;
  - `norm_topk_prob` with `+1e-20`;
  - `× routed_scaling_factor`.
- Users of this code: Kimi-K2.7 (scale 2.827) and GigaChat3.1 (scale 1.0).
- Same semantics in separate files:
  - GLM-4.7-Flash, `glm4_moe_lite/modeling_glm4_moe_lite.py:376-397`, scale 1.8.
  - Nemotron-H, `nemotron_h/modeling_nemotron_h.py:884-905`, scale 2.5.
  - MiniCPM5, `minicpm5_moe/modeling_minicpm5_moe.py:121-142`, scale 3.66.
- GLM-5.3-Flash's config declares the same scheme (`scoring_func sigmoid`, `topk_method noaux_tc`,
  scale 2.5; see `alternatives.md`).

**E. Sigmoid with selection bias, always renormalise, no scale.**

- MiniMax-M2: `minimax_m2/modeling_minimax_m2.py:56-62`. The bias is a buffer on the MoE block,
  passed in.

**F. Top-1 on raw logits, then sigmoid of the selected logit, no renormalisation.**

- Llama 4: `llama4/modeling_llama4.py:150-155`.
- The score scales the expert *input*, not the output, and an always-on shared expert is added
  (`llama4.md`).

Consequence (INFERRED from the code above). The families differ in how combine weights change
when an expert is removed or k is lowered:

- In A, C, D and E the surviving weights are renormalised to sum to 1. In D they then get the
  routed scale.
- In B the surviving weights are not renormalised.
- In F the single weight is independent of the other experts.

## transformers 5 MoE interface

Contract used by the routing code in this project: `gate(h) -> (logits, weights, indices)` and
`experts(h, indices, weights)`. Facts at `TF c809674`:

- **Families that match:** every family above except Llama 4. Each card's "Interface" section
  cites the router `return` line and the experts `forward` signature.
  - **Llama 4** returns a dense `[T, E]` score matrix and applies scores to the expert input (see
    `llama4.md`).
  - **gpt-oss** matches the signature, but its eager loop uses `one_hot(num_classes=E)`
    (`gpt_oss/modeling_gpt_oss.py:93`) and stores gate and up interleaved (see `gpt-oss.md`).
- **Eager sentinel.** Most eager expert loops use `one_hot(num_classes=E+1)` and skip index `E`,
  e.g. `qwen4_moe/modeling_qwen4_moe.py:684`.
- **Default backend.** `experts_implementation` defaults to `"auto"`. It picks `grouped_mm` or
  `batched_mm` and falls back to eager (`modeling_utils.py:1894-1916`).
- **Sentinel indices in the fused backends.** An index `≥ E` is masked and clamped only when
  `self._is_expert_parallel` (`integrations/moe.py:172-179` for batched_mm, `529-532` for
  grouped_mm). Outside expert parallelism an index `E` reaches `gate_up_proj[expert_ids]`
  unclamped (INFERRED from the code). The portable way to disable a slot is therefore the
  duplicate top-1 index with weight 0, not index `E`.
- **Checkpoint fusion.** Per-expert `gate_proj`/`up_proj`/`down_proj` tensors are merged at load
  into `gate_up_proj [E, 2I, H]` (gate then up along dim 1) and `down_proj [E, H, I]` by the
  `qwen2_moe` converter (`conversion_mapping.py:1550-1564`). Aliases:
  - `minimax_m2 → mixtral` (L52)
  - `deepseek_v3 → qwen2_moe` (L57)
  - `glm4_moe_lite → qwen2_moe` (L62)
  - `qwen3_next → qwen2_moe` (L73)
  - `granitemoehybrid → granitemoe` (L114)
  - `minicpm5_moe` = `qwen2_moe` plus `q_proj → q_gate_proj` (L2523-2526)

  Expert-row surgery on a loaded model therefore indexes dim 0 of the fused tensors. Surgery on
  a checkpoint edits per-expert tensor names.

## Landscape models seen but not carded

Found in HF listings on 2026-12-16. Config read where a revision is given. Not analysed further.

| Repo @ revision | `model_type` | transformers at `c809674` |
|---|---|---|
| `Qwen/Qwen3.6-35B-A3B` @ `345d467b117d1fd5eda9b879a5988de9ae5f47a7` | `qwen3_5_moe` | present |
| `Kwaipilot/KAT-Coder-V2.5-Dev` @ `7be56fe773e72b6f5ca93c1ae45d828ddb893922` | `qwen3_5_moe` (fine-tune) | present |
| `Qwen/Qwen3.8-Flash-Next` @ `812d96e10a0dd82b69d749e68693698cf6c36daa` | `qwen4_exp` | present |
| `zai-org/GLM-5.3-Flash` @ `46a050bec13002ad29ee795c16e61cf4fa3c4a9c` | `glm5_next` | present (facts in `alternatives.md`) |
| `moonshotai/Kimi-Linear-48B-A3B-Instruct` @ `e1df551a447157d4658b573f9a695d57658590e9` | `kimi_linear` | present (facts in `alternatives.md`) |
| `moonshotai/Kimi-K3` @ `0352df43ab9ad7b90c37b473adbcdda2d4a7a66b` | `kimi_k3` | absent |
| `MiniMaxAI/MiniMax-M3.1-Flash` @ `ce7f4df87d2e05262f5775f373dac4772f134041` | `minimax_m3_vl` | present, not inspected |
| `XiaomiMiMo/MiMo-V2.6-Flash-RL` @ `9ab15d2b55a7c40b0886b26ca22ef3b52f1d9f92` | `mimo_v2` (repo code) | only `mimo_v2_flash` present |
| `stepfun-ai/Step-3.7-Flash` @ `5f6244077ac62e04eec3f320501ff8c2b293373a` | `step3p7` | present, not inspected |
| `ibm-granite/granite-4.2-30b` @ `9e668ce1c538387ef24d3644e9b0606647762636` | `granite` (dense) | present, not MoE |

Also seen in listings without a pinned config: ERNIE-5.5-Flash, Hy4-flash, Ling-3.x, GigaChat4,
Nemotron-3-Super/Ultra, Mistral-Large-4, and diffusion LMs (LLaDA2, Nemotron-Labs-Diffusion).

## Pitfalls found while building the cards

- **GLM-4.7-Flash.** `model.safetensors.index.json` `metadata.total_size` equals the parameter
  count, not bytes (`glm4-moe-lite.md`).
- **Gemma 4 26B-A4B.** The index `total_parameters` disagrees with the HF API count
  (`gemma4-moe.md`).
- **Mistral-Small-4.** `max_position_embeddings` is 1,048,576 in the config, while the model card
  states 256k (`mistral4.md`). The repo ships two weight layouts.
- **Llama 4.** `no_rope_layers[i] == 1` means the layer *uses* RoPE
  (`llama4/modeling_llama4.py:321`).
- **`deepseek_v3` MTP.** `_keys_to_ignore_on_load_unexpected` is hard-coded to layer index 61
  (`deepseek_v3/modeling_deepseek_v3.py:539`). GigaChat's MTP keys (`model.layers.26.*`) are
  therefore reported as unexpected rather than silently ignored (`gigachat3.md`).
- **MiniMax-M2.7.** The config sets `use_mtp`, but the checkpoint index has no MTP tensors
  (`minimax-m2.md`).
- **Qwen4 QSA indexer.** It has no learned per-head weights, unlike DSA (`alternatives.md` §5).
- **Nemotron-3-Nano.** The INFERRED total differs from the HF API count by 2,944 parameters. The
  difference is not resolved (`nemotron-h.md`).
