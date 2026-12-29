---
name: ml-methods-kb
description: >-
  Source-grounded method references with paper equations and pinned code: pruning (magnitude,
  SparseGPT, Wanda, N:M, structured/depth/width, MoE expert pruning and merging), low-rank and
  model merging, quantization algorithms (GPTQ, AWQ, HQQ) and formats (MXFP4, NVFP4, FP8, GGUF),
  distillation (forward vs reverse KL, on-policy), PEFT (LoRA, QLoRA, DoRA), RL and preference
  training (PPO, DPO, GRPO, RLVR), forgetting, speculative decoding (exact acceptance, EAGLE,
  Medusa, MTP), long-context and KV (GQA, MLA, YaRN, sinks, KV compression), serving and
  offload. Use when implementing, comparing or critiquing any of these methods.
license: Apache-2.0
metadata:
  kb: docs/kb/methods/
---

# ML methods knowledge base

Read the reference before implementing or citing a method. Each file gives the objective with
equation/algorithm numbers, defaults, the reference implementation at a pinned SHA, common
misstatements checked against the primary source, and INFERRED notes on MoE applicability.

| Question | File |
|---|---|
| Magnitude, SparseGPT, Wanda (metric and comparison group), N:M | `docs/kb/methods/compression/unstructured_and_semistructured_pruning.md` |
| Structured, depth/width, head pruning, Minitron | `docs/kb/methods/compression/structured_pruning_and_depth_width.md` |
| MoE expert pruning, merging, decomposition, dynamic skipping | `docs/kb/methods/compression/moe_expert_pruning_and_merging.md` |
| SVD-style compression; task arithmetic, TIES, DARE, soups | `docs/kb/methods/compression/low_rank_and_model_merging.md` |
| GPTQ, AWQ, HQQ, SmoothQuant, QAT | `docs/kb/methods/compression/quantization_algorithms.md` |
| MX (MXFP4/6/8), NVFP4, FP8, GGUF block structs; effective bits | `docs/kb/methods/compression/quantization_formats.md` |
| KD: forward vs reverse KL, sequence-level, on-policy (GKD), TRL trainers | `docs/kb/methods/training/distillation.md` |
| LoRA, QLoRA (NF4, double quant), DoRA; PEFT on MoE experts/routers | `docs/kb/methods/training/peft.md` |
| PPO, DPO, GRPO and variants, RLVR, MoE routing replay; TRL defaults | `docs/kb/methods/training/preference_and_rl.md` |
| Catastrophic forgetting, recovery fine-tuning, capability regression | `docs/kb/methods/training/forgetting_and_capability_preservation.md` |
| Exact speculative sampling, notation pitfalls, Medusa/EAGLE/MTP, verification cost on MoE | `docs/kb/methods/inference/speculative_decoding.md` |
| MQA/GQA/MLA KV bytes, sinks, KV quantization/eviction, RoPE scaling and YaRN mscale | `docs/kb/methods/inference/long_context_and_kv.md` |
| PagedAttention, batching, prefix caching, MoE offload (llama.cpp, kTransformers), roofline | `docs/kb/methods/inference/serving_systems.md` |

## Rules
- Cite the reference's primary source (paper section/equation or code path at the SHA), not the
  KB file, in anything public.
- Library defaults change: the KB records them at a pinned SHA. Re-check before relying on a
  default in a new run.
- If a file in the table does not exist yet, say so; do not fill the gap from memory.
