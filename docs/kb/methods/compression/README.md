# Compression method references: index

**Scope:** source-grounded references for model-compression methods. Every file:
- gives paper equations, algorithm and section numbers;
- gives paper defaults versus reference-code defaults, with code pinned to a commit and line
  ranges;
- reports MoE-specific behaviour where the paper has any;
- lists "common misstatements" checked against the primary source;
- labels the author's own reasoning INFERRED.

**Sources verified on 2026-12-16.** Pins are listed at the top of each file.

These files describe public methods only. They contain no project results.

## Files

| File | Covers |
|---|---|
| `unstructured_and_semistructured_pruning.md` | magnitude, SparseGPT (2301.00774), Wanda (2306.11695), RIA (code-level), N:M / 2:4 sparsity and its metadata cost |
| `structured_pruning_and_depth_width.md` | LLM-Pruner (2305.11627), SliceGPT (2401.15024), ShortGPT (2403.03853), angular-distance layer removal (2403.17887), Minitron (2407.14679, 2408.11796), head pruning (1905.10650) |
| `moe_expert_pruning_and_merging.md` | expert-pruning criteria (frequency, router mass, EAN, REAP, MAN/MSAN, HOPE, RAZOR, EASY-EP, NAEE, OptEP, AIMER, Super Experts), expert merging (MC-SMoE, HC-SMoE, REAM, Sub-MoE, PuzzleMoE), MoE-I², post-pruning repair, dynamic skipping |
| `low_rank_and_model_merging.md` | FWSVD (2207.00112), ASVD (2312.05821), SVD-LLM (2403.07378), rank arithmetic; task arithmetic (2212.04089), TIES (2306.01708), DARE (2311.03099), model soups (2203.05482), mergekit internals |
| `quantization_algorithms.md` | GPTQ (2210.17323), AWQ (2306.00978), HQQ (blog + code), SmoothQuant (2211.10438), QuIP# (2402.04396), AQLM (2401.06118), QAT basics (1712.05877, 2305.17888) |
| `quantization_formats.md` | OCP MX v1.0 (MXFP8/6/4, MXINT8, E8M0), NVFP4 (two-level scaling), FP8 E4M3/E5M2, every GGUF block struct at a pinned llama.cpp SHA, effective-bpw arithmetic, llama.cpp mixed recipes (Q4_K_M, MXFP4_MOE) |

## Which method for which question

| Question | Start with | Section |
|---|---|---|
| Which whole experts can be removed from a routed MoE, and by what score? | MAN family table, REAP, HOPE | `moe_expert_pruning_and_merging.md` §1–§4 |
| Prune or merge experts? | REAP's argument against merging, plus the merging table | `moe_expert_pruning_and_merging.md` §2, §5 |
| How do I repair a model after removing experts (router, replacement output)? | post-mask methods | `moe_expert_pruning_and_merging.md` §7 |
| Can I skip experts per token instead of deleting them? | NAEE dynamic skipping; the static-k baseline | `moe_expert_pruning_and_merging.md` §8 |
| Make individual matrices sparse without retraining? | SparseGPT (reconstruction) vs Wanda (score only) | `unstructured_and_semistructured_pruning.md` §2–§3 |
| Does 2:4 sparsity actually save memory or time? | N:M section, metadata arithmetic | `unstructured_and_semistructured_pruning.md` §5 |
| Remove whole layers? | ShortGPT BI vs angular distance; Minitron contiguous-block finding | `structured_pruning_and_depth_width.md` §3–§4 |
| Shrink width (channels, heads, `d_model`)? | LLM-Pruner, SliceGPT, Minitron activation importance | `structured_pruning_and_depth_width.md` §1, §2, §4 |
| Recover quality after pruning with distillation? | Minitron KD loss and teacher correction | `structured_pruning_and_depth_width.md` §4 |
| Factorise matrices into low rank, and at what rank does it pay off? | rank arithmetic; SVD-LLM whitening | `low_rank_and_model_merging.md` §0, §3 |
| Combine two fine-tunes of the same base? | task arithmetic, TIES, DARE; mergekit defaults | `low_rank_and_model_merging.md` §4–§8 |
| 4-bit weight-only PTQ with calibration data? | GPTQ vs AWQ | `quantization_algorithms.md` §1–§2 |
| 4-bit weight-only PTQ without calibration data? | HQQ | `quantization_algorithms.md` §3 |
| W8A8 with activation outliers? | SmoothQuant | `quantization_algorithms.md` §4 |
| Around 2 bits per weight? | QuIP#, AQLM (codebook overhead arithmetic) | `quantization_algorithms.md` §5–§6 |
| Training with quantization in the loop? | Jacob et al. simulated quantization; LLM-QAT | `quantization_algorithms.md` §7 |
| How many bits per weight does format X really cost? | `bpw = d + w/k` and the GGUF tables | `quantization_formats.md` §1–§4 |
| MXFP4 vs NVFP4? | scale type, block size, per-tensor scale | `quantization_formats.md` §1–§2, §4.4 |
| What is inside a Q4_K_M or MXFP4_MOE GGUF? | llama-quant recipe rules | `quantization_formats.md` §5 |

## Related knowledge bases
- `docs/kb/deepseek-v41/`: model-specific facts (router math, native FP4/FP8 layouts) referred to
  in the MoE applicability notes.
- `docs/research/prior_art.md`: project prior-art matrix. The MoE file adds method-level detail
  and records where its findings differ (`moe_expert_pruning_and_merging.md` §9).

## Known gaps
- **RIA:** equation numbers are UNVERIFIED. The paper (OpenReview) could not be opened, so the
  section is cited from code.
- **MoE-I²:** no reference code. The linked repository was empty at fetch time.
- **Venues:** not verified except AWQ (MLSys, stated in the paper). arXiv metadata requests were
  rate-limited.
- **Code not inspected:** ShortGPT, Minitron, Michel et al., QuIP#, NVIDIA cuBLAS/TensorRT
  NVFP4. Statements about these come from the papers or blog only.
