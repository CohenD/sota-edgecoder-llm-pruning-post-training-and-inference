---
name: deepseek-v41
description: >-
  Source-grounded facts about DeepSeek-V4.1-Flash(-1214): layers and tensor shapes, router math
  (sqrt-softplus, selection-only bias), compressed sparse attention and KV bytes, Engram, the
  DSpark draft head, MXFP4/FP8 numerics, checkpoint conversion, text-only removal, prompt and tool
  format, and runtime (vLLM/SGLang/llama.cpp/MLX) support. Use before any estimate, code or claim
  that depends on V4.1 internals.
license: Apache-2.0
metadata:
  kb: docs/kb/deepseek-v41/
  revision: 1589ebaad349c28fa53ee02584ff0b48c1728522
---

# DeepSeek-V4.1-Flash(-1214): architecture skill

**Authority order:**
1. The pinned checkpoint `deepseek-ai/DeepSeek-V4.1-Flash-1214` @ `1589ebaa…`: `config.json`,
   `inference/*.py` and the safetensors headers.
2. Runtimes at the pinned commits in the KB.
3. Verified papers.
4. Nothing else.

Never fill gaps from DeepSeek-V3 or V4 memory. The router, attention and residual stream all
differ. Generic skills never override this KB.

## Core facts (verified; details and citations in the KB)
| Item | Value |
|---|---|
| Layers / hidden size | 40 / 5120. Hyper-connections: 4 residual copies (`hc_mult=4`), Sinkhorn mixing |
| Causal encoder-decoder (CED) | Tech report §2.2: layers 0–19 are a causal encoder, 20–39 the decoder. Layer 20's single cache (built from the residual stream after layer 19) serves every decoder layer. No cross-attention; all attention is causal. Matters for prefill cost and for any layer removal (`text_only_and_removal.md` §3) |
| MoE | 384 routed experts top-6 + 1 shared expert per layer; SwiGLU, intermediate 2304 |
| Router | sqrt-softplus scores. The `noaux_tc` bias is used **only to select** experts. Weights come from unbiased scores, are renormalized over the selected set, then × 1.5 |
| Attention | One 512-d KV latent, 64 query heads, sliding window 128 in every layer. Long-range KV is produced only by layers 2, 8, 14 (2:1 compressed) and 20 (1:1); the other layers reuse it. Indexer picks top-512 |
| Engram | Layers 1 and 14. N-gram hash lookups that depend only on token ids, so they can be prefetched. Tables total 188.8 GiB (FP8) |
| DSpark | 3 stages (`mtp.*`). Drafts a block of 5 tokens per pass. Each stage is an MoE with 128 experts, top-3. The reference repo has the forward pass but no speculation loop |
| Storage | Routed experts MXFP4 (4.25 b), 18,800,640 B each. Total 475.24 GiB, of which experts are 268.95 GiB and Engram 188.83 GiB |
| Per-token bytes (batch 1, native) | Dense ≈ 8.5 GB > routed ≈ 4.5 GB, so cutting k alone saves little |
| Runtimes | Stock transformers 5.27.1 has `deepseek_v4`, not `deepseek_v41` |

## Where to look (read only the file you need)
| Question | KB file |
|---|---|
| Forward pass, shapes per layer | `docs/kb/deepseek-v41/arch_layer_by_layer.md` |
| Gate math; what to renormalize when changing k or removing experts | `routing_math.md` |
| What is cached per token; KV bytes at 128K / 500K / 1M | `kv_cache_and_attention.md` |
| Engram hashing, sizes, prefetch/offload | `engram.md` |
| DSpark draft/verify, what it shares with the backbone | `dspark_mtp.md` |
| Dtypes, scale formats, kernels, `convert.py`, byte inventory | `numerics_and_checkpoint.md` |
| Dropping vision; what must not be dropped | `text_only_and_removal.md` |
| Chat template, thinking modes, reasoning effort, tool calls | `prompt_encoding_and_tools.md` |
| Flash vs -1017 vs -1214 | `flash_vs_1214.md` |
| vLLM recipe and implementation | `vllm.md` |
| SGLang / llama.cpp / MLX / transformers support | `sglang_llamacpp_mlx.md` |
| Where to patch routing, quantization, KV or spec decoding in each engine | `runtime_source_map.md` |
| Every class and function in the reference code | `source_map.md` |
| Papers and reports | `papers_and_reports.md` |
| Unresolved questions and known discrepancies | `open_questions.md` |

Experimental findings about V4.1 (measurements, ablations) are private:
`private/kb/deepseek-v41/`.

## Rules when using this skill
- Cite as `inference/model.py:L…`, `config.json:<key>`, `tensors.json:<name>`, or a runtime
  file at its pinned SHA.
- Label anything inferred as INFERRED. Say "unknown" when the sources are silent.
- Check `open_questions.md` before relying on a subtle detail, such as the KV storage format,
  the speculation acceptance rule, or the YaRN mscale.
- A new checkpoint revision needs a new verification pass (diff `config.json` and
  `inference/`). Record it in the KB's `CHANGELOG.md`.
- For deeper work, delegate to the `deepseek-architect` agent.
