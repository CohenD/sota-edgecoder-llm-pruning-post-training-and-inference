# Inference methods: index

**Scope.** Source-grounded references for inference acceleration: speculative decoding, KV-cache
and long-context methods, and serving systems including MoE expert offload. Every statement cites
a primary source (arXiv id with section, equation or algorithm, or repo @ SHA with file:lines).
Anything marked INFERRED is reasoning, with the arithmetic shown. Public, verified facts only:
no project results or plans.

**Sources verified on 2026-12-16.** Pins are listed at the top of each file. Code pins used here:
- vllm-project/vllm `2bb0055ea8eb580baa5d77daab5cf565b9c191c7`
- sgl-project/sglang `e7ff651c693ba4dcad6fb39dea157f1bbfaf5886`
- ggml-org/llama.cpp `e24105dc935c74598eb405540d3b7b37a68df1c3`
- SafeAILab/EAGLE `cb7e0841fe0c206c6ed74a197ad5e2a1f13f5a2b`
- kvcache-ai/ktransformers `9247536b9995e4354ca514cb5fe2dc68bcc079f8`

| File | Covers |
|---|---|
| [speculative_decoding.md](speculative_decoding.md) | Leviathan/Chen exact speculative sampling (acceptance, residual, E[tokens] under i.i.d. α, walltime factor); typical (lossy) acceptance; Medusa; EAGLE / EAGLE-2 / EAGLE-3; DeepSeek-V3 MTP as drafter; lookahead and n-gram drafting; DFlash block-diffusion drafting; tree attention; sourced MoE verification-cost findings (EAGLE §4.1, Cascade, expert-union latency model); vLLM/SGLang code map |
| [long_context_and_kv.md](long_context_and_kv.md) | MQA, GQA (uptraining), MLA (latent KV, decoupled RoPE, absorbed MQA mode); per-token KV byte formulas with worked examples; sliding window and StreamingLLM sinks; KIVI; H2O and SnapKV; PI, NTK-aware, NTK-by-parts, YaRN (temperature formula and vLLM implementation), Dynamic scaling; DeepSeek Sparse Attention and its cache layout in vLLM |
| [serving_systems.md](serving_systems.md) | Orca continuous batching; PagedAttention and vLLM prefix caching; RadixAttention and cache-aware scheduling; Sarathi / Sarathi-Serve chunked prefill; GShard and DeepSpeed-MoE expert parallelism; MoE-Infinity, Fiddler, kTransformers, llama.cpp `-ot` / `--n-cpu-moe` / MoE cache; roofline model |

## Discrepancies between widely used sources and primary sources

Each item is detailed in its file.
- **Notation**: Chen et al. reverse p and q relative to Leviathan et al.
- **Leviathan Eq. 1**, (1−α^{γ+1})/(1−α), is the expected tokens per target call under an i.i.d.
  assumption. It is not a speedup.
- **Medusa typical acceptance** is not distribution-preserving. Medusa also claims that matching
  distributions can still be rejected. That holds for its independent-sampling scheme, not for
  Leviathan's rule.
- **MoE verification**: for MoE targets, verifying γ+1 tokens does not cost the same as one step,
  because of the expert union.
- **YaRN** scales q and k each by sqrt(1/t), so the logit factor is (0.1 ln s + 1)². DeepSeek-V2
  writes the factor as sqrt(t).
- **Scope limits that get dropped**:
  - SnapKV compresses only prompt KV;
  - StreamingLLM does not extend context;
  - DSA reduces attention compute, not stored KV, and adds an indexer-key cache.
- **llama.cpp**: `--n-cpu-moe` is layer-granular. `-ot` uses regex *search* and the first match
  wins.
