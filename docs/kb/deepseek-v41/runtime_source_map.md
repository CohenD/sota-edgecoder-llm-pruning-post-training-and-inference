# Runtime source map: where to change routing, quantization, KV cache and speculative decoding

This is a read-only map. Line ranges are at the pinned commits below. Read the file before
patching, because line numbers drift on every upstream commit. URL form:
`https://github.com/<repo>/blob/<SHA>/<path>#L<a>-L<b>`.

| Engine | Repo | SHA |
|---|---|---|
| vLLM | vllm-project/vllm | b66b8efad5f0020a9df0249ab1fff420c6dfc2a9 |
| SGLang | sgl-project/sglang | c1afbba7d9a2711c2327c6a013842196f9ed14dd |
| llama.cpp | ggml-org/llama.cpp | 96ffc6887ffc1661383339799b5ec9133230cc09 |
| mlx-lm | ml-explore/mlx-lm | 7c8a2a6f1a624a26d1a2eba854501d4e481dd640 |
| deepseek-recipe | deepseek-ai/deepseek-recipe | 935817c66f5d6e64838f419692545f06787e485f |
| HF reference | deepseek-ai/DeepSeek-V4.1-Flash-1214 (HF) | 1589ebaad349c28fa53ee02584ff0b48c1728522 |

The HF reference `inference/model.py`, `kernel.py` and `engram.py` are mapped in `source_map.md`.

## A. MoE routing (gate, top-k, bias, expert masks)

| Engine | Path | Lines | What is there |
|---|---|---|---|
| vLLM | vllm/models/deepseek_v4/nvidia/model.py | L211-L347 | `DeepseekV4MoE.__init__`: GateLinear fp32, `scoring_func` (default sqrtsoftplus; MegaMoE accepts only sqrtsoftplus, L259-L262), `e_score_correction_bias` (L313), `bias_vl` for image sentinels (L319-L322) |
| vLLM | vllm/models/deepseek_v4/nvidia/model.py | L348-L455 | `_init_mega_moe_experts` / `_init_fused_moe_experts` (FusedMoE construction and backend) |
| vLLM | vllm/models/deepseek_v4/nvidia/model.py | L456-L541 | `forward` / `_forward_fused_moe`: the natural hook for a top-k or expert-mask patch (bias and bias_vl passed at L445-L447, L465-L481) |
| vLLM | vllm/models/deepseek_v41/nvidia/model.py | L147-L224 | V4.1 subclass: DSpark layers 128 experts top-3; `defer_finalize` / `forward_unfinalized` (top-k reduction deferred to the mHC boundary) |
| vLLM | vllm/model_executor/layers/fused_moe/router/fused_topk_bias_router.py | L148-L196; L381-L395 | `fused_topk_bias` kernel entry; image-token mask selects `bias_vl` |
| SGLang | python/sglang/srt/models/deepseek_v2.py | L608-L690 | `MoEGate` (fp32 correction bias, `e_score_correction_bias_vl`) |
| SGLang | python/sglang/srt/models/deepseek_v2.py | L770-L965 | `DeepseekV2MoE` init; `TopK(...)` built at L965 (HashTopK at L900) |
| SGLang | python/sglang/srt/models/deepseek_v4.py | L3355-L3371 | V4/V4.1 decoder builds the MoE with `vl_correction_bias` and AMD MXFP8 activations |
| SGLang | python/sglang/srt/layers/moe/topk.py | L310-L311; L708-L790; L1784; L2991 | `sqrtsoftplus_log1p` flag ("DeepSeek-V4.1 routing"); `TopK`; `biased_grouped_topk_impl`; `select_experts` |
| llama.cpp | src/models/deepseek41.cpp | L1190-L1211 | router logits, `ffn_exp_probs_b` / `_vl` choice, `build_moe_ffn(...)` with `n_expert_used()` |
| llama.cpp | src/llama-graph.cpp | L2431-L2550 | generic `build_moe_ffn`: gating func (SQRT_SOFTPLUS at L2488), `ggml_argsort_top_k` selection (L2544) |
| llama.cpp | src/llama-hparams.cpp | L82-L95 | per-layer `n_expert_used(il)` array (deepseek41 calls it with default il=0) |
| mlx-lm | mlx_lm/models/deepseek_v41/layers.py | L476-L507 | `Router`: `sqrt(softplus(logits)) + e_score_correction_bias`, `argpartition` top-k, normalization |
| mlx-lm | mlx_lm/models/deepseek_v41/layers.py | L508-L560 | `Experts` (SwitchGLU), `SharedMLP`, `MoE` |

## B. Quantization (experts MXFP4, dense MXFP8, Engram tables)

| Engine | Path | Lines | What is there |
|---|---|---|---|
| vLLM | vllm/model_executor/layers/fused_moe/oracle/mxfp4.py | L93-L145; L455-L478; L920-L1000 | MXFP4 MoE backend enum; priority list; `select_deepseek_v4_mxfp4_moe_backend` |
| vLLM | vllm/models/deepseek_v41/nvidia/quantization.py | L1-L16; L220-L357; L376-L386 | SM80/SM90 methods: MXFP8 to BF16 GEMM, FP8 GEMV decode; Marlin/Humming MXFP4 experts |
| vLLM | vllm/models/deepseek_v41/quant_config.py | whole file (293 lines) | V4.1 quant config |
| vLLM | vllm/model_executor/layers/fused_moe/{marlin_moe.py L579-L581, trtllm_mxfp4_moe.py L257-L259, flashinfer_b12x_moe.py L165-L169} | as listed | device-capability gates (SM75+, SM100, SM120) |
| vLLM | vllm/config/engram.py; docs/features/engram.md | L44-L110; L31-L110 | Engram storage options (cpu_offload, disk_offload [Qwen4Exp only per docstring], peer groups); FP8 or MXFP4 table quant (`engram_embed_quant`) |
| vLLM | vllm/config/offload.py | L34; L83-L130 | `cpu_offload_params`, `offload_backend` (uva/prefetch) used by the 1-GPU GB300 recipe |
| SGLang | python/sglang/srt/models/deepseek_v4.py | L6048 onward | `_DeepSeekV4QuantTargetMapper` (weight-name mapping for quant targets) |
| SGLang | python/sglang/srt/layers/moe/ | dir | MoE runners (`flashinfer_trtllm_moe.py`, `mega_moe*.py`, `moe_runner/`); `--moe-runner-backend flashinfer_mxfp4` in the H200 command |
| llama.cpp | conversion/deepseek41.py | L118-L127; L213-L223 | lossless converter (FP8 to BF16, MXFP4 bit-exact, Engram as BF16); MXFP4 writer |
| llama.cpp | convert_hf_to_gguf.py | L282-L300 | `--dspark` dispatch |
| llama.cpp | common/arg.cpp | L2741-L2760 | `-ot/--override-tensor`, `--cpu-moe`, `--n-cpu-moe` (weight placement) |
| mlx-lm | mlx_lm/models/deepseek_v41/checkpoint.py | L11; L56-L112 | dropped prefixes; `sanitize` keeps fp8/fp4 packed and remaps UE8M0 scales |

## C. KV cache (CSA2 compressed KV, SWA, indexer keys, FP4/FP8 records)

| Engine | Path | Lines | What is there |
|---|---|---|---|
| vLLM | vllm/models/deepseek_v41/attention.py | L196-L268; L617-L628; L565, L701 | record layouts (MXFP8 528 B, V4 584 B), kv dtype resolution (`fp8_ds_mla`, `nvfp4_ds_mla` 288 B), PP-split restrictions |
| vLLM | vllm/models/deepseek_v41/nvidia/model.py | L249-L334 | attention class by GPU (Ampere / Hopper / SM120 FlashInfer / SM100 MegaAttn / FlashMLA) |
| vLLM | vllm/models/deepseek_v41/compressor.py | L304-L307 | compress ratio limited to 1 and 2 |
| vLLM | vllm/models/deepseek_v41/sparse_mla.py | L292-L300 | sparse MLA dispatch |
| vLLM | vllm/models/deepseek_v41/nvidia/specialized_decode/ampere/__init__.py | L3-L62 | SM80-only kernels and record sizes; `is_ampere` requires exactly SM80 |
| vLLM | vllm/models/deepseek_v41/decoder_replay_layers.py; nvidia/decoder_replay_cudagraph.py | whole files | SWA bounded replay |
| SGLang | python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py | L180-L230; L265-L470; L572-L612 | unified FP8 option; `KVLayout.V41_FP4` for ratios 1 and 2; single-KV pools; indexer pool (FP4 option) |
| SGLang | python/sglang/srt/mem_cache/dsv41_request_window.py | whole file (498 lines) | per-request window state |
| SGLang | python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py; v41_indexer/ | files | V4.1 sparse attention and indexer |
| SGLang | python/sglang/srt/layers/engram.py; layers/engram_staging.py | L795-L940; L1-L80 | Engram host table (PCIe vs ATS read ordering), pinned-memory staging |
| llama.cpp | src/llama-kv-cache-dsv4.cpp | L180-L916 onward | compression plans (`dsv4_build_comp_plan` L448), comp state (L916+) |
| llama.cpp | src/models/deepseek41.cpp | L14; L23-L80; L282-L333 | `LLAMA_DSV41_SPARSE` switch; KV/index source hparams; pruning helpers |
| mlx-lm | mlx_lm/models/deepseek_v41/layers.py | L63-L112; L131-L194; L195-L290; L331-L475 | `LayerCache`; Compressor and FP4 fake-quant; Indexer and FP8 fake-quant; Attention and `_compress` |

## D. Speculative decoding (DSpark; there is no MTP in V4.1)

| Engine | Path | Lines | What is there |
|---|---|---|---|
| vLLM | vllm/models/deepseek_v41/nvidia/dspark.py | L1-L12 (718 lines) | drafter from `mtp.{0,1,2}.*` in the target checkpoint; sparse non-causal attention |
| vLLM | vllm/v1/worker/gpu/spec_decode/dspark/config.py; speculator.py | L20-L60; 511 lines | `DSparkSpeculatorConfig` (draft top-k, LM-head quant, confidence-driven adaptive verification); speculator |
| vLLM | vllm/config/speculative.py | L109; L634 | `dspark` method literal; adaptive-verification gate |
| vLLM | recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml | L74-L78; L105-L108 | production spec config; per-batch-size token schedule |
| SGLang | python/sglang/srt/models/deepseek_v4_dspark.py | 1179 lines | draft model |
| SGLang | python/sglang/srt/speculative/dspark_components/ | dspark_planner.py (1137), dspark_verify.py (1272), dspark_worker_v2.py (1526), dspark_draft_sampler.py (424), dspark_config.py (464), dspark_block_accept_estimator.py (841) | planner, verification, worker, sampling, acceptance estimator |
| llama.cpp | src/models/dspark.cpp; common/speculative.cpp | 1058 lines; L1008-L1020 | DSpark draft graph; DFlash/DSpark drafter with SWA bounded replay |
| llama.cpp | src/models/deepseek41.cpp | L220-L226 | no MTP graph; DSpark is a separate GGUF (`--spec-type draft-dspark`) |
| llama.cpp | common/arg.cpp | L372-L408; L564-L575 | DSpark spec-type wiring and draft download |
| mlx-lm | n/a | n/a | not implemented (`mtp.` dropped, checkpoint.py L11) |

## E. Prompt and parsing (for harness parity)

| Engine | Path | Lines | What is there |
|---|---|---|---|
| HF reference | encoding/encoding.py | L56-L187; L579-L610; L721-L878; L1026-L1126 | tokenize_prompt; effort; render; parse |
| vLLM | vllm/tokenizers/deepseek_v41.py; deepseek_v41_encoding.py | L26-L47, L243-L310; L193-L224 | escaping, kwargs, effort |
| vLLM | vllm/parser/deepseek_v4.py; deepseek_v41.py | L61-L347; L17-L75 | DSML streaming parser |
| SGLang | python/sglang/srt/function_call/deepseekv41_detector.py; entrypoints/openai/serving_deepseek_recipe.py | L1-L17; L51-L54 | detector; effort env default |
| llama.cpp | common/chat.cpp | L621-L623; L1589-L1600 | V4.1 message renderer; template detection |
| deepseek-recipe | deepseek-recipe-encoding/src/v4/dsv41.rs; deepseek-recipe/src/protocol/reasoning.rs | L17-L30, L120-L200; L16-L70 | Rust encoder; effort normalization |

## Notes (INFERRED)

- mlx-lm's `Router` (`layers.py` L476-L507) is the smallest routing implementation reviewed, but
  mlx-lm refuses checkpoints with Engram layers, so it cannot run 1214 as published
  (`sglang_llamacpp_mlx.md` §3).
- llama.cpp is the only engine reviewed that runs the full model (Engram + MXFP4 + DSpark) with
  CPU/GPU weight placement flags. Its MoE hook is `build_moe_ffn` (`llama-graph.cpp`), which
  every MoE architecture shares. A DSV4.1-only change belongs in `deepseek41.cpp` L1190-L1211.
- In vLLM, deferred finalize (top-k reduction at the next mHC boundary) means a routing patch must
  respect `defers_finalize` (`deepseek_v41/nvidia/model.py` L176-L224).
