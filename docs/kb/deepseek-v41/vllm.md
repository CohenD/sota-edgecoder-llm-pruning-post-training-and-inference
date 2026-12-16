# vLLM and DeepSeek-V4.1-Flash(-1214)

Clone: https://github.com/vllm-project/vllm @ **b66b8efad5f0020a9df0249ab1fff420c6dfc2a9**
(commit date 2026-12-16), cloned with `--depth 1`. Nothing was installed or run.

Abbreviations:
- `[V]` = https://github.com/vllm-project/vllm/blob/b66b8efad5f0020a9df0249ab1fff420c6dfc2a9
- `[R]` = `[V]/recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` (2864 lines, `date_updated:
  2026-12-14`, L8)

A second, older copy of the recipe is in vllm-project/recipes @
00effd86a8e9a10d88d21e03d2d00550dbd136aa, `models/deepseek-ai/DeepSeek-V4.1-Flash.yaml` (958
lines, date_updated 2026-10-17). The in-tree copy above is the newer one and is used here.

## 1. Status and versions

- Supported. `DeepseekV41ForCausalLM` is registered to `vllm.models.deepseek_v41`
  ([V]/vllm/model_executor/models/registry.py#L386-L389). The DSpark drafter
  `DSparkV41DraftModel` is registered at #L729-L731.
- The architecture shipped in vLLM 0.30.0 (PR #56228). The recipe requires **0.31.0+**, for the
  KV-offload fix #57145 and the ROCm Engram host-memory gate #57491 ([R]#L36-L41, #L2450-L2453).
- vLLM keeps its own config class, which flattens `text_config`
  ([V]/vllm/transformers_utils/configs/deepseek_v41.py#L8-L56). Stock transformers has no
  `deepseek_v41`. vLLM pins `transformers >=5.18.0,<5.28.0` ([V]/requirements/common.txt#L11).
- Platform dispatch is `amd` if ROCm, else `nvidia` ([V]/vllm/models/deepseek_v41/__init__.py#L21-L31).
  There is no CPU, XPU or Metal implementation for this architecture in the tree. INFERRED from
  the dispatch, which has only these two branches.

## 2. Recipe: flags and configurations

Base serve command, assembled from [R]. Frontend default is Rust (`default_frontend: rust`, L42).

```
VLLM_ENGINE_READY_TIMEOUT_S=3600 vllm serve deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --tokenizer-mode deepseek_v41 \                                  # L54-L56
  --tool-call-parser deepseek_v41 --enable-auto-tool-choice \       # L63-L68
  --reasoning-parser deepseek_v41 \                                 # L69-L73
  --speculative-config '{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic","rejection_sample_method":"block","enable_adaptive_verification":true}' \  # L74-L78
  [--language-model-only]  [--mm-encoder-tp-mode data]              # L109-L117
  -tp <N>
```

| Item | Value | Citation |
|---|---|---|
| Verified hardware | h100, h200, b200, gb200, gb300, b300, mi300x, mi325x, mi350x, mi355x, dgx_station_gb300; default gb200 | [R]#L16-L28 |
| Context | `context_length: 1048576` | [R]#L53 |
| Params (recipe) | "552B" total, "8-16B" active | [R]#L51-L52 |
| Checkpoint variants | `default` = 1017 (L124-L191); `fp8_1214` = 1214, **opt-in** (L192-L209); `fp8` = 0909 launch (L210-L218). All three `vram_minimum_gb: 614` | [R]#L124-L218 |
| TP defaults | 4 default; h100 8; b200, b300, gb200, gb300, mi355x 2; dgx_station_gb300 1 | [R]#L261-L273 |
| Engram device cost | 47.2 GiB per rank at TP4 and 94.4 GiB at TP2, so TP2 offloads Engram to pinned host memory | [R]#L275-L282 |
| H100 override | `--engram-config '{"cpu_offload":true}' --max-num-batched-tokens 4096`, `VLLM_USE_V2_MODEL_RUNNER=1`, expandable segments. Comment: Engram tables 183 GiB FP8; the indexer logits buffer is 8192 x 1M x 2 B = 16 GiB | [R]#L137-L157 |
| Smallest verified (1 GPU) | dgx_station_gb300 (one GB300 + Grace): `--offload-backend uva --cpu-offload-gb 60 --cpu-offload-params routed_experts.w13_weight routed_experts.w2_weight --engram-config '{"cpu_offload":true}' --gpu-memory-utilization 0.97 --max-model-len 1048576 --max-num-batched-tokens 8192 --long-prefill-token-threshold 6144`. "60 GiB is the lowest verified offload at 1M context with DSpark on; 55 fails the minimum-KV check". vram_minimum_gb 244 | [R]#L167-L191 |
| dgx_station spec | `num_speculative_tokens_per_batch_size [[1,4,5],[5,24,1]]` | [R]#L105-L108 |
| dgx_station attention | `FLASHMLA_MEGA_ATTN_DSV41`, `--kv-cache-dtype fp8_ds_mla` | [R]#L368-L375 |
| Blackwell attention | `--attention-config '{"backend":"FLASHINFER_MLA_SPARSE_DSV41","indexer_kv_dtype":"mxfp4","indexer_sparse_logits":true}' --kv-cache-dtype fp8 --max-num-seqs 128` | [R]#L340-L347 |
| H200 + Engram offload | about 81.2 GiB weights per GPU, 38.5 GiB KV (about 20M tokens) | [R]#L388-L396 |
| DEP | `deep_gemm_mega_moe` MoE backend | [R]#L397-L410, #L539-L583 |
| PD disaggregation | 1P1D with NixlConnector | [R]#L411-L426 |
| KV offload | verified | [R]#L229-L233 |
| AMD | `--moe-backend aiter`; "DeepseekV41ForCausalLM does not support torch.compile"; `VLLM_USE_BREAKABLE_CUDAGRAPH=1`; adaptive verification off | [R]#L100-L104, #L243-L258 |

Guide prose ([R] L2254-L2520):
- L2262-L2284: six differences from V4.
- L2324-L2326: YaRN.
- L2387-L2393: "DSpark is the only speculative method for this checkpoint. V4.1 dropped the MTP
  module..."; "The drafter's experts add roughly 14B parameters".
- L2422-L2446: memory table, about 511 GB on disk (476 GiB):

  | Component | Size |
  |---|---|
  | routed + DSpark experts, MXFP4 | 259.5 GiB |
  | Engram, FP8 | 183.1 GiB |
  | attention, dense, routers, FP8 | 6.9 GiB |
  | embedding + head BF16, norms FP32 | 3.9 GiB |
  | UE8M0 scales | 21.9 GiB |

  614 GB = total x 1.2 headroom. Global KV is "890 bytes per token".

  The recipe's 183.1 GiB Engram figure excludes the 5.72 GiB of E8M0 row scales, which it counts in
  the separate scale row; with scales the tables are 188.83 GiB (`numerics_and_checkpoint.md` §6).
- **Error in the guide:** the reasoning-effort table at L2345-L2365 (low 25 / high 50 / default 50)
  contradicts vLLM's own encoder, which uses 50 / 75 / 75 / 100 with default high (75). See
  prompt_encoding_and_tools.md section 4.

## 3. Prompt and parser plumbing

- Tokenizer mode `deepseek_v41`:
  - [V]/vllm/tokenizers/deepseek_v41.py (special-token escaping #L26-L47; apply_chat_template
    #L243-L310, thinking default ON, effort default "high")
  - [V]/vllm/tokenizers/deepseek_v41_encoding.py (effort map #L193-L224)
  - registry [V]/vllm/tokenizers/registry.py#L54
- Rust renderer: [V]/rust/src/chat/src/renderer/deepseek_v41/mod.rs and
  [V]/rust/src/chat/src/renderer/deepseek.rs#L347-L405.
- Tool parser:
  - [V]/vllm/parser/deepseek_v41.py#L17-L75 on the shared [V]/vllm/parser/deepseek_v4.py
    (#L61-L140 parameter decoding, #L226-L347 state machine)
  - engine wrapper [V]/vllm/tool_parsers/deepseekv41_engine_tool_parser.py
  - registration [V]/vllm/tool_parsers/__init__.py#L45-L46
- Reasoning parser registration: [V]/vllm/reasoning/__init__.py#L35-L36.

## 4. Model implementation map (NVIDIA path)

Main file: [V]/vllm/models/deepseek_v41/nvidia/model.py (2068 lines). The MoE base class is in
[V]/vllm/models/deepseek_v4/nvidia/model.py (1430 lines).

### 4.1 MoE routing
- Base router, [V]/vllm/models/deepseek_v4/nvidia/model.py#L211-L541:
  - `GateLinear` in fp32
  - `scoring_func sqrtsoftplus`
  - `noaux_tc` with `e_score_correction_bias`
  - a second bias `bias_vl` applied to image tokens (5 consecutive sentinel ids from
    `IMAGE_SENTINEL_BASE_ID`)
  - MegaMoE gates, `FusedMoEFactory`, `fused_topk_bias`, `bf16_mega_gate`
- Top-k kernel: [V]/vllm/model_executor/layers/fused_moe/router/fused_topk_bias_router.py
  (`fused_topk_bias` #L148-L196; image-mask `bias_vl` selection #L381-L395).
- V4.1 subclass `DeepseekV4MoE`, [V]/vllm/models/deepseek_v41/nvidia/model.py#L147-L224:
  - DSpark layers use `dspark_n_routed_experts=128`, top-3
  - `defer_finalize` for TRTLLM-MXFP4 (SM100) and DeferringMarlin, which leaves the top-k
    reduction to the next mHC boundary

### 4.2 Expert quantization (MXFP4) by GPU
- Backend oracle, [V]/vllm/model_executor/layers/fused_moe/oracle/mxfp4.py:
  - backend enum #L93-L145
  - priority list `_get_priority_backends` #L455-L478: TRTLLM_MXFP4_MXFP8, DEEPGEMM_MXFP4, MARLIN,
    BATCHED_MARLIN, HUMMING
  - `select_deepseek_v4_mxfp4_moe_backend` #L920-L1000
- Pre-SM100 methods, [V]/vllm/models/deepseek_v41/nvidia/quantization.py#L1-L16:
  - On SM80 and SM90 (except H100 at TP1), MXFP8 linears run as BF16 GEMMs on weights dequantized
    at load. Small-batch decode uses an FP8 GEMV.
  - Marlin MXFP4 experts on A100. Humming on H100 unless `--moe-backend marlin`.
  - `DeferringMarlinExperts` / `MarlinMxfp4MoEMethod` #L220-L357; `mxfp4_moe_method` #L376-L386.
- Device gates:
  - Marlin MoE needs SM75+ ([V]/vllm/model_executor/layers/fused_moe/marlin_moe.py#L579-L581)
  - TRTLLM-MXFP4 needs the SM100 family ([V]/vllm/model_executor/layers/fused_moe/trtllm_mxfp4_moe.py#L257-L259)
  - B12X needs the SM120 family ([V]/vllm/model_executor/layers/fused_moe/flashinfer_b12x_moe.py#L165-L169)
- vLLM-side quant config: [V]/vllm/models/deepseek_v41/quant_config.py (293 lines).

### 4.3 Sparse attention, indexer and KV cache
- Backend choice, `_select_dsv4_attn_cls` ([V]/vllm/models/deepseek_v41/nvidia/model.py#L249-L334):

  | GPU | Path |
  |---|---|
  | SM80 (A100/A800 only) | `DeepseekV41AmpereAttention`; no backend choice, no PCP |
  | SM90, no backend set | `DeepseekV41HopperAttention` (CuTe DSL decode, no 64-head padding) |
  | SM12x | `DeepseekV4FlashInferSM120Attention` |
  | SM100 | MegaAttn (`FLASHMLA_MEGA_ATTN_DSV41`) where the topology allows it, else FlashMLA |
  | PCP > 1 | requires FlashMLA sparse |

- KV record formats, [V]/vllm/models/deepseek_v41/attention.py:
  - #L196-L210: on SM100 and Ampere, the V4.1 MXFP8 record is 512 fp8 + 16 scale bytes. Elsewhere
    the V4 584 B record is used.
  - #L227-L268: kv-cache-dtype resolution, `fp8_ds_mla` and `nvfp4_ds_mla`.
  - #L617-L628: `nvfp4_ds_mla` is a 288 B record and requires the V4.1 records.
  - #L565, #L701: pipeline-parallel splits inside a KV-sharing group are not supported.
- Compressor supports only compress ratios 1 and 2 ([V]/vllm/models/deepseek_v41/compressor.py#L304-L307).
  Sparse MLA: [V]/vllm/models/deepseek_v41/sparse_mla.py#L292-L300.
- SM80 kernels: [V]/vllm/models/deepseek_v41/nvidia/specialized_decode/ampere/__init__.py#L3-L62.
  - CuTe DSL kernels for A100/A800 only.
  - Records: 528 B MXFP8 SWA, 288 B NVFP4 compressed, 68 B MXFP4 index keys.
  - FlashMLA and DeepGEMM build only for SM90/SM100.
  - `is_ampere()` requires capability **exactly 80**: "other SM8x parts have less" shared memory
    (#L50-L62).
- SWA bounded replay: [V]/vllm/models/deepseek_v41/decoder_replay_layers.py and
  [V]/vllm/models/deepseek_v41/nvidia/decoder_replay_cudagraph.py.

### 4.4 mHC
- Decoder layer: [V]/vllm/models/deepseek_v41/nvidia/model.py#L393-L470 (`hc_mult`, Sinkhorn
  iterations, Engram hook, attention and FFN).

### 4.5 Engram
- Config: [V]/vllm/config/engram.py#L44-L110.
  - `cpu_offload: bool = True` by default (pinned host memory, accessed via UVA).
  - `disk_offload` exists, but its docstring scopes it to "Qwen4Exp PLE tables" (#L51-L54).
    Whether it applies to DSV4.1 is not verified.
  - Other fields: DP shared memory, THP, and NVLink/RDMA peer groups.
- Implementation:
  - [V]/vllm/models/deepseek_v41/common/engram.py (1975 lines: compressed token map #L131,
    hash multipliers #L182, `NgramHashState` #L378, lookup kernel #L554)
  - [V]/vllm/models/deepseek_v41/nvidia/ops/engram_pool.py and engram_peer.py
  - [V]/vllm/models/deepseek_v41/nvidia/specialized_decode/engram/prefetch.py
- Engram needs `lookback_token_ids` ([V]/vllm/models/deepseek_v41/nvidia/model.py#L1296).
- Docs: [V]/docs/features/engram.md#L1-L110.
  - Tables can be FP8 or packed MXFP4 (`engram_embed_quant`).
  - In nvidia/DeepSeek-V4.1-Flash-NVFP4 the MXFP4 tables are about 104 GB (97 GiB).

### 4.6 DSpark speculative decoding
- Drafter weights ship in the target checkpoint under `mtp.{0,1,2}.*`. Non-causal draft attention
  goes through sparse top-k ([V]/vllm/models/deepseek_v41/nvidia/dspark.py#L1-L12; 718 lines).
- `DSparkSpeculatorConfig` ([V]/vllm/v1/worker/gpu/spec_decode/dspark/config.py#L20-L60):
  - it subclasses the DFlash config
  - its options include `dspark_draft_topk` and `draft_lm_head_quantization`
  - the confidence head drives adaptive verification
  - PCP is supported
- Speculator: [V]/vllm/v1/worker/gpu/spec_decode/dspark/speculator.py (511 lines).
- Method literal `dspark`: [V]/vllm/config/speculative.py#L109. Adaptive verification exists only
  for dspark (#L634).
- SM120 note: [V]/tests/v1/attention/test_deepseek_v41_sm120_flattened_qlen.py#L3-L13 explains
  that adaptive verification could not start on RTX PRO 6000 (SM120) for lack of a
  device-query-lens gate. Its tests "pin the allowlist". INFERRED: SM120 is now admitted, but no
  SM120 recipe row exists.

### 4.7 Unsupported or guarded features (NotImplementedError / ValueError)
- [V]/vllm/models/deepseek_v41/nvidia/model.py:
  - PCP with NIXL pull requires PP=1 (#L241-L246)
  - SM80 takes no attention backend choice and no PCP (#L265)
  - PCP needs FlashMLA (#L279)
  - cross-stage relay (#L876)
  - PCP needs DCP=1 and no MegaMoE (#L909)
  - MegaMoE needs EP (#L925)
- No torch.compile ([R]#L243-L258).
- `FLASHINFER_MLA_SPARSE(_SM120)` names are rejected for V4.1; use `FLASHINFER_MLA_SPARSE_DSV41`
  ([V]/vllm/models/deepseek_v41/nvidia/model.py#L290-L298).

## 5. Quantized checkpoints referenced by vLLM

- `nvidia/DeepSeek-V4.1-Flash-NVFP4` @ c48dca0146b56d64c8116dbb6fcace8b7cc835f8. MIT, "Model
  Optimizer", base = Flash (launch). Created 2026-09-16.
  - Used in [V]/tests/evals/gsm8k/configs/DeepSeek-V4.1-Flash-NVFP4-DSpark-TP4.yaml: TP4, minimum
    acceptance length 2.5, DSpark draft kept in MXFP4.
- `nvidia/DeepSeek-V4.1-Flash-1017-NVFP4` @ 3ae9c0d3fbbea5370bd06e679d22044db15883f1. MIT, base =
  1017.
- No NVIDIA NVFP4 build of **1214** was found in the HF search (search done 2026-12-16).

## 6. Minimum hardware (summary)

| Configuration | Status | Evidence |
|---|---|---|
| 1x GB300 (252 GB HBM) + Grace host memory; 60 GiB experts + Engram offloaded over UVA | smallest **verified** | [R]#L167-L191 |
| 2x B200/B300/GB200/GB300/MI355X (TP2, Engram offloaded) | verified | [R]#L261-L282 |
| 8x H100 80 GB with Engram offload | verified | [R]#L137-L157, #L261-L273 |
| A100 (SM80) | code path exists (Marlin MXFP4 + Ampere CuTe DSL attention). No recipe row | quantization.py#L1-L16; ampere/__init__.py |
| RTX 50xx / RTX PRO 6000 (SM120) | code paths exist (FlashInfer SM120 attention, B12X/Marlin MoE). No recipe row and no verified memory plan | model.py#L249-L334; flashinfer_b12x_moe.py#L165-L169 |
| RTX 3090/4090 (SM86/SM89) | **not supported** (INFERRED): the Ampere package requires exactly SM80, and FlashMLA/DeepGEMM build only for SM90/SM100 | ampere/__init__.py#L3-L62 |
| CPU-only, Apple | not supported in vLLM (INFERRED from the dispatch) | deepseek_v41/__init__.py#L21-L31 |

INFERRED for consumer use:
- vLLM's generic `--cpu-offload-gb` UVA path and Engram `cpu_offload` are the only levers for
  fitting 475 GiB of weights on a single small GPU.
- The recipe validates this only on GB300 + Grace (NVLink-C2C). Over PCIe on an SM120 card it
  would be untested and very slow.
- For consumer hardware, llama.cpp is the more realistic engine; see sglang_llamacpp_mlx.md.

## Open questions
- Whether `disk_offload` works for DSV4.1 Engram tables. Its docstring names only Qwen4Exp.
- Whether `fp8_1214` will become the default variant. It is currently opt-in because of the
  vllm-ascend overlay ([R]#L192-L196).
