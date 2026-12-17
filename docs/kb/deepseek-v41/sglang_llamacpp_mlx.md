# Support for DeepSeek-V4.1-Flash(-1214) in SGLang, llama.cpp, MLX / mlx-lm and transformers

All repos were cloned `--depth 1` on 2026-12-16 and read only. Nothing was installed, imported or
run.

| Tag | Repo | Commit (git rev-parse HEAD) | Commit date |
|---|---|---|---|
| SGL | https://github.com/sgl-project/sglang | c1afbba7d9a2711c2327c6a013842196f9ed14dd | 2026-12-16 |
| LCPP | https://github.com/ggml-org/llama.cpp | 96ffc6887ffc1661383339799b5ec9133230cc09 | 2026-12-16 |
| MLX | https://github.com/ml-explore/mlx-lm | 7c8a2a6f1a624a26d1a2eba854501d4e481dd640 | 2026-12-15 |
| TF | https://github.com/huggingface/transformers (sparse clone; version 5.28.0.dev0) | 1d95f4f02a6d2dbfbbe5373b8af2325449259d3a | 2026-12-15 |
| DSR | https://github.com/deepseek-ai/deepseek-recipe | 935817c66f5d6e64838f419692545f06787e485f | 2026-10-20 |

File URLs have the form `https://github.com/<repo>/blob/<commit>/<path>#Lx-Ly`.

## Support matrix

| Engine | Status | Engram | DSpark | Vision | Key evidence |
|---|---|---|---|---|---|
| vLLM (b66b8efa) | **supported** (see vllm.md) | yes, plus host offload | yes | yes | registry.py#L386-L389 |
| SGLang (c1afbba7) | **supported** | yes, plus a host table | yes (`DSPARK`) | yes | configs/deepseek_v41.py, models/deepseek_v4.py |
| llama.cpp (96ffc688) | **supported** (arch `deepseek41`) | yes (lazy-read table) | yes (separate DFLASH-type GGUF, `--spec-type draft-dspark`) | yes (mmproj) | src/models/deepseek41.cpp |
| mlx-lm (7c8a2a6f) | **partial**: text only, no Engram, no DSpark. **Rejects the official config** | no (raises) | no (drops `mtp.`) | no (drops `vision.`) | models/deepseek_v41/config.py#L61-L67 |
| transformers (1d95f4f0, 5.28.0.dev0) | **not supported**: only `deepseek_v4` exists | n/a | n/a | n/a | see section 4 |
| deepseek-recipe (935817c6) | prompt encoding and parsing only (no inference) | n/a | n/a | n/a | deepseek-recipe-encoding/src/v4/dsv41.rs |

## 1. SGLang

Architecture and config:
- [SGL]/python/sglang/srt/configs/deepseek_v41.py:
  - #L23-L40 normalizes the config and maps `DeepseekV41ForCausalLM` to the V4 model class
  - #L43-L61 `DeepseekV41Config` subclasses `DeepseekV3Config`
- One model file serves V4 and V4.1: [SGL]/python/sglang/srt/models/deepseek_v4.py (6230 lines).
  It branches on `is_dsv41` (e.g. #L984, #L1037, #L4986-L5113). EntryClass is at #L6045.
- MoE routing:
  - The decoder layer builds `DeepseekV2MoE(..., is_deepseek_v4=True,
    vl_correction_bias=model_type=="deepseek_v41" and vision present)`
    ([SGL]/python/sglang/srt/models/deepseek_v4.py#L3355-L3367).
  - On AMD (aiter), the V4.1 FP4 experts take MXFP8 activations (#L3369-L3371).
  - `MoEGate` with fp32 `e_score_correction_bias` and the optional `e_score_correction_bias_vl`:
    [SGL]/python/sglang/srt/models/deepseek_v2.py#L608-L690.
  - TopK construction: #L900-L965.
  - Kernel side: [SGL]/python/sglang/srt/layers/moe/topk.py (`TopK` #L708; the `sqrtsoftplus_log1p`
    flag, "DeepSeek-V4.1 routing", at #L310-L311; `biased_grouped_topk_impl` #L1784;
    `select_experts` #L2991).
- Sparse attention and KV:
  - [SGL]/python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py
  - [SGL]/python/sglang/srt/layers/attention/dsv4/v41_indexer/
  - KV pool [SGL]/python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py (2510 lines). The V4.1 main
    cache uses `KVLayout.V41_FP4` for compress ratios 1 and 2 (#L200-L230). The indexer pool and
    its FP4 option are at #L572-L612.
  - [SGL]/python/sglang/srt/mem_cache/dsv41_request_window.py
  - `--enable-decoder-swa-bounded-replay` appears in the H200 and MI355X commands.
- Engram:
  - [SGL]/python/sglang/srt/layers/engram.py (2082 lines). It has a host-table implementation
    `_HostTable` (#L823), PCIe-aware address-ordered reads when no ATS / NVLink-C2C is present
    (`_sorted_host_reads`, #L795-L806), and peer shards (#L942, #L1091).
  - Scheduler-side staging of Engram rows into pinned memory for non-ATS hosts:
    [SGL]/python/sglang/srt/layers/engram_staging.py#L1-L7, gated by
    `SGLANG_OPT_DSV41_ENGRAM_HOST_STAGING` (#L64).
- DSpark:
  - Draft model: [SGL]/python/sglang/srt/models/deepseek_v4_dspark.py (1179 lines).
  - [SGL]/python/sglang/srt/speculative/dspark_components/: dspark_planner.py (1137 lines),
    dspark_verify.py (1272), dspark_worker_v2.py (1526), dspark_draft_sampler.py (424),
    dspark_config.py (464), dspark_block_accept_estimator.py (841).
  - CLI: `--speculative-algorithm DSPARK --speculative-dspark-block-size 5`.
- Vision: [SGL]/python/sglang/srt/models/deepseek_v41_vit.py.
- Prompt and tool parsing:
  - Rendering goes through the `sgl-deepseek-recipe==0.2.3` bindings
    ([SGL]/python/pyproject.toml#L86; [SGL]/python/sglang/srt/entrypoints/openai/serving_deepseek_recipe.py,
    554 lines; spec name "dsv41" at [SGL]/python/sglang/srt/entrypoints/openai/chat_encoding.py#L13-L46).
  - Tool detector: [SGL]/python/sglang/srt/function_call/deepseekv41_detector.py#L1-L17.
  - Reasoning parser `deepseek-v41`: [SGL]/python/sglang/srt/parser/reasoning_parser.py#L2779.
  - `auto` detection: [SGL]/python/sglang/srt/parser/template_detection.py#L1049-L1050.
- Official launch commands for 1214, from
  [SGL]/python/sglang/cli/_commands/deepseek-ai--DeepSeek-V4.1-Flash-1214.json (10 entries):

  | hw | GPUs | verified | notes |
  |---|---|---|---|
  | b300 | 4 | **verified** | `--tp 4 --ep-size 4 --mem-fraction-static 0.8 --speculative-algorithm DSPARK --speculative-dspark-block-size 5 --cuda-graph-max-bs-decode 64 --reasoning-parser auto --tool-call-parser auto` (low-latency); high-throughput drops DSPARK and adds `--max-running-requests 256` |
  | gb300, b200 | 4 | unverified | same as b300 |
  | h200 | 8 | unverified | `--attention-backend dsv4 --moe-runner-backend flashinfer_mxfp4 --enable-decoder-swa-bounded-replay`; no DSPARK |
  | mi355x | 2 | unverified | `--tp 2 --ep-size 1 --mem-fraction-static 0.85`, DSPARK, `--enforce-shared-experts-fusion` |

  Every command passes `--trust-remote-code`.
- Consumer-GPU recipe: not found. No RTX or SM120 entries in the command JSON.

## 2. llama.cpp / GGUF

- Model: [LCPP]/src/models/deepseek41.cpp (1247 lines).
  - #L13: "ref: deepseek-ai/DeepSeek-V4.1-Flash-1017 inference/model.py, engram.py"
  - #L14: `LLAMA_DSV41_SPARSE=0` disables the sparse attention path
  - #L23-L80 hparams: compress ratio <= 2, KV and index source layers, candidate pool
  - #L84-L120 Engram metadata checks
  - #L139-L209 tensors, including `hc_*`, `engram_kv` and `engram_gate`, plus `ffn_exp_probs_b` and
    `ffn_exp_probs_b_vl`
  - #L223-L225: "DeepSeek-V4.1 has no MTP graph: its DSpark draft is a separate DFLASH GGUF
    (convert_hf_to_gguf.py --dspark), used with --spec-type draft-dspark"
  - #L230-L392 Engram n-gram hash, a port of `engram.py NgramHashState.forward`
  - #L1190-L1211 MoE call. The vision bias `ffn_exp_probs_b_vl` is used for the whole ubatch when
    it carries embeddings (`ubatch.embd != nullptr`). vLLM instead masks per token. This is a
    difference, INFERRED from comparing the two.
- Related sources:
  - [LCPP]/src/models/deepseek4.cpp (1476 lines; the gating func must be `SQRT_SOFTPLUS`, #L55-L56)
  - [LCPP]/src/models/dspark.cpp (1058 lines)
  - [LCPP]/src/llama-kv-cache-dsv4.cpp (2473 lines; compression plans and comp state)
  - generic MoE top-k: [LCPP]/src/llama-graph.cpp#L2431-L2550 (`build_moe_ffn`; `SQRT_SOFTPLUS`
    gating at #L2488)
- Conversion: [LCPP]/conversion/deepseek41.py (466 lines). The class docstring at #L118-L127 says
  the conversion is lossless:
  - FP8 linears are dequantized to BF16.
  - Routed experts are copied bit-exact as GGML MXFP4.
  - Engram tables become exact BF16 lookups, written as one `per_layer_token_embd` "so the runtime
    can read it lazily".
  - Router and Engram gate are F32.
  - DSpark is converted only with `--dspark` (`DeepseekV41DSparkModel`); vision only with `--mmproj`.
  - Dispatch is in [LCPP]/convert_hf_to_gguf.py#L282-L300.
- Chat and tools: [LCPP]/common/chat.cpp#L1589-L1600 detects V4.1 templates by the literal
  `｜DSML｜ calls>` and routes them to the DeepSeek V3.2/V4 handler. #L621-L623 is the V4.1
  message renderer.
  - INFERRED: llama.cpp renders prompts with the GGUF-embedded Jinja template, which DeepSeek marks
    reference-only. The effort map then follows the Jinja version (medium = 75), not encoding.py.
- SWA Bounded Replay in the DFlash/DSpark drafter: [LCPP]/common/speculative.cpp#L1013-L1015.
- CLI levers relevant to consumer offload (generic, [LCPP]/common/arg.cpp):
  - `--override-tensor` / `-ot` (#L2741)
  - `--cpu-moe` (#L2747), `--n-cpu-moe N` (#L2754)
  - `--cache-type-k` (#L2433)
  - `--override-kv` (#L2943)
  - DSpark spec type handling (#L372-L408, #L564-L575)
- Top-k comes from `hparams.n_expert_used()` with the default layer index 0
  ([LCPP]/src/llama-hparams.cpp#L82-L88; called at deepseek41.cpp#L1206). INFERRED: overriding
  `expert_used_count` with `--override-kv` would change top-k globally. Not tested.
- PRs, from the GitHub search API on 2026-12-16. **Unverified (GitHub API unavailable
  2026-12-16)**: the list could not be re-checked at publication. Treat numbers, states and dates as
  leads, not facts:
  - V4 #24162 (merged 2026-06-29)
  - DSpark spec #25173 (2026-07-28)
  - **V4.1 "model: DSV4.1 flash" #31086 (merged 2026-10-25)**
  - #30817 (closed, unmerged)
  - #31288 CUDA top-k fusion for 384 experts
  - #31615 Metal routing fusion
  - #28392 FP8 KV cache
  - #33578 prompt-processing optimization (2026-12-09)
  - open: #33617, #33316 (mxfp8 pass-through), #25860
  - URLs: https://github.com/ggml-org/llama.cpp/pull/<n>
- Community GGUFs of **1214** (HF API, 2026-12-16):
  - `unsloth/DeepSeek-V4.1-Flash-1214-GGUF` @ d84dcdef7b153330554f89c54070152486b12b8f. MIT,
    created 2026-12-14. Total sizes from the tree API:

    | Quant | GiB |
    |---|---|
    | UD-IQ1_S | 217.0 |
    | UD-IQ1_M | 233.2 |
    | UD-IQ2_XXS | 279.8 |
    | UD-Q2_K_XL | 311.8 |
    | UD-IQ3_XXS | 367.6 |
    | UD-IQ3_S | 394.5 |
    | UD-Q3_K_XL | 457.5 |
    | UD-Q4_K_XL | 472.0 |
    | UD-Q8_K_XL | 473.5 |
    | Q8_0 | 479.2 |
    | BF16 | 650.9 |
    | mmproj F16/BF16 | 0.9 |
    | DSpark Q8_0 | 7.4 |

    The tree also holds a `dspark/` folder (7.9 GiB: a BF16 DSpark GGUF and a README) and an
    `engram/` folder with separate Engram table files in BF16, IQ4_NL, MXFP8, Q5_K, Q6_K and Q8_0
    (1,128.7 GiB in total; the MXFP8 file is 202,758,032,592 B). Their use and contents were not
    reviewed.

  - Others: AtomicChat/…-1214-GGUF, AtomicChat/…-1214-GSQ-RCO-GGUF, OpenferenceLabs/…-1214-GGUF,
    Lucebox/…-1214-ROCMFP-GGUF, mxxm-t/…-1214-GGUF. Their contents are unreviewed.
  - `ggml-org/DeepSeek-V4.1-Flash-1017-GGUF` @ 6bc1f89d4b7ae7125ce9a795ea20ef6b5d0e8099 is the
    1017 build by the llama.cpp org (Q2_K, Q2_K_S, ...).
  - INFERRED: even the smallest 1214 GGUF (217 GiB) exceeds typical consumer RAM+VRAM below
    256 GB. Whether the Engram tensor is kept BF16 or quantized in each quant is not checked.

## 3. MLX / mlx-lm

- Model dir: [MLX]/mlx_lm/models/deepseek_v41/ with config.py (68 lines), model.py (343),
  layers.py (642), checkpoint.py (112) and kernels.py (78). It is registered via
  `"deepseek_v41_text": "deepseek_v41"` ([MLX]/mlx_lm/models/__init__.py#L32).
- **Hard block:** `ModelArgs.__post_init__` raises when `engram_layer_ids` is non-empty: "Layers
  ... use engram memory, which this implementation does not have: the n-gram hash tables, the
  hashed embedding lookup and the engram attention are all missing"
  ([MLX]/mlx_lm/models/deepseek_v41/config.py#L61-L67). The official config has
  `engram_layer_ids [1,14]`, so 1214 does not load as published.
- Checkpoint sanitizer:
  - drops `vision.`, `aligner.`, `image_` and `mtp.` (#L11) and every `.engram.` key (#L60-L65)
  - keeps the fp8/fp4 weights packed (#L57)
- Routing: `Router` with `sqrt(softplus)` scores plus `e_score_correction_bias` and argpartition
  top-k ([MLX]/mlx_lm/models/deepseek_v41/layers.py#L476-L507); `Experts` via SwitchGLU (#L508-L524).
- KV: `LayerCache` with the sliding window, compressed KV and index keys (#L63-L112). FP4/FP8
  fake-quant helpers (#L167-L194, #L274-L290). Indexer with candidate blocks (#L195-L272).
- PR history (GitHub search, 2026-12-16; **unverified (GitHub API unavailable 2026-12-16)**):
  "Add DeepSeek-V4.1 model" #1895, merged
  2026-09-29; issue #1894; #1936. No `deepseek_v4` model dir at this commit; the V4 PR #1797 is
  open.
- Community MLX build: `mlx-community/DeepSeek-V4.1-Flash-1017-oQ4e-mtp` @
  8080db68c4d9323ad69e0e8c2496b0d673a336bc.
  - 1017, not 1214. 402.4 GiB.
  - The card says it includes the Engram tables (affine 4-bit), vision and the "DSpark MTP weights".
  - It names no runtime, and mlx-lm @7c8a2a6f cannot use Engram. Which runtime serves it is
    unknown.
- Apple MLX core (mx.quantize MXFP4) can represent the experts natively. INFERRED from mlx-lm
  keeping FP4 packed; no MLX core source was inspected.

## 4. transformers

- At 1d95f4f0 (5.28.0.dev0) only `models/deepseek_v4` exists ([TF]/src/transformers/models/auto/auto_mappings.py#L155;
  [TF]/src/transformers/models/auto/modeling_auto.py#L139, #L852). No `deepseek_v41`; not found.
- PRs (GitHub search, 2026-12-16; **unverified (GitHub API unavailable 2026-12-16)**):
  - #48721 (text model) and #48768 (vision): closed, unmerged
  - #50919 "Add DeepSeek-V4.1-Flash": **open** (2026-11-18)
  - issue #48755: open
- vLLM pins `transformers >=5.18.0,<5.28.0` and ships its own config class (vllm.md section 1).
  The config.json `transformers_version 5.6.0` is only metadata.
- INFERRED: code written against the transformers-5 MoE interface
  (`gate(h) -> (logits, weights, indices)`) cannot target 1214 through stock transformers. Use the
  reference `inference/model.py` (see `source_map.md`) or an engine.

## 5. Other derivatives seen in the HF search (not reviewed; listed for leads only)

These are from the HF API search `DeepSeek-V4.1-Flash`, sorted by downloads, on 2026-12-16:
- `ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF` (gguf, quantization tag; the most
  downloaded) and `-Coder-GGUF`
- `intel-ai/DeepSeek-V4.1-Flash-MXFP4-Mixed-CT-AutoRound` @ f3f6db03 (base Flash; license "other")
- EXL3 builds (`bertholomus/…-1017-EXL3-2.5bpw`, exllamav3)
- "dsx", "basalt", "trellis", "ninfer" libraries (unknown runtimes)

Licenses and contents were not checked beyond what is stated here.

**Correction (KB 1.2.0, 2026-12-17).** The earlier sentence "None is a 1214 NVFP4 build" was wrong:
`LibertAIDAI/DeepSeek-V4.1-Flash-1214-NVFP4` was created on 2026-12-14 (HF API `createdAt`). See §5.1.

### 5.1 Derivatives at pinned revisions (HF API `api/models/<id>?blobs=true`, 2026-12-17)

Size is the sum of the `siblings[].size` fields (all files, GiB = 2^30 B). License and base model come
from the model card metadata (`cardData.license`, `cardData.base_model`). Contents, quality and
runtime compatibility were **not** reviewed; these rows are facts about the repositories only.

| Repo | Revision | Created | Size (GiB) | License | Base (card) |
|---|---|---|---|---|---|
| `unsloth/DeepSeek-V4.1-Flash-1214-GGUF` | d84dcdef7b153330554f89c54070152486b12b8f | 2026-12-14 | 5,483.6 (all quants, `engram/` and `dspark/` folders) | mit | 1214 |
| `antirez/deepseek-v4.1-flash-gguf` | 430c6440ef58ddb561e43d8e7b13ecc0e4a8cc2a | 2026-09-11 | 2,441.8 | mit | Flash, 1017, 1214 |
| `ggml-org/DeepSeek-V4.1-Flash-1017-GGUF` | 6bc1f89d4b7ae7125ce9a795ea20ef6b5d0e8099 | 2026-11-07 | 606.0 | mit | 1017 |
| `ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF` | 65d53bc8be65123e255ff02f3ded958b6dbf54fd | 2026-10-23 | 489.6 | mit | 1017 |
| `ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-GGUF` | 54229d38d588a66d1c6cff08af7b281b9326c656 | 2026-11-02 | 171.1 | mit | 1017 |
| `mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-ngram-mtp` | 8dcf1c38117b3cdcc7acbe2602848a732f1af33e | 2026-12-14 | 476.8 | mit | 1214 |
| `mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-mtp` | 5e2a5e838c9ab26be3567667428da2a04256b116 | 2026-12-14 | 402.4 | mit | 1214 |
| `mlx-community/DeepSeek-V4.1-Flash-1214-oQ2.5e-mtp` | 8e6d4366a0f4612bcccc081f8ee749c74b385de4 | 2026-12-14 | 319.2 | mit | 1214 |
| `mlx-community/DeepSeek-V4.1-Flash-1214-oQ2e-mtp` | 5dc96fd188cd883f89df1ee9579cf72af67c58ea | 2026-12-14 | 291.8 | mit | 1214 |
| `Xylolabs/DeepSeek-V4.1-Flash-1214-MLX-3bit` | a24126edfa4b68723a8ffaac61a51732a2f8090d | 2026-12-14 | 354.9 | mit | 1214 |
| `Xylolabs/DeepSeek-V4.1-Flash-1214-MLX-4bit` | 28221a6927d759931d466e37a57e7e8ea955b9e3 | 2026-12-14 | 402.4 | mit | 1214 |
| `nvidia/DeepSeek-V4.1-Flash-1017-NVFP4` | 3ae9c0d3fbbea5370bd06e679d22044db15883f1 | 2026-10-30 | 399.5 | mit | 1017 |
| `LibertAIDAI/DeepSeek-V4.1-Flash-1214-NVFP4` | 9f00b9b97b1f611a0024882cdcc941186a6a00e6 | 2026-12-14 | 399.5 | mit | 1214 |
| `intel-ai/DeepSeek-V4.1-Flash-1214-MXFP4-AutoRound` | e54d252f14cb0022f0b1bf67885e1fc403309cfa | 2026-12-15 | 475.5 | mit | 1214 |
| `patrickbdevaney/DeepSeek-V4.1-Flash-1017-REAP192-GGUF` | 71e3c41e1e7979bdb529d7431e1622908b88b0dc | 2026-10-26 | 93.9 | mit | 1017 |
| `patrickbdevaney/DeepSeek-V4.1-Flash-1017-REAP192-MXFP4` | f513f136706d379d0f3fda6e674291c1bbbe8408 | 2026-10-24 | 151.6 | mit | 1017 |
| `patrickbdevaney/DeepSeek-V4.1-Flash-1017-REAP192-domain-masks` | efcb475f0914b42468dd1d9d47ee59750bd589fc | 2026-11-04 | < 0.01 (expert-mask JSON files only) | mit | 1017 |
| `LibertAIDAI/DeepSeek-V4.1-Flash-REAP-256E` | 76ced425f1b8200e0aae6f9a926d23396275e210 | 2026-09-11 | 196.4 | mit | Flash |
| `LibertAIDAI/DeepSeek-V4.1-Flash-REAP-272E` | f792019bcb369768220f01088f0f7af230786982 | 2026-09-11 | 207.6 | mit | Flash |
| `jackmaxwil/DeepSeek-V4.1-Flash-REAP-50` | 7cbd0a6f561a124be98a13b0e111f384a6f9be18 | 2026-11-08 | 340.7 | mit | 1017 |
| `jackmaxwil/DeepSeek-V4.1-Flash-REAP-75` | 9b26ba8c3ee747b3bd5cb31037854f9a52653298 | 2026-11-08 | 273.4 | mit | 1017 |
| `kryat/DeepSeek-V4.1-Flash-1214-REAP-256E-EXL3-2.9bpw` | 3c36b03fb951ac360c862c2aeeb808341bc3e94e | 2026-12-16 | 136.9 | mit | an EXL3 build of 1214 |
| `vanch007/DeepSeek-V4.1-Flash-1214-REAP160-3bit-DSpark-Uncensored-oMLX` | a4fb005fd8eb71d1b44413b140a249b48256a5d5 | 2026-12-15 | 206.0 | mit | 1214 |

Notes:
- The REAP names encode the kept experts per layer (e.g. 192 of 384) or the pruned percentage
  (`REAP-50`, `REAP-75`); this reading of the names is INFERRED, not checked against the configs.
- Pruned 1214 builds exist only from community uploaders (last two rows); none from the REAP or
  KEEP authors was found. The KEEP repository README (github.com/IST-DASLab/keep-engine, default
  branch, 2026-12-17) reads "Code coming soon."
- The smallest weight repo above is 93.9 GiB (`REAP192-GGUF`, all files); no row fits a 32 GB or
  64 GB unified-memory machine (arithmetic on the sizes above).

## Open questions

- llama.cpp: does the server tokenize special-token spellings in user text as control tokens
  (unlike 1214 `tokenize_prompt`)? Not checked.
- llama.cpp: which quant types do the Engram rows get inside the unsloth UD quants, and how are the
  separate `engram/` files (§2) meant to be combined with them? Not checked.
- mlx-community oQ4e checkpoint: which runtime supports its Engram tables? Unknown.
- SGLang: no consumer-GPU path or recipe was found. Whether the non-ATS Engram host-table path
  works on a PCIe workstation is untested.
