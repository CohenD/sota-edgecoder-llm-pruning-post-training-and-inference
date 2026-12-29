# Serving systems: method reference

**Scope.**
- KV memory management: PagedAttention, prefix caching, RadixAttention.
- Batching: continuous batching (Orca), chunked prefill (Sarathi, Sarathi-Serve).
- MoE distribution and offload: GShard, DeepSpeed-MoE, MoE-Infinity, Fiddler, kTransformers, and
  llama.cpp expert placement.
- The roofline model.
- Where each is implemented in vLLM, SGLang and llama.cpp.

Public, verified facts only.

**Sources verified on 2026-12-16.**

| Key | Source | Pin |
|---|---|---|
| vLLM-paper | Kwon et al., "Efficient Memory Management for LLM Serving with PagedAttention" (SOSP'23) | arXiv:2309.06180 |
| Orca | Yu et al., "Orca: A Distributed Serving System for Transformer-Based Generative Models" (OSDI'22) | https://www.usenix.org/conference/osdi22/presentation/yu (abstract page only) |
| SGLang-paper | Zheng et al., "SGLang: Efficient Execution of Structured Language Model Programs" | arXiv:2312.07104 |
| Sarathi | Agrawal et al., "SARATHI: Efficient LLM Inference by Piggybacking Decodes with Chunked Prefills" | arXiv:2308.16369 |
| Sarathi-Serve | Agrawal et al., "Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve" | arXiv:2403.02310 |
| GShard | Lepikhin et al., "GShard" | arXiv:2006.16668 |
| DS-MoE | Rajbhandari et al., "DeepSpeed-MoE" | arXiv:2201.05596 |
| MoE-Infinity | Xue et al., "MoE-Infinity" | arXiv:2401.14361 (latest version) |
| Fiddler | Kamahori et al., "Fiddler: CPU-GPU Orchestration for Fast Inference of MoE Models" | arXiv:2402.07033 (ICLR 2025 version) |
| Unveiled | Yuan et al., "LLM Inference Unveiled: Survey and Roofline Model Insights" | arXiv:2402.16363 |
| Roofline | Williams, Waterman, Patterson, "Roofline: an insightful visual performance model for multicore architectures", CACM 52(4), 2009 | DOI 10.1145/1498765.1498785 (not opened here; the definitions below come from Unveiled §2.2) |
| vLLM | github.com/vllm-project/vllm | `2bb0055ea8eb580baa5d77daab5cf565b9c191c7` |
| SGLang | github.com/sgl-project/sglang | `e7ff651c693ba4dcad6fb39dea157f1bbfaf5886` |
| llama.cpp | github.com/ggml-org/llama.cpp | `e24105dc935c74598eb405540d3b7b37a68df1c3` |
| kTransformers | github.com/kvcache-ai/ktransformers | `9247536b9995e4354ca514cb5fe2dc68bcc079f8` |

---

## 1. Continuous (iteration-level) batching: Orca
- Orca abstract (USENIX page):
  - "iteration-level scheduling, a new scheduling mechanism that schedules execution at the
    granularity of iteration";
  - "selective batching, which applies batching only to a selected set of operations";
  - 36.9× throughput over FasterTransformer at the same latency on GPT-3 175B.
- Secondary description, vLLM-paper §2.3: after each iteration, finished requests leave the batch
  and new ones join, "a new request can be processed after waiting for a single iteration". With
  special kernels this removes padding.
- UNVERIFIED here: Orca's internal details, such as which operations selective batching excludes.
  Only the abstract page was opened.

## 2. PagedAttention / vLLM
- Problem (vLLM-paper §1, §3): existing systems used only **20.4%-38.2%** of KV memory for
  actual token states. The rest went to reservation, internal fragmentation and external
  fragmentation.
- Method (§4.1-4.2):
  - KV is stored in fixed-size **blocks** in non-contiguous memory;
  - a block table maps logical to physical blocks, allocated on demand;
  - internal fragmentation is limited to the last block and there is no external fragmentation.
- Sharing (§4.4):
  - per-block **reference counts** and **copy-on-write** cover parallel sampling and beam search;
  - prefixes can be shared across requests.
- Scheduling (§4.5):
  - FCFS; the latest-arrived requests are preempted first;
  - evicted blocks are recovered by **swapping** to CPU RAM or by **recomputation**;
  - recomputation overhead "is never higher than 20% of swapping's latency" (§7.3).
- Block size (§7.2): default 16. 16-128 was best on ShareGPT, and large blocks hurt the short
  Alpaca sequences.
- Result: 2-4× throughput vs FasterTransformer and Orca at the same latency (abstract).
- **vLLM at the pin**:
  - prefix caching is on by default (`vllm/config/cache.py:289`), with a SHA-256 default hash
    (`:291`);
  - each block hash chains the parent block's hash, the block token ids and extra keys
    (`vllm/v1/core/kv_cache_utils.py:746-776`, `hash_block_tokens`). A block matches only if its
    whole prefix matches;
  - free blocks form an LRU queue (`kv_cache_utils.py:247-260`);
  - longest-hit lookup is in `vllm/v1/core/kv_cache_manager.py:391` (`get_computed_blocks`).

## 3. RadixAttention / SGLang
- SGLang-paper §3:
  - finished requests' KV is **kept**, in a **radix tree** that maps token sequences to KV;
  - the paged layout uses a page size of one token;
  - eviction is **LRU over leaves**, so shared ancestors survive longer;
  - nodes in use by the running batch have reference counters and cannot be evicted.
- **Cache-aware scheduling** (§3):
  - sort waiting requests by matched-prefix length (longest first) instead of FCFS;
  - Theorem (§3): for a batch, DFS order over the radix tree achieves the optimal hit rate when
    cache size ≥ the maximum request length. Longest-shared-prefix-first equals DFS order;
  - the authors note that greedy cache-aware scheduling "can lead to starvation".
- **SGLang at the pin**:
  - `RadixCache` at `python/sglang/srt/mem_cache/radix_cache.py:361` (`match_prefix` L450,
    `evict` L642);
  - eviction strategies (LRU, LFU, FIFO, SLRU, …) in `mem_cache/evict_policy.py:11-121`;
  - schedule policies `lpm`, `dfs-weight`, `fcfs`, `hrrn`, … in
    `managers/schedule_policies/policy.py:4-15`.

## 4. Chunked prefill: Sarathi and Sarathi-Serve
- **Sarathi** (arXiv:2308.16369 §4):
  - **chunked-prefills** split a prompt into equal-size chunks, with attention masks set so that
    later chunks attend to earlier ones;
  - **decode-maximal batching**: one prefill chunk plus as many decodes as fit. The decodes
    "piggyback" on the compute-bound chunk at much lower cost than a decode-only batch;
  - chunk size is chosen by the P:D ratio and tile quantization (§4.4).
  - Results (abstract): up to 10× decode throughput and 1.33× end-to-end for LLaMA-13B on A6000;
    6.29× fewer pipeline bubbles on GPT-3.
- **Sarathi-Serve** (arXiv:2403.02310 §4):
  - **stall-free scheduling** admits new prefills (chunked) without pausing ongoing decodes.
    Orca and vLLM stall decodes to run prefills (§4.2);
  - a per-iteration **token budget** trades the TBT SLO against chunk overhead and tile
    quantization (§4.3).
  - Results (abstract): 2.6× serving capacity for Mistral-7B on one A100, up to 3.7× for Yi-34B
    on two A100s, and up to 5.6× with pipeline parallelism on Falcon-180B, vs vLLM.
- **vLLM at the pin**: `enable_chunked_prefill: bool = True`
  (`vllm/config/scheduler.py:166`). Chunks are bounded by `max_num_batched_tokens` (`:48`).
  **SGLang**: `chunked_prefill_size` (`python/sglang/srt/arg_groups/fields/schedule.py:81`).

## 5. Expert parallelism (datacenter MoE)
- **GShard** (§2.2, Algorithm 1). Top-2 gating with:
  - **expert capacity** O(N/E): tokens that overflow both experts get a zero combine vector and
    pass through the residual;
  - **local group dispatching**: G groups, each with capacity 2N/(G·E);
  - **auxiliary loss** `ℓ_aux = (1/E) Σ_e (c_e/S)·m_e`, total loss `ℓ_nll + k·ℓ_aux`;
  - **random routing**: the 2nd expert is dispatched with probability ∝ g_2.
  - Expert dispatch is resharded with `AllToAll` (§3).
- **DeepSpeed-MoE inference** (§5):
  - at small batch, MoE latency "depends primarily on the time it takes to load the model
    parameters from the main memory", so model size and achievable memory bandwidth decide it;
  - it combines expert parallelism, expert-slicing, tensor-slicing (non-expert parameters,
    within a node) and data parallelism;
  - **hierarchical all-to-all** cuts hops from O(p) to O(G + p/G) at 2× communication volume;
  - results: 7.3× better latency than baseline MoE systems, and up to 4.5× faster and 9× cheaper
    than quality-equivalent dense models.
- **vLLM at the pin**:
  - `enable_eplb` (expert-parallel load balancing) and `expert_placement_strategy` (default
    `"linear"`), at `vllm/config/parallel.py:347-356`;
  - `EPLBConfig` at L178.

## 6. MoE offloading for consumer hardware

| System | Mechanism (source) | Reported result |
|---|---|---|
| **MoE-Infinity** | Targets batch-size-one personal machines, where few experts are reused heavily during decode. Traces per-request **Expert Activation Matrices** (L×E counts, iteration- and request-level; §"Formulation of predicting activation during decode"). On cache-full, matches the most similar historical EAM, computes a priority with layer decay, and evicts the lowest (§"Sparsity-aware expert cache algorithm", Algorithm). The paper counts only 10-30 activation groups across rEAM clusters (K-means; §"Intuitions"). | 3.1-16.7× per-token latency vs vLLM, Ollama, DeepSpeed, BrainStorm (abstract) |
| **Fiddler** | Per expert, chooses between (b) copy weights to GPU and (c) copy activations to CPU and compute there. (c) wins at small input sizes: a Mixtral expert is >300 MB in 16-bit, activation is `input × 4096` (§3.2). Algorithm 1 uses profiled `cpu_lat(s)`, `gpu_lat(s)`, `transfer_lat()`. Non-expert weights live on the GPU; popular experts (offline calibration profile) fill the remaining GPU memory (§3.3-3.4). AVX512_BF16 CPU kernel. | 1.26× single-batch, 1.30× long prefill, 11.57× beam search vs baselines (abstract, `_commands.tex:10-12`) |
| **kTransformers** (kt-kernel + SGLang fork) | "hot" experts on GPU, "cold" on CPU (`kt-kernel/README.md:281`). Flags (`README.md:526-530`): `--kt-num-gpu-experts`; `--kt-max-deferred-experts-per-token` ("deferred experts for pipelined execution"); `--kt-gpu-prefill-token-threshold`; `--kt-enable-dynamic-expert-update`; `--kt-expert-placement-strategy {uniform, frequency, front-loading, random}`. CPU backends AMXINT4/AMXINT8/RAWINT4/FP8/BF16/LLAMAFILE. README warns that AMXINT4 "may cause huge accuracy drop for some models, e.g., Qwen3-30B-A3B" (L535). | No peer-reviewed numbers opened here; README claims not reproduced |
| **llama.cpp** | Placement by regex over tensor names (next section) plus an optional GPU expert cache | none (code only) |

- INFERRED: Fiddler's popularity placement assumes expert popularity is "almost universal across
  different input domains" (§3.4, citing Mixtral/OpenMoE). Domain-specialised routing, such as
  code versus prose, would break that assumption. It should be measured per model.

### 6.1 llama.cpp expert placement (code at the pin)
- `-ot, --override-tensor <tensor name pattern>=<buffer type>,...` (`common/arg.cpp:2740-2745`):
  - `parse_tensor_buffer_overrides` (`arg.cpp:229-261`) splits on `,` and `=`, and rejects
    unknown buffer types;
  - the loader applies **`std::regex_search`** (not a full match) on each tensor name, and the
    **first matching override wins** (`src/llama-model-loader.cpp:1391-1395`);
  - with mmap on, CPU overrides log a warning recommending `--load-mode none` (L1399-1403).
- `-cmoe, --cpu-moe`: all expert tensors go to CPU, using
  `LLM_FFN_EXPS_REGEX = "\\.ffn_(up|down|gate|gate_up)_(ch|)exps"`
  (`common/common.h:1304, 1312-1314`; `arg.cpp:2746-2752`).
- `-ncmoe, --n-cpu-moe N`: experts of the **first N layers** go to CPU. This pushes one override
  `blk\.<i>\.ffn_(up|down|gate|gate_up)_(ch|)exps` per layer i < N
  (`common.h:1308-1310, 1316-1323`; `arg.cpp:2753-2762`). It is layer-granular, not
  expert-granular.
- `--moe-cache-mib N` and `--moe-cache-cpu-share F` (`arg.cpp:2763-2783`): a **GPU cache for the
  CPU-resident experts**. The share F of misses is computed on the CPU instead of uploaded once
  the cache is full. Implemented in `src/llama-moe-cache.{h,cpp}`.
  - Replacement policy, "ClassLRU" (`llama-moe-cache.cpp:46-53`):
    - CRF (combined recency and frequency) = uses decayed with a half-life of 128 tokens;
    - class = ⌊log2 CRF⌋, with 8 classes and one LRU list each;
    - victim = an empty slot, or the LRU slot of the list with the maximum age/2^class.
  - Defaults are 0 (disabled) and share 0.0 (`common/common.h:625-626`).
  - Comparison with MoE-Infinity's EAM-matching or Fiddler's static popularity has not been
    measured (UNVERIFIED).
- `-ncffn` is the dense-FFN analogue (`arg.cpp:2784-2794`).

### 6.2 vLLM offload knobs (pin)
- `cpu_offload_gb` uses UVA zero-copy access to pinned CPU memory and "requires fast CPU-GPU
  interconnect".
- `cpu_offload_params` restricts offload to exact name segments, e.g. `experts`
  (`vllm/config/offload.py:22-42`).
- Prefetch offload works at layer granularity: `offload_group_size`, `offload_num_in_group`,
  `offload_prefetch_step` (`offload.py:45-70`).
- No per-expert caching policy was found in these configs (searched `vllm/config/*.py` only).

## 7. Roofline model
- Definition (Unveiled §2.2, attributing the model to Williams et al.):
  - plot performance (OPS) against arithmetic intensity (OPs/byte);
  - the compute roof is a horizontal line at peak OPS;
  - the memory roof is a line through the origin with slope = peak bandwidth;
  - a layer's attainable performance is the roof at its intensity;
  - below the "turning point" the layer is memory-bound, above it compute-bound;
  - one MAC counts as 2 OPs (footnote).
- Formula, INFERRED from that geometry:
  - `attainable = min(peak_OPS, AI × BW)`;
  - the ridge point is `AI* = peak_OPS / BW`.
- Unveiled §2.2 (LLM-Viewer, Llama-2-7B on A6000): in prefill most layers are compute-bound; in
  decode "all computations are memory-bound".
- The DS-MoE §5 argument that small-batch MoE latency is set by parameter bytes over bandwidth is
  the same statement for MoE.
- INFERRED, decode lower bound per step:
  `t ≥ (bytes of weights touched + KV bytes read) / BW`.
  - For an MoE, "weights touched" = shared/dense weights + the union of routed experts over the
    batch (and over the γ+1 positions under speculative verification;
    `speculative_decoding.md` §7) + KV.
  - This is a bound, not a prediction. Measured efficiency varies.

## 8. Applicability to MoE coding models on consumer hardware (INFERRED)
- On a single-user box, prefix caching (vLLM hash chain, SGLang radix tree) is the main lever for
  agentic coding loops that resend long, mostly identical repository context. Both require exact
  token-prefix identity, so any edit early in the prompt invalidates everything after it.
- Chunked prefill bounds the decode stall when a long repo context arrives mid-session.
- In expert placement, llama.cpp's `--n-cpu-moe` is layer-granular, while kTransformers and
  Fiddler place individual experts. MoE-Infinity and llama.cpp's MoE cache adapt online. Which
  wins depends on routing locality, which must be profiled per model and domain (see the
  `expert-profiling` skill).
