# Catalog index: skills added in this expansion

**Scope.** This index has one row per skill added to the on-demand catalog by `manifest.yaml` (73 skills).
These skills are not installed or listed in sessions. Read them on demand from `third_party/skills/<source>/<name>/`.

**Sources verified on 2026-12-16.**

| Source id | Repository | Commit |
|---|---|---|
| kdense | K-Dense-AI/scientific-agent-skills | `157fc7be3a4b6784821be0b58fa19d69b26990e0` |
| orchestra | Orchestra-Research/AI-research-SKILLs | `773a52944ba4747a18bd4ae9ade53fff041adcbc` |
| nvidia | NVIDIA/skills | `350d0d11e6e87450b81bfb2f5c970671516ab620` |
| huggingface | huggingface/skills | `b6c2970abe68217cdca8236c92c1cb82cbb1b0c7` |

The sources for the corrections are listed in `ERRATA.md`.

**Quality key.**

| Grade | Meaning |
|---|---|
| A | Accurate |
| B | Minor errata |
| C | Major errata, kept for breadth (read the ERRATA note first) |
| B* | Spot-checked only: a danger scan and a skim, with no line-level verification. Treat it as B. |

All K-Dense and NVIDIA additions are B*, because the task asked for safety re-checks rather than errata for those sources.

| Skill | Source | Discipline | Quality | When to read it |
|---|---|---|---|---|
| moe-training | orchestra | MoE | C | Overview of MoE training concepts (load balancing, capacity, EP). For DeepSeek routing, trust the ERRATA and the deepseek-v41 skill. |
| model-pruning | orchestra | pruning/merging | C | Survey of magnitude, Wanda and SparseGPT pruning and N:M sparsity. Use the paper or code citations in ERRATA for any formula. |
| model-merging | orchestra | pruning/merging | B | Merging dense fine-tunes with mergekit (linear, SLERP, TIES, DARE). MoE assembly goes through `mergekit-moe`. |
| knowledge-distillation | orchestra | distillation | C | Distillation loss options and training loops. Check the KL direction and the TRL trainers in ERRATA. |
| speculative-decoding | orchestra | spec-decoding | C | Background on draft-model, Medusa and lookahead methods. Use ERRATA for the current vLLM API and the exact acceptance rule. |
| long-context | orchestra | long-context/KV | B | RoPE scaling (PI, NTK, YaRN), ALiBi and long-context fine-tuning. Set rope config before loading. |
| gptq | orchestra | quantization | C | GPTQ concepts and workflow. The library has moved to GPTQModel. |
| awq | orchestra | quantization | B | AWQ concepts and the transformers `AwqConfig`. Use `backend=` for the kernel. |
| hqq | orchestra | quantization | B | Calibration-free HQQ quantization. Backends go through `prepare_for_inference`. |
| bitsandbytes | orchestra | quantization | B | 8-bit and NF4 loading, QLoRA-style memory planning. Redo the memory arithmetic yourself. |
| gguf | orchestra | quantization | C | GGUF formats and the quantize workflow. Use the ERRATA bpw table and the CMake build. |
| flash-attention | orchestra | kernels | B | FA2/FA3 and SDPA backend selection. Use the `sdpa_kernel` API. |
| ml-training-recipes | orchestra | theory/optimization | B* | Optimizer, LR schedule and architecture rules of thumb. Ignore its keep/discard loop. |
| llama-cpp | orchestra | inference engines | C | Running GGUF models on CPU, Metal or CUDA. Check flags against `--help` of the pinned build, and see ERRATA for MoE offload flags. |
| vllm | orchestra | inference engines | B | vLLM serving basics. Current spec-decode and metrics names are in ERRATA. |
| sglang | orchestra | inference engines | B | SGLang serving and the radix cache. Current speculative flags are in ERRATA. |
| tensorrt-llm | orchestra | inference engines | B | TRT-LLM LLM API overview. Prefer trtllm-serve-config-guide for serving. |
| peft | orchestra | PEFT/fine-tuning | B | LoRA/QLoRA configuration and target modules. |
| trl-fine-tuning | orchestra | RL/preference | C | Breadth on SFT/DPO/RM. The installed trl-training skill is the primary reference. |
| grpo-rl-training | orchestra | RL/preference | B | GRPO reward-function design and TRL GRPOConfig. KL is off by default. |
| verl | orchestra | RL/preference | B* | RL post-training at scale with verl (RLHF, GRPO, PPO), per its description. |
| miles | orchestra | RL/preference | B* | RL for large MoE models with miles, which its description calls a fork of slime. |
| slime | orchestra | RL/preference | B* | Megatron plus SGLang RL scaling framework. |
| openrlhf | orchestra | RL/preference | B* | Ray and vLLM based RLHF (PPO, GRPO, RLOO, DPO). The custom-rewards page is not vendored. |
| simpo | orchestra | RL/preference | B* | Reference-free preference optimization. TRL route: `trl.experimental.cpo` with `loss_type="simpo"`. |
| torchforge | orchestra | RL/preference | B* | PyTorch-native agentic RL (Monarch, TorchTitan). |
| megatron-core | orchestra | distributed | C | TP/PP/EP/CP concepts and Megatron flags. Do not use its DeepSeek-V3 recipe. |
| accelerate | orchestra | distributed | B* | Multi-GPU and mixed-precision launch with Accelerate. |
| ray-train | orchestra | distributed | B* | Ray Train orchestration. Cluster launch only through gpu-job. |
| torchtitan | orchestra | distributed | B* | PyTorch-native pretraining with FSDP2, TP, PP, CP and Float8. |
| saelens | orchestra | interpretability | B | Training and loading SAEs. The API changed in v6 (see ERRATA). |
| transformer-lens | orchestra | interpretability | B* | HookedTransformer activation caching and patching on supported architectures. |
| pyvene | orchestra | interpretability | B* | Declarative causal interventions: causal tracing, activation patching, interchange intervention training. |
| lm-evaluation-harness | orchestra | evaluation/statistics | B | Standard benchmark runs on local models. Code tasks run only in the sandbox. |
| litgpt | orchestra | transformer architecture | B* | Readable reference implementations and fine-tuning recipes. |
| nanogpt | orchestra | transformer architecture | B* | Minimal GPT training, as a teaching reference. |
| mamba | orchestra | alternative architectures | B* | Selective SSM background. The numbers in it are unsourced. |
| rwkv | orchestra | alternative architectures | B* | RNN-style linear-attention models. Its context claims are unverified. |
| huggingface-tokenizers | orchestra | data/tokenization | B* | Training and using fast tokenizers (BPE, WordPiece, Unigram). |
| sentencepiece | orchestra | data/tokenization | B* | SentencePiece BPE and unigram training. |
| nemo-curator | orchestra | data/tokenization | B | Data curation concepts (dedup, filtering). The API is probably stale. |
| ray-data | orchestra | data/tokenization | B* | Distributed preprocessing pipelines with Ray Data. |
| ml-paper-writing | orchestra | research methods/writing | B* | Structure and checklists for ML conference papers, used after publication approval. |
| systems-paper-writing | orchestra | research methods/writing | B* | Paragraph-level blueprints for systems-venue papers. |
| presenting-conference-talks | orchestra | research methods/writing | B* | Turning a paper into a talk (optional breadth). |
| creative-thinking-for-research | orchestra | research methods/writing | B* | Ideation techniques. Keep the output in `private/`. |
| compiler | orchestra | research methods/writing | B* | Compiling an agent-native research artifact (ARA) from sources. |
| research-manager | orchestra | research methods/writing | B* | Provenance recording of decisions and dead ends, only when asked and only under `private/`. |
| scientific-writing | kdense | research methods/writing | B* | Scientific prose, IMRaD structure, reporting guidelines. |
| citation-management | kdense | research methods/writing | B* | BibTeX hygiene and citation validation using public identifiers. |
| scientific-brainstorming | kdense | research methods/writing | B* | Structured ideation with responsible-use guardrails. |
| scholar-evaluation | kdense | research methods/writing | B* | Structured evaluation of a paper or claim. |
| statsmodels | kdense | evaluation/statistics | B* | Regression, GLMs and tests with statsmodels (pinned 0.15.0 upstream). |
| pymc | kdense | evaluation/statistics | B* | Bayesian models and diagnostics with PyMC. |
| exploratory-data-analysis | kdense | evaluation/statistics | B* | First-pass inspection of run-output tables. |
| sympy | kdense | theory/optimization | B* | Symbolic checks of derivations (bytes, FLOPs, bounds). |
| pymoo | kdense | theory/optimization | B* | Multi-objective search and Pareto fronts. |
| nemo-mbridge-perf-moe-dispatcher-selection | nvidia | MoE | B* | Choosing alltoall, DeepEP or HybridEP dispatchers by hardware and EP degree. |
| nemo-mbridge-perf-moe-comm-overlap | nvidia | MoE | B* | Overlapping EP dispatch/combine with compute. |
| nemo-mbridge-perf-moe-long-context | nvidia | MoE | B* | CP sizing and recompute for long-context MoE training. |
| nemo-mbridge-perf-moe-hardware-configs | nvidia | MoE | B* | Point-in-time MoE training configs by hardware, used as seeds to re-measure. |
| tilegym-converting-cutile-to-triton | nvidia | kernels | B* | Porting cuTile kernels to Triton (TMA descriptors, autotune grids). |
| tilegym-monkey-patch-kernels-to-transformers | nvidia | kernels | B* | Swapping custom kernels into HF transformers modules by monkey-patching. The autonomous loop was removed. |
| cuda-python | nvidia | kernels | B* | cuda.core / cuda.bindings from Python. |
| modelopt-day0-release | nvidia | quantization | B* | Gate sequence for releasing a quantized checkpoint (canary, uncertainty, verbosity gates). |
| aisim-deployment-search | nvidia | inference engines | B* | Simulated search over serving configurations. The output is a prediction. |
| aisim-gpu-selection-and-sizing | nvidia | inference engines | B* | Simulated GPU type and count sizing for a latency target. |
| dynamo-find-serving-recipe | nvidia | inference engines | B* | Finding published serving recipes as seeds. |
| edge-llm-convert-model | nvidia | inference engines | B* | TensorRT Edge-LLM conversion for edge devices. |
| jetson-inference-mem-tune | nvidia | inference engines | B* | Memory flags per runtime on Jetson (vLLM, SGLang, llama.cpp, Edge-LLM). |
| nccl-docs | nvidia | distributed | B* | Version-matched NCCL documentation and env-var lookup. |
| nemo-gym-reward-profiling | nvidia | RL/preference | B* | Profiling reward coverage and difficulty before choosing RL tasks. |
| huggingface-trackio | huggingface | evaluation/statistics | B* | Local metric logging and querying with Trackio (local mode only). |
