# Competency coverage matrix

Which skill, reference and agent covers each discipline a frontier MoE-efficiency lab needs,
where the authoritative sources are, what is still missing, and how coverage is validated.
Snapshot 2026-12-16. Evaluation results are private; this page only says whether a check exists.
The `docs/kb/methods/compression/` references are being written; until a file exists, the
`ml-methods-kb` skill says so rather than answering from memory.

**Layers.**
- **Installed skills** (`.claude/skills/`): listed in every session, so they are kept few.
- **KB references** (`docs/kb/`): source-grounded and pinned; reached through the index skills
  `deepseek-v41`, `model-architectures` and `ml-methods-kb`.
- **Catalog** (`third_party/skills/`, ~110 entries): read on demand. Quality grades are in
  `CATALOG_INDEX.md` and corrections in `ERRATA.md`.
- **Agents** (`.claude/agents/`): 12 specialists. Each one's "Skills and references" section
  routes it to the layers above. No new agents were added for breadth.

**Validation codes.**
- **S1**: recall smoke test (`evals/skill_efficacy`).
- **S2**: capability tasks (`evals/capability`, private design tasks).
- **V**: independent citation verification of the KB.
- **T**: unit tests in this repo.
- **—**: none yet.

## Fundamental AI science
| Topic | Skills / references | Authoritative sources | Agent | Gaps | Validation |
|---|---|---|---|---|---|
| Deep-learning theory, optimization, loss landscapes, numerical stability | catalog `orchestra/ml-training-recipes`; `mlx-core-semantics` (dtype/precision) | papers via arxiv MCP / `edgecoder.litsearch` | methodologist, critical-reviewer | no curated theory reference; covered by primary papers on demand | S2 (B1 numerical bug) |
| Transformer internals | `model-architectures`, `deepseek-v41`, `ml-methods-kb` (long-context and KV) | transformers code at pinned SHA; tech reports | deepseek-architect, inference-systems | — | V (DeepSeek KB), S1, S2 (R3, W1, B3) |
| Representation learning, scaling laws | catalog `orchestra/nanogpt`, `litgpt` | primary papers | literature-scout | no scaling-law reference | — |
| Mechanistic interpretability (patching, circuits, SAEs) | `nnsight` (installed, local only); catalog `orchestra/{transformer-lens,saelens,pyvene}` | library docs at pinned commits | moe-pruning, adaptive-routing | no SAE-on-router reference | — |
| Alternative architectures (SSM, hybrids, conditional compute) | `model-architectures` → `alternatives.md`, hybrid cards; catalog `orchestra/{mamba,rwkv}` | arXiv sections + implementations cited per card | deepseek-architect, literature-scout | — | — |

## Architecture and specialization
| Topic | Skills / references | Authoritative sources | Agent | Gaps | Validation |
|---|---|---|---|---|---|
| MoE architecture and training | `model-architectures`, `deepseek-v41`; catalog `orchestra/{moe-training,megatron-core}` (C-grade, errata) | configs + modelling code at SHA | deepseek-architect, moe-pruning | expert-parallel training recipes are secondary-source only | S2 (R4, C3) |
| Routing math, load balancing | `deepseek-v41` (`routing_math.md`), `model-architectures` (router families) | V4.1 `inference/model.py`; DeepSeek-V3 §2.1.2 | adaptive-routing | — | V, S1, S2 (R1, I3, B2) |
| Expert merging, low-rank | `ml-methods-kb` → `compression/{moe_expert_pruning_and_merging,low_rank_and_model_merging}.md`; catalog `orchestra/model-merging` | papers + code at SHA | moe-pruning | — | — |
| Pruning (Wanda, SparseGPT, reconstruction, activation-aware) | `ml-methods-kb` → `compression/unstructured_and_semistructured_pruning.md`; catalog `orchestra/model-pruning` (C-grade) | arXiv 2306.11695, 2301.00774 + code | moe-pruning | — | S2 (I1) |
| Domain capability extraction, dynamic sparsity | `expert-profiling`, `routing-experiment`; `ml-methods-kb` (dynamic skipping) | project code `edgecoder.routing` | moe-pruning, adaptive-routing | prior art tracked in `docs/research/prior_art.md` | T, S2 (K3) |
| Head / layer / depth / width pruning | `ml-methods-kb` → `compression/structured_pruning_and_depth_width.md`; `deepseek-v41` (`text_only_and_removal.md`, CED constraints) | papers + code | moe-pruning | — | — |
| Model merging | `ml-methods-kb` (task arithmetic, TIES, DARE) | papers with equations | moe-pruning, post-training | — | — |
| Catastrophic forgetting | `ml-methods-kb` → `training/forgetting_and_capability_preservation.md` | papers | post-training, benchmark-eval | — | — |
| Architecture surgery, checkpoint transformation | `checkpoint-inspection`, `deepseek-v41` (`numerics_and_checkpoint.md`), `model-architectures` (what to slice) | safetensors headers, `convert.py` at SHA | deepseek-architect | no tested surgery tool yet | S2 (W4) |

## Training and post-training
| Topic | Skills / references | Authoritative sources | Agent | Gaps | Validation |
|---|---|---|---|---|---|
| Pretraining, continued pretraining | catalog `orchestra/{torchtitan,megatron-core,litgpt}`, `pytorch-fsdp2` (installed) | library docs at pinned commits | post-training | out of compute scope | — |
| SFT, LoRA, QLoRA, DoRA | `trl-training` (installed), `ml-methods-kb` → `training/peft.md`; catalog `orchestra/peft` | papers; TRL b292ec4, peft bf1ff3a | post-training | — | — |
| Distillation (logit, representation, sequence, trajectory) | `ml-methods-kb` → `training/distillation.md`; catalog `orchestra/knowledge-distillation` (C-grade: KL direction errata) | MiniLLM, GKD, Kim & Rush; TRL trainers | post-training | trajectory distillation for agents: primary papers only | — |
| Progressive compression | `ml-methods-kb` (Minitron-style prune + distill) | papers | moe-pruning, post-training | — | — |
| RLHF/RLAIF/RLVR, GRPO, DPO, PPO | `trl-training`, `ml-methods-kb` → `training/preference_and_rl.md`; catalog `orchestra/{grpo-rl-training,verl,openrlhf,simpo,slime,miles}` | papers; TRL defaults at SHA | post-training | — | — |
| Router-only training | `ml-methods-kb` (PEFT on routers), `deepseek-v41` (bias semantics) | code | post-training, adaptive-routing | no dedicated reference | — |
| QAT | `ml-methods-kb` → `compression/quantization_algorithms.md` | papers | quant-specdec | — | — |
| Curriculum, synthetic data | catalog `orchestra/{nemo-curator,ray-data}`, `data-curation` agent | dataset cards | data-curation | thin | — |
| Coding and agentic post-training | `trl-training`, `benchmark-run` | papers, SWE-Gym/SWE-smith cards | post-training, data-curation | no curated reference | — |
| Safety preservation | `ml-methods-kb` (capability regression) | papers | benchmark-eval | no safety eval suite selected | — |

## Inference and systems
| Topic | Skills / references | Authoritative sources | Agent | Gaps | Validation |
|---|---|---|---|---|---|
| Speculative decoding (MTP, DSpark, EAGLE, Medusa), exact vs approximate verification | `ml-methods-kb` → `inference/speculative_decoding.md`; `deepseek-v41` (`dspark_mtp.md`); catalog `orchestra/speculative-decoding` (C-grade) | Leviathan, Chen (note notation flip), EAGLE code, vLLM at SHA | quant-specdec | DFlash and block-diffusion drafters only if verifiable | S1, S2 (R2, I2) |
| Long context, sparse attention, MLA, GQA, KV compression, extension | `ml-methods-kb` → `inference/long_context_and_kv.md`; `deepseek-v41` (`kv_cache_and_attention.md`) | papers + engine code | inference-systems | — | V, S2 (R3, C2, W1) |
| Engram | `deepseek-v41` (`engram.md`) | V4.1 code + report | inference-systems | — | V |
| FP4/FP8/MXFP4/NVFP4, GPTQ, AWQ, HQQ, GGUF | `ml-methods-kb` → `compression/quantization_{algorithms,formats}.md`; `mlx-quantization`, `quant-eval`; catalog `orchestra/{gptq,awq,hqq,gguf,bitsandbytes}` | OCP MX spec, NVIDIA docs, llama.cpp structs at SHA | quant-specdec | — | S2 (W3) |
| Expert residency, SSD offload, prefetch | `feasibility-estimate`, `ml-methods-kb` → `inference/serving_systems.md` (llama.cpp `--moe-cache-mib`, kTransformers) | engine code at SHA | inference-systems | no measured SSD model yet | T (feasibility model) |
| Batching, prefix caching, scheduling | `ml-methods-kb` (PagedAttention, RadixAttention, chunked prefill) | vLLM, SGLang at SHA | inference-systems | — | — |
| Roofline modelling | `feasibility-estimate`, `ml-methods-kb` | Williams et al. (DOI), arXiv 2402.16363 | inference-systems | — | T, S2 (C4) |
| CUDA, Triton, Metal, MLX kernels | `cccl`, `compute-sanitizer-diagnose-cuda-bugs`, `mlx-metal-kernels`, `mlx-performance`; catalog `nvidia/*`, `orchestra/flash-attention` | vendor docs | inference-systems | Triton: catalog only | — |
| TP, EP, PP, FSDP | `pytorch-fsdp2`; catalog `orchestra/{megatron-core,accelerate,ray-train,torchtitan}`, `nvidia/nccl-docs` | docs | inference-systems, post-training | — | — |
| vLLM, SGLang, llama.cpp, MLX, TensorRT-LLM | `deepseek-v41` (`vllm.md`, `sglang_llamacpp_mlx.md`, `runtime_source_map.md`), `mlx-*`; catalog `orchestra/{vllm,sglang,llama-cpp,tensorrt-llm}` (stale-flag errata) | engine source at SHA | inference-systems | — | V |

## Data and evaluation
| Topic | Skills / references | Authoritative sources | Agent | Gaps | Validation |
|---|---|---|---|---|---|
| Tokenization | catalog `orchestra/{huggingface-tokenizers,sentencepiece}`; `deepseek-v41` (`prompt_encoding_and_tools.md`) | tokenizer.json at revision | data-curation | — | V |
| Licensing, dedup, contamination | `data-curation` agent, `literature-review` | dataset cards, licenses | data-curation | no automated contamination checker | — |
| Agent trajectories, synthetic data | `data-curation`; catalog `orchestra/nemo-curator` | SWE-Gym, SWE-smith, nebius cards | data-curation | — | — |
| Repo-level evaluation; SWE-bench, LiveCodeBench, Terminal-Bench, EvalPlus | `benchmark-run`, `scripts/sandbox_run.sh`; catalog `orchestra/lm-evaluation-harness` (host-exec parts stripped) | benchmark repos | benchmark-eval | SWE-bench harness needs Docker, which this container does not have | — |
| Long-context and tool-use evaluation | `benchmark-run` | — | benchmark-eval | no suite selected yet | — |
| Equivalence, non-inferiority, uncertainty, reproducibility | `statistical-analysis`, `statistical-power`, `result-interpretation`, `experimental-design`; `edgecoder.tracking.Run` manifests | Schuirmann (TOST), McNemar | methodologist, critical-reviewer | — | S1, S2 (S1–S4) |
| Pareto analysis | `result-interpretation` | — | benchmark-eval | no tooling | — |

## Research discovery
| Topic | Skills / references | Authoritative sources | Agent | Gaps | Validation |
|---|---|---|---|---|---|
| Literature synthesis, citation networks | `literature-review`, `hf-cli`; MCP arxiv / huggingface / deepwiki; `edgecoder.litsearch` (OpenAlex, S2) | primary papers | literature-scout | OpenReview reviews need a login (owner decision) | S1 (P1, P2) |
| Novelty assessment | `literature-review`, `docs/research/prior_art.md` | — | literature-scout | assessments are private | — |
| Implementing algorithms from papers | `ml-methods-kb` (equations + reference code) | papers + code at SHA | all implementing agents | — | S2 (I1–I3, hidden tests) |
| Ideation, finding weaknesses, discriminating experiments, alternatives | `hypothesis-generation`, `experimental-design`, `rigor-review`; catalog `orchestra/{brainstorming-research-ideas,creative-thinking-for-research}`, `kdense/scientific-brainstorming` | — | methodologist, critical-reviewer | — | S2 (private design, combination, alternatives tasks) |
| Peer review, publication | `rigor-review`, `publication-prep`; catalog `kdense/{peer-review,scientific-writing}`, `orchestra/{ml-paper-writing,systems-paper-writing}` | venue guidelines | critical-reviewer | publication requires owner approval | — |

## Open gaps (ranked by impact on current research)
1. **Stage-2 capability results.** Needed before claiming that any skill improves applied work.
2. **No automated contamination checker** for calibration and eval corpora.
3. **SWE-bench-style execution** needs Docker or a remote sandbox (compute budget decision).
4. **Router-only training and trajectory distillation** have no curated reference yet. Write
   them when post-training work starts, not before.
5. **OpenReview reviews.** These need an owner decision: a free account, with the credential
   kept only as an environment secret.
