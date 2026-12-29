# Third-party skills: review summary and catalog

Eight skill repositories were security-reviewed and assessed for relevance on 2026-12-16. Each
was cloned read-only at a pinned commit, and nothing from them was executed or installed. The
review covered:
- licenses
- every skill's purpose, relevance and risk
- a grep sweep for network calls, credentials, `eval`/`exec`, install commands and prompt
  injection
- hooks, settings, MCP and plugin files
- technical accuracy of the candidate skills

What was copied, from which commit, and how it was patched is in `manifest.yaml`.
`scripts/vendor_skills.py` re-applies it (`--check` reports drift).

## Layers (generic vs DeepSeek-specific)

| Layer | Where | Loaded |
|---|---|---|
| Project workflows (in-house) | `.claude/skills/{literature-review, checkpoint-inspection, feasibility-estimate, expert-profiling, routing-experiment, gpu-job, quant-eval, benchmark-run, result-interpretation, publication-prep, session-handoff}` | Listed every session |
| **DeepSeek-V4.1-specific** (in-house, source-grounded) | `.claude/skills/deepseek-v41/` + `docs/kb/deepseek-v41/` | Listed; references read on demand |
| Generic research methodology (vendored) | `.claude/skills/{experimental-design, statistical-power, statistical-analysis, hypothesis-generation, rigor-review}` | Listed every session |
| Generic ML engineering (vendored) | `.claude/skills/{nnsight, pytorch-fsdp2, trl-training, hf-cli, cccl, compute-sanitizer-diagnose-cuda-bugs, mlx-quantization, mlx-performance, mlx-metal-kernels, mlx-core-semantics}` | Listed every session |
| Catalog (vendored, not listed) | `third_party/skills/<source>/<skill>/` | Read on demand via this file |

Rules:
- Generic skills must not make architecture claims about DeepSeek models. The DeepSeek skill and
  knowledge base are the only authority there.
- When a generic skill contradicts the knowledge base, the knowledge base wins, and the
  contradiction is reported.

## Decisions by repository

| Repository @ commit | License | Skills | Installed | Catalog | Key findings |
|---|---|---|---|---|---|
| K-Dense-AI/scientific-agent-skills @ `157fc7be` | MIT (per-skill licenses mixed) | 177 | 4 | 4 | Statistics and design skills are rigorous. **136 skills carry a self-citation instruction** (removed). Several pre-approve tools via `allowed-tools` (removed). 10+ skills route queries to paid services (OpenRouter, Parallel, Exa, BGPT, Modal), and `autoskill` reads screen-capture history; all rejected. No hooks or MCP configs. |
| Orchestra-Research/AI-research-SKILLs @ `773a5294` | MIT | 98 | 3 | 1 | Core-topic skills are **technically wrong** and would contradict the DeepSeek KB: the moe-training DeepSeek router, swapped forward/reverse KL in distillation, Wanda thresholding in pruning, removed vLLM speculative flags. `autoresearch` tells the agent not to ask permission and to use any cloud compute (high risk, rejected). The README tells agents to fetch and follow a remote prompt. |
| alpharomercoma/mlx-agentic-development @ `c07fb719` | Apache-2.0 | 8 | 4 | 4 | Current for MLX 0.32 / mlx-lm 0.31, with a dated verification ledger. Its **SessionStart hook** runs `.venv/bin/python` in every session (excluded). Its own placebo-controlled study found the facts helped but the skill packaging did not. |
| googlecolab/google-colab-cli @ `8ba63ff1` (`colab-operator` identical to v0.8.1) | Apache-2.0 | 1 | 0 | 1 | Used as a reference under `gpu-job`. The default OAuth flow is copy-paste: use ADC. Teardown is not guaranteed on SIGKILL or network loss, and there is no wall-clock cap. Post-0.8.1 `mcp_config.json` runs unpinned `uvx git+…` (rejected). |
| PicoMLX/mlx-swift-lm-skill @ `26344263` | MIT | 2 | 0 | 2 | Docs only, low risk, but written for mlx-swift-lm 2.x (upstream is 3.33). Catalog until a Swift runtime exists. |
| hung-phan/ml-skills @ `bc99221e` | **No license file** | 1 (+80 refs) | 0 | 0 | Cannot be redistributed. Its "use FIRST for any ML task" trigger would compete with our skills, and its MoE page misstates DeepSeek-V3 routing. Rejected. |
| huggingface/skills @ `b6c2970a` | Apache-2.0 (`hf-mem` declares MIT) | 18 (+10 MCP-served) | 2 | 3 | `hf-cli`, `huggingface-datasets` and the MCP-served `hf-share-trace` give step-by-step paths for **uploading `~/.claude` session traces** (removed or rejected). Paid compute (Jobs, sandboxes, Endpoints, SageMaker) is one instruction away, so `gpu-job` stays the only route. `hf skills add` installs from unpinned `main`. No token is ever printed. |
| NVIDIA/skills @ `350d0d11` | Apache-2.0 (code) + CC-BY-4.0 (skills) | 538 | 2 | 8 | The `nvidia-skills` plugin installs **SessionStart and UserPromptSubmit hooks** that read every prompt and inject `npx skills … -y` install commands (rejected). 136 skills pre-approve unrestricted Bash (removed). One skill is "NVIDIA Proprietary / internal" (rejected). 34 skills use hosted NVIDIA APIs. The quantization-search and eval-statistics methods are excellent, but they are NeMo/ModelOpt-specific, so they are catalog references. |

## Catalog (read on demand; not listed as skills)

To use one, Read its `SKILL.md` and the reference files it links. Catalog skills have the same
patches and local notes as installed ones.

| Skill | Path | Use it for |
|---|---|---|
| scientific-critical-thinking | `third_party/skills/kdense/scientific-critical-thinking/` | Evidence-appraisal checklists: biases, confounders, evidence hierarchy (biomedical framing) |
| peer-review | `third_party/skills/kdense/peer-review/` | Claim–evidence matrix and manuscript review, at publication time |
| arbor | `third_party/skills/kdense/arbor/` | Hypothesis-tree research orchestration. The idea is useful; its merge gate needs paired statistics |
| paper-lookup | `third_party/skills/kdense/paper-lookup/` | Provenance-recording retrieval over free scholarly APIs |
| brainstorming-research-ideas | `third_party/skills/orchestra/brainstorming-research-ideas/` | Ten ideation lenses (overlaps hypothesis-generation, so it is not installed) |
| mlx-compile-and-transforms | `third_party/skills/mlx-agentic/mlx-compile-and-transforms/` | `mx.compile`, grad/vmap pitfalls |
| mlx-env-setup | `third_party/skills/mlx-agentic/mlx-env-setup/` | Installing MLX on a Mac |
| mlx-lm-workflows | `third_party/skills/mlx-agentic/mlx-lm-workflows/` | mlx-lm convert, generate and serve (partly unverified upstream) |
| mlx-profiling | `third_party/skills/mlx-agentic/mlx-profiling/` | Metal capture and profiling (partly unverified upstream) |
| colab-operator | `third_party/skills/colab-cli/colab-operator/` | Colab CLI reference, always used *through* gpu-job |
| mlx-swift-lm, mlx-swift | `third_party/skills/picomlx-swift/` | Swift MLX inference (outdated API, see notes) |
| hf-mem | `third_party/skills/huggingface/hf-mem/` | Download-free VRAM / KV fit estimate; a cross-check for feasibility-estimate only |
| huggingface-papers | `third_party/skills/huggingface/huggingface-papers/` | HF paper pages, linked models and datasets (read endpoints only) |
| huggingface-datasets | `third_party/skills/huggingface/huggingface-datasets/` | Dataset Viewer API: splits, rows, search and filters without downloading |
| modelopt-quant-recipe-search | `third_party/skills/nvidia/modelopt-quant-recipe-search/` | **Read from quant-eval:** quantization as a constrained search; active bytes including scales |
| nemo-gym-analyzing-results | `third_party/skills/nvidia/nemo-gym-analyzing-results/` | **Read from result-interpretation / benchmark-run:** comparability before noise, CI of the difference, non-inferiority margins |
| convert-hf-to-te | `third_party/skills/nvidia/convert-hf-to-te/` | Transformer Engine / FP8 conversion with BF16 parity first |
| trtllm-serve-config-guide | `third_party/skills/nvidia/trtllm-serve-config-guide/` | Source-backed TRT-LLM serving configs (B200/H200 focus) |
| nemo-mbridge-perf-moe-optimization-workflow | `third_party/skills/nvidia/nemo-mbridge-perf-moe-optimization-workflow/` | MoE performance measurement contract; training-equivalent vs benchmark-only changes |
| skillevaluator | `third_party/skills/nvidia/skillevaluator/` | Design reference for skill-uplift evaluation (do not run: it sends prompts to an external LLM) |
| nemo-rl-auto-research | `third_party/skills/nvidia/nemo-rl-auto-research/` | Research-ledger mechanics and stop rules |
| jetson-speculative-decoding | `third_party/skills/nvidia/jetson-speculative-decoding/` | Edge speculative-decoding acceptance criteria |

Pinned links for reference only (not vendored). Verify against upstream before relying on them:
- Orchestra `22-agent-native-research-artifact/compiler`: structured paper-ingestion schema.
- Orchestra `20-ml-paper-writing/ml-paper-writing`: citation-verification workflow.
- Orchestra `06-post-training/{verl, miles, slime}`: MoE RL frameworks.
- Orchestra `01-model-architecture/torchtitan`: FSDP2 + EP training.
- Orchestra `11-evaluation/lm-evaluation-harness`: likelihood and perplexity checks.

All of these are at
https://github.com/Orchestra-Research/AI-research-SKILLs/tree/773a52944ba4747a18bd4ae9ade53fff041adcbc.

### Breadth expansion (2026-12-16)
73 more catalog skills were added for breadth: Orchestra core topics (MoE training, pruning,
distillation, speculative decoding, quantization, inference engines, PEFT, RL post-training,
distributed training, interpretability, alternative architectures, tokenization, data, paper
writing), K-Dense scientific methods, NVIDIA MoE/perf/kernel skills and HF trackio (local mode).
Policy: a technically flawed skill may enter the **catalog** with a precise ERRATA banner and note
(correction + primary source) because knowing the alternatives helps ideation and critique; a
dangerous one (egress, pipe-to-shell, permission bypass, executing model output on the host) is
rejected or patched. Quality grades and when to read each skill: [CATALOG_INDEX.md](CATALOG_INDEX.md).
Line-level corrections with sources: [ERRATA.md](ERRATA.md). Rejections: [REJECTED.md](REJECTED.md).
For verified method facts prefer `docs/kb/methods/` (skill `ml-methods-kb`); the catalog adds
tooling and practice, not ground truth.

## Gaps no external repo filled (built in-house)

- DeepSeek-V4.1 architecture: `deepseek-v41` skill and KB.
- MoE expert pruning and merging, adaptive top-k: `routing-experiment`, `expert-profiling`.
- MTP/DSpark speculative decoding and KV-cache compression.
- LLM-evaluation statistics (paired by task, seed variance): `result-interpretation`, `benchmark-run`.
- Triton and Metal kernel *methodology* for MoE dispatch (CCCL and compute-sanitizer cover CUDA primitives and debugging).

## Does any of this help? (measured, not assumed)

`evals/skill_efficacy/` runs the same graded tasks without a skill, with the skill on demand,
and with it injected. Skills that do not beat the no-skill arm, or that introduce errors, get
fixed or removed.
