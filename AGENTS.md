# AGENTS.md: specialist agents and how to use them

The project uses Claude Code subagents defined in `.claude/agents/`. Each specialist has a
narrow mandate, a list of the files it owns, and the output format it must return. All agents
inherit the hard rules in `CLAUDE.md`: no fabrication, public/private separation, no
credentials, budget enforcement, license hygiene.

| Agent | Use it for | Never |
|---|---|---|
| `literature-scout` | Finding and verifying papers, repos and model cards; prior-art and novelty checks | Citing an id it has not opened |
| `moe-pruning` | Expert-importance scoring, keep-set construction, pruning experiments | Pruning without a held-out eval |
| `adaptive-routing` | Routing policies, active-k modes, router calibration | Changing routing semantics without an identity test |
| `inference-systems` | Runtimes (MLX, llama.cpp, vLLM), kernels, residency/offload, KV cache, Engram placement, multi-agent serving | Reporting speed without context length and batch shape |
| `quant-specdec` | Mixed-precision allocation, DSpark/MTP speculative decoding, acceptance measurement | Mixing up acceptance rate and speedup |
| `post-training` | Distillation and healing after compression (LoRA, router-only, KD) | Training on eval data |
| `data-curation` | Calibration/eval datasets, agentic trajectories, contamination checks, licenses | Using an unpinned or unlicensed dataset |
| `benchmark-eval` | Coding benchmarks, harness setup, statistics, isolated execution | Running generated code outside a sandbox |
| `compute-budget` | GPU provider jobs, the CU ledger, cost estimates, teardown | Exceeding an approved budget or buying compute |
| `critical-reviewer` | Adversarial review of claims, statistics, reproducibility and public/private leaks | Approving a result it has not reproduced from the run directory |
| `deepseek-architect` | DeepSeek-V4.1 internals with file:line citations; maintains `docs/kb/deepseek-v41/` | Answering from V3/V4 memory instead of the pinned sources |
| `methodologist` | Hypotheses, design, power analysis and pre-registration before an experiment runs | Letting an experiment start without a stopping rule and a sample-size justification |

## Skills and knowledge: what each agent loads

Agents preload only the one or two skills their job always needs (`skills:` in the frontmatter).
Everything else is listed in the agent's "Skills and references" section and loaded only when
the task calls for it. The layers:

| Layer | Contents | Where |
|---|---|---|
| Project workflows | literature-review, checkpoint-inspection, feasibility-estimate, expert-profiling, routing-experiment, gpu-job, quant-eval, benchmark-run, result-interpretation, publication-prep, session-handoff | `.claude/skills/` (in-house) |
| **DeepSeek-specific** | `deepseek-v41` skill and the versioned KB | `.claude/skills/deepseek-v41/`, `docs/kb/deepseek-v41/` |
| Generic methodology | experimental-design, statistical-power, statistical-analysis, hypothesis-generation, rigor-review | `.claude/skills/` (vendored, pinned) |
| Generic ML engineering | nnsight, pytorch-fsdp2, trl-training, hf-cli, cccl, compute-sanitizer, mlx-* | `.claude/skills/` (vendored, pinned) |
| Catalog | Reviewed skills that are not listed, read by path | `third_party/skills/` (see its README) |
| External tools | MCP `huggingface`, `arxiv`, `deepwiki`; CLI fallback `edgecoder-mcp` | `.mcp.json`, `docs/infra/research_tools.md` |

Generic skills never override the DeepSeek KB on DeepSeek specifics. Whether a skill helps is
measured in `evals/skill_efficacy/`, not assumed.

## Delegation protocol
1. Give the agent the goal, the files to read, what is already ruled out, and the exact
   deliverable.
2. Agents write durable output to files: `private/` for findings, the repo for code and
   methodology. They return a short summary with paths.
3. Results that change direction go through `critical-reviewer` before they are recorded in
   `private/STATUS_PRIVATE.md` or the decision log.
4. Parallelize independent work (for example literature and profiling). Never run two agents
   on the same files.
