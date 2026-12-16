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

## Delegation protocol
1. Give the agent the goal, the files to read, what is already ruled out, and the exact
   deliverable.
2. Agents write durable output to files: `private/` for findings, the repo for code and
   methodology. They return a short summary with paths.
3. Results that change direction go through `critical-reviewer` before they are recorded in
   `private/STATUS_PRIVATE.md` or the decision log.
4. Parallelize independent work (for example literature and profiling). Never run two agents
   on the same files.
