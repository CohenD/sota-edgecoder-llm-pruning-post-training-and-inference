# STATUS

_Last updated: 2026-12-16 (session 1, tooling update). Public-safe summary. Detailed results and plans are kept
privately (see CLAUDE.md)._

## Exists and is tested
- **Architecture inventory** of DeepSeek-V4.1-Flash-1214 from its safetensors headers
  (`docs/architecture/deepseek_v41_flash_1214.md`).
- **Feasibility model** (roofline + expert-union + speculative decoding + KV + Engram-on-SSD),
  calibrated against public M5 Ultra measurements (`src/edgecoder/feasibility`).
- **Routing-policy framework**:
  - patches HF `transformers` MoE models
  - fixed / top-p / threshold / entropy policies
  - expert masks and routing recorders
  - exact identity on qwen3_moe, olmoe and deepseek_v3
- **Layer-streamed CPU executor** for MoE checkpoints larger than RAM; exact against the full
  model on tiny models.
- **Fidelity metrics**, pinned calibration/eval data sources, run manifests.
- **Compute-provider abstraction** (local, Colab CLI) with a CU ledger and hard budget
  enforcement.
- **E001 analysis script:** `scripts/analyze_e001.py`. **Budget-enforced job launcher:**
  `scripts/launch_job.py`.
- **Agent infrastructure:** `CLAUDE.md`, `AGENTS.md`, 12 specialist agents (including
  `deepseek-architect` and `methodologist`), 11 in-house workflow skills.
- **Vetted third-party skills:** 13 installed and 21 catalogued from 7 security-reviewed repos,
  pinned and patched through `third_party/skills/manifest.yaml` (`scripts/vendor_skills.py
  --check` detects drift). Review summary: `third_party/skills/README.md`.
- **Research MCP servers** (`.mcp.json`): Hugging Face, arXiv (`arxiv-mcp-server` 0.8.2),
  DeepWiki, all verified with live calls in a cloud session. CLI fallback `edgecoder-mcp`.
  A `PreToolUse` outbound guard enforces the data-exposure policy (`docs/infra/research_tools.md`).
- **Skill-efficacy harness** (`evals/skill_efficacy/`): pre-registered three-arm protocol,
  16 tasks with verified keys, deterministic grader. The pilot has not been run yet.
- **Cloud environment setup script** saved to the owner's environment. It installs the CPU-torch
  venv, Colab CLI 0.8.1 and the arXiv MCP server, and is unproven until a fresh container
  builds with it.

## In progress
- **DeepSeek-V4.1 knowledge base** (`docs/kb/deepseek-v41/`, not yet published): 15 source-cited
  reference files are drafted. They are awaiting an independent citation check before publication
  and before the `deepseek-v41` skill is written.

## Paused (CPU proxy, 0 CU; results kept private)
- **E001:** active-expert elasticity, adaptive budgets, routing locality, domain keep-sets
  (`experiments/E001-topk-elasticity/`).
- **E001b:** adaptive policies under drop semantics (same protocol).
- **E001c:** keep-sets that protect attention-sink experts (same protocol).
- **E002:** teacher-forced MTP draft acceptance under expert reduction and pruning
  (`experiments/E002-mtp-acceptance/`). The MTP head loads from the checkpoint
  (`src/edgecoder/runtime/mtp.py`).

## Next
0. Verify and publish the DeepSeek KB, write the `deepseek-v41` skill, then run the
   skill-efficacy pilot.
1. Finish the E001 analysis. Decide which flagship-relevant quantities need GPU measurement.
2. First GPU experiment on a single-GPU MoE proxy, with task metrics, once the owner approves a
   budget.
3. Port the flagship's routing hooks to a runtime that supports `deepseek_v41` (vLLM / SGLang /
   llama.cpp / MLX).

## Owner actions needed
- **Approve a GPU compute budget** (CU cap, accelerator list, per-job cap). Without it, paid
  jobs are refused by design.
- **Choose a Colab authentication route** (`docs/infra/compute_providers.md`).
- **Decide on durable private storage** for unpublished results (ADR-0002).
