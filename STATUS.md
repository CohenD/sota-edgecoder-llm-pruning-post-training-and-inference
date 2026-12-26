# STATUS

_Last updated: 2026-12-26. Public-safe summary. Detailed results and plans are kept
privately (see CLAUDE.md)._

## Added 2026-12-26
- **DeepSeek-V4.1 KB fix:** several tool results in one message are joined with a blank line
  (`docs/kb/deepseek-v41/prompt_encoding_and_tools.md`, `6c8744d`).
- **CPU-only evaluation runs** (0 GPU credits) continue on the flagship. Methods, results and next
  actions are not public until the owner reviews them.

## Added 2026-12-21 to 2026-12-23
- **Incremental-decode runtime for expert-pruned DeepSeek-V4.1** (`src/edgecoder/flagship/runtime_v41.py`):
  - batched decode, grouped experts and fused dequantisation;
  - small-GPU options: FP8-stored spine, host-side embedding, and a disk expert tier with parallel per-layer reads;
  - bounded prefill transients;
  - DSpark draft head (`mtp.*`) with greedy drafting and exact acceptance accounting (sequential verification; no
    multi-token verify pass yet, so no speed-up is measured).
- **GPU jobs now run** on the owner's Colab account, through the `edgecoder.compute` ledger and an owner-approved
  budget (`scripts/launch_job.py`, with `--high-mem` for high-RAM VMs). Launcher changes:
  - unbilled handling of refused allocations;
  - remote-log following with a second kernel client after a lost connection;
  - a 240 s recovery margin before the session cap.
- **Data split:** dotted SWE-smith repository names are kept, and renamed projects are joined (`e3ec60f`).
- All flagship measurements (pruning fidelity, generation correctness, draft acceptance, recovery training) are private
  until the owner reviews them.

## Added 2026-12-21
- **Expert-pruning checkpoint builder** for DeepSeek-V4.1-Flash-1214:
  - Code: `src/edgecoder/flagship/prune_checkpoint.py`, CLI `scripts/prune_v41.py`, tests in
    `tests/test_prune_checkpoint.py` (offline). Commands and methodology:
    `docs/methods/v41_expert_pruning_build.md`.
  - Streams one shard at a time from Hub byte ranges. Writes are atomic and resumable, with
    sha256 done-markers.
  - Emits a expert-subset fingerprint, per-tensor sha256 manifest, index and configs.
  - Supports uniform or non-uniform retention (per-layer count or padding) and an optional
    full-router sidecar.
  - Refuses hash or group routing.
- DeepSeek-V4.1 KB 1.3.0: complete list of expert-indexed tensors (`routing_math.md` §7).
- Equivalence and size results are private until the owner reviews them.
- **Layer-local recovery utilities** for pruned MoE layers (`src/edgecoder/train/layer_local.py`, tests in
  `tests/test_layer_local.py`, CPU-only):
  - router adaptation (selection-bias correction + low-rank gate update), shared-expert and expert LoRA;
  - an exact Gram-matrix reconstruction loss;
  - two-stage routing consistent with training;
  - reduced top-k support.

  Recovery runs on the flagship are queued; results are private.

## Added 2026-12-18
- **Data v2.1:** repository split keyed on the repository name, so a renamed or forked repository
  cannot land on both sides. Post-cutoff evaluation repositories are pinned to the evaluation side.
  SWE-bench Verified repositories are excluded by name (`94d8c70`).
- **CPU-only follow-up runs** (0 GPU credits): a speculative-decoding identity check on a CPU
  proxy, seed replication for an earlier control, reruns of the agentic-domain analyses on data
  v2.1, and one flagship study on streamed DeepSeek-V4.1 weights. Results are private until the
  owner reviews them.
- **GPU work** is still blocked on the owner accepting the Colab terms.

## Added 2026-12-17
- **Bash outbound guard rewrite** committed after three independent review rounds (`296fdf8`;
  threat model in `docs/infra/outbound_threat_model.md`).
- **Ledger fix:** a Colab job that never receives a runtime is not billed for wall time (`bdade66`).
- **MLX bandwidth microbenchmarks** for Apple silicon (`bench/mlx/`, mlx 0.32.5): sequential read,
  dense GEMV, expert gather and dequantisation timing, with a verification mode. Not yet run on hardware.
- **Expert-subset selection** (random / frequency / contribution, optional sink-expert protection,
  per-layer static k): `src/edgecoder/routing/expert_selection.py`. **Recovery training** (router-only
  distillation, LoRA, LoRA + distillation): `src/edgecoder/train/recovery.py`. **Benchmark loaders**
  (HumanEval+/MBPP+ via evalplus, LiveCodeBench, GSM8K, MMLU): `src/edgecoder/eval/benchmarks.py`.
  GPU job configs `configs/experiments/g002_*.yaml`, `g003_*.yaml` (not launched).
- **Data v2** (`src/edgecoder/data/sources_v2.py`): calibration/evaluation splits by repository,
  SWE-bench Verified repositories excluded, agent scaffold stripped, both tool-call formats rendered,
  an evaluation-only set of post-cutoff code (PyPI release diffs pinned by sha256), n-gram overlap
  diagnostics. Fixes two v1 defects (a benchmark repository in the agentic split; OpenAI-style tool
  calls dropped by the renderer).
- **NOTICE** updated for every new dataset, draft model and reference code (licenses and pins).
- **GPU:** two Colab A100 allocation attempts failed before any runtime was assigned (0 CU actually
  spent). Retry waits on the owner accepting the Colab terms in a browser.

## Added 2026-12-16 (night)
- **Storage tiers** design (`docs/infra/storage_tiers.md`): GitHub for code and notes, private
  Hugging Face repos for versioned model artifacts (internal 800 GB cap), one dedicated Drive folder
  for bulk artifacts (`drive.file` scope, no `drive.mount`), recipes instead of weights where possible.
- **Artifact manifest + resumable Drive uploader** (`src/edgecoder/storage/`, stdlib, tested
  offline against a fake server). Not yet used against real Drive.
- **Second CPU proxy supported:** `openbmb/MiniCPM5-15B-A2.5B` (160 experts, top-16) runs through
  the streamed executor (checkpoint-name alias fix, exact on a tiny model).
- **G001 launcher** fixed for ADC-only Colab login; pilot config
  `configs/experiments/g001_pilot_minicpm5.yaml`. Waiting on the owner's login; 0 CU spent.
- Bash outbound guard rewrite: two independent review rounds (committed 2026-12-17 after a third).

## Next (public view)
- Owner: accept the Colab terms once in a browser, then the first GPU task-level evaluation runs within
  the approved budget. Optional: run `bench/mlx` on an Apple-silicon Mac (~30 min).
- Proxy reruns on data v2; flagship measurements through header-only and range-read inspection.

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
- **Vetted third-party skills:** 13 installed and ~95 catalogued (73 added for breadth, flawed ones
  with ERRATA notes; `third_party/skills/CATALOG_INDEX.md`, `ERRATA.md`) from 7 security-reviewed repos,
  pinned and patched through `third_party/skills/manifest.yaml` (`scripts/vendor_skills.py
  --check` detects drift). Review summary: `third_party/skills/README.md`.
- **Research MCP servers** (`.mcp.json`): Hugging Face, arXiv (`arxiv-mcp-server` 0.8.2),
  DeepWiki, all verified with live calls in a cloud session. CLI fallback `edgecoder-mcp`.
  A `PreToolUse` outbound guard enforces the data-exposure policy (`docs/infra/research_tools.md`).
- **Skill-efficacy harness** (`evals/skill_efficacy/`): pre-registered three-arm protocol,
  16 tasks with verified keys, deterministic grader (v1.1, deviation logged). Stage-1 pilot run;
  results private. **Capability assessment** (`evals/capability/`): 26 public tasks (derivation,
  wrong assumptions, calculations, implement-from-paper with hidden tests, debugging, statistics,
  critique) plus private design tasks; stage 2 run (results private).
- **Knowledge base** (`docs/kb/`): DeepSeek-V4.1 KB 1.1.0 (15 files, independently verified:
  448 claims checked, 9 corrected); architecture cards for 14 other MoE/hybrid families plus
  alternatives; method references for compression, training and inference. Index skills `deepseek-v41`,
  `model-architectures`, `ml-methods-kb`. Coverage map: `docs/research/competency_matrix.md`.
- **Literature search** without keys: `python -m edgecoder.litsearch` (OpenAlex, Semantic
  Scholar), behind the outbound guard (`docs/infra/literature_sources.md`).
- **Private research storage:** separate private repo checked out at `./private`, synced by
  `scripts/private_sync.py` (verifies private visibility before any transfer, verifies the push).
  Git hooks and CI keep `private/` out of this repo (`docs/infra/private_storage.md`).
- **Outbound protections:** MCP/web guard, Bash guard, no-network sandbox for untrusted code
  (`scripts/sandbox_run.sh`); threat model in `docs/infra/outbound_threat_model.md`.
- **Cloud environment setup script** saved to the owner's environment. It installs the CPU-torch
  venv, Colab CLI 0.8.1 and the arXiv MCP server, and is unproven until a fresh container
  builds with it.

## In progress
- Offline analysis of E002 + union data (0 CU).

## Research experiments (CPU proxy, 0 CU; results kept private)
- **E001:** active-expert elasticity, adaptive budgets, routing locality, domain expert subsets
  (`experiments/E001-topk-elasticity/`).
- **E001b:** adaptive policies under drop semantics (done: `runs/E001b/20261216T153131`).
- **E003:** expert-subset criterion comparison (done, private protocol: `runs/E003/20261216T163215`).
- **E001c:** expert subsets that protect attention-sink experts (done: `runs/E001c/20261216T113503`).
- **E002:** teacher-forced MTP draft acceptance under expert reduction and pruning
  (`experiments/E002-mtp-acceptance/`). The MTP head loads from the checkpoint
  (`src/edgecoder/runtime/mtp.py`).

## Next
0. Infrastructure work is closed (capability assessment run; decision rule applied).
1. Finish the E001 analysis. Decide which flagship-relevant quantities need GPU measurement.
2. First GPU experiment on a single-GPU MoE proxy, with task metrics, once the owner approves a
   budget.
3. Port the flagship's routing hooks to a runtime that supports `deepseek_v41` (vLLM / SGLang /
   llama.cpp / MLX).

## Owner actions needed
- **Approve a GPU compute budget** (CU cap, accelerator list, per-job cap). Without it, paid
  jobs are refused by design.
- **Choose a Colab authentication route** (`docs/infra/compute_providers.md`).
- **Add `CohenD/Edgecoder-Private` to the "pruner" environment's Repositories** so new sessions
  get it automatically.
- **Approve the `.claude/settings.json` hook registration** (session-start pull, end-of-turn
  autosave, Bash guard, telemetry opt-outs).
- **Consider restricting the environment network** to an allowlist
  (`docs/infra/outbound_threat_model.md`).
- Optional: OpenReview account (reviews) and OpenAlex key, as environment secrets only.
