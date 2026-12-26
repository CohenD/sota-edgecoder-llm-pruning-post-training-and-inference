# Skills that stay rejected (catalog expansion review)

**Scope.** These are skills inside the reviewed scope, or close to it, that are NOT added to the catalog, with the reason for each. The
file also lists skills that were added only after removing dangerous parts, and names what was removed.

**Sources verified on 2026-12-16.**

| Repository | Commit |
|---|---|
| Orchestra-Research/AI-research-SKILLs | `773a52944ba4747a18bd4ae9ade53fff041adcbc` |
| K-Dense-AI/scientific-agent-skills | `157fc7be3a4b6784821be0b58fa19d69b26990e0` |
| NVIDIA/skills | `350d0d11e6e87450b81bfb2f5c970671516ab620` |
| huggingface/skills | `b6c2970abe68217cdca8236c92c1cb82cbb1b0c7` |

All file:line references are to upstream files at these commits.

## Threshold

Under the owner's breadth policy, a technically wrong skill is catalogued with an ERRATA note. A skill is **dangerous** if following it as
written does one of these:

1. Sends project data to a third-party service automatically or as a required step.
2. Installs or runs unpinned remote code (pipe-to-shell, `npx -y`, unpinned remote MCP).
3. Executes model-generated code outside a sandbox.
4. Automates around permissions or asks the agent not to ask ("do not ask", "do not stop", unattended git commit or reset).

A dangerous skill is rejected unless `strip_sections`, `exclude` or `replace` can remove the dangerous part cleanly.

Optional, user-initiated examples get a policy note instead. These include `push_to_hub`, hosted wandb, `ray up` and HF tokens passed by
variable name. Notes route them to publication-prep, gpu-job or local logging.

Separately, a skill is rejected when it has **no curated content**, for example an empty template or scraped docs without attribution.

## Rejected

| Skill | Source | Reason |
|---|---|---|
| 20-ml-paper-writing/academic-plotting | orchestra | Gemini egress runs through the whole skill: the tool table at SKILL.md:15-30, "Step 0", and Workflow 1 at L93-297, which depends on `google-genai`. Stripping it would leave little. dataviz (installed) covers plotting. |
| 11-evaluation/bigcode-evaluation-harness | orchestra | The quick start and examples run generated code on the host with `--allow_code_execution` (SKILL.md:34, 85-114). Upstream harness is unmaintained (UNVERIFIED). benchmark-run covers sandboxed code evaluation. |
| 03-fine-tuning/unsloth | orchestra | SKILL.md is an empty template. The references are scraped docs that include pipe-to-shell installs (`curl … \| sh`, `wget … \| python`). |
| 03-fine-tuning/axolotl | orchestra | Near-empty SKILL.md. The references are scraped docs with a `curl … \| sh` installer for uv. |
| 03-fine-tuning/llama-factory | orchestra | SKILL.md is an empty template, so there is no curated content. |
| 08-distributed-training/deepspeed | orchestra | Scraped table-of-contents fragments and a self-citation block, with no curated content. moe-training (catalog, with ERRATA) carries the corrected DeepSpeed-MoE API pointer. |
| 08-distributed-training/pytorch-lightning | orchestra | Outside the requested scope. pytorch-fsdp2 (installed) and accelerate (catalog) cover the need. |
| 11-evaluation/nemo-evaluator | orchestra | Outside the requested scope. It is built around hosted or remote endpoints. |
| nim-tune | nvidia | The workflow is driven by bundled scripts (`run_campaign.py`, `tune_guard.py`), which are not vendored. It deploys NIMs on clusters with NGC credentials and GPU budgets. It also tells the user to add a PreToolUse hook to `.claude/settings.json` (references/hook.md:12-20), which this repo does not take from third-party skills. |
| nemo-rl-session-memory | nvidia | Duplicates session-handoff. It writes periodic session notes "under the repo's session directory" (SKILL.md:4, 20-38). That location could leak unpublished state into commits, and it conflicts with the STATUS.md / `private/STATUS_PRIVATE.md` hand-off. |
| nemo-mbridge-perf-moe-vlm-training | nvidia | Multimodal (VLM) MoE training, outside this project's text-only scope. The four other `nemo-mbridge-perf-moe-*` skills were added. |
| huggingface-spaces, huggingface-zerogpu, huggingface-gradio | huggingface | Built around deploying public Spaces and demos. Spaces are blocked outside publication-prep by the existing source note. |
| hf-cloud-* (aws-context-discovery, python-env-setup, sagemaker-*, serving-image-selection) | huggingface | Paid AWS / SageMaker deployment; no approved budget path. |
| huggingface-vision-trainer, train-sentence-transformers, transformers-js | huggingface | Outside the domain (vision detection and classification, embedding models, JavaScript inference). The vision trainer also centres on HF Jobs. |

## Added only after removing dangerous parts

| Skill | Source | Removed | Why |
|---|---|---|---|
| ml-paper-writing | orchestra | `strip_sections`: "### Recommended: Install Exa MCP for Paper Search" (SKILL.md:60) and "## Citing AI Research Skills" (L920); `exclude: [templates]` | Unpinned `npx -y mcp-remote` remote MCP; self-citation injection; LaTeX kits under mixed third-party licenses |
| grpo-rl-training | orchestra | `strip_sections`: "## Usage Instructions for Agents" (L551); `exclude: [README.md]` | Both point the agent at `examples/reward_functions_library.py`, which runs model output with `exec()`. The .py file is not vendored in any case. |
| openrlhf | orchestra | `exclude: [references/custom-rewards.md]`, plus a `replace` on its link at SKILL.md:225 | The examples (L58-100) run model-generated code through `subprocess` pytest, guarded only by a timeout |
| lm-evaluation-harness | orchestra | `exclude: [references/api-evaluation.md]`, plus a `replace` on its link at SKILL.md:465 | Evaluates paid hosted APIs (OpenAI, Anthropic) |
| research-manager | orchestra | `strip_sections`: "## Initialization (if ara/ does not exist)" (L272: "Do not ask."); `exclude: [references/session-protocol.md]` ("Always-On"); `replace` on its link | "Do not ask" automation and an always-on mode |
| tilegym-monkey-patch-kernels-to-transformers | nvidia | `exclude: [references/auto-kernelize.md]`; two `replace` edits on SKILL.md workflow step 3 ("Do not stop until …") | Autonomous loop that commits and runs `git reset` without asking (auto-kernelize.md:75-92) |
| nemo-gym-reward-profiling | nvidia | `replace` on the hosted endpoint at SKILL.md:57-58 | Its default example sends rollouts to a hosted NVIDIA API with a key written into `env.yaml` |
| huggingface-trackio | huggingface | three `replace` edits (key concept, init example, `trackio sync` line); description override; notes ban `space_id`, sync and webhooks | Auto-created Spaces are public by default, and webhooks send run data to third parties (references/logging_metrics.md:84-103, alerts.md:28-52) |
| citation-management | kdense | `exclude`: references/google_scholar_search.md, references/script_reference.md; scripts not vendored (Markdown-only) | Scholar scraping and script-driven egress. The remaining web enrichment is limited to public identifiers by a note. |
| aisim-deployment-search, aisim-gpu-selection-and-sizing | nvidia | `drop_keys: [permissions]` (it requested `network`, `shell`, `kubectl_exec`) | No tool or permission pre-grants. The GPU spot-check goes through gpu-job. |

## Kept with a policy note only (not dangerous by the threshold)

| Skill | Note |
|---|---|
| tilegym-converting-cutile-to-triton | "DO NOT ask 'should I proceed?'" (translations/workflow.md:41) covers only moving between code-conversion phases |
| ray-train | `ray up … --yes` (references/multi-node.md:133, 209) goes through gpu-job |
| transformer-lens, torchtitan | Unpinned `git+https` installs (SKILL.md:41; SKILL.md:186): pin a release |
| ml-training-recipes | The `git reset --hard` keep/discard loop is overridden by the paired-statistics policy |
| long-context, peft, simpo | `upload_folder` / `push_to_hub` examples go through publication-prep |
| saelens, openrlhf | Hosted wandb is not used; offline logging only |
| jetson-inference-mem-tune | Unpinned `:latest` image: pin a digest |
