# E001: Active-expert elasticity, adaptive budgets, routing locality and domain keep-sets (CPU proxy)

- **Status:** running (CPU)
- **Config:** `configs/experiments/e001_topk_elasticity_gigachat_cpu.yaml`
- **Script:** `scripts/run_e001.py` (`--smoke` for a 2-minute check)
- **Hardware:** 4-core x86 CPU (AMX-BF16), 15 GB RAM. The model is streamed layer by layer from
  local safetensors.
- **Compute:** ~1–1.5 CPU-hours. 0 CU.

## Question
How do quality-relevant behaviors change as the number of active experts per token falls, under
fixed and adaptive policies? How concentrated, local and domain-specific is expert usage? These
properties decide the value of pruning, runtime modes and expert residency. They also set the
expert-union cost of speculative verification.

## Model and data
- **Proxy:** `ai-sage/GigaChat3.1-10B-A1.8B-bf16` @ `189fff27a1dee68473960c3d5bca53e0e07a3191`.
  - MIT license, deepseek_v3 architecture.
  - 26 layers: layer 0 dense, then MoE layers with 64 routed experts, top-4, plus 1 shared
    expert.
  - Router: sigmoid with selection bias, renormalized.
- **Domains:** 16 calibration and 16 evaluation windows of 512 tokens each, one window per
  document. The split comes from document-id hashes. Sources (pinned revisions in
  `src/edgecoder/data/sources.py`):
  - agentic SWE trajectories (SWE-smith, tool split)
  - Python code tasks (BigCodeBench)
  - encyclopedic prose (WikiText-103)
  - biomedical QA (PubMedQA)
  - legal opinions (LexGLUE SCOTUS)

## Stages
- **A. Descriptive routing statistics** (native routing, calibration split):
  - per-domain expert frequency and router mass
  - experts needed for 90% / 99% of mass
  - expert union over windows of n consecutive tokens, against the union expected if tokens
    routed independently with the same marginals
  - fitted locality ρ
  - consecutive-token overlap
  - cross-domain Jensen–Shannon divergence and keep-set Jaccard
- **B. Policy sweep** (evaluation split), each policy compared with native (top-64 reference):
  - fixed k ∈ {3, 2, 1}
  - k=2 without renormalization ("drop")
  - k=2 ranked by gate weight instead of biased score
  - top-p ∈ {0.6, 0.8}
  - relative threshold τ=0.5
  - entropy-scaled budget

  Metrics: KL lower bound, top-1 agreement, ΔNLL ± SE, mean active experts, routing mass kept,
  union curve.
- **C. Domain keep-sets** (evaluation split): per-layer masks keeping 75% / 50% of experts by
  calibration-split router mass. Each mask comes from one source (agentic, code, or general =
  prose + medical + legal) and is evaluated on every domain.

## Hypotheses
H1, H2 and H5 were fixed in the config and this protocol before stage B/C outputs existed.
H3–H4 are descriptive. Stage A had completed when this file was written, so they are **not**
pre-registered.

- **H1 (elasticity).** Fidelity degrades monotonically as k falls from 4 → 3 → 2 → 1. For this
  normalized router, renormalized truncation beats "drop" at equal k.
- **H2 (adaptive budgets).** At matched mean active experts, at least one adaptive policy
  (top-p, threshold or entropy) beats fixed-k fidelity on code/agentic data.
- **H3 (locality).** Consecutive tokens reuse experts more than independent routing with the
  same marginals would. The n-token union grows sub-independently.
- **H4 (domain structure).** Expert usage is closer between code and agentic data than between
  code and prose/biomedical/legal.
- **H5 (domain keep-sets).** On held-out code/agentic data, masks calibrated on code/agentic
  data retain more fidelity than masks calibrated on general text at the same keep fraction.
  The reverse holds on general-text domains.

## Decision rules
- Results decide which quantities need to be measured on the flagship (locality, elasticity,
  domain overlap), and which policies are worth carrying into GPU experiments with task
  metrics.
- Fidelity screening alone never justifies a quality claim.

## Threats to validity
- Small n (16 windows × 511 predicted tokens per domain).
- The proxy differs from the flagship in expert count, k and score function.
- The KL is a top-64 lower bound.
- One window per document.
- English/Python only.

## Results
Recorded privately (`private/results/E001.md`) pending owner approval.

## E001b: follow-up, adaptive policies under drop semantics
- **Config:** `configs/experiments/e001b_drop_semantics_gigachat_cpu.yaml`
- **Run:** `python scripts/run_e001.py <config> --stages B`
- **Design:** identical data, split and metrics to stage B, but every reduced-expert policy keeps
  the native normalizer (drop semantics, as in 2609.04575).
- **Question:** does any adaptive policy beat fixed-k at matched mean active experts once the
  normalization is held fixed?
- **Pre-registered before any E001b output.** Prediction: the adaptive-vs-fixed difference stays
  within ±0.01 top-1 at matched cost.

## E001c: keep-sets that protect attention-sink experts
- **Config:** `configs/experiments/e001c_sink_protected_keepsets_gigachat_cpu.yaml`
- **Run:** `python scripts/run_e001.py <config> --stages AC`
- **Design:** keep-set construction always retains experts that the native model routes at the
  window's first (attention-sink) position in ≥ 25% of the calibration windows. The rest of the
  budget is filled by router mass, so the expert count is unchanged.
- **Prior work:** experts tied to massive activations / attention sinks are disproportionately
  important ("super experts", arXiv 2507.23279).
- **Pre-registered before any E001c output.** Prediction: protected keep-sets of every
  calibration source stay within +0.5 nats of native in their own calibration domains at 75%.
