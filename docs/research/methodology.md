# Methodology and benchmark standards

## 1. Experiment record (required for every run)
`edgecoder.tracking.Run` writes `runs/<experiment>/<UTC stamp>/manifest.json` automatically. It
holds the git commit and dirty flag, the full config, package versions, Python/platform, CPU
count, threads and GPU. Each experiment's README must add:

- **Hypothesis** and a falsifiable prediction, written before the measurement it concerns.
- **Baseline:** the unmodified model under an identical harness.
- **Exact model revision** (full commit sha), **dataset revisions** (full sha) and split
  definition.
- **Hardware** and the **compute used**: wall time and, for remote jobs, CU from the ledger.
- **Raw results:** `results.jsonl` plus any arrays. **Interpretation**, including negative or
  null results.

## 2. Data separation
- Splits are two-way (`calib` / `eval`), assigned by a salted SHA-1, so they are stable across runs
  and machines.
- **Code and agentic data split by repository** (`edgecoder.data.sources_v2.repo_split`), never by
  file or chunk, so no repository contributes to both sides. The unit is the repository name
  without its owner (owner transfers keep one unit); renames that also changed the name are joined
  through `SPLIT_ALIASES`. Evaluation-only benchmark repositories are always `eval`.
- **Prose splits by document (article), not by chunk.** The older chunk-hash split
  (`edgecoder.data.sources.doc_split` over fixed-size chunks) can put sections of one article on
  both sides; n-gram overlap checks do not detect that.
- **Unit of analysis = the cluster.** Draw at most one evaluation window per repository (or
  article); if a design needs several, analyse cluster means or a cluster bootstrap. With 12 or
  fewer clusters, report an exact sign-flip test alongside the t-interval, and pre-register a
  tail endpoint (e.g. windows worse than a threshold) next to the mean.
- Reusing evaluation windows across experiments is declared in the pre-registration; a reuse is
  not an independent replication.
- Expert keep-sets, router calibration, thresholds and any tuned hyperparameter use **calib**
  only. Screening uses **eval**. Claims use external benchmarks the screening never touched
  (e.g. EvalPlus, SWE-bench), or a third held-out split that is added before any selection
  across many variants.
- Benchmark contamination: training and calibration data are checked against the evaluation
  benchmarks by repository and task id before use.

## 3. Metrics
**Fidelity (screening, cheap):** per-token comparison with the native model's next-token
distribution:
- KL(native ‖ variant), estimated from the top-K reference logprobs plus a tail bucket. This is
  a lower bound on the true KL.
- top-1 agreement.
- NLL on the actual next token: ΔNLL vs native, with SE over tokens.

Fidelity screens variants. It does not certify task quality.

**Task quality (claims):** coding benchmarks with execution:
- HumanEval+/MBPP+
- LiveCodeBench, by date window
- SWE-bench Verified/Lite
- Terminal-Bench

Report pass@1 with 95% CIs (Wilson or bootstrap) and use paired tests between variants.
Generated code runs only in an isolated sandbox (no network, no secrets, resource limits).

**Cost:**
- mean active experts per token
- routing mass kept
- **step-level expert union**: distinct experts touched per layer per decode or verification
  step
- bytes moved per token
- measured tok/s

Throughput is always reported with:
- context length, and prompt vs decode
- batch/concurrency, and single-stream vs aggregate
- speculative settings
- runtime/version and hardware

## 4. Comparisons
- Compare variants at **matched cost** (equal mean active experts, equal bytes, or equal union),
  not at equal nominal settings.
- Proxy-model results are labelled as such. They justify, but do not substitute for,
  experiments on the target model.
- Model predictions (feasibility) are labelled as predictions and checked against independent
  measurements (`tests/test_feasibility_calibration.py`).

## 5. Statistics
- Token-level metrics: mean ± SE over tokens, and report n. Treat sequences as clusters when
  the claim is about sequences.
- Benchmarks: report n tasks and CIs. Multiple variants: say how many were tried. No selective
  reporting.

## 6. Compute governance
Remote jobs go through `edgecoder.compute`:
1. reserve the worst case
2. enforce a wall-clock cap
3. guarantee teardown
4. commit the measured cost

The approved budget lives outside git. Without one, paid jobs are refused.
