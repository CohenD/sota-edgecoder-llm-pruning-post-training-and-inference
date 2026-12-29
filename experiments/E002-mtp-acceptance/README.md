# E002: Draft acceptance under active-expert reduction and pruning (CPU proxy, teacher-forced)

- **Status:** design. Code and unit test are ready; the run waits for E001 to free the CPU.
- **Config:** `configs/experiments/e002_mtp_acceptance_gigachat_cpu.yaml`
- **Script:** `scripts/run_e002.py` (`--smoke` for a quick check)
- **Compute:** ~0.5 CPU-hour, 0 CU.

## Question
Speculative decoding and expert reduction are usually studied separately. When the target model
uses fewer experts per token, or a pruned expert set, how does the acceptance of its built-in
multi-token-prediction (MTP) draft change? How does it change when the draft's own MoE is
reduced as well? The answer decides whether runtime quality modes must be co-tuned with draft
length.

## Method
- **Model:** the GigaChat3.1-10B-A1.8B proxy ships one DeepSeek-V3-style MTP module
  (`model.layers.26.*`, itself an MoE with 64 experts).
  `edgecoder.runtime.mtp.MTPHead` assembles it from the checkpoint. A unit test checks the
  assembly against a hand-built reference.
- **Procedure:** teacher-forced, greedy.
  1. For each position t, the draft predicts token t+2 from the main model's hidden state at t
     and the true token t+1.
  2. Acceptance proxy α = P(draft argmax = the same model's argmax at t+1). The draft and the
     verifier both use the variant under test.
  3. Also reported:
     - agreement with the *native* target
     - draft accuracy on the actual text
     - main-model top-1 agreement with native
- **Hidden-state convention check:** implementations differ on whether the MTP input is the
  final hidden state before or after the final norm. For the native variant both are measured,
  and the convention with the higher α is adopted.
- **Variants:**
  - native
  - fixed k = 3 and 2
  - k = 2 with drop semantics (normalize by the native top-k mass, as in 2609.04575; added before any E002 output)
  - top-p 0.8
  - target k2 with draft k2
  - native target with draft k2
  - agentic-calibrated keep-sets at 75% / 50% (masks from E001's calibration statistics)
- **Data:** 8 eval-split windows × 512 tokens each, from agentic SWE trajectories, Python code
  and prose. The hash split is the same as E001.

## Hypotheses (pre-registered before any E002 output)
- **H1.** α falls monotonically with target active experts. α at k2 is at least 10% (relative)
  below native on code/agentic data.
- **H2.** Reducing only the draft's MoE (native target, draft k2) costs less α than reducing
  the target.
- **H3.** Domain keep-sets calibrated on agentic data keep α on agentic/code data closer to
  native than on prose.

## Threats to validity
- Teacher forcing uses the true token t+1, not the model's own accepted token.
- Greedy α is a proxy for sampled acceptance.
- n is small.
- The proxy's MTP module differs from DSpark's block drafter.

## Results
Recorded privately (`private/results/E002.md`) pending owner approval.
