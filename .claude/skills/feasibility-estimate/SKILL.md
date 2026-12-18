---
name: feasibility-estimate
description: Estimate decode/prefill throughput, memory fit and concurrency for a model/hardware/configuration with the calibrated roofline model. Use before proposing targets or hardware.
---

# feasibility-estimate

## Steps
1. Make sure `configs/hardware/<device>.yaml` exists, with sources and `verified` flags. Mark
   assumptions explicitly.
2. Run:
   ```bash
   edgecoder-feasibility --hardware <device> --model <model> --out private/research/feasibility_<device>.md
   ```
3. For custom scenarios, use `edgecoder.feasibility.perf`:
   - `memory_plan(...)` for fit
   - `decode_step(...)` with `SpecDecode`, `locality`, `resident_per_layer`, `miss_policy`
   - `prefill_time_s(...)`
4. Report each scenario with:
   - context
   - batch
   - single vs aggregate
   - speculative settings (α, block)
   - expert locality ρ: measured value, or the assumption made
   - residency and precision
5. Check calibration with `pytest tests/test_feasibility_calibration.py`. If a new public
   measurement exists, add it as a test before trusting extrapolations.

## Never
- Present a model output as a measurement.
- Quote short-context tok/s as long-context capability.
