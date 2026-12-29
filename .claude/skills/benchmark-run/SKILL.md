---
name: benchmark-run
description: Run coding benchmarks (HumanEval+/MBPP+, LiveCodeBench, SWE-bench, Terminal-Bench) in an isolated sandbox with proper statistics.
---

# benchmark-run

## Steps
1. **Pin** the harness version, dataset revision, prompt template, sampling settings
   (temperature, n, max tokens) and seeds.
2. **Isolate** execution of generated code:
   - container with no network, no mounted secrets, CPU/mem/time limits
   - never execute in the main session environment
3. **Run** the unmodified baseline and every variant under the identical harness.
4. **Report** pass@1 with a Wilson or bootstrap 95% CI and n. For paired comparisons use a
   McNemar or paired bootstrap on per-task outcomes.
5. **Store** per-task outcomes in `runs/` and the summary in `private/results/`.
