# Benchmarks

Planned harnesses, wired up as experiments need them:
- **HumanEval+ / MBPP+** (EvalPlus)
- **LiveCodeBench**, by date window to limit contamination
- **SWE-bench Verified / Lite**: agentic, Docker-isolated
- **Terminal-Bench**

Rules (see `docs/research/methodology.md`):
- pinned harness and dataset revisions
- identical harness for baseline and variants
- 95% CIs and paired tests
- generated code runs only in isolated sandboxes with no network or credentials
