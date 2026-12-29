---
name: result-interpretation
description: "Turn raw run outputs into a reproducible, honest result: ablations, statistics, threats to validity, negative results. Use after every experiment and before any decision."
---

# result-interpretation

## Checklist
- **Reproduce** from the run dir. `manifest.json` gives the git commit, config, versions and
  hardware. Recompute the summary from `results.jsonl`.
- **Effect sizes and uncertainty:** SE, CI, n tokens/tasks. Is the effect larger than
  seed/variance noise?
- **Matched-cost comparison:** equal active experts, bytes or union, not just nominal k.
- **Pre-registration:** did the outcome support, refute or fail to test each hypothesis?
  Report all three kinds.
- **Generalization limits:** proxy → flagship, fidelity → task quality, short → long context.
- **Leakage:** calibration/eval split hashes, benchmark contamination.
- **Write-up:** `private/results/<id>.md`. If direction changes, add an entry to
  `private/research/decision_log.md` and update `private/STATUS_PRIVATE.md`.
- **Review:** have `critical-reviewer` check before recording the conclusion.
