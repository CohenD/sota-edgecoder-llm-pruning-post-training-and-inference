# Staged capability assessment

Recall is not expertise. This protocol checks whether skills and knowledge-base references make
agents **better at research work**, not only better at quoting facts. It complements the recall
smoke test in [`evals/skill_efficacy`](../skill_efficacy/README.md).

## Stages
| stage | set | purpose | cost |
|---|---|---|---|
| 1 | `evals/skill_efficacy/tasks.yaml` (16) | recall smoke test, abstention | 3 agent runs |
| 2 | `evals/capability/tasks.yaml` (26 public) + private design tasks (3) | capability | 3 agent runs |
| 3 | on demand | targeted re-test after a skill or KB change | 1–2 runs |

Stage 2 categories: derivation (R), wrong-assumption detection (W), memory and compute
calculation (C), implementing algorithms from papers (I, graded by hidden unit tests), bug
diagnosis (B), statistics choice (S), claim critique (K), and privately: experiment design,
novel combinations, alternatives when a hypothesis fails.

## Arms
`closed` (no tools), `on_demand` (the full installed skill listing plus the KB index; the agent
decides what to read), `injected` (the expected skills' text in the prompt). The on-demand
listing deliberately includes every installed skill, so skill **selection** is measured too.

## Metrics
- **Correctness** per category (deterministic graders: numeric tolerance, keyword groups,
  hidden unit tests run in `scripts/sandbox_run.sh` with no network).
- **Implementation correctness**: unit-test pass rate (I tasks).
- **Math correctness**: R and C categories.
- **Citation accuracy**: `check_citations` resolves `path:Lx-Ly` citations; a sample of
  resolvable citations is checked by hand for content.
- **Skill selection**: answers report `skills_read`. `skill_selection` gives precision and the
  fraction of tasks where an expected skill was consulted. It is cross-checked against the Read
  calls in the agent transcript.
- **Context consumption**: subagent token usage per arm (from the run notification).
- **Reasoning quality** (design, combination, alternatives): a keyword rubric screen, then a
  blind judge pass with the same rubric. The judge does not see the arm label.
- **Calibration**: Brier score of stated confidence.

## Statistics and stopping
Paired exact McNemar between arms per stage, with Holm correction across the three
comparisons. With 26 to 29 items, this is a screen for large effects (≥ ~25 points), not a
precise estimate. Decision rule: if `on_demand` is not better than `closed` on a category and
selection precision is below 0.5, improve that skill's description or routing, re-test once,
and stop. Infrastructure work does not continue indefinitely; research resumes after stage 2.

## Running
```bash
python scripts/skill_eval.py --tasks evals/capability/tasks.yaml prompt --arm on_demand --out $SCRATCH/cap/od.txt
# give the prompt verbatim to a fresh subagent; save its JSON reply
python scripts/skill_eval.py --tasks evals/capability/tasks.yaml grade --answers on_demand:0:od.json --out private/results/capability/summary.md
```

## Deviations
- **2026-12-16, stage 2 run 1:** the `injected` arm was not run. With every expected skill and
  its KB files inlined, the prompt was ~785 KB (~200k tokens), and stage 1 showed no difference
  between `on_demand` and `injected`. Stage 2 compares `closed` and `on_demand` only.
- **2026-12-16, stage 2 grading (v1 -> v1.1):** R4's keyword alternatives missed a correct
  phrasing ("bias added only for top-k selection; combine weights use the unbiased affinities")
  used by both arms, and the synonyms "drops"/"rises" (all answers read by hand before the change); alternatives added. `skill_selection` now strips annotations such as
  "deepseek-v41 (routing_math.md)" to the skill name. Applies to both arms equally.
