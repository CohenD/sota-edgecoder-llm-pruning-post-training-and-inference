# Skill-efficacy evaluation (pre-registered protocol, v1)

**Question.** Does giving an agent one of this repository's skills (in-house or vendored)
measurably improve the correctness and calibration of its research answers? Or does the skill
only *look* like expertise?

**Why.** Installing a skill guarantees nothing. One vendored MLX kit ran a placebo-controlled
study of its own skills (`third_party/skills/alpharomercoma__mlx-agentic-development/`, see
`RESULTS.md` upstream). Its reviewers found the factual content helped, but the skill packaging
gave no significant benefit by itself. We hold every skill to that standard.

## Arms

| Arm | What the agent gets | What it tests |
|---|---|---|
| `closed` | Questions only, no tools | Prior knowledge, willingness to abstain |
| `on_demand` | Each relevant skill's name, description and path. It may Read only those files | Real Claude Code usage: does the agent open the skill when it matters, and does the skill then help? |
| `injected` | Full skill text (SKILL.md + reference files) in the prompt, no tools | Upper bound: is the skill's *content* correct and sufficient? |

All arms use the same model, the same prompt template (`edgecoder.eval.skill_efficacy.build_prompt`)
and the same deterministic grader. Replicates are independent agent runs.

## Tasks

`tasks.yaml` (v1) has 16 items in three categories:
- `deepseek`: architecture facts and arithmetic for DeepSeek-V4.1-Flash-1214, including one
  trap that asks for a config field that does not exist.
- `methodology`: CIs, paired tests, pass@k, MXFP4 bits, speculative-decoding yield, multiple
  comparisons.
- `citation`: one real paper and one fabricated arXiv id, which must be refused.

Every key is a verified public fact (source given per item) or arithmetic on one. Grading types:
numeric with tolerance, numeric pair, keyword groups (`all_of`/`none_of`), and abstention.

## Metrics and decision rule (fixed before the pilot)

- **Primary:** per-arm accuracy, overall and by category.
- **Paired comparison:** exact McNemar test, `on_demand` vs `closed` and `injected` vs `closed`.
- **Calibration:** Brier score of the stated confidence.
- **A skill earns its place** when, at the full scale (≥3 replicates, ≥30 items per category):
  - `on_demand` beats `closed` in its category with p < 0.05, or
  - it prevents a hallucination class (traps) that `closed` falls into, and `injected` shows no
    errors caused by the skill's content.
- A skill whose `injected` arm makes **new** errors that `closed` does not make has wrong content:
  fix it or remove it.
- **The pilot (1 replicate, 16 items) cannot reach significance.** It validates the harness, the
  answer keys and the skill content, and estimates effect sizes for sizing the full run.

## Threats to validity

- Batching all items in one agent call allows cross-item leakage.
- The `on_demand` instruction ("read only these files") is not enforced by tooling.
- The keyword grader can be fooled by hedged answers that list alternatives. Traps use `none_of`
  to limit this, and graded transcripts are spot-checked by hand.
- The task authors also wrote the skills, so the items may favour what the skills contain. A
  held-out item set written from primary sources by a different agent is planned for v2.

## Running

```bash
S=$SCRATCH/skill_eval
for arm in closed on_demand injected; do python scripts/skill_eval.py prompt --arm $arm --out $S/$arm.txt; done
# Give each prompt verbatim to a fresh general-purpose subagent; save its JSON reply as $S/<arm>_r<k>.json
python scripts/skill_eval.py grade --answers closed:0:$S/closed_r0.json on_demand:0:$S/on_demand_r0.json \
    injected:0:$S/injected_r0.json --out private/results/skill_eval/pilot_v1.md
```

Results are kept in `private/results/skill_eval/` like every other experiment result.

## Deviations
- **2026-12-16, after the stage-1 pilot (grader v1 → v1.1).** Two false negatives were found by
  reading every failed item: (1) the `abstain` markers missed correct refusals phrased "cannot
  answer", "may not exist", "won't guess"; (2) D2's keyword alternatives missed "only for top-k
  selection ... unbiased scores". Markers and alternatives were added. The change applies to all
  arms equally. Raw v1 scores are kept beside the corrected ones.
