"""Build arm prompts and grade answers for the skill-efficacy evaluation.

    python scripts/skill_eval.py prompt --arm closed --out $SCRATCH/skill_eval/closed.txt
    python scripts/skill_eval.py grade --answers closed:0:closed_r0.json on_demand:0:od_r0.json \
        --out private/results/skill_eval/summary.md

See evals/skill_efficacy/README.md for the protocol. Answers are produced by subagents (one per
arm and replicate) given the prompt verbatim; the grader is deterministic.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from edgecoder.eval.skill_efficacy import (
    build_prompt,
    grade_arm,
    load_tasks,
    parse_answers,
    summarize,
)

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default=str(ROOT / "evals/skill_efficacy/tasks.yaml"))
    ap.add_argument("--skills-root", default=str(ROOT / ".claude/skills"))
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prompt")
    p.add_argument("--arm", required=True, choices=["closed", "on_demand", "injected"])
    p.add_argument("--out", required=True)
    p.add_argument("--category", default=None, help="restrict to one task category")
    g = sub.add_parser("grade")
    g.add_argument("--answers", nargs="+", required=True, help="arm:replicate:path")
    g.add_argument("--out", required=True)
    a = ap.parse_args()

    tasks = load_tasks(Path(a.tasks))
    if a.cmd == "prompt":
        if a.category:
            tasks = [t for t in tasks if t.category == a.category]
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(build_prompt(tasks, a.arm, Path(a.skills_root)))
        print(f"wrote {a.out} ({len(tasks)} tasks)")
        return
    results, per_item = [], {}
    for spec in a.answers:
        arm, rep, path = spec.split(":", 2)
        res = grade_arm(tasks, parse_answers(Path(path).read_text()), arm, int(rep))
        results.append(res)
        for x in res.graded:
            per_item.setdefault(x.id, {})[f"{arm}:{rep}"] = int(x.correct)
    report = summarize(results) + "\n\nPer item:\n```json\n" + json.dumps(per_item, indent=1) + "\n```\n"
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(report)
    print(report)


if __name__ == "__main__":
    main()
