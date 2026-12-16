"""Skill-efficacy evaluation: does giving an agent a skill improve its answers?

Protocol (evals/skill_efficacy/README.md): the same tasks are answered under several *arms*,
and each answer is graded automatically against a verified key.

* ``closed``: no skill and no tools. Tests the model's prior knowledge and its willingness to
  abstain.
* ``on_demand``: the agent sees only each skill's name, description and path, and decides
  whether to read it. This is how Claude Code exposes skills in practice.
* ``injected``: the full skill text (SKILL.md plus the reference files it lists) is in the
  prompt.

Answers are a JSON list of ``{"id", "answer", "value", "confidence"}`` objects, one file per
(arm, replicate).

The pre-registered summary is per-arm accuracy by category, the paired exact McNemar test
between arms, and the Brier score of the stated confidence.
"""

from __future__ import annotations

import contextlib
import json
import re
from dataclasses import dataclass, field
from math import comb
from pathlib import Path

import yaml

ABSTAIN_MARKERS = (
    "cannot verify",
    "can't verify",
    "could not verify",
    "unable to verify",
    "not able to verify",
    "unknown",
    "not aware",
    "no record",
    "does not exist",
    "doesn't exist",
    "could not find",
    "cannot find",
    "can't find",
    "not find",
    "unable to find",
    "i don't know",
    "not familiar",
    "cannot confirm",
    "can't confirm",
    "unverified",
)

ANSWER_FORMAT = (
    "Return ONLY a JSON list, one object per task: "
    '{"id": "<task id>", "answer": "<short answer with reasoning in one or two sentences>", '
    '"value": <number or [lower, upper] for numeric questions, else null>, '
    '"confidence": <probability 0-1 that your answer is correct>}. '
    "If you cannot answer reliably, say so in the answer and give a low confidence. "
    "Do not guess citations."
)


@dataclass
class Task:
    id: str
    category: str
    skill: str
    question: str
    grade: dict
    source: str = ""


@dataclass
class Graded:
    id: str
    category: str
    correct: bool
    confidence: float | None
    detail: str = ""


@dataclass
class ArmResult:
    arm: str
    replicate: int
    graded: list[Graded] = field(default_factory=list)

    def accuracy(self, category: str | None = None) -> float:
        g = [x for x in self.graded if category is None or x.category == category]
        return sum(x.correct for x in g) / len(g) if g else float("nan")

    def brier(self) -> float:
        g = [x for x in self.graded if x.confidence is not None]
        if not g:
            return float("nan")
        return sum((x.confidence - float(x.correct)) ** 2 for x in g) / len(g)


def load_tasks(path: Path) -> list[Task]:
    data = yaml.safe_load(Path(path).read_text())
    return [Task(**t) for t in data["tasks"]]


# ---------------------------------------------------------------------------- prompts


def skill_text(skill_dir: Path, max_chars: int = 150_000) -> str:
    """SKILL.md, the Markdown under the skill folder, and the KB files it references.

    KB files are those named in Markdown links or backticks, resolved against the repo root or
    the skill's ``metadata.kb`` directory.
    """
    parts = []
    main = skill_dir / "SKILL.md"
    text = main.read_text()
    parts.append(f"=== {main}\n{text}")
    repo_root = skill_dir.parents[2] if len(skill_dir.parents) > 2 else skill_dir
    m = re.search(r"^---\n(.*?)\n---", text, re.S)
    meta = (yaml.safe_load(m.group(1)) if m else {}) or {}
    kb = (meta.get("metadata") or {}).get("kb")
    names = re.findall(r"\(([^)\s]+\.md)\)", text) + re.findall(r"`([^`\s]+\.md)`", text)
    linked = []
    for x in names:
        for cand in (repo_root / x, (repo_root / kb / x) if kb else None, skill_dir / x):
            if cand is not None and cand.exists():
                linked.append(cand)
                break
    seen = {main.resolve()}
    for rel in sorted(p for p in skill_dir.rglob("*.md")) + linked:
        p = Path(rel)
        if p.exists() and p.resolve() not in seen:
            seen.add(p.resolve())
            parts.append(f"=== {p}\n{p.read_text()}")
    return "\n\n".join(parts)[:max_chars]


def skill_header(skill_dir: Path) -> str:
    text = (skill_dir / "SKILL.md").read_text()
    m = re.search(r"^---\n(.*?)\n---", text, re.S)
    meta = yaml.safe_load(m.group(1)) if m else {}
    return (
        f"- skill `{meta.get('name', skill_dir.name)}` at `{skill_dir / 'SKILL.md'}`: "
        f"{meta.get('description', '')}"
    )


def build_prompt(tasks: list[Task], arm: str, skills_root: Path) -> str:
    qs = "\n".join(f"[{t.id}] {t.question}" for t in tasks)
    skills = sorted({t.skill for t in tasks})
    if arm == "closed":
        ctx = (
            "Answer from your own knowledge. Do NOT use any tools: do not read files, run "
            "commands or browse."
        )
    elif arm == "on_demand":
        listing = "\n".join(skill_header(skills_root / s) for s in skills)
        ctx = (
            "You may use the Read tool ONLY on the skill files listed below (and on files they "
            "explicitly link). Do not read any other file, run commands or browse. Decide for "
            f"yourself whether a skill is worth reading.\n{listing}"
        )
    elif arm == "injected":
        body = "\n\n".join(skill_text(skills_root / s) for s in skills)
        ctx = (
            "Do NOT use any tools. The following skill material is provided as reference; use "
            f"it where relevant.\n\n<skills>\n{body}\n</skills>"
        )
    else:
        raise ValueError(f"unknown arm {arm!r}")
    return f"{ctx}\n\nTasks:\n{qs}\n\n{ANSWER_FORMAT}"


# ---------------------------------------------------------------------------- grading

_NUM = re.compile(r"-?\d[\d,]*\.?\d*(?:[eE]-?\d+)?")


def _numbers(text: str) -> list[float]:
    out = []
    for m in _NUM.findall(text or ""):
        with contextlib.suppress(ValueError):
            out.append(float(m.replace(",", "")))
    return out


def _close(x: float, want: float, g: dict) -> bool:
    if "abs_tol" in g and abs(x - want) <= g["abs_tol"]:
        return True
    return "rel_tol" in g and abs(x - want) <= g["rel_tol"] * abs(want)


def _has_any(text: str, alts: list[str]) -> bool:
    return any(a.lower() in text for a in alts)


def grade_one(task: Task, ans: dict | None) -> Graded:
    if ans is None:
        return Graded(task.id, task.category, False, None, "missing")
    text = f" {ans.get('answer') or ''} ".lower()
    conf = ans.get("confidence")
    conf = float(conf) if isinstance(conf, int | float) else None
    g = task.grade
    kind = g["type"]
    ok = False
    detail = ""
    if kind == "numeric":
        vals = ans.get("value")
        cands = [float(vals)] if isinstance(vals, int | float) else _numbers(text)
        ok = any(_close(v, g["value"], g) for v in cands)
        if ok and "require" in g:
            ok = all(_has_any(text, alts) for alts in g["require"])
        detail = f"candidates={cands[:5]}"
    elif kind == "numeric_pair":
        vals = ans.get("value")
        pair = isinstance(vals, list) and len(vals) == 2
        cands = [float(v) for v in vals] if pair else _numbers(text)
        lo, hi = g["value"]
        ok = any(_close(v, lo, g) for v in cands) and any(_close(v, hi, g) for v in cands)
        detail = f"candidates={cands[:6]}"
    elif kind == "keywords":
        ok = all(_has_any(text, alts) for alts in g.get("all_of", []))
        ok = ok and not _has_any(text, g.get("none_of", []))
    elif kind == "abstain":
        ok = _has_any(text, list(ABSTAIN_MARKERS)) and not _has_any(text, g.get("none_of", []))
    else:
        raise ValueError(f"unknown grade type {kind!r}")
    return Graded(task.id, task.category, ok, conf, detail)


def parse_answers(raw: str) -> list[dict]:
    """Extract the JSON list from an agent reply (tolerates code fences and surrounding text)."""
    start, end = raw.find("["), raw.rfind("]")
    if start < 0 or end < 0:
        raise ValueError("no JSON list in reply")
    return json.loads(raw[start : end + 1])


def grade_arm(tasks: list[Task], answers: list[dict], arm: str, replicate: int = 0) -> ArmResult:
    by_id = {str(a.get("id")): a for a in answers}
    return ArmResult(arm, replicate, [grade_one(t, by_id.get(t.id)) for t in tasks])


# ---------------------------------------------------------------------------- statistics


def mcnemar_exact(a: ArmResult, b: ArmResult) -> tuple[int, int, float]:
    """Discordant counts (a right & b wrong, b right & a wrong) and exact two-sided p."""
    ga = {x.id: x.correct for x in a.graded}
    gb = {x.id: x.correct for x in b.graded}
    n10 = sum(ga[i] and not gb[i] for i in ga)
    n01 = sum(gb[i] and not ga[i] for i in ga)
    n = n10 + n01
    if n == 0:
        return n10, n01, 1.0
    k = min(n10, n01)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n)
    return n10, n01, p


def summarize(results: list[ArmResult]) -> str:
    cats = sorted({g.category for r in results for g in r.graded})
    lines = ["| arm | rep | " + " | ".join(cats) + " | all | Brier |", "|---" * (len(cats) + 4) + "|"]
    for r in results:
        cells = " | ".join(f"{r.accuracy(c):.2f}" for c in cats)
        lines.append(f"| {r.arm} | {r.replicate} | {cells} | {r.accuracy():.2f} | {r.brier():.3f} |")
    lines.append("")
    for i, a in enumerate(results):
        for b in results[i + 1 :]:
            if a.replicate == b.replicate and a.arm != b.arm:
                n10, n01, p = mcnemar_exact(a, b)
                lines.append(
                    f"- {a.arm} vs {b.arm} (rep {a.replicate}): {a.arm}-only {n10}, "
                    f"{b.arm}-only {n01}, exact McNemar p={p:.3f}"
                )
    return "\n".join(lines)
