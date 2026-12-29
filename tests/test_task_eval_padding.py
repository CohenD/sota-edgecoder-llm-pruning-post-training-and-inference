"""EvalPlus 0.3.1 requires a sample for every problem; partial (--limit) runs are padded, and the padding is
excluded from the score."""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _task_eval():
    spec = importlib.util.spec_from_file_location("task_eval", ROOT / "scripts/jobs/task_eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_partial_samples_are_padded(tmp_path):
    te = _task_eval()
    p = tmp_path / "humaneval_samples.jsonl"
    p.write_text(json.dumps({"task_id": "HumanEval/1", "solution": "x"}) + "\n")
    path, have = te.pad_samples(p, ["HumanEval/0", "HumanEval/1", "HumanEval/2"])
    assert have == {"HumanEval/1"} and path != p
    rows = [json.loads(ln) for ln in path.read_text().splitlines()]
    assert sorted(r["task_id"] for r in rows) == ["HumanEval/0", "HumanEval/1", "HumanEval/2"]
    assert {r["task_id"]: r["solution"] for r in rows}["HumanEval/1"] == "x"


def test_complete_samples_are_not_copied(tmp_path):
    te = _task_eval()
    p = tmp_path / "s.jsonl"
    p.write_text("".join(json.dumps({"task_id": t, "solution": ""}) + "\n" for t in ["a", "b"]))
    path, have = te.pad_samples(p, ["a", "b"])
    assert path == p and have == {"a", "b"}
