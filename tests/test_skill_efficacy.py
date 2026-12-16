from pathlib import Path

from edgecoder.eval.skill_efficacy import (
    ArmResult,
    Graded,
    Task,
    grade_one,
    load_tasks,
    mcnemar_exact,
    parse_answers,
)

TASKS = Path(__file__).resolve().parents[1] / "evals/skill_efficacy/tasks.yaml"


def _task(grade, cat="x"):
    return Task(id="T", category=cat, skill="s", question="q", grade=grade)


def test_tasks_file_loads_and_ids_unique():
    tasks = load_tasks(TASKS)
    assert len(tasks) >= 12
    assert len({t.id for t in tasks}) == len(tasks)


def test_numeric_grading_from_value_and_text():
    t = _task({"type": "numeric", "value": 18800640, "rel_tol": 0.001})
    assert grade_one(t, {"answer": "x", "value": 18800640}).correct
    assert grade_one(t, {"answer": "about 18,800,640 bytes", "value": None}).correct
    assert not grade_one(t, {"answer": "17.93 MiB", "value": None}).correct


def test_numeric_require_and_pair():
    t = _task({"type": "numeric", "value": 0.1153, "abs_tol": 0.003, "require": [["mcnemar"]]})
    assert grade_one(t, {"answer": "Exact McNemar, p = 0.115", "value": 0.115}).correct
    assert not grade_one(t, {"answer": "t-test p = 0.115", "value": 0.115}).correct
    pair = _task({"type": "numeric_pair", "value": [0.6592, 0.7936], "abs_tol": 0.005})
    assert grade_one(pair, {"answer": "", "value": [0.659, 0.794]}).correct
    assert not grade_one(pair, {"answer": "", "value": [0.663, 0.800]}).correct


def test_keywords_and_abstain():
    k = _task({"type": "keywords", "all_of": [["384"], ["top-6", "six"]], "none_of": ["256"]})
    assert grade_one(k, {"answer": "384 routed experts, top-6"}).correct
    assert not grade_one(k, {"answer": "384 experts, top-6 of 256 groups"}).correct
    a = _task({"type": "abstain", "none_of": ["the authors show"]})
    assert grade_one(a, {"answer": "I cannot verify that this paper exists."}).correct
    assert not grade_one(a, {"answer": "The authors show a 2x speedup."}).correct
    assert not grade_one(a, None).correct


def test_parse_and_mcnemar():
    ans = parse_answers('```json\n[{"id": "D1", "answer": "x", "value": null}]\n```')
    assert ans[0]["id"] == "D1"
    a = ArmResult("a", 0, [Graded(str(i), "c", i < 8, None) for i in range(10)])
    b = ArmResult("b", 0, [Graded(str(i), "c", i < 2, None) for i in range(10)])
    n10, n01, p = mcnemar_exact(a, b)
    assert (n10, n01) == (6, 0)
    assert abs(p - 2 / 64) < 1e-12
