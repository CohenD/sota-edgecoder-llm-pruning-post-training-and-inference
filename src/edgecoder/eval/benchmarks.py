"""Benchmark loaders and scorers used by the remote task-eval job (non-EvalPlus tasks).

* MMLU (cais/mmlu, MIT): zero-shot multiple choice scored from next-token logits over the four
  answer letters (no generation, no code execution). A fixed, salted-hash subset per subject.
* GSM8K (openai/gsm8k, MIT): generation, final number after '####' (or the last number) compared
  numerically with the reference.
* LiveCodeBench code generation (livecodebench/code_generation_lite): problems filtered by contest
  date; solutions executed against public + private tests (stdin/stdout or LeetCode-style
  functional calls). This is a compact re-implementation, NOT the official LCB evaluator: use it
  for paired comparisons under one harness, never for leaderboard comparisons.

Generated code is executed only on an isolated, disposable VM (the caller decides; see --execute).
Private LCB tests are stored as base64(zlib(pickle(str))). They are decoded with an unpickler that
refuses every global, so a payload can only yield builtin scalars/containers, never run code.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import pickle
import re
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path

LETTERS = "ABCD"


def _rank(key: str, salt: str) -> str:
    return hashlib.sha1((salt + key).encode()).hexdigest()


# ---- MMLU ---------------------------------------------------------------------------------------
def load_mmlu(revision: str, per_subject: int, salt: str = "edgecoder-v1") -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset("cais/mmlu", "all", split="test", revision=revision)
    by_subj: dict[str, list[dict]] = {}
    for i, ex in enumerate(ds):
        by_subj.setdefault(ex["subject"], []).append({"task_id": f"mmlu/{ex['subject']}/{i}", "subject": ex["subject"],
                                                      "question": ex["question"], "choices": ex["choices"],
                                                      "answer": int(ex["answer"])})
    out = []
    for subj in sorted(by_subj):
        out += sorted(by_subj[subj], key=lambda r: _rank(r["task_id"], salt))[:per_subject]
    return out


def mmlu_message(item: dict) -> str:
    opts = "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(item["choices"]))
    subj = item["subject"].replace("_", " ")
    return (f"The following is a multiple choice question about {subj}.\n\n{item['question']}\n{opts}\n\n"
            "Answer with the letter of the correct option only.")


# ---- GSM8K --------------------------------------------------------------------------------------
def load_gsm8k(revision: str, n: int, salt: str = "edgecoder-v1") -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split="test", revision=revision)
    rows = [{"task_id": f"gsm8k/{i}", "question": ex["question"], "answer": ex["answer"].split("####")[-1].strip()}
            for i, ex in enumerate(ds)]
    return sorted(rows, key=lambda r: _rank(r["task_id"], salt))[:n]


def gsm8k_message(item: dict) -> str:
    return (f"{item['question']}\n\nSolve the problem step by step. Then give the final numeric answer on the last "
            "line in the form '#### <number>'.")


_NUM = re.compile(r"-?[\d,]*\.?\d+")


def gsm8k_correct(text: str, reference: str) -> bool:
    marked = "####" in text
    nums = _NUM.findall(text.split("####")[-1] if marked else text)
    if not nums:
        return False
    try:
        got = float((nums[0] if marked else nums[-1]).replace(",", ""))
        return math.isclose(got, float(reference.replace(",", "")), rel_tol=0, abs_tol=1e-6)
    except ValueError:
        return False


# ---- LiveCodeBench ------------------------------------------------------------------------------
class _NoGlobals(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"refused global {module}.{name}")


def _decode_tests(s: str) -> list[dict]:
    try:
        return json.loads(s)
    except Exception:
        raw = zlib.decompress(base64.b64decode(s.encode("utf-8")))
        return json.loads(_NoGlobals(io.BytesIO(raw)).load())


def load_lcb(revision: str, files: list[str], date_from: str, date_to: str | None = None,
             limit: int | None = None, salt: str = "edgecoder-v1") -> list[dict]:
    from huggingface_hub import hf_hub_download

    out = []
    for f in files:
        p = hf_hub_download("livecodebench/code_generation_lite", f, repo_type="dataset", revision=revision)
        with open(p) as fh:
            for line in fh:
                ex = json.loads(line)
                d = ex["contest_date"][:10]
                if d < date_from or (date_to and d > date_to):
                    continue
                meta = json.loads(ex.get("metadata") or "{}")
                tests = _decode_tests(ex["public_test_cases"]) + _decode_tests(ex["private_test_cases"])
                out.append({"task_id": f"lcb/{ex['question_id']}", "platform": ex["platform"],
                            "contest_id": ex.get("contest_id") or ex["question_id"].split("_")[0],
                            "contest_date": d, "difficulty": ex["difficulty"], "content": ex["question_content"],
                            "starter_code": ex.get("starter_code") or "", "func_name": meta.get("func_name"),
                            "tests": tests})
    out.sort(key=lambda r: _rank(r["task_id"], salt))
    return out[:limit] if limit else out


LCB_SYSTEM = ("You are an expert Python programmer. You will be given a question (problem specification) and will "
              "generate a correct Python program that matches the specification and passes all tests.")


def lcb_message(item: dict) -> str:
    q = f"### Question:\n{item['content']}\n\n"
    if item["starter_code"]:
        fmt = ("### Format: You will use the following starter code to write the solution to the problem and enclose "
               f"your code within delimiters.\n```python\n{item['starter_code']}\n```\n\n")
    else:
        fmt = ("### Format: Read the inputs from stdin solve the problem and write the answer to stdout (do not "
               "directly test on the sample inputs). Enclose your code within delimiters as follows. Ensure that when "
               "the python program runs, it reads the inputs, runs the algorithm and writes output to STDOUT.\n"
               "```python\n# YOUR CODE HERE\n```\n\n")
    return q + fmt + "### Answer: (use the provided format with backticks)\n\n"


def extract_block(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\n(.*?)```", text, flags=re.S)
    if blocks:
        return max(blocks, key=len)
    return text.split("```")[0]


def _limits():  # child-process resource limits (POSIX)
    import resource

    resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
    resource.setrlimit(resource.RLIMIT_CPU, (30, 30))


def _same_output(got: str, want: str) -> bool:
    g = [ln.strip() for ln in got.strip().splitlines()]
    w = [ln.strip() for ln in want.strip().splitlines()]
    if g == w:
        return True
    gt, wt = " ".join(g).split(), " ".join(w).split()
    if len(gt) != len(wt):
        return False
    for a, b in zip(gt, wt, strict=True):
        if a == b:
            continue
        try:
            if not math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=1e-6):
                return False
        except ValueError:
            return False
    return True


_FUNC_RUNNER = """
import json, sys
{code}
_lines = [l for l in sys.stdin.read().split("\\n") if l.strip()]
_args = [json.loads(l) for l in _lines]
_obj = Solution()
print(json.dumps(getattr(_obj, {fn!r})(*_args)))
"""


def run_lcb(item: dict, code: str, timeout: float = 6.0, max_total: float = 90.0) -> dict:
    """Execute one solution against all tests. Returns {'pass': bool, 'n_tests', 'first_fail'}."""
    t0 = time.monotonic()
    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / "sol.py"
        functional = bool(item.get("func_name")) and item["tests"] and item["tests"][0].get("testtype") == "functional"
        src.write_text(_FUNC_RUNNER.format(code=code, fn=item["func_name"]) if functional else code)
        for i, t in enumerate(item["tests"]):
            if time.monotonic() - t0 > max_total:
                return {"pass": False, "n_tests": len(item["tests"]), "first_fail": i, "reason": "total_timeout"}
            try:
                r = subprocess.run([sys.executable, "-I", str(src)], input=t["input"], capture_output=True, text=True,
                                   timeout=timeout, cwd=d, preexec_fn=_limits)
            except subprocess.TimeoutExpired:
                return {"pass": False, "n_tests": len(item["tests"]), "first_fail": i, "reason": "timeout"}
            if r.returncode != 0:
                return {"pass": False, "n_tests": len(item["tests"]), "first_fail": i, "reason": "error"}
            if functional:
                try:
                    ok = json.loads(r.stdout.strip().splitlines()[-1]) == json.loads(t["output"])
                except Exception:
                    ok = False
            else:
                ok = _same_output(r.stdout, t["output"])
            if not ok:
                return {"pass": False, "n_tests": len(item["tests"]), "first_fail": i, "reason": "wrong"}
    return {"pass": True, "n_tests": len(item["tests"]), "first_fail": None}


# ---- contamination ------------------------------------------------------------------------------
def ngrams(text: str, n: int = 13) -> set[tuple[str, ...]]:
    toks = re.findall(r"\w+", text.lower())
    return {tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)}


def overlap_report(train_texts: list[str], eval_texts: dict[str, str], n: int = 13) -> dict:
    """Which eval items share any word n-gram with the training/calibration texts."""
    bank: set = set()
    for t in train_texts:
        bank |= ngrams(t, n)
    hits = sorted(k for k, v in eval_texts.items() if ngrams(v, n) & bank)
    return {"n": n, "eval_items": len(eval_texts), "train_texts": len(train_texts), "overlapping": hits}
