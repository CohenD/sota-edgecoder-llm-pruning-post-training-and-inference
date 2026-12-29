"""End-to-end smoke of the remote task-eval job script on a tiny random model (downloads a tokenizer)."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = [pytest.mark.ml, pytest.mark.network, pytest.mark.slow]
ROOT = Path(__file__).resolve().parents[1]


def test_task_eval_smoke(tmp_path):
    out = tmp_path / "g001"
    subprocess.run([sys.executable, str(ROOT / "scripts/jobs/task_eval.py"), "--config",
                    str(ROOT / "configs/experiments/g001_task_eval_minicpm5.yaml"), "--smoke", "--out", str(out)],
                   check=True, cwd=tmp_path)
    summary = json.loads((out / "summary.json").read_text())
    assert "native" in summary and summary["native"]["usage"]["generated_tokens"] > 0
    assert (tmp_path / "g001.tar.gz").exists()
