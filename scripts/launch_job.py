#!/usr/bin/env python
"""Launch a job script on a compute provider with budget enforcement (dry-run unless --go).

Example (prints the exact command and the worst-case CU, launches nothing):
  python scripts/launch_job.py --provider colab --accelerator A100 --max-hours 0.4 --name G001-pilot \\
      --script scripts/jobs/task_eval.py --config configs/experiments/g001_task_eval_minicpm5.yaml \\
      --artifact /content/g001.tar.gz -- --install <git-sha> --execute --limit 16 --out /content/g001
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

from edgecoder.compute import PROVIDERS, JobSpec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=sorted(PROVIDERS), default="local")
    ap.add_argument("--accelerator", default="CPU")
    ap.add_argument("--max-hours", type=float, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--script", required=True)
    ap.add_argument("--config", help="YAML config, passed inline to the job as JSON")
    ap.add_argument("--auth", choices=["adc"], help="colab: use Application Default Credentials")
    ap.add_argument("--artifact", action="append", default=[], help="remote path to download before teardown")
    ap.add_argument("--high-mem", action="store_true", help="colab: request a high-RAM VM")
    ap.add_argument("--reattach-log", help="colab: remote log to follow if the client connection drops "
                    "(the job's last line must match '] exit <rc>')")
    ap.add_argument("--no-keepalive", action="store_true", help="colab: with --reattach-log, do not attach a second "
                    "kernel client while following the remote log")
    ap.add_argument("--session", help="colab: run in this open session instead of a new one, and stop it afterwards")
    ap.add_argument("--go", action="store_true", help="actually launch (default: dry run)")
    ap.add_argument("job_args", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    args = [x for x in a.job_args if x != "--"]
    if a.config:
        args = ["--config", json.dumps(yaml.safe_load(Path(a.config).read_text())), *args]
    kw = {"auth": a.auth, "session": a.session} if a.provider == "colab" else {}
    provider = PROVIDERS[a.provider](**kw)
    job = JobSpec(a.name, Path(a.script), accelerator=a.accelerator, max_hours=a.max_hours, args=args,
                  artifacts=a.artifact, high_mem=a.high_mem, reattach_log=a.reattach_log,
                  keepalive=bool(a.reattach_log) and not a.no_keepalive)
    res = provider.launch(job, dry_run=not a.go)
    if a.go:
        print(json.dumps({"job_id": res.job_id, "returncode": res.returncode, "hours": res.wall_hours,
                          "log": str(res.stdout_path), "ledger": provider.ledger.summary()}, indent=2))
        return res.returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
