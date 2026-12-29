"""Run manifests and JSONL result logging (lightweight, dependency-free experiment tracking)."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import time
from importlib import metadata
from pathlib import Path

PACKAGES = ("torch", "transformers", "datasets", "safetensors", "huggingface_hub", "numpy", "edgecoder")


def git_state(root: str | Path = ".") -> dict:
    def run(*args):
        try:
            return subprocess.check_output(["git", *args], cwd=root, text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            return None

    return {"commit": run("rev-parse", "HEAD"), "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(run("status", "--porcelain"))}


def environment() -> dict:
    versions = {}
    for p in PACKAGES:
        try:
            versions[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            versions[p] = None
    try:
        import torch

        threads = torch.get_num_threads()
        cuda = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        threads, cuda = None, None
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        "torch_threads": threads,
        "cuda_device": cuda,
        "packages": versions,
    }


class Run:
    """Creates runs/<experiment>/<timestamp>/ with manifest.json and results.jsonl."""

    def __init__(self, experiment: str, config: dict, root: str | Path = "runs"):
        self.t0 = time.time()
        stamp = time.strftime("%Y%m%dT%H%M%S", time.gmtime(self.t0))
        self.dir = Path(root) / experiment / stamp
        self.dir.mkdir(parents=True, exist_ok=True)
        self.manifest = {"experiment": experiment, "started_utc": stamp, "config": config,
                         "git": git_state(), "environment": environment()}
        self._write_manifest()

    def _write_manifest(self):
        (self.dir / "manifest.json").write_text(json.dumps(self.manifest, indent=2, default=str))

    def log(self, record: dict) -> None:
        with open(self.dir / "results.jsonl", "a") as f:
            f.write(json.dumps({"t": round(time.time() - self.t0, 2), **record}, default=float) + "\n")

    def finish(self, summary: dict) -> None:
        self.manifest["wall_time_s"] = round(time.time() - self.t0, 1)
        self.manifest["summary"] = summary
        self._write_manifest()
