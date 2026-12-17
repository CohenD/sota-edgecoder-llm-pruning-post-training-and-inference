"""Compute provider abstraction.

A provider runs a self-contained Python job script and returns its artifacts. Every launch
goes through the budget ledger (reserve -> run -> commit/release), enforces a wall-clock cap,
and always tears the remote session down. Providers never handle credentials. Authentication
is the CLI's own business (OS keyring or ADC) and is set up by the owner, never via this code.

Implemented:
  LocalProvider     run the script in a subprocess (CPU smoke tests, zero cost)
  ColabCLIProvider  google-colab-cli (`colab run`, pinned 0.8.1): fresh VM per job, released
                    on exit. Flags verified against `colab <cmd> --help` for 0.8.1.
"""

from __future__ import annotations

import shlex
import shutil
import subprocess
import sys
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

from edgecoder.compute.budget import Ledger

SAFE_ENV_PREFIXES = ("EDGECODER_", "HF_HUB_ENABLE_HF_TRANSFER", "PYTHONHASHSEED", "TOKENIZERS_PARALLELISM")


@dataclass
class JobSpec:
    name: str
    script: Path                     # self-contained python entry point
    accelerator: str = "CPU"
    max_hours: float = 0.5           # wall-clock cap; also the reservation size
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)   # NON-SECRET values only
    high_mem: bool = False
    idle_timeout_s: float = 1800.0   # fail if no output for this long
    artifacts: list[str] = field(default_factory=list)  # remote paths to download before teardown

    def __post_init__(self):
        self.script = Path(self.script)
        for k in self.env:
            if not k.startswith(SAFE_ENV_PREFIXES):
                raise ValueError(f"env var {k!r} is not on the non-secret allowlist {SAFE_ENV_PREFIXES}")


@dataclass
class JobResult:
    job_id: str
    returncode: int
    wall_hours: float
    stdout_path: Path
    command: list[str]


class Provider(ABC):
    name: str

    def __init__(self, ledger: Ledger | None = None, log_dir: str | Path = "runs/_jobs"):
        self.ledger = ledger if ledger is not None else Ledger()
        self.log_dir = Path(log_dir)

    @abstractmethod
    def available(self) -> tuple[bool, str]: ...

    @abstractmethod
    def command(self, job: JobSpec, job_id: str) -> list[str]: ...

    def cleanup(self, job_id: str) -> None:  # best-effort teardown hook
        return None

    def fetch(self, job: JobSpec, job_id: str, dest: Path) -> list[Path]:  # download artifacts hook
        return []

    def billable_hours(self, log: Path, hours: float) -> float:
        """Hours to charge. Default: all wall time (conservative)."""
        return hours

    def launch(self, job: JobSpec, dry_run: bool = True) -> JobResult | list[str]:
        job_id = f"{job.name}-{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}-{uuid.uuid4().hex[:6]}"
        cmd = self.command(job, job_id)
        if dry_run:
            quote = self.ledger.quote(self.name, job.accelerator, job.max_hours)
            print(f"[dry-run] {self.name}/{job.accelerator} worst case {quote:.2f} CU: {shlex.join(cmd)}")
            return cmd
        ok, why = self.available()
        if not ok:
            raise RuntimeError(f"provider {self.name} unavailable: {why}")
        self.ledger.reserve(job_id, self.name, job.accelerator, job.max_hours, note=str(job.script))
        self.log_dir.mkdir(parents=True, exist_ok=True)
        out = self.log_dir / f"{job_id}.log"
        t0 = time.time()
        rc = -1
        try:
            with out.open("w") as f:
                proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=job.max_hours * 3600)
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            rc = -9
        finally:
            try:
                self.fetch(job, job_id, self.log_dir / job_id)
            finally:
                self.cleanup(job_id)
            hours = (time.time() - t0) / 3600
            billed = self.billable_hours(out, hours)
            note = f"rc={rc}" if billed == hours else f"rc={rc}; no runtime assigned, {hours:.3f} h not billed"
            self.ledger.commit(job_id, hours=billed, note=note)
        return JobResult(job_id, rc, hours, out, cmd)


class LocalProvider(Provider):
    name = "local"

    def available(self):
        return True, "local subprocess"

    def command(self, job, job_id):
        return [sys.executable, "-I", str(job.script), *job.args]


class ColabCLIProvider(Provider):
    name = "colab"
    PINNED_VERSION = "0.8.1"

    def __init__(self, *a, auth: str | None = None, **kw):
        super().__init__(*a, **kw)
        self.auth = auth  # None (CLI default oauth2 keyring) or "adc"

    def _base(self):
        return ["colab", *(["--auth", self.auth] if self.auth else [])]

    # Messages colab-cli 0.8.1 prints when the runtime request fails before any VM is assigned.
    _NO_RUNTIME = ("Allocation request for", "while allocating")

    def billable_hours(self, log, hours):
        """Zero only when the log shows the allocation failed and nothing else happened; otherwise all
        wall time (conservative)."""
        try:
            lines = [ln for ln in Path(log).read_text(errors="ignore").splitlines() if ln.strip()]
        except OSError:
            return hours
        if 1 <= len(lines) <= 3 and lines[0].startswith("[colab] Creating session") and \
                any(m in lines[-1] for m in self._NO_RUNTIME) and all(ln.startswith("[colab]") for ln in lines):
            return 0.0
        return hours

    def available(self):
        if shutil.which("colab") is None:
            return False, f"colab CLI not installed (uv tool install google-colab-cli=={self.PINNED_VERSION})"
        try:  # same auth strategy as the job itself (with --auth adc, the default oauth2 check would fail)
            v = subprocess.run([*self._base(), "usage"], capture_output=True, text=True, timeout=60)
        except Exception as e:  # pragma: no cover - environment dependent
            return False, f"colab usage failed: {e}"
        if v.returncode != 0:
            return False, "not authenticated (see docs/infra/compute_providers.md)"
        return True, v.stdout.strip()[:200]

    def command(self, job, job_id):
        cmd = [*self._base(), "run", "--session", job_id, "--timeout", str(job.idle_timeout_s)]
        if job.artifacts:  # keep the VM alive after the script so artifacts can be downloaded; cleanup stops it
            cmd += ["--keep"]
        if job.accelerator != "CPU":
            cmd += ["--gpu", job.accelerator]
        if job.high_mem:
            cmd += ["--high-mem"]
        for k, v in job.env.items():
            cmd += ["--env", f"{k}={v}"]
        return [*cmd, str(job.script), *job.args]

    def fetch(self, job, job_id, dest):
        got = []
        dest.mkdir(parents=True, exist_ok=True)
        for remote in job.artifacts:
            local = dest / Path(remote).name
            r = subprocess.run([*self._base(), "download", "--session", job_id, remote, str(local)],
                               capture_output=True, text=True, timeout=1800)
            if r.returncode == 0:
                got.append(local)
        return got

    def cleanup(self, job_id):
        # `colab run` releases its VM on exit unless --keep; this also covers timeouts and crashes.
        subprocess.run([*self._base(), "stop", "--session", job_id], capture_output=True, timeout=120)


PROVIDERS = {"local": LocalProvider, "colab": ColabCLIProvider}
