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

import re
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
    # If the client loses its connection while the remote job keeps running, poll this remote log (append its new
    # lines to the local log) until a line matches done_pattern (group 1 = the job's exit code), the log goes
    # stale for idle_timeout_s, or the wall-clock cap is near. None: no recovery (teardown at once).
    reattach_log: str | None = None
    done_pattern: str = r"\] exit (-?\d+)\s*$"
    poll_s: float = 60.0
    # While following the remote log, keep a second kernel client attached (provider-specific; see
    # ColabCLIProvider.recover). Off by default: it starts a real client process.
    keepalive: bool = False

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

    def recover(self, job: JobSpec, job_id: str, log: Path, rc: int, t0: float) -> int:
        """Called when the client command failed, before fetch and teardown; returns the final return code."""
        return rc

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
            if rc != 0:
                rc = self.recover(job, job_id, out, rc, t0)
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

    def __init__(self, *a, auth: str | None = None, session: str | None = None, **kw):
        super().__init__(*a, **kw)
        self.auth = auth  # None (CLI default oauth2 keyring) or "adc"
        # Run in this open session instead of a new one (a machine is hard to get). The job still has its own ledger entry, limit and teardown;
        # the job that opened the session must have ended, and its hours must be committed before.
        self.session = session

    def _sid(self, job_id: str) -> str:
        return self.session or job_id

    def _base(self):
        return ["colab", *(["--auth", self.auth] if self.auth else [])]

    # Messages colab-cli 0.8.1 prints when the runtime request fails before any VM is assigned.
    _NO_RUNTIME = ("Allocation request for", "while allocating", "Allocation refused", "Backend rejected accelerator")

    def billable_hours(self, log, hours):
        """Zero only when the log shows the allocation failed and nothing else happened; otherwise all
        wall time (conservative)."""
        try:
            lines = [ln for ln in Path(log).read_text(errors="ignore").splitlines() if ln.strip()]
        except OSError:
            return hours
        if 1 <= len(lines) <= 4 and any(ln.startswith("[colab] Creating session") for ln in lines) and \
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
        if self.session:
            if job.args or job.env:
                raise ValueError("a job in an open session takes no arguments and no environment")
            return [*self._base(), "exec", "--session", self.session, "--timeout", str(job.idle_timeout_s), "--file", str(job.script)]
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

    # Messages colab-cli prints when its connection to a still-running kernel drops.
    _LOST = ("Connection was lost",)
    # Stop polling this long before the cap, to download artifacts and stop the VM (seconds each for small artifacts).
    # A job's own deadline must end before cap - RECOVER_MARGIN_S - session start-up, or a job that lost its client
    # is torn down before its last results are written (2026-12-22: 600 s cut a run 7 min before its deadline).
    RECOVER_MARGIN_S = 240.0

    def _pull(self, job_id: str, remote: str, local: Path) -> bool:
        try:
            r = subprocess.run([*self._base(), "download", "--session", self._sid(job_id), remote, str(local)],
                               capture_output=True, text=True, timeout=300)
        except subprocess.TimeoutExpired:
            return False
        return r.returncode == 0

    KEEPALIVE_MAX_STARTS = 30

    def _keepalive_start(self, job_id: str, out: Path) -> subprocess.Popen:
        """A second kernel client: `colab exec` queues `pass` behind the job's running cell (its setup call waits with no
        limit), so it stays connected until that cell ends, then runs `pass` and exits 0. It ignores the job's output.
        Why: on 2026-12-22 a runtime whose only client dropped (websocket reset) was gone ~21 min later, while the
        log downloads (plain HTTPS) kept working until then. Whether a connected client prevents that is unverified."""
        with out.open("a") as f:
            p = subprocess.Popen([*self._base(), "exec", "--session", self._sid(job_id), "--timeout", "0"], stdin=subprocess.PIPE,
                                 stdout=f, stderr=subprocess.STDOUT, text=True)
        p.stdin.write("pass\n")
        p.stdin.close()
        return p

    def recover(self, job, job_id, log, rc, t0):
        """After a lost connection, follow the job through its remote log instead of tearing the VM down."""
        log = Path(log)
        if not job.reattach_log or not any(m in log.read_text(errors="ignore") for m in self._LOST):
            return rc
        done = re.compile(job.done_pattern)
        tmp = log.with_name(log.name + ".remote")
        known = set(log.read_text(errors="ignore").splitlines())
        start = None
        last_growth, fails = time.time(), 0
        deadline = t0 + job.max_hours * 3600 - self.RECOVER_MARGIN_S

        def note(msg):
            with log.open("a") as f:
                f.write(f"[edgecoder] {time.strftime('%H:%M:%S', time.gmtime())} {msg}\n")

        note(f"client connection lost (rc={rc}); following remote log {job.reattach_log}")
        ka = {"proc": None, "starts": 0}

        def keepalive():  # (re)start the second client whenever it is not running, up to KEEPALIVE_MAX_STARTS
            if not job.keepalive:
                return
            p = ka["proc"]
            if p is not None and p.poll() is None:
                return
            if p is not None:  # rc 0: its `pass` ran (job cell ended, or it attached to a fresh kernel); else dropped
                note(f"keep-alive client exited rc={p.returncode}")
            if ka["starts"] >= self.KEEPALIVE_MAX_STARTS:
                return
            ka["starts"] += 1
            try:
                ka["proc"] = self._keepalive_start(job_id, log.with_name(log.name + ".keepalive"))
                note(f"keep-alive client started ({ka['starts']})")
            except OSError as e:
                ka["proc"] = None
                note(f"keep-alive client failed to start: {e}")

        try:
            while time.time() < deadline:
                keepalive()
                if not self._pull(job_id, job.reattach_log, tmp):
                    fails += 1
                    if fails >= 5:
                        note("remote log unavailable 5 times in a row: giving up")
                        break
                    time.sleep(job.poll_s)
                    continue
                fails = 0
                lines = tmp.read_text(errors="ignore").splitlines()
                if start is None:  # skip what the client already streamed before the drop
                    start = max((i + 1 for i, ln in enumerate(lines) if ln in known), default=0)
                if len(lines) > start:
                    with log.open("a") as f:
                        f.write("\n".join(lines[start:]) + "\n")
                    start, last_growth = len(lines), time.time()
                for ln in reversed(lines):
                    m = done.search(ln)
                    if m:
                        note(f"remote job finished: exit {m.group(1)}")
                        return int(m.group(1))
                if time.time() - last_growth > job.idle_timeout_s:
                    note(f"remote log stale for {job.idle_timeout_s:.0f} s: giving up")
                    break
                time.sleep(job.poll_s)
            else:
                note("wall-clock cap near: giving up")
            return rc
        finally:
            p = ka["proc"]
            if p is not None and p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    p.kill()

    def fetch(self, job, job_id, dest):
        got = []
        dest.mkdir(parents=True, exist_ok=True)
        for remote in job.artifacts:
            local = dest / Path(remote).name
            r = subprocess.run([*self._base(), "download", "--session", self._sid(job_id), remote, str(local)],
                               capture_output=True, text=True, timeout=1800)
            if r.returncode == 0:
                got.append(local)
        return got

    def cleanup(self, job_id):
        # `colab run` releases its VM on exit unless --keep; this also covers timeouts and crashes.
        subprocess.run([*self._base(), "stop", "--session", self._sid(job_id)], capture_output=True, timeout=120)


PROVIDERS = {"local": LocalProvider, "colab": ColabCLIProvider}
