import sys
import time

import pytest

from edgecoder.compute import (
    Approval,
    BudgetExceeded,
    ColabCLIProvider,
    JobSpec,
    Ledger,
    LocalProvider,
    UnknownRate,
)


def ledger(tmp_path, **kw):
    a = Approval(limit_cu=10.0, per_job_cap_cu=6.0, max_job_hours=3.0, allowed=["colab/T4", "colab/L4"], **kw)
    return Ledger(tmp_path / "ledger.jsonl", approval=a)


def test_no_approval_refuses_paid_jobs(tmp_path):
    led = Ledger(tmp_path / "l.jsonl", approval=Approval())
    with pytest.raises(BudgetExceeded):
        led.reserve("j", "colab", "T4", 0.1)
    led.reserve("cpu", "local", "CPU", 5.0)  # zero-cost jobs always allowed


def test_reserve_commit_and_caps(tmp_path):
    led = ledger(tmp_path)
    led.reserve("a", "colab", "L4", 2.0)  # 2 h x 2.73 (measured) = 5.46 CU worst case
    assert led.reserved() == pytest.approx(5.46)
    with pytest.raises(BudgetExceeded):
        led.reserve("b", "colab", "L4", 2.4)  # 6.55 CU > remaining 4.54
    with pytest.raises(BudgetExceeded):
        led.reserve("c", "colab", "A100", 0.1)  # accelerator not approved
    with pytest.raises(BudgetExceeded):
        led.reserve("d", "colab", "T4", 3.5)  # over per-job hours
    led.commit("a", hours=1.0, cu=1.7)
    s = led.summary()
    assert s["spent_cu"] == pytest.approx(1.7) and s["reserved_cu"] == 0 and s["remaining_cu"] == pytest.approx(8.3)
    with pytest.raises(ValueError):
        led.commit("a", hours=1.0)


def test_unknown_rate_refused(tmp_path):
    led = Ledger(tmp_path / "l.jsonl", approval=Approval(limit_cu=100, allowed=["colab/V100"]))
    with pytest.raises(UnknownRate):
        led.reserve("g", "colab", "V100", 0.5)  # not in the rates table


def test_colab_command_and_env_allowlist(tmp_path):
    p = ColabCLIProvider(ledger=ledger(tmp_path), auth="adc")
    job = JobSpec("e002", tmp_path / "job.py", accelerator="L4", max_hours=1.0, args=["--x", "1"],
                  env={"EDGECODER_SEED": "0"})
    cmd = p.command(job, "e002-id")
    assert cmd[:3] == ["colab", "--auth", "adc"] and "run" in cmd and cmd[cmd.index("--gpu") + 1] == "L4"
    assert cmd[-3:] == [str(tmp_path / "job.py"), "--x", "1"] and "EDGECODER_SEED=0" in cmd
    assert "--keep" not in cmd
    kept = p.command(JobSpec("e002", tmp_path / "job.py", accelerator="L4", artifacts=["/content/o.tar.gz"]), "id")
    assert "--keep" in kept
    with pytest.raises(ValueError):
        JobSpec("bad", tmp_path / "job.py", env={"HF_TOKEN": "x"})


def test_colab_available_uses_same_auth(tmp_path, monkeypatch):
    import subprocess as sp

    from edgecoder.compute import providers

    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd)
        return sp.CompletedProcess(cmd, 0, stdout="balance ok", stderr="")

    monkeypatch.setattr(providers.shutil, "which", lambda name: "/fake/colab")
    monkeypatch.setattr(providers.subprocess, "run", fake_run)
    ok, _ = ColabCLIProvider(ledger=ledger(tmp_path), auth="adc").available()
    assert ok and calls == [["colab", "--auth", "adc", "usage"]]


@pytest.mark.parametrize("text,billed", [
    ("[colab] Creating session 'x'...\n[colab] Allocation request for A100 timed out. Run `colab sessions`\n", 0.0),
    ("[colab] Creating session 'x'...\n[colab] Backend returned HTTP 502 while allocating A100. If this\n", 0.0),
    ("[colab] Creating session 'x'...\n[colab] Session ready\nloading model\n[colab] Allocation request for\n", 0.5),
    ("[colab] Creating session 'x'...\n[colab] Allocation refused (precondition failed). This can mean too many\n", 0.0),
    ("[colab] --high-mem ignored: this accelerator only offers one machine shape.\n[colab] Creating session 'x'...\n"
     "[colab] Allocation refused (precondition failed). This can mean\n", 0.0),
    ("[colab] Creating session 'x'...\n[colab] Backend rejected accelerator 'G4'. You may not have quota\n", 0.0),
    ("", 0.5),
])
def test_colab_bills_nothing_when_no_runtime_assigned(tmp_path, text, billed):
    log = tmp_path / "job.log"
    log.write_text(text)
    assert ColabCLIProvider(ledger=ledger(tmp_path)).billable_hours(log, 0.5) == billed


def test_local_provider_runs_and_logs(tmp_path):
    script = tmp_path / "job.py"
    script.write_text("print('ok')\n")
    led = ledger(tmp_path)
    res = LocalProvider(ledger=led, log_dir=tmp_path / "jobs").launch(JobSpec("t", script), dry_run=False)
    assert res.returncode == 0 and res.stdout_path.read_text().strip() == "ok"
    assert led.summary()["open_jobs"] == [] and led.spent() == 0


def _lost_log(tmp_path):
    log = tmp_path / "job.log"
    log.write_text("[colab] Session READY\n[10:00:00 +1s] a\n[10:00:01 +2s] b\nRuntimeError: Connection was lost.\n")
    return log


def _puller(contents):
    """A fake `colab download` that serves successive remote log contents (the last one repeats)."""
    calls = []

    def pull(job_id, remote, local):
        calls.append(remote)
        local.write_text(contents[min(len(calls), len(contents)) - 1])
        return True
    return pull, calls


def test_colab_recover_follows_remote_log_to_exit(tmp_path, monkeypatch):
    p = ColabCLIProvider(ledger=ledger(tmp_path))
    pull, calls = _puller(["[10:00:00 +1s] a\n[10:00:01 +2s] b\n[10:05:00 +300s] c\n",
                           "[10:00:00 +1s] a\n[10:00:01 +2s] b\n[10:05:00 +300s] c\n[10:09:00 +540s] exit 0\n"])
    monkeypatch.setattr(p, "_pull", pull)
    log = _lost_log(tmp_path)
    job = JobSpec("t", tmp_path / "j.py", accelerator="T4", max_hours=1.0, reattach_log="/content/rt_out/job.log",
                  poll_s=0)
    assert p.recover(job, "t-1", log, 1, time.time()) == 0
    text = log.read_text()
    assert text.count("] a\n") == 1 and text.count("] b\n") == 1  # already-streamed lines are not repeated
    assert "] c\n" in text and "] exit 0\n" in text and "remote job finished: exit 0" in text
    assert calls == ["/content/rt_out/job.log"] * 2


def test_colab_recover_only_after_lost_connection(tmp_path, monkeypatch):
    p = ColabCLIProvider(ledger=ledger(tmp_path))
    pull, calls = _puller(["x\n"])
    monkeypatch.setattr(p, "_pull", pull)
    log = tmp_path / "job.log"
    log.write_text("Traceback ...\nValueError: boom\n")
    job = JobSpec("t", tmp_path / "j.py", accelerator="T4", max_hours=1.0, reattach_log="/r.log", poll_s=0)
    assert p.recover(job, "t-1", log, 1, time.time()) == 1 and calls == []
    log2 = _lost_log(tmp_path)  # lost connection but no reattach_log: no recovery either
    assert p.recover(JobSpec("t", tmp_path / "j.py", poll_s=0), "t-1", log2, 1, time.time()) == 1 and calls == []


def test_colab_recover_gives_up_on_stale_log(tmp_path, monkeypatch):
    p = ColabCLIProvider(ledger=ledger(tmp_path))
    pull, _ = _puller(["[10:00:00 +1s] a\n[10:00:01 +2s] b\n[10:01:00 +60s] still going\n"])
    monkeypatch.setattr(p, "_pull", pull)
    log = _lost_log(tmp_path)
    job = JobSpec("t", tmp_path / "j.py", accelerator="T4", max_hours=1.0, reattach_log="/r.log", poll_s=0,
                  idle_timeout_s=0.0)
    assert p.recover(job, "t-1", log, 1, time.time()) == 1
    assert "stale" in log.read_text() and log.read_text().count("still going") == 1


class _FakeProc:
    """Stands in for the keep-alive client: poll() returns None for `alive` calls, then `rc`."""

    def __init__(self, alive, rc):
        self.alive, self.rc, self.returncode, self.terminated = alive, rc, None, False

    def poll(self):
        if self.terminated:
            return self.returncode
        if self.alive > 0:
            self.alive -= 1
            return None
        self.returncode = self.rc
        return self.rc

    def terminate(self):
        self.terminated, self.returncode = True, -15

    def wait(self, timeout=None):
        return self.returncode

    def kill(self):
        self.terminate()


def test_colab_recover_keepalive_restarts_then_stops(tmp_path, monkeypatch):
    p = ColabCLIProvider(ledger=ledger(tmp_path))
    pull, _ = _puller(["[10:00:00 +1s] a\n[10:00:01 +2s] b\n[10:05:00 +300s] c\n"] * 3 +
                      ["[10:00:00 +1s] a\n[10:00:01 +2s] b\n[10:09:00 +540s] exit 0\n"])
    monkeypatch.setattr(p, "_pull", pull)
    procs = [_FakeProc(alive=0, rc=1), _FakeProc(alive=0, rc=0), _FakeProc(alive=10**6, rc=0)]
    started = []
    monkeypatch.setattr(p, "_keepalive_start", lambda job_id, out: started.append(job_id) or procs[len(started) - 1])
    log = _lost_log(tmp_path)
    job = JobSpec("t", tmp_path / "j.py", accelerator="T4", max_hours=1.0, reattach_log="/r.log", poll_s=0,
                  keepalive=True)
    assert p.recover(job, "t-1", log, 1, time.time()) == 0
    text = log.read_text()
    assert started == ["t-1"] * 3  # restarted after each exit (rc=1 dropped, rc=0 ran its pass)
    assert "keep-alive client exited rc=1" in text and "keep-alive client exited rc=0" in text
    assert procs[2].terminated  # the one still running when the job finished is stopped


def test_colab_recover_keepalive_terminated_on_exit_and_off_by_default(tmp_path, monkeypatch):
    p = ColabCLIProvider(ledger=ledger(tmp_path))
    pull, _ = _puller(["[10:00:00 +1s] a\n[10:09:00 +540s] exit 3\n"])
    monkeypatch.setattr(p, "_pull", pull)
    live = _FakeProc(alive=10**6, rc=0)
    started = []
    monkeypatch.setattr(p, "_keepalive_start", lambda job_id, out: started.append(job_id) or live)
    job = JobSpec("t", tmp_path / "j.py", accelerator="T4", max_hours=1.0, reattach_log="/r.log", poll_s=0,
                  keepalive=True)
    assert p.recover(job, "t-1", _lost_log(tmp_path), 1, time.time()) == 3
    assert started == ["t-1"] and live.terminated
    started.clear()
    job_off = JobSpec("t", tmp_path / "j.py", accelerator="T4", max_hours=1.0, reattach_log="/r.log", poll_s=0)
    assert p.recover(job_off, "t-1", _lost_log(tmp_path), 1, time.time()) == 3 and started == []


def test_launch_recovers_after_lost_connection(tmp_path, monkeypatch):
    led = ledger(tmp_path)
    p = ColabCLIProvider(ledger=led, log_dir=tmp_path / "jobs")
    monkeypatch.setattr(p, "available", lambda: (True, "test"))
    monkeypatch.setattr(p, "command", lambda job, job_id: [sys.executable, "-c",
                                                            "print('RuntimeError: Connection was lost.'); raise SystemExit(1)"])
    fetched, stopped = [], []
    monkeypatch.setattr(p, "fetch", lambda job, job_id, dest: fetched.append(job_id) or [])
    monkeypatch.setattr(p, "cleanup", lambda job_id: stopped.append(job_id))
    pull, _ = _puller(["[11:00:00 +5s] working\n[11:00:09 +9s] exit 0\n"])
    monkeypatch.setattr(p, "_pull", pull)
    job = JobSpec("t", tmp_path / "j.py", accelerator="T4", max_hours=0.5, reattach_log="/r.log", poll_s=0)
    res = p.launch(job, dry_run=False)
    assert res.returncode == 0 and fetched == [res.job_id] and stopped == [res.job_id]
    assert "] exit 0" in res.stdout_path.read_text()
    assert led.summary()["open_jobs"] == []


def test_colab_job_in_an_open_session(tmp_path):
    """The job runs with `exec` in the named session, and every later call (download, keep-alive, stop) uses that session."""
    p = ColabCLIProvider(ledger=object(), log_dir=tmp_path, auth="adc", session="OLD-1")
    job = JobSpec("J", tmp_path / "job.py", accelerator="L4", max_hours=1.0, args=[], artifacts=["/content/o.tgz"])
    cmd = p.command(job, "J-new")
    assert cmd[:5] == ["colab", "--auth", "adc", "exec", "--session"] and cmd[5] == "OLD-1" and cmd[-2:] == ["--file", str(tmp_path / "job.py")]
    assert p._sid("J-new") == "OLD-1" and ColabCLIProvider(ledger=object(), log_dir=tmp_path)._sid("J-new") == "J-new"
    with pytest.raises(ValueError):
        p.command(JobSpec("J", tmp_path / "job.py", accelerator="L4", max_hours=1.0, args=["x"], artifacts=[]), "J-new")
