#!/usr/bin/env python3
"""Git hooks for the PUBLIC repository: keep private research, large artifacts and credentials out.

Installed by `git config core.hooksPath .githooks` (the SessionStart hook does this).
  pre-commit: blocks staged paths under private/ (including a gitlink), large-artifact file
              types, files over 5 MiB and credential-like strings in added lines; WARNS when an
              added line contains a term from the private denylist (private/mcp_denylist.txt).
  pre-push:   blocks pushing any commit that adds or modifies a path under private/, and
              re-scans the pushed diff for credential-like strings.
CI repeats the tracked-path check (.github/workflows/ci.yml). Stdlib only.
"""

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True,
                           text=True).stdout.strip() or ".")
MAX_BYTES = 5 * 1024 * 1024
BLOCKED_SUFFIXES = (".safetensors", ".gguf", ".bin", ".pt", ".pth", ".ckpt", ".npz", ".npy",
                    ".parquet", ".arrow", ".h5", ".onnx")
SECRETS = [re.compile(p) for p in (
    r"hf_[A-Za-z0-9]{30,}", r"gh[pousr]_[A-Za-z0-9]{30,}", r"github_pat_[A-Za-z0-9_]{40,}",
    r"sk-(?:ant-)?[A-Za-z0-9_\-]{32,}", r"AKIA[0-9A-Z]{16}", r"AIza[0-9A-Za-z_\-]{35}",
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----", r"ya29\.[0-9A-Za-z_\-]{20,}")]
ZERO = "0" * 40


def git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout


def is_private(path):
    return path == "private" or path.startswith("private/")


def denylist():
    f = ROOT / "private" / "mcp_denylist.txt"
    if not f.exists():
        return []
    terms = (ln.split("#", 1)[0].strip().lower() for ln in f.read_text().splitlines())
    return [t for t in terms if t]


def added_lines(diff):
    cur = None
    for ln in diff.splitlines():
        if ln.startswith("+++ "):
            cur = ln[6:] if ln.startswith("+++ b/") else None
        elif ln.startswith("+") and not ln.startswith("+++") and cur:
            yield cur, ln[1:]


def scan_diff(diff, errors, warnings):
    deny = denylist()
    for path, line in added_lines(diff):
        for pat in SECRETS:
            if pat.search(line):
                errors.append(f"credential-like string in {path}")
        low = line.lower()
        for t in deny:
            if t in low:
                warnings.append(f"{path}: private denylist term {t!r}")


def pre_commit():
    errors, warnings = [], []
    staged = [p for p in git("diff", "--cached", "--name-only", "-z").split("\0") if p]
    for p in staged:
        if is_private(p):
            errors.append(f"staged private path: {p}")
            continue
        if p.lower().endswith(BLOCKED_SUFFIXES):
            errors.append(f"large-artifact file type: {p}")
        fp = ROOT / p
        if fp.is_file() and fp.stat().st_size > MAX_BYTES:
            errors.append(f"file over 5 MiB: {p}")
    for ln in git("ls-files", "-s", "--", "private").splitlines():
        errors.append(f"index contains private entry: {ln}")
    scan_diff(git("diff", "--cached", "-U0"), errors, warnings)
    return report("commit", errors, warnings)


def pre_push():
    errors, warnings = [], []
    for line in sys.stdin.read().splitlines():
        parts = line.split()
        if len(parts) != 4 or parts[1] == ZERO:
            continue
        local_sha, remote_sha = parts[1], parts[3]
        if remote_sha == ZERO:
            base = git("merge-base", local_sha, "origin/HEAD").strip()
            rng = f"{base}..{local_sha}" if base else local_sha
        else:
            rng = f"{remote_sha}..{local_sha}"
        for p in git("log", "--format=", "--name-only", rng).splitlines():
            if is_private(p.strip()):
                errors.append(f"push range {rng[:20]} touches private path {p.strip()}")
        diff = git("log", "-p", "-U0", "--format=", rng)
        scan_diff(diff, errors, warnings)
    return report("push", errors, sorted(set(warnings))[:20])


def report(what, errors, warnings):
    for w in warnings:
        print(f"[guard] WARNING {w} (is this an unpublished idea? see ADR-0002)", file=sys.stderr)
    if errors:
        for e in sorted(set(errors)):
            print(f"[guard] BLOCKED {what}: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(pre_push() if sys.argv[1:] == ["pre-push"] else pre_commit())
