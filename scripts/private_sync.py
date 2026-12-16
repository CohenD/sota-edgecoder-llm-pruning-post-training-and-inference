#!/usr/bin/env python3
"""Synchronize ./private (a separate PRIVATE GitHub repository) with its remote.

The public repository ignores ``private/``. That directory is its own git checkout of a
private repository, with a separate history (docs/decisions/ADR-0002-public-private-separation.md).
This script is the only sanctioned way to move private research state off the container.

Safety properties, checked before every network transfer (fail closed):
  * the remote repository is confirmed ``"private": true`` through the GitHub API;
  * the private remote is not the public repository's remote;
  * the public repository tracks nothing under ``private/``;
  * the private tree holds no large artifacts (weights, datasets) and nothing that looks like a
    credential.
After a push it compares ``git ls-remote`` with local HEAD and prints VERIFIED only on a match.
The script never deletes local files: remove a local copy only after a VERIFIED push.

Commands::

    python3 scripts/private_sync.py check              # all safety checks, no transfer
    python3 scripts/private_sync.py bootstrap          # turn an existing plain private/ into a checkout
    python3 scripts/private_sync.py pull               # session start
    python3 scripts/private_sync.py push -m "msg"      # milestone
    python3 scripts/private_sync.py ensure             # SessionStart hook: clone/bootstrap/pull
    python3 scripts/private_sync.py autosave           # Stop hook: commit+push if dirty, never fails

Stdlib only. Authentication comes from the session's git/gh configuration; no token is read,
printed or stored here.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRIV = ROOT / "private"
DEFAULT_REPO = "CohenD/Edgecoder-Private"
BRANCH = "main"
MAX_FILE_BYTES = 20 * 1024 * 1024
BLOCKED_SUFFIXES = {
    ".safetensors", ".gguf", ".bin", ".pt", ".pth", ".ckpt", ".npz", ".npy", ".parquet",
    ".arrow", ".h5", ".onnx", ".tar", ".zst",
}
SECRET_PATTERNS = [
    re.compile(p)
    for p in (
        r"hf_[A-Za-z0-9]{30,}",
        r"gh[pousr]_[A-Za-z0-9]{30,}",
        r"github_pat_[A-Za-z0-9_]{40,}",
        r"sk-(?:ant-)?[A-Za-z0-9_\-]{32,}",
        r"AKIA[0-9A-Z]{16}",
        r"AIza[0-9A-Za-z_\-]{35}",
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
        r"ya29\.[0-9A-Za-z_\-]{20,}",
    )
]
PRIVATE_GITIGNORE = """\
# Private research repo: notes, results, plans. Never weights, datasets or credentials.
*.safetensors
*.gguf
*.bin
*.pt
*.pth
*.ckpt
*.npz
*.npy
*.parquet
*.arrow
.env
.env.*
*credential*
*.pem
runs/
cache/
"""


class SyncError(RuntimeError):
    pass


def repo_name() -> str:
    return os.environ.get("EDGECODER_PRIVATE_REPO", DEFAULT_REPO)


def remote_url(repo: str) -> str:
    return f"https://github.com/{repo}"


def git(*args: str, cwd: Path = PRIV, check: bool = True) -> str:
    r = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=120)
    if check and r.returncode != 0:
        raise SyncError(f"git {' '.join(args)} failed: {r.stderr.strip()[:400]}")
    return r.stdout.strip()


def norm(url: str) -> str:
    url = url.strip().lower().removesuffix(".git").rstrip("/")
    url = re.sub(r"^(git@github\.com:|ssh://git@github\.com/)", "https://github.com/", url)
    return re.sub(r"https://[^@/]+@", "https://", url)


def confirm_private(repo: str) -> None:
    """Fail closed unless the GitHub API positively reports the repository as private."""
    try:
        r = subprocess.run(
            ["gh", "api", f"repos/{repo}"], capture_output=True, text=True, timeout=60
        )
    except FileNotFoundError as e:
        raise SyncError("gh CLI not available; cannot confirm the remote is private") from e
    if r.returncode != 0:
        raise SyncError(
            f"cannot read repos/{repo} via the GitHub API ({r.stderr.strip()[:200]}). The repo "
            "must exist and be attached to this session (add_repo / environment Repositories)."
        )
    meta = json.loads(r.stdout)
    if meta.get("private") is not True or meta.get("visibility", "private") != "private":
        raise SyncError(f"{repo} is NOT private (private={meta.get('private')}); refusing")
    if norm(meta.get("html_url", "")) != norm(remote_url(repo)):
        raise SyncError(f"API returned a different repository ({meta.get('html_url')})")


def check_public_side() -> None:
    tracked = git("ls-files", "--", "private", cwd=ROOT)
    if tracked:
        raise SyncError(f"public repo TRACKS private paths: {tracked.splitlines()[:5]}")
    r = subprocess.run(["git", "check-ignore", "-q", "private/probe"], cwd=ROOT)
    if r.returncode != 0:
        raise SyncError("public .gitignore no longer ignores private/")


def check_private_remote(repo: str) -> None:
    if not (PRIV / ".git").exists():
        raise SyncError("private/ is not a git checkout (run bootstrap)")
    url = git("remote", "get-url", "origin")
    if norm(url) != norm(remote_url(repo)):
        raise SyncError(f"private/ origin is {url}, expected {remote_url(repo)}")
    public = git("remote", "get-url", "origin", cwd=ROOT)
    if norm(url) == norm(public):
        raise SyncError("private/ origin equals the PUBLIC repository's origin; refusing")


def scan_tree() -> list[str]:
    problems = []
    for p in PRIV.rglob("*"):
        if ".git" in p.relative_to(PRIV).parts or not p.is_file():
            continue
        rel = p.relative_to(PRIV)
        if p.suffix.lower() in BLOCKED_SUFFIXES:
            if subprocess.run(["git", "check-ignore", "-q", str(rel)], cwd=PRIV).returncode:
                problems.append(f"large-artifact type not ignored: {rel}")
            continue
        size = p.stat().st_size
        if size > MAX_FILE_BYTES:
            problems.append(f"file over {MAX_FILE_BYTES >> 20} MiB: {rel}")
            continue
        try:
            text = p.read_text(errors="ignore")
        except OSError:
            continue
        for pat in SECRET_PATTERNS:
            if pat.search(text):
                problems.append(f"credential-like string ({pat.pattern[:16]}…) in {rel}")
                break
    return problems


def full_check(repo: str, need_checkout: bool = True) -> None:
    check_public_side()
    if need_checkout:
        check_private_remote(repo)
    confirm_private(repo)
    problems = scan_tree()
    if problems:
        raise SyncError("private tree failed the pre-transfer scan:\n  " + "\n  ".join(problems))


def remote_head() -> str:
    out = git("ls-remote", "origin", f"refs/heads/{BRANCH}")
    return out.split()[0] if out else ""


def cmd_check(repo: str) -> None:
    full_check(repo)
    print(f"OK: private/ -> {repo} (private), public repo tracks nothing under private/")


def cmd_bootstrap(repo: str) -> None:
    check_public_side()
    confirm_private(repo)  # before anything touches the network with private data
    PRIV.mkdir(exist_ok=True)
    if not (PRIV / ".git").exists():
        git("init", "-q", "-b", BRANCH)
        git("remote", "add", "origin", remote_url(repo))
    check_private_remote(repo)
    gi = PRIV / ".gitignore"
    if not gi.exists():
        gi.write_text(PRIVATE_GITIGNORE)
    problems = scan_tree()
    if problems:
        raise SyncError("refusing to bootstrap:\n  " + "\n  ".join(problems))
    git("fetch", "-q", "origin")
    has_remote = bool(remote_head())
    git("add", "-A")
    if git("status", "--porcelain"):
        git("commit", "-q", "-m", "Bootstrap private research state")
    if has_remote:
        git("merge", "-q", "--no-edit", "--allow-unrelated-histories", f"origin/{BRANCH}")
    git("push", "-q", "-u", "origin", BRANCH)
    verify()


def cmd_pull(repo: str) -> None:
    full_check(repo)
    git("fetch", "-q", "origin")
    if not remote_head():
        print("remote has no commits yet; nothing to pull")
        return
    if git("status", "--porcelain"):
        git("add", "-A")
        git("commit", "-q", "-m", f"Local changes before pull {stamp()}")
    git("merge", "-q", "--no-edit", f"origin/{BRANCH}")
    print(f"pulled: HEAD {git('rev-parse', '--short', 'HEAD')}")


def stamp() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%MZ")


def verify() -> None:
    local = git("rev-parse", "HEAD")
    git("fetch", "-q", "origin")
    remote = remote_head()
    if remote != local:
        raise SyncError(f"remote {remote[:12] or '(none)'} != local {local[:12]}: NOT persisted")
    print(f"VERIFIED: origin/{BRANCH} == {local[:12]}")


def cmd_push(repo: str, message: str | None) -> None:
    full_check(repo)
    git("add", "-A")
    if git("status", "--porcelain"):
        git("commit", "-q", "-m", message or f"Sync {stamp()}")
    git("fetch", "-q", "origin")
    if remote_head():
        git("merge", "-q", "--no-edit", f"origin/{BRANCH}")
    git("push", "-q", "-u", "origin", BRANCH)
    verify()


def managed_clone(repo: str) -> Path | None:
    """The platform-managed checkout of the private repo (e.g. /home/user/edgecoder-private)."""
    cand = ROOT.parent / repo.split("/", 1)[1].lower()
    if (cand / ".git").exists():
        url = git("remote", "get-url", "origin", cwd=cand, check=False)
        if norm(url) == norm(remote_url(repo)):
            return cand
    return None


def cmd_ensure(repo: str) -> int:
    """Session start: make private/ a verified checkout and pull. Never fails the session."""
    try:
        if (PRIV / ".git").exists():
            cmd_pull(repo)
        elif PRIV.exists() and any(PRIV.iterdir()):
            cmd_bootstrap(repo)
        elif managed_clone(repo):
            # The platform clones an attached repository next to this one; reuse that checkout.
            check_public_side()
            confirm_private(repo)
            if PRIV.exists():
                PRIV.rmdir()  # empty directory only
            PRIV.symlink_to(managed_clone(repo))
            check_private_remote(repo)
            cmd_pull(repo)
            print(f"private/ -> {managed_clone(repo)} ({repo})")
        else:
            check_public_side()
            confirm_private(repo)
            r = subprocess.run(["git", "clone", "-q", remote_url(repo), str(PRIV)],
                               capture_output=True, text=True, timeout=300)
            if r.returncode:
                raise SyncError(f"clone failed: {r.stderr.strip()[:200]}")
            check_private_remote(repo)
            print(f"cloned private research state into private/ ({repo})")
    except (SyncError, subprocess.TimeoutExpired, OSError) as e:
        print(f"private research state NOT synced: {e}. Work in private/ is local-only until "
              "this is fixed (docs/infra/private_storage.md).")
    return 0


def cmd_autosave(repo: str) -> int:
    """For hooks: quiet no-op when not configured; never returns non-zero."""
    if not (PRIV / ".git").exists():
        return 0
    try:
        dirty = bool(git("status", "--porcelain"))
        ahead = git("rev-list", "--count", f"origin/{BRANCH}..HEAD", check=False) not in ("", "0")
        if dirty or ahead:
            cmd_push(repo, f"Autosave {stamp()}")
    except (SyncError, subprocess.TimeoutExpired, OSError) as e:
        print(f"private autosave FAILED (state is only local): {e}", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("check", "bootstrap", "pull", "autosave", "ensure"):
        sub.add_parser(name)
    p = sub.add_parser("push")
    p.add_argument("-m", "--message")
    a = ap.parse_args(argv)
    repo = repo_name()
    if a.cmd == "autosave":
        return cmd_autosave(repo)
    if a.cmd == "ensure":
        return cmd_ensure(repo)
    try:
        {
            "check": lambda: cmd_check(repo),
            "bootstrap": lambda: cmd_bootstrap(repo),
            "pull": lambda: cmd_pull(repo),
            "push": lambda: cmd_push(repo, a.message),
        }[a.cmd]()
    except SyncError as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
