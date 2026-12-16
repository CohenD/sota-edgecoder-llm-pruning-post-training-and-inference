#!/usr/bin/env python3
"""PreToolUse hook for Bash: block shell commands that would move private research off the machine.

This is a tripwire for mistakes, not a sandbox: a determined program can always reach the
network some other way. The structural controls are described in docs/infra/outbound_threat_model.md
(separate private repository, git guards, no-network sandbox for untrusted code). This hook
catches the common accidental paths:

  1. a network-capable command that also names a private/ path (curl -d @private/..., cat
     private/x | gh ..., scp private/... host:);
  2. a network-capable command whose text contains a private denylist term;
  3. staging private/ into the public repository (git add -f private, git add private);
  4. git push to an explicit URL (pushes go to the configured origin only);
  5. publishing commands (hf upload, gh gist create, gh release upload/create, gh repo create
     without --private): publication needs the owner's approval (publication-prep skill);
  6. piping downloaded content into a shell or interpreter (curl ... | sh).

scripts/private_sync.py is the sanctioned path for private data; it verifies the remote is a
private repository before any transfer. Exit 2 blocks the call and returns the reason to Claude.
Stdlib only.
"""

import json
import os
import re
import sys
from pathlib import Path

NET_TOOLS = re.compile(
    r"(?<![\w/.-])(curl|wget|nc|ncat|netcat|socat|ssh|scp|sftp|rsync|ftp|telnet|gh|hf|"
    r"huggingface-cli|edgecoder-mcp|aws|gsutil|gcloud|bq|az|rclone|colab|ngrok|"
    r"git\s+(?:push|send-email|remote\s+(?:add|set-url)))(?![\w-])"
)
NET_CODE = re.compile(
    r"(urllib|requests\.|httpx|aiohttp|http\.client|socket\.|fetch\(|/dev/tcp/|"
    r"smtplib|ftplib|paramiko|litsearch|mcp_client)"
)
PRIVATE_REF = re.compile(r"(?<![\w=-])(?:[\w.${}/-]*/)?private(?=/|\s|$|[\"'])")
SANCTIONED = re.compile(r"scripts/private_sync\.py")
PUBLISH = re.compile(
    r"(?<![\w-])(hf\s+upload|huggingface-cli\s+upload|hf\s+repo\s+create|gh\s+gist\s+create|"
    r"gh\s+release\s+(?:create|upload)|twine\s+upload|npm\s+publish)"
)
GH_REPO_CREATE = re.compile(r"gh\s+repo\s+create(?![^|;&]*--private)")
PIPE_TO_SHELL = re.compile(r"(curl|wget)[^|;&]*\|\s*(?:sudo\s+)?(sh|bash|zsh|python3?|perl)\b")
GIT_ADD = re.compile(r"git\s+add\b([^;&|]*)")
FILE_ARG = re.compile(r"(?:=@|\s@|--input\s+|--data-binary\s+@|-T\s+|--upload-file\s+)([^\s;&|]+)")
GIT_PUSH_URL = re.compile(r"git\s+(?:-C\s+\S+\s+)?push\b[^;&|]*\s(?:https?://|git@|ssh://)")


def denylist(root: Path) -> list[str]:
    path = Path(os.environ.get("EDGECODER_MCP_DENYLIST", root / "private/mcp_denylist.txt"))
    if not path.exists():
        return []
    terms = (ln.split("#", 1)[0].strip().lower() for ln in path.read_text().splitlines())
    return [t for t in terms if t]


def verdict(cmd: str, root: Path) -> str | None:
    """Return a reason to block, or None."""
    networked = bool(NET_TOOLS.search(cmd) or NET_CODE.search(cmd))
    sanctioned = bool(SANCTIONED.search(cmd))
    if PIPE_TO_SHELL.search(cmd):
        return ("piping downloaded content into a shell or interpreter. Download to a file, "
                "review it, pin it, then run it (CLAUDE.md rule 8)")
    if PUBLISH.search(cmd) or GH_REPO_CREATE.search(cmd):
        return ("publishing to an external service needs the owner's explicit approval "
                "(publication-prep skill)")
    if GIT_PUSH_URL.search(cmd):
        return "git push to an explicit URL; push only to the configured origin remote"
    for m in GIT_ADD.finditer(cmd):
        if PRIVATE_REF.search(" " + m.group(1)):
            return ("staging private/ into the PUBLIC repository. private/ is a separate "
                    "repository: use scripts/private_sync.py")
    if networked and not sanctioned and PRIVATE_REF.search(cmd):
        # Pulling/pushing the private checkout itself goes through private_sync.py.
        return ("a network-capable command references private/. Private research leaves the "
                "machine only through scripts/private_sync.py (verified private remote)")
    if networked:
        # Files the command uploads (curl -d @f, gh -F body=@f, --input f) are checked too.
        for ref in FILE_ARG.findall(cmd):
            f = Path(ref.strip("'\""))
            if PRIVATE_REF.search(" " + str(f)) or "/private/" in str(f.resolve()):
                return ("a network-capable command uploads a file from private/; use "
                        "scripts/private_sync.py")
            try:
                if f.is_file() and f.stat().st_size < 2_000_000:
                    cmd = cmd + "\n" + f.read_text(errors="ignore")
            except OSError:
                pass
        low = cmd.lower()
        for term in denylist(root):
            if term in low:
                return ("a network-capable command contains a private denylisted term. External "
                        "services get public identifiers only (CLAUDE.md rule 9)")
    return None


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except json.JSONDecodeError:
        return 0
    if payload.get("tool_name") != "Bash":
        return 0
    cmd = (payload.get("tool_input") or {}).get("command", "")
    root = Path(os.environ.get("CLAUDE_PROJECT_DIR", "."))
    reason = verdict(cmd, root)
    if reason:
        print(f"Blocked Bash: {reason}. See docs/infra/outbound_threat_model.md.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
