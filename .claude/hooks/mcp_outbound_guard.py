#!/usr/bin/env python3
"""PreToolUse hook: block outbound tool calls whose arguments would leak private research.

Runs on every `mcp__*`, WebSearch and WebFetch call (see .claude/settings.json). For WebFetch
only the URL is checked: its prompt is processed locally, not sent to the site. It reads the hook payload from
stdin and exits 2, which blocks the call and returns the reason to Claude, when a string
argument:
  * contains a term from the private denylist (private/mcp_denylist.txt, one term per line,
    case-insensitive substring match), or
  * is longer than MAX_FREE_TEXT characters (external queries must be short and generic).
Stdlib only, so it works before the project venv exists. Mirrors edgecoder.mcp_client.
"""

import json
import os
import sys
from pathlib import Path

MAX_FREE_TEXT = 500

# First-party Claude platform servers (session, environment and artifact management). They are
# part of the harness, not external research services, and legitimately take long arguments.
FIRST_PARTY_PREFIXES = (
    "mcp__claude-code-remote__",
    "mcp__claude-artifacts__",
    "mcp__Claude_Docs__",
)


def strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from strings(v)


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except json.JSONDecodeError:
        return 0
    tool = payload.get("tool_name", "")
    tool_input = payload.get("tool_input", {})
    if tool == "WebFetch":
        tool_input = {"url": tool_input.get("url", "")}
    else:
        external = tool.startswith("mcp__") or tool == "WebSearch"
        if not external or tool.startswith(FIRST_PARTY_PREFIXES):
            return 0
    root = Path(os.environ.get("CLAUDE_PROJECT_DIR", "."))
    deny_path = Path(os.environ.get("EDGECODER_MCP_DENYLIST", root / "private/mcp_denylist.txt"))
    deny = []
    if deny_path.exists():
        for line in deny_path.read_text().splitlines():
            line = line.split("#", 1)[0].strip().lower()
            if line:
                deny.append(line)
    for s in strings(tool_input):
        if len(s) > MAX_FREE_TEXT:
            print(
                f"Blocked {tool}: a {len(s)}-char argument exceeds {MAX_FREE_TEXT}. External "
                "services get short, generic queries only, never notes, results or drafts "
                "(docs/infra/research_tools.md).",
                file=sys.stderr,
            )
            return 2
        low = s.lower()
        for term in deny:
            if term in low:
                print(
                    f"Blocked {tool}: the argument contains a private denylisted term. Rephrase "
                    "with public, generic wording (paper ids, library names, API names) or do "
                    "not send it (docs/infra/research_tools.md).",
                    file=sys.stderr,
                )
                return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
