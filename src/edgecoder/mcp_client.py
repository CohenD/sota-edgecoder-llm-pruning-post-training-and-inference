"""Minimal MCP client (stdlib only) with an outbound-data guard.

Two uses:

* CLI fallback when an MCP server is not loaded in the current Claude Code session
  (for example DeepWiki or Context7, which are scoped to specific subagents), or when MCP is
  unavailable entirely.
* A single choke point that refuses to send text matching the private denylist to an external
  service. Unpublished research must never leave the machine through a search box.

Usage::

    edgecoder-mcp tools https://mcp.deepwiki.com/mcp
    edgecoder-mcp call https://mcp.deepwiki.com/mcp read_wiki_structure '{"repoName": "vllm-project/vllm"}'

The denylist is one term per line (case-insensitive substring match, ``#`` comments) in
``private/mcp_denylist.txt`` or the file named by ``EDGECODER_MCP_DENYLIST``. A missing file
means an empty denylist, but outbound free-text arguments are still length-limited.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from collections.abc import Iterable
from pathlib import Path

PROTOCOL_VERSION = "2025-06-18"
DEFAULT_DENYLIST = Path("private/mcp_denylist.txt")
MAX_FREE_TEXT = 500  # characters per string argument sent to an external service


class OutboundBlocked(ValueError):
    """Raised when an outbound MCP argument violates the data-exposure policy."""


def load_denylist(path: Path | None = None) -> list[str]:
    path = path or Path(os.environ.get("EDGECODER_MCP_DENYLIST", DEFAULT_DENYLIST))
    if not path.exists():
        return []
    terms = []
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            terms.append(line.lower())
    return terms


def _strings(obj: object) -> Iterable[str]:
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _strings(v)
    elif isinstance(obj, list | tuple):
        for v in obj:
            yield from _strings(v)


def check_outbound(arguments: dict, denylist: list[str], max_len: int = MAX_FREE_TEXT) -> None:
    """Refuse arguments that contain denylisted terms or overly long free text."""
    for s in _strings(arguments):
        if len(s) > max_len:
            raise OutboundBlocked(
                f"string argument of {len(s)} chars exceeds {max_len}: external queries must be "
                "short, generic questions, never pasted notes or results"
            )
        low = s.lower()
        for term in denylist:
            if term in low:
                raise OutboundBlocked(f"argument contains a denylisted term ({term!r})")


def _parse(body: str) -> dict:
    body = body.strip()
    if body.startswith("{"):
        return json.loads(body)
    for line in body.splitlines():  # SSE framing
        if line.startswith("data:"):
            return json.loads(line[5:])
    raise ValueError(f"unparseable MCP response: {body[:200]!r}")


class HttpMCP:
    """Streamable-HTTP MCP session (initialize → requests)."""

    def __init__(self, url: str, timeout: float = 60.0):
        self.url = url
        self.timeout = timeout
        self.session_id: str | None = None
        self._id = 0
        init = self._post(
            "initialize",
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "edgecoder-mcp", "version": "0.1"},
            },
        )
        self.server_info = init.get("result", {}).get("serverInfo", {})
        self._post("notifications/initialized", None, notify=True)

    def _post(self, method: str, params: dict | None, notify: bool = False) -> dict:
        msg: dict = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        if not notify:
            self._id += 1
            msg["id"] = self._id
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "MCP-Protocol-Version": PROTOCOL_VERSION,
        }
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
        req = urllib.request.Request(
            self.url, data=json.dumps(msg).encode(), headers=headers, method="POST"
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            sid = resp.headers.get("Mcp-Session-Id")
            if sid:
                self.session_id = sid
            body = resp.read().decode("utf-8", "replace")
        return {} if notify else _parse(body)

    def list_tools(self) -> list[dict]:
        return self._post("tools/list", {}).get("result", {}).get("tools", [])

    def call(self, tool: str, arguments: dict) -> dict:
        return self._post("tools/call", {"name": tool, "arguments": arguments})


def call_tool(url: str, tool: str, arguments: dict, denylist: list[str] | None = None) -> dict:
    check_outbound(arguments, load_denylist() if denylist is None else denylist)
    return HttpMCP(url).call(tool, arguments)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tools", help="list a server's tools")
    t.add_argument("url")
    c = sub.add_parser("call", help="call one tool")
    c.add_argument("url")
    c.add_argument("tool")
    c.add_argument("arguments", help="JSON object")
    a = ap.parse_args(argv)

    if a.cmd == "tools":
        s = HttpMCP(a.url)
        print(json.dumps(s.server_info))
        for tool in s.list_tools():
            desc = (tool.get("description") or "").replace("\n", " ")[:160]
            print(f"- {tool['name']}: {desc}")
        return 0
    try:
        res = call_tool(a.url, a.tool, json.loads(a.arguments))
    except OutboundBlocked as e:
        print(f"BLOCKED: {e}", file=sys.stderr)
        return 2
    for part in res.get("result", {}).get("content", []):
        if part.get("type") == "text":
            print(part["text"])
    if "error" in res:
        print(json.dumps(res["error"]), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
