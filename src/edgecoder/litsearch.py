"""Keyless literature discovery: citation graph and work search (stdlib only).

Sources (see ``docs/infra/literature_sources.md`` for terms, limits and the evaluation):

* OpenAlex (``api.openalex.org``): default for ``citations``, ``references`` and ``search``.
  Keyless requests draw on a per-network daily budget (documented as $0.10/day: a single-work
  lookup is free, a list/filter call costs $0.0001, a search call $0.001).
* Semantic Scholar Graph API (``api.semanticscholar.org``): optional second source for
  ``citations`` and ``references`` (``source="s2"`` or ``"both"``). The keyless pool is shared by
  every unauthenticated client and returns 429 under load, so calls retry with backoff.

Privacy: every request carries the fixed User-Agent ``edgecoder-litsearch/0.1``, no email, no key
and no cookie. Every outbound query string goes through ``edgecoder.mcp_client.check_outbound``
(private denylist and length limit) before it is sent.

Usage::

    python -m edgecoder.litsearch citations 2306.11695 --limit 20
    python -m edgecoder.litsearch references 2401.04088 --source both
    python -m edgecoder.litsearch search "mixture of experts expert pruning" --limit 10
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from edgecoder.mcp_client import OutboundBlocked, check_outbound, load_denylist

USER_AGENT = "edgecoder-litsearch/0.1"
OPENALEX = "https://api.openalex.org"
S2 = "https://api.semanticscholar.org/graph/v1"
TIMEOUT = 30.0
MAX_RETRIES = 4
# Minimum spacing between requests to one host (seconds). OpenAlex documents 10 req/s keyless;
# Semantic Scholar's keyless pool is shared, so stay well below one request per second.
MIN_INTERVAL = {"api.openalex.org": 0.2, "api.semanticscholar.org": 1.1}
OA_FIELDS = "id,display_name,publication_year,ids,doi,cited_by_count"
S2_FIELDS = "title,year,externalIds,venue,citationCount"
OA_MAX_PER_PAGE = 200
OA_OR_BATCH = 50  # ids per ``openalex:A|B|...`` filter
S2_MAX_LIMIT = 1000

_ARXIV_RE = re.compile(r"^(\d{4}\.\d{4,5}|[a-z\-]+(\.[A-Z]{2})?/\d{7})(v\d+)?$")
_last_call: dict[str, float] = {}
_lock = threading.Lock()


class LitSearchError(RuntimeError):
    """A source refused or failed a request (rate limit, budget exhausted, not found)."""


# --------------------------------------------------------------------------- helpers


def normalize_arxiv_id(arxiv_id: str) -> str:
    """``arXiv:2306.11695v2`` / ``https://arxiv.org/abs/2306.11695`` -> ``2306.11695``."""
    s = arxiv_id.strip()
    s = re.sub(r"^(https?://)?(www\.)?(export\.)?arxiv\.org/(abs|pdf)/", "", s, flags=re.I)
    s = re.sub(r"^arxiv:", "", s, flags=re.I).removesuffix(".pdf")
    m = _ARXIV_RE.match(s)
    if not m:
        raise ValueError(f"not an arXiv identifier: {arxiv_id!r}")
    return m.group(1)


def _guard(*strings: str) -> None:
    check_outbound({"q": list(strings)}, load_denylist())


def _throttle(host: str) -> None:
    gap = MIN_INTERVAL.get(host, 1.0)
    with _lock:
        wait = _last_call.get(host, 0.0) + gap - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _last_call[host] = time.monotonic()


def _get_json(url: str) -> Any:
    """GET with per-host spacing, fixed User-Agent and Retry-After-aware backoff on 429/5xx."""
    host = urllib.parse.urlsplit(url).hostname or ""
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    delay = 2.0
    for attempt in range(MAX_RETRIES + 1):
        _throttle(host)
        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read()[:300].decode("utf-8", "replace")
            if e.code in (429, 500, 502, 503, 504) and attempt < MAX_RETRIES:
                retry_after = e.headers.get("Retry-After")
                try:
                    pause = float(retry_after) if retry_after else delay
                except ValueError:
                    pause = delay
                if pause > 120:  # e.g. OpenAlex daily budget spent: do not hang until midnight
                    raise LitSearchError(f"{host}: HTTP {e.code}, retry after {pause:.0f}s: {body}") from e
                time.sleep(pause)
                delay *= 2
                continue
            raise LitSearchError(f"{host}: HTTP {e.code}: {body}") from e
    raise LitSearchError(f"{host}: gave up after {MAX_RETRIES} retries")  # pragma: no cover


def _strip(url: str | None, prefix: str) -> str | None:
    if not url:
        return None
    return url[len(prefix) :] if url.lower().startswith(prefix.lower()) else url


def _record(title, year, arxiv, doi, cited_by, venue, source, source_id) -> dict:
    doi = doi.lower() if doi else None
    if not arxiv and doi and doi.startswith("10.48550/arxiv."):
        arxiv = doi.split("arxiv.", 1)[1]
    return {
        "title": title or "",
        "year": year,
        "arxiv": arxiv,
        "doi": doi,
        "cited_by": cited_by,
        "venue": venue or None,
        "source": source,
        "source_id": source_id,
    }


def parse_openalex_work(w: dict) -> dict:
    ids = w.get("ids") or {}
    arxiv = _strip(ids.get("arxiv"), "https://arxiv.org/abs/")
    doi = _strip(w.get("doi") or ids.get("doi"), "https://doi.org/")
    return _record(
        w.get("display_name") or w.get("title"),
        w.get("publication_year"),
        arxiv,
        doi,
        w.get("cited_by_count"),
        None,
        "openalex",
        _strip(w.get("id"), "https://openalex.org/"),
    )


def parse_openalex_list(payload: dict) -> list[dict]:
    return [parse_openalex_work(w) for w in payload.get("results", [])]


def parse_s2_edges(payload: dict, key: str) -> list[dict]:
    """``key`` is ``citingPaper`` (citations endpoint) or ``citedPaper`` (references)."""
    out = []
    for edge in payload.get("data") or []:
        p = edge.get(key) or {}
        if not p.get("title"):
            continue  # S2 returns stub entries with no metadata for unresolved references
        ext = p.get("externalIds") or {}
        out.append(
            _record(
                p.get("title"),
                p.get("year"),
                ext.get("ArXiv"),
                ext.get("DOI"),
                p.get("citationCount"),
                p.get("venue"),
                "s2",
                p.get("paperId"),
            )
        )
    return out


def _norm_title(t: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()


def dedupe(records: list[dict]) -> list[dict]:
    """Merge records from several sources: same arXiv id, DOI or normalised title = same work.

    The first occurrence wins; later duplicates fill its missing fields and add their source.
    """
    out: list[dict] = []
    index: dict[str, dict] = {}
    for r in records:
        keys = [
            k
            for k in (
                f"arxiv:{r['arxiv']}" if r.get("arxiv") else None,
                f"doi:{r['doi']}" if r.get("doi") else None,
                f"title:{_norm_title(r['title'])}" if r.get("title") else None,
            )
            if k
        ]
        hit = next((index[k] for k in keys if k in index), None)
        if hit is None:
            hit = dict(r)
            out.append(hit)
        else:
            for f, v in r.items():
                if hit.get(f) in (None, "") and v not in (None, ""):
                    hit[f] = v
            if r["source"] not in hit["source"].split("+"):
                hit["source"] += "+" + r["source"]
            if r.get("cited_by") is not None:
                hit["cited_by"] = max(hit.get("cited_by") or 0, r["cited_by"])
        for k in keys:
            index.setdefault(k, hit)
    return out


# --------------------------------------------------------------------------- OpenAlex


def _oa_url(path: str, params: dict | None = None) -> str:
    q = f"?{urllib.parse.urlencode(params, safe=':|,')}" if params else ""
    return f"{OPENALEX}{path}{q}"


def openalex_work(arxiv_id: str) -> dict:
    """Resolve an arXiv id to its OpenAlex work (free singleton lookup via the arXiv DOI)."""
    aid = normalize_arxiv_id(arxiv_id)
    _guard(aid)
    path = "/works/doi:10.48550/arXiv." + aid
    return _get_json(_oa_url(path, {"select": OA_FIELDS + ",referenced_works"}))


def _oa_citations(aid: str, limit: int, sort: str) -> list[dict]:
    wid = _strip(openalex_work(aid)["id"], "https://openalex.org/")
    params = {
        "filter": f"cites:{wid}",
        "per-page": min(limit, OA_MAX_PER_PAGE),
        "select": OA_FIELDS,
        "sort": "cited_by_count:desc" if sort == "cited_by" else "publication_date:desc",
    }
    return parse_openalex_list(_get_json(_oa_url("/works", params)))[:limit]


def _oa_references(aid: str, limit: int) -> list[dict]:
    refs = [_strip(u, "https://openalex.org/") for u in openalex_work(aid).get("referenced_works", [])]
    out: list[dict] = []
    for i in range(0, min(len(refs), limit), OA_OR_BATCH):
        batch = refs[i : min(i + OA_OR_BATCH, limit)]
        params = {"filter": "openalex:" + "|".join(batch), "per-page": len(batch), "select": OA_FIELDS}
        out.extend(parse_openalex_list(_get_json(_oa_url("/works", params))))
    return out


# --------------------------------------------------------------------------- Semantic Scholar


def _s2_edges(aid: str, kind: str, limit: int) -> list[dict]:
    params = urllib.parse.urlencode({"fields": S2_FIELDS, "limit": min(limit, S2_MAX_LIMIT)})
    url = f"{S2}/paper/arXiv:{aid}/{kind}?{params}"
    key = "citingPaper" if kind == "citations" else "citedPaper"
    return parse_s2_edges(_get_json(url), key)[:limit]


# --------------------------------------------------------------------------- public API


def citations(arxiv_id: str, limit: int = 25, source: str = "openalex", sort: str = "cited_by") -> list[dict]:
    """Works citing ``arxiv_id`` (forward citations).

    ``source``: ``openalex`` (default), ``s2`` or ``both`` (merged with :func:`dedupe`).
    ``sort`` (OpenAlex only): ``cited_by`` (most cited first) or ``date`` (newest first).
    Semantic Scholar returns citing papers newest first and cannot sort server-side.
    """
    aid = normalize_arxiv_id(arxiv_id)
    _guard(aid)
    recs: list[dict] = []
    if source in ("openalex", "both"):
        recs += _oa_citations(aid, limit, sort)
    if source in ("s2", "both"):
        recs += _s2_edges(aid, "citations", limit)
    if source not in ("openalex", "s2", "both"):
        raise ValueError(f"unknown source {source!r}")
    return dedupe(recs) if source == "both" else recs


def references(arxiv_id: str, limit: int = 100, source: str = "openalex") -> list[dict]:
    """Works cited by ``arxiv_id`` (backward references)."""
    aid = normalize_arxiv_id(arxiv_id)
    _guard(aid)
    recs: list[dict] = []
    if source in ("openalex", "both"):
        recs += _oa_references(aid, limit)
    if source in ("s2", "both"):
        recs += _s2_edges(aid, "references", limit)
    if source not in ("openalex", "s2", "both"):
        raise ValueError(f"unknown source {source!r}")
    return dedupe(recs) if source == "both" else recs


def search(query: str, limit: int = 10) -> list[dict]:
    """OpenAlex full-text work search (title, abstract, full text). Costs $0.001 per call."""
    _guard(query)
    params = {"search": query, "per-page": min(limit, OA_MAX_PER_PAGE), "select": OA_FIELDS}
    return parse_openalex_list(_get_json(_oa_url("/works", params)))[:limit]


# --------------------------------------------------------------------------- CLI


def format_record(r: dict) -> str:
    ident = (
        f"arXiv:{r['arxiv']}" if r.get("arxiv") else (f"doi:{r['doi']}" if r.get("doi") else r["source_id"])
    )
    cites = "-" if r.get("cited_by") is None else r["cited_by"]
    return f"{r.get('year') or '----'}\t{cites}\t{ident}\t{r['title']}\t[{r['source']}]"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--json", action="store_true", help="print JSON instead of TSV")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("citations", "references"):
        p = sub.add_parser(name, parents=[common], help=f"{name} of an arXiv paper")
        p.add_argument("arxiv_id")
        p.add_argument("--limit", type=int, default=25 if name == "citations" else 100)
        p.add_argument("--source", choices=("openalex", "s2", "both"), default="openalex")
        if name == "citations":
            p.add_argument("--sort", choices=("cited_by", "date"), default="cited_by")
    s = sub.add_parser("search", parents=[common], help="OpenAlex work search")
    s.add_argument("query")
    s.add_argument("--limit", type=int, default=10)
    a = ap.parse_args(argv)

    try:
        if a.cmd == "citations":
            recs = citations(a.arxiv_id, a.limit, a.source, a.sort)
        elif a.cmd == "references":
            recs = references(a.arxiv_id, a.limit, a.source)
        else:
            recs = search(a.query, a.limit)
    except OutboundBlocked as e:
        print(f"BLOCKED: {e}", file=sys.stderr)
        return 2
    except (LitSearchError, ValueError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    if a.json:
        print(json.dumps(recs, indent=1, ensure_ascii=False))
    else:
        for r in recs:
            print(format_record(r))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
