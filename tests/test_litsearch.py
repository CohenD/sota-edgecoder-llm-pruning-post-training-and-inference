"""Offline tests for edgecoder.litsearch: parse saved API responses, never touch the network."""

import json
from pathlib import Path

import pytest

from edgecoder import litsearch as ls
from edgecoder.mcp_client import OutboundBlocked

FIX = Path(__file__).parent / "fixtures" / "litsearch"


def load(name: str) -> dict:
    return json.loads((FIX / name).read_text())


@pytest.fixture
def fake_http(monkeypatch):
    """Route _get_json to fixtures by URL substring and record every URL requested."""
    routes: dict[str, str] = {}
    seen: list[str] = []

    def fake(url):
        seen.append(url)
        for frag, name in routes.items():
            if frag in url:
                return load(name)
        raise AssertionError(f"unexpected URL {url}")

    monkeypatch.setattr(ls, "_get_json", fake)
    monkeypatch.setattr(ls, "load_denylist", lambda: ["secret method"])
    return routes, seen


def test_normalize_arxiv_id():
    assert ls.normalize_arxiv_id("2306.11695") == "2306.11695"
    assert ls.normalize_arxiv_id("arXiv:2306.11695v3") == "2306.11695"
    assert ls.normalize_arxiv_id("https://arxiv.org/abs/2401.04088v1") == "2401.04088"
    assert ls.normalize_arxiv_id("https://arxiv.org/pdf/2401.04088.pdf") == "2401.04088"
    assert ls.normalize_arxiv_id("hep-th/9901001") == "hep-th/9901001"
    with pytest.raises(ValueError):
        ls.normalize_arxiv_id("2306.11695&per-page=200")


def test_parse_openalex_work():
    r = ls.parse_openalex_work(load("openalex_work_2306.11695.json"))
    assert r["arxiv"] == "2306.11695"
    assert r["doi"] == "10.48550/arxiv.2306.11695"
    assert r["source_id"] == "W4381586827"
    assert r["title"].startswith("A Simple and Effective Pruning")
    assert isinstance(r["cited_by"], int)


def test_parse_openalex_doi_only_derives_arxiv():
    r = ls.parse_openalex_work(
        {
            "id": "https://openalex.org/W1",
            "display_name": "x",
            "doi": "https://doi.org/10.48550/arXiv.2401.04088",
            "ids": {},
        }
    )
    assert r["arxiv"] == "2401.04088"


def test_parse_s2_edges():
    cits = ls.parse_s2_edges(load("s2_citations_2401.04088.json"), "citingPaper")
    refs = ls.parse_s2_edges(load("s2_references_2306.11695.json"), "citedPaper")
    assert len(cits) == 3 and all(c["source"] == "s2" and c["arxiv"] for c in cits)
    assert refs[0]["doi"] == "10.48550/arxiv.2310.17157" and refs[0]["arxiv"] == "2310.17157"
    assert ls.parse_s2_edges({"data": [{"citedPaper": {"paperId": None, "title": None}}]}, "citedPaper") == []


def test_citations_openalex(fake_http):
    routes, seen = fake_http
    routes["/works/doi:10.48550/arXiv.2306.11695"] = "openalex_work_2306.11695.json"
    routes["filter=cites:W4381586827"] = "openalex_cites_2306.11695.json"
    recs = ls.citations("arXiv:2306.11695v2", limit=2)
    assert len(recs) == 2
    assert recs[0]["cited_by"] >= recs[1]["cited_by"]
    assert "sort=cited_by_count:desc" in seen[1] and "per-page=2" in seen[1]


def test_references_openalex_batches_ids(fake_http):
    routes, seen = fake_http
    routes["/works/doi:"] = "openalex_work_2306.11695.json"
    routes["filter=openalex:"] = "openalex_cites_2306.11695.json"  # any list payload will do
    ls.references("2306.11695")
    assert "filter=openalex:W1845051632|W2108598243|W2119144962" in seen[1]


def test_search_and_guard(fake_http):
    routes, seen = fake_http
    routes["search="] = "openalex_search.json"
    recs = ls.search("speculative decoding", limit=3)
    assert len(recs) == 3 and recs[0]["arxiv"]
    assert "search=speculative+decoding" in seen[0]
    n = len(seen)
    with pytest.raises(OutboundBlocked):
        ls.search("does the Secret Method beat Wanda")
    with pytest.raises(OutboundBlocked):
        ls.search("x" * 600)
    assert len(seen) == n  # nothing was sent


def test_dedupe_merges_sources():
    a = ls._record("Mixtral of Experts", 2024, "2401.04088", None, 10, None, "openalex", "W1")
    b = ls._record("Mixtral of Experts.", 2024, None, "10.48550/arXiv.2401.04088", 12, "arXiv", "s2", "p1")
    c = ls._record("Other paper", 2023, None, None, None, None, "s2", "p2")
    out = ls.dedupe([a, b, c])
    assert len(out) == 2
    assert out[0]["source"] == "openalex+s2" and out[0]["cited_by"] == 12 and out[0]["venue"] == "arXiv"


def test_user_agent_is_generic():
    assert ls.USER_AGENT == "edgecoder-litsearch/0.1"
    assert "@" not in ls.USER_AGENT


def test_cli_tsv(fake_http, capsys):
    routes, _ = fake_http
    routes["search="] = "openalex_search.json"
    assert ls.main(["search", "speculative decoding", "--limit", "2"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 2 and lines[0].split("\t")[2].startswith("arXiv:")
    assert ls.main(["search", "secret method", "--json"]) == 2
