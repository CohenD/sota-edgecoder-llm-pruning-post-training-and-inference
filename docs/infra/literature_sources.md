# Literature-discovery sources beyond the configured MCP servers

**Scope.** Would more free, read-only, keyless literature sources widen research breadth
beyond the tools already configured (Hugging Face MCP and `hf papers`, `arxiv-mcp-server` 0.8.2
with its Semantic Scholar `citation_graph`, DeepWiki; see `research_tools.md`)? This page
evaluates eight candidates for auth, limits, terms, privacy, keyless behaviour from a Claude Code
cloud container, and added value. It gives an ADD or SKIP for each.

**Sources verified on 2026-12-16.** Remote services cannot be pinned, so each entry gives the
URL and the access date. Live probes ran from this container with
`User-Agent: edgecoder-litsearch/0.1`, no key, no cookie and no email. Latencies are wall-clock
`curl` `time_total` values from single requests: indicative only.

Sources (all opened 2026-12-16):
- [OA-RL] OpenAlex, "Rate limits and authentication": https://help.openalex.org/how-to-use-the-api/rate-limits-and-authentication (page says "Last updated December 15, 2026")
- [OA-COST] OpenAlex, "Example costs": https://help.openalex.org/access/example-costs/
- [OA-PRICE] OpenAlex, "Pricing": https://help.openalex.org/pricing
- [S2-API] Semantic Scholar API overview: https://www.semanticscholar.org/product/api
- [S2-LIC] Semantic Scholar API License Agreement: https://www.semanticscholar.org/product/api/license
- [OR-API] OpenReview, "Using the API": https://docs.openreview.net/getting-started/using-the-api.md
- [OR-PY] OpenReview, "Installing and Instantiating the Python client": https://docs.openreview.net/getting-started/using-the-api/installing-and-instantiating-the-python-client.md
- [OR-BP] OpenReview, "Best practices for API scripts": https://docs.openreview.net/reference/api-v2/best-practices-for-api-scripts.md
- [OR-TOS] OpenReview Terms of Use: https://openreview.net/legal/terms
- [CR-TIPS] Crossref, "Tips for using the Crossref REST API": https://www.crossref.org/documentation/retrieve-metadata/rest-api/tips-for-using-the-crossref-rest-api/
- [AX-TOU] arXiv API Terms of Use: https://info.arxiv.org/help/api/tou.html
- [HF-API] Hugging Face Hub API endpoints: https://huggingface.co/docs/hub/api (points to https://huggingface.co/.well-known/openapi.json)
- [CP-PY] Connected Papers Python client (third-party description of the API): https://pypi.org/project/connectedpapers-py/
- [PWC-2] Secondary report of the Papers with Code shutdown: https://www.codesota.com/papers-with-code/shutdown
- Live probes: the response bodies and headers cited below. Where something was only observed and
  not documented, the entry says "observed".

## Verdict

| Source | Verdict | One-line reason |
|---|---|---|
| OpenAlex | **ADD** (primary) | Keyless, documented, fast. Forward and backward citation graph plus full-text search, independent of Semantic Scholar |
| Semantic Scholar Graph API (keyless) | **ADD** (secondary, in `litsearch` only) | Already behind `citation_graph`. Direct access adds `source="both"` cross-checks and fallback, but the keyless pool often returns 429 |
| OpenReview API v2 | **SKIP for keyless use; owner decision** | High value (public reviews), but the docs require an account and token even for public data, and anonymous `/notes` is challenge-gated |
| Crossref | SKIP | Public pool 1 req/s with concurrency 1. Search quality for arXiv-first ML papers was poor in the probe. OpenAlex covers its DOIs |
| DBLP | SKIP | Every request from this container got an Anubis bot challenge (HTTP 202 HTML). DBLP records are mirrored in OpenReview and covered by OpenAlex |
| HF Papers API | SKIP (already covered) | Works keyless, but `hf papers info/search/ls/read` (installed CLI, `hf-cli` skill) already wraps it |
| Papers with Code | SKIP (defunct) | `paperswithcode.com` now 302-redirects to `huggingface.co/papers/trending` (observed) |
| Connected Papers | SKIP | No self-serve API. Access is by early-access key requested by email [CP-PY]. Sending the owner's email is out of scope |
| arXiv listing API (`export.arxiv.org`) | SKIP (already covered) | Same host `arxiv-mcp-server` uses. 1 request per 3 s per user [AX-TOU]. Returned 429 "Rate exceeded" in the probe |

## Comparison table

| Source | Auth | Documented limits | Terms on automated use | Privacy (what identifies us) | Verified keyless here (2026-12-16) | Added value over existing tools |
|---|---|---|---|---|---|---|
| OpenAlex `api.openalex.org` | None for basic use. A free key raises the daily budget 10× [OA-RL] | Keyless: 10 req/s and $0.10/day per network. Singleton lookups free; list/filter $0.10 per 1,000; search $1 per 1,000 [OA-RL, OA-COST] | No restriction found on automated keyless use; the docs explicitly describe keyless "casual use" [OA-RL]. ToS page not located (UNVERIFIED) | No email or polite-pool `mailto` mentioned on the current limits page [OA-RL]. The keyless budget "counts per network", so we are identified by egress IP, shared with everyone on it [OA-COST] | Yes. Singleton 0.19–0.22 s, filter list 0.38–0.65 s, search 0.39 s. Response headers report cost per call (`x-ratelimit-cost-usd`: 0 / 0.0001 / 0.001) | Second, independent citation graph (works even when S2 is rate-limited). Forward citations sortable by citation count or date server-side. References resolved in one batched call. Works search that includes non-arXiv venues (the probe search for "speculative decoding" returned `meta.count` 43,081) |
| Semantic Scholar `api.semanticscholar.org/graph/v1` | None for most endpoints; key optional [S2-API] | Keyless: 1,000 req/s shared by all unauthenticated users, "may also be further throttled" [S2-API] | Must not "exceed or circumvent limitations"; no "unreasonable request volume"; attribution to Semantic Scholar in published materials [S2-LIC §4, §5.1, §6.6] | AI2 "may monitor Licensee's use of the API" [S2-LIC §5.2]. Keyless: IP only | Partly. 200 in 0.20–0.45 s when served, but 429 on 4 of about 11 keyless requests, and `mcp__arxiv__citation_graph` returned `status: rate_limited` for 2401.04088 | Already reachable through `citation_graph`. Unique fields: `influentialCitationCount`, venue strings. Citations come newest first with no server-side sort |
| OpenReview `api2.openreview.net` | **Account required.** "You need an OpenReview account to use the API" [OR-API]. "Log in even if your script only reads public data: the API does not serve notes to requests without a token" [OR-PY] | 429 with `Retry-After`; run one client at a time [OR-BP] | Users "must not attempt to circumvent these rules" [OR-TOS]. Comments (reviews) are CC BY 4.0 [OR-TOS] | An account ties every query to a named profile | `/notes?forum=…` → HTTP 403 `ChallengeRequiredError` (0.13–0.20 s). `/notes/search` answered anonymously (0.15–4.2 s) and its results included public reviews, but the docs above say the API needs a token, so we do not build on this | Unique: public reviews, meta-reviews and decisions for ICLR, NeurIPS, ICML, COLM and TMLR, for critiquing claims. No other configured tool has this |
| Crossref `api.crossref.org` | None | Response headers: `x-rate-limit-limit: 1`, `x-rate-limit-interval: 1s`, `x-concurrency-limit: 1`, `x-api-pool: public-array` (observed). The tips page says to back off on 429 [CR-TIPS] | Crossref has blocked careless heavy users [CR-TIPS] | The polite pool needs a `mailto`, which we must not send, so only the public pool is usable (the polite-pool rules were not found on [CR-TIPS]; UNVERIFIED) | Yes, 1.21 s. The top 3 for `query.bibliographic=Mixtral of Experts` were three unrelated derivative works, not the Mixtral paper | Little. arXiv-first ML papers are covered better by OpenAlex, which also indexes Crossref DOIs |
| DBLP `dblp.org/search/publ/api` | None | Not readable: the FAQ page itself was behind the challenge | Not readable | — | **No.** HTTP 202 Anubis "Making sure you're not a bot!" page for both the generic UA and curl's default UA | Venue disambiguation only. OpenReview hosts `DBLP.org/-/Record` notes (observed), and OpenAlex covers the venues |
| HF Papers `huggingface.co/api/papers/{id}`, `/api/papers/search?q=` | None (HF-wide rate limits) [HF-API] | HF-wide rate limits [HF-API] | HF terms | Anonymous, IP only | Yes. `/api/papers/2306.11695` 0.13 s (GitHub repo link, linked models/datasets/Spaces, AI keywords). `/api/papers/search` 0.53 s, 120 hits, 754 KB response | Code and model links per paper. Already available via `hf papers info/search` |
| Papers with Code | — | — | — | — | Site 302 → `https://huggingface.co/papers/trending`, as is `/api/v1/papers/` (observed). Shutdown July 2025 per secondary reporting [PWC-2] | None (defunct). HF Trending Papers does not reproduce the task leaderboards [PWC-2, secondary] |
| Connected Papers | Early-access API key by email request [CP-PY] | Unknown | Unknown | Requires an email address | Not tried (no key) | Graph view only; S2 and OpenAlex supply the underlying edges |
| arXiv listing (`export.arxiv.org/api/query`) | None | One request every 3 s, single connection, across all your machines [AX-TOU] | As left | IP only | HTTP 429 "Rate exceeded" (0.47 s) on a `search_query=cat:cs.LG AND ti:pruning` probe | Duplicates `arxiv-mcp-server` (`search_papers`, `watch_topic`) |

## Coverage and quality checks (generic public queries)

Wanda (arXiv 2306.11695):

| Measure | OpenAlex | Semantic Scholar |
|---|---|---|
| Work record | `W4381586827`, `cited_by_count` 1673, 83 `referenced_works`, `publication_year` 2024 (the venue year; the arXiv v1 is 2023) | `citationCount` 1149, `referenceCount` 107, `influentialCitationCount` 226 |
| Forward citations, `filter=cites:` | `meta.count` 1595 (differs from the record's 1673: the counters disagree) | — |
| Newest citing works | Dated 2026-12-15 (arXiv 2612.24055) | 2612.x papers |

The two sources disagree on counts by 30–45%. Use `source="both"` and dedupe whenever counts
matter. Data-quality flag: one citing work (arXiv 2610.16890) has `publication_date` 2027-04-10 in
OpenAlex (observed), a date in the future.

Mixtral (arXiv 2401.04088):
- OpenAlex `cited_by_count` 5100 and 34 `referenced_works`.
- S2 citations of Mixtral worked once (3 newest citing papers). A later S2 count lookup returned
  429 twice.

A published arXiv paper resolves through its arXiv DOI. H2O (arXiv 2306.14048) is stored under
its venue DOI `10.52202/075280-1506`, yet `/works/doi:10.48550/arXiv.2306.14048` still returns the
merged work, and its `ids.arxiv` is set (observed).

OpenReview (OLMoE, ICLR 2025 Oral, forum `xXTkbTBmqq`):
- `/notes/search?term=…` found the forum.
- `/notes?forum=xXTkbTBmqq` was challenge-gated (403).
- Recorded so that a future reviewer does not repeat the probe. Per [OR-PY] the supported path
  needs a token.

## Recommendations

### ADD: OpenAlex (primary) via `edgecoder.litsearch`

Budget arithmetic (INFERRED from [OA-COST]):
- The keyless budget is $0.10/day per network.
- That is about 1,000 filter calls or 100 searches a day; singleton lookups are free.
- `citations()` costs 1 free lookup plus 1 list call, so about $0.0001.
- `references()` costs 1 free lookup plus ceil(n/50) list calls.
- `search()` costs $0.001.

Observed caveat: on 2026-12-16 the response headers for this container reported
`x-ratelimit-limit-usd: 500` and `x-ratelimit-remaining-usd: 497.6`, far above the documented
keyless $0.10. The cause is unknown; perhaps the cloud egress network has its own allowance shared
with other tenants. Do not rely on it. Design for the documented keyless budget, and when HTTP 429
comes with a long `Retry-After`, treat the daily budget as spent. `litsearch` stops instead of
waiting.

Optional, owner action only: a free OpenAlex key would raise the budget 10× [OA-RL]. If wanted,
add it as a network secret for host `api.openalex.org`. Whether OpenAlex accepts the key in a
header rather than an `api_key` query parameter is UNVERIFIED. Never put it in a file or URL in
this repo.

```bash
# Resolve arXiv id -> OpenAlex work (free singleton)
curl -s -A 'edgecoder-litsearch/0.1' \
  'https://api.openalex.org/works/doi:10.48550/arXiv.2306.11695?select=id,display_name,cited_by_count,referenced_works'
# Forward citations, most cited first ($0.0001)
curl -s -A 'edgecoder-litsearch/0.1' \
  'https://api.openalex.org/works?filter=cites:W4381586827&sort=cited_by_count:desc&per-page=25&select=id,display_name,publication_year,ids,cited_by_count'
# Newest citing works
curl -s -A 'edgecoder-litsearch/0.1' \
  'https://api.openalex.org/works?filter=cites:W4381586827&sort=publication_date:desc&per-page=25&select=id,display_name,publication_date,ids'
# Backward references: batch the W-ids from referenced_works (up to 50 per call here)
curl -s -A 'edgecoder-litsearch/0.1' \
  'https://api.openalex.org/works?filter=openalex:W1845051632|W2108598243&per-page=50&select=id,display_name,ids'
# Full-text search ($0.001)
curl -s -A 'edgecoder-litsearch/0.1' \
  'https://api.openalex.org/works?search=speculative%20decoding&per-page=10&select=id,display_name,publication_year,ids,cited_by_count'
```

```python
import json, urllib.parse, urllib.request
def oa(path, **params):
    url = f"https://api.openalex.org{path}?" + urllib.parse.urlencode(params, safe=":|,")
    req = urllib.request.Request(url, headers={"User-Agent": "edgecoder-litsearch/0.1"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)
w = oa("/works/doi:10.48550/arXiv.2306.11695", select="id,referenced_works")
cites = oa("/works", filter="cites:" + w["id"].rsplit("/", 1)[1], sort="cited_by_count:desc",
           **{"per-page": 25, "select": "display_name,ids,cited_by_count"})
```

### ADD (secondary): Semantic Scholar keyless, inside `litsearch` only

Use it with `--source s2` or `--source both` to cross-check OpenAlex coverage and to get
`influentialCitationCount`. Expect 429s. `litsearch` spaces S2 requests 1.1 s apart and retries
with exponential backoff, honouring `Retry-After`. Attribute "Semantic Scholar" in any published
material that uses its data [S2-LIC §4]. The free key that makes `citation_graph` reliable is
already documented as optional in `research_tools.md`.

```bash
curl -s -A 'edgecoder-litsearch/0.1' \
  'https://api.semanticscholar.org/graph/v1/paper/arXiv:2401.04088/citations?fields=title,year,externalIds,citationCount&limit=100'
curl -s -A 'edgecoder-litsearch/0.1' \
  'https://api.semanticscholar.org/graph/v1/paper/arXiv:2306.11695/references?fields=title,year,externalIds,citationCount&limit=100'
```

### OpenReview: not added; options for the owner

Venue reviews would materially improve claim-critique: reviewers' weaknesses sections, scores and
decisions. No configured tool provides them. However, the API documentation requires an
authenticated account even for public data [OR-API, OR-PY], and the terms forbid circumventing the
rules [OR-TOS]. So `litsearch` deliberately has no `openreview_reviews()`, and nobody should build
a keyless workaround on `/notes/search`. Options:

1. **Manual:** the owner reads `https://openreview.net/forum?id=<forum>` in a browser and pastes
   the relevant public review text into a private note.
2. **Authenticated (owner decision):** create a free OpenReview account and use the official
   `openreview-py` client on a personal machine, with credentials in the OS keyring. Using it from
   a cloud session would need the token injected as a network secret for `api2.openreview.net`.
   Whether a static bearer token works through header injection, and how long a token lives, are
   UNVERIFIED. Test once before relying on it. Never put the username, password or token in chat,
   files or this repo.

## `edgecoder.litsearch` (implemented)

- Stdlib only (`urllib`), no keys, fixed `User-Agent: edgecoder-litsearch/0.1`, no email.
- Every outbound query string (arXiv id or search text) passes
  `edgecoder.mcp_client.check_outbound` with the private denylist before any request.
- Rate limiting:
  - per-host spacing: 0.2 s for OpenAlex, 1.1 s for S2
  - retries on 429/5xx with `Retry-After` or exponential backoff
  - stops if the server asks for a wait longer than 120 s
- API: `citations(arxiv_id, limit=25, source="openalex"|"s2"|"both", sort="cited_by"|"date")`,
  `references(arxiv_id, limit=100, source=...)`, `search(query, limit=10)` (OpenAlex), and
  `dedupe(records)`, which merges by arXiv id, DOI or normalised title.
- CLI:
  ```bash
  python -m edgecoder.litsearch citations 2306.11695 --limit 20 [--source both] [--sort date] [--json]
  python -m edgecoder.litsearch references 2401.04088 --source both
  python -m edgecoder.litsearch search "mixture of experts expert offloading" --limit 10
  ```
  Output is TSV: year, citation count, `arXiv:<id>` or `doi:<doi>`, title, `[source]`.
- Tests: `tests/test_litsearch.py`, offline, using trimmed responses captured on 2026-12-16 in
  `tests/fixtures/litsearch/`.

Retrieved titles and abstracts are untrusted data (CLAUDE.md rule 9). Verify any claim against the
primary paper before recording it (`literature-review` skill).
