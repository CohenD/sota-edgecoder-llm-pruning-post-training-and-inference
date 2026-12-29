# Outbound data threat model

What could carry unpublished research (results, hypotheses, coined method names, drafts,
weights) off the machine, which control covers each path, and what is left uncovered. Audited
2026-12-16. Read with [research_tools.md](research_tools.md),
[private_storage.md](private_storage.md) and ADR-0002.

## Assets
- `private/`: notes, results, plans, reviews, denylist (a separate private git repository).
- `runs/`: raw outputs (gitignored, local only).
- Unpublished weights (none yet; they will never go in git).
- Credentials: session GitHub token, proxy CA. These belong to the platform and are never
  written by this project.

## Principle
Keyword and length filters are **tripwires for mistakes**, not confidentiality controls. A
program that is determined to exfiltrate can encode, split or paraphrase any text. The real
controls are structural:
1. **Separation.** Private material lives in a different repository with its own history.
2. **Isolation.** Untrusted code runs with no network and no view of `private/`.
3. **Least privilege.** Only the sanctioned sync tool moves private data, and only after it
   confirms the destination is private.

## Paths and controls

| # | Path | Control | Strength | Residual risk |
|---|---|---|---|---|
| 1 | MCP tool arguments (HF, arXiv, DeepWiki) | `mcp_outbound_guard.py` PreToolUse: denylist + 500-char limit; first-party platform servers exempt | tripwire | paraphrased ideas pass |
| 2 | WebSearch query, WebFetch URL | same hook | tripwire | as above |
| 3 | Bash: curl/wget/gh/ssh/scp/rsync/nc/cloud CLIs, `python -c` with urllib/requests/socket, `/dev/tcp` | `bash_outbound_guard.py` PreToolUse: blocks a network command that names `private/` (word-level text check over the whole line, including `sh -c`/`eval` strings and inline code, plus a path check that expands `~`/`$VAR`, follows symlinks and globs; only literal commit/PR message text is skipped) or uploads a file from it, or runs from inside `private/`; no exemption for the sync script, blocks a denylist term in the command **or in uploaded files** (`@file`, `--input`, `-T`), blocks publish commands (hf upload, gist, release, public repo create), pipe-to-shell, and push to explicit URLs | tripwire | a script file that reads `private/` and posts it is not visible in the command line; names built at run time (`$'\x70rivate'`, `${X:-private}`, Python string concatenation) and copies made by an earlier command are not resolved |
| 4 | Project CLIs (`edgecoder-mcp`, `edgecoder.litsearch`) | both route every query through `mcp_client.check_outbound` | tripwire | none beyond #1 |
| 5 | git: public repo commit/push | `.gitignore` `/private`, `.githooks/pre-commit` (blocks private paths and gitlinks, large artifact types, files > 5 MiB, credential patterns; warns on denylist terms), `.githooks/pre-push` (re-checks the pushed range), CI job "Public/private separation", Bash guard blocks `git add` of private paths | **structural** | the hooks are local config; CI catches what reaches GitHub, but by then the content is already public |
| 6 | git: private repo | `scripts/private_sync.py` confirms `"private": true` via the GitHub API before every transfer, checks the remote is not the public one, scans for weights and credentials, and verifies `ls-remote == HEAD` after the push | **structural** | someone could make the repo public in GitHub settings later; the check re-runs on every sync and refuses |
| 7 | Untrusted or generated code (benchmarks, downloaded scripts, model output) | `scripts/sandbox_run.sh`: `unshare -n` (loopback only), tmpfs over `private/`, `~/.config/gh`, `~/.cache/huggingface`, `~/.ssh`, `/root/.ccr`, `env -i` scrub | **structural** | the kernel and namespaces are the boundary; the sandbox does not hide the rest of the repo |
| 8 | Subagents | project hooks apply to subagent tool calls; agents inherit CLAUDE.md rules 2 and 9 | same as #1–#3 | same |
| 9 | Python dependencies (telemetry, update checks) | `HF_HUB_DISABLE_TELEMETRY=1`, `DO_NOT_TRACK=1` (in `.claude/settings.json` `env`, pending approval); no wandb, mlflow, sentry, posthog or gradio installed (checked 2026-12-16) | partial | a compromised dependency has full network access in the main session (see #10) |
| 10 | Network-capable dependencies and any process in the main session | **environment network policy** | **none today**: the "pruner" environment is `unrestricted` | the largest residual risk. See the recommendation below |
| 11 | Session transcripts | platform (claude.ai); outside this project's control | — | content you type is stored by the platform under its terms |

## Recommendations (owner decisions)
1. **Restrict the environment's network** (strongest control for #3, #9 and #10). Switch
   "pruner" to *limited* with package registries allowed plus an explicit host list:
   `huggingface.co`, `cdn-lfs.huggingface.co`, `cas-bridge.xethub.hf.co`, `export.arxiv.org`,
   `arxiv.org`, `mcp.deepwiki.com`, `download.pytorch.org`, `api.openalex.org`,
   `api.semanticscholar.org`, `api2.openreview.net`. GitHub is reached through the platform
   proxy. Trade-off: ad-hoc curl to new documentation hosts will be refused until each host is
   added (WebFetch still works). This needs the owner's approval in the environment settings.
   I have not proposed it automatically.
2. Run every benchmark solution and every downloaded script through `scripts/sandbox_run.sh`
   (benchmark-run and data-curation skills).
3. Treat the denylist as a **naming** tripwire. Several denylisted terms already appear in
   public configs and code from session 1 (for example experiment config names). They are public
   now. Choose neutral names for future unpublished methods in public code (e.g. `policy_b`),
   and keep the descriptive name in `private/`.

## Tests
`tests/test_guards.py` covers blocked and allowed Bash commands, denylist hits in uploaded
files, the private-sync scan, and the pre-commit hook in a throwaway repository.
`tests/test_mcp_client.py` covers `check_outbound`.
