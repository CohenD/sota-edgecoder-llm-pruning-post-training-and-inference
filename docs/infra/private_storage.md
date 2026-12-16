# Durable private research storage

Cloud containers are ephemeral and the public repository must never hold unpublished research
(ADR-0002). Private state therefore lives in a **separate private GitHub repository**, checked
out at `./private` (ignored by the public repo as `/private` and `/private/`), with its own git
history.

## Owner setup (once)
1. On GitHub, create an **empty private** repository `CohenD/sota-edgecoder-private` (no README).
   A different name works if you set `EDGECODER_PRIVATE_REPO=owner/name` as an environment
   variable.
2. Give the Claude GitHub App access to it: github.com → Settings → Applications → Installed
   GitHub Apps → Claude → Repository access → add `sota-edgecoder-private`. If the repo is
   still not visible, reconnect GitHub in claude.ai (Settings → Connectors → GitHub).
3. In claude.ai Code, open the "pruner" environment → Repositories → add
   `CohenD/sota-edgecoder-private`, so that every new session has access without asking again.

No token, key or password is involved: git and `gh` use the session's platform credentials.

## How sync works
- **Session start** (`.claude/hooks/session-start.sh` → `private_sync.py ensure`): sets the
  public repo's `core.hooksPath` to `.githooks`, then clones, bootstraps or pulls `private/`.
  If the repo is not reachable it prints a warning, and work stays local-only.
- **Milestones**: `python3 scripts/private_sync.py push -m "E001c results"`.
- **End of every turn and session end** (Stop / SessionEnd hooks → `autosave`): commit and push
  if anything changed. It never blocks the session; a failure is printed.
- Before any transfer: confirm `"private": true` via the GitHub API, check the remote is not
  the public repo, check the public repo tracks nothing under `private/`, and scan for weights,
  files > 20 MiB and credential-like strings. After a push: `VERIFIED` only if `ls-remote`
  equals local HEAD.
- The script never deletes anything. Delete a local copy only after a `VERIFIED` push.

## What does not go in either repository
Credentials of any kind, model weights, datasets, activation dumps and `runs/` outputs. Large
artifacts stay outside git (local disk, or an owner-approved bucket later). Record their path,
checksum and revision in `private/`.
