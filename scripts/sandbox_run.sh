#!/bin/bash
# Run untrusted or generated code (benchmark solutions, downloaded scripts, model output) with:
#   * no network: a fresh network namespace with only loopback (unshare -n);
#   * no private research: tmpfs mounted over ./private, ~/.config/gh, ~/.cache/huggingface and
#     ~/.ssh inside a private mount namespace (unshare -m), so the host view is unchanged;
#   * no credentials: a scrubbed environment (env -i) with a throwaway HOME.
# Usage: scripts/sandbox_run.sh [--workdir DIR] -- CMD [ARGS...]
# Needs root or unprivileged user namespaces (falls back to --map-root-user). Fails closed:
# if the namespaces cannot be created, the command is NOT run.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORKDIR="$PWD"
if [ "${1:-}" = "--workdir" ]; then WORKDIR="$(cd "$2" && pwd)"; shift 2; fi
[ "${1:-}" = "--" ] && shift
[ $# -gt 0 ] || { echo "usage: $0 [--workdir DIR] -- CMD..." >&2; exit 64; }
SANDBOX_HOME="$(mktemp -d)"
trap 'rm -rf "$SANDBOX_HOME"' EXIT
MAP=""
[ "$(id -u)" = 0 ] || MAP="--map-root-user"
# shellcheck disable=SC2016
env ROOT_DIR="$ROOT" WORKDIR_IN="$WORKDIR" HOME_IN="$SANDBOX_HOME" \
  PATH_IN="/usr/local/bin:/usr/bin:/bin:$ROOT/.venv/bin" \
  unshare -n -m $MAP -- /bin/bash -c '
  set -euo pipefail
  mount --make-rprivate / 2>/dev/null || true
  for d in "$ROOT_DIR/private" /root/.config/gh /root/.cache/huggingface /root/.ssh /root/.ccr; do
    [ -d "$d" ] && mount -t tmpfs -o size=1m,mode=000 tmpfs "$d"
  done
  ip link set lo up 2>/dev/null || true
  cd "$WORKDIR_IN"
  exec env -i PATH="$PATH_IN" HOME="$HOME_IN" LANG=C.UTF-8 PYTHONDONTWRITEBYTECODE=1 \
      HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 DO_NOT_TRACK=1 "$@"
' sandbox "$@"
