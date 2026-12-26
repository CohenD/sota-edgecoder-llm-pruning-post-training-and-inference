#!/bin/bash
# SessionStart: install the public repo's git guards and sync private research state.
# Dependencies are installed by the cloud environment's setup script, not here.
set -uo pipefail
cd "${CLAUDE_PROJECT_DIR:-.}" || exit 0
git config core.hooksPath .githooks
if [ "${CLAUDE_CODE_REMOTE:-}" = "true" ] || [ -d private/.git ]; then
  timeout 120 python3 -I scripts/private_sync.py ensure || true
fi
exit 0
