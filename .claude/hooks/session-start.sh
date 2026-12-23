#!/usr/bin/env bash
# Claude Code on the web starts from a fresh clone: install the locked toolchain so the agent can
# run `just check` straight away. Local sessions already have a .venv, so this is a no-op there.
set -euo pipefail
[[ "${CLAUDE_CODE_REMOTE:-}" == "true" ]] || exit 0
cd "$CLAUDE_PROJECT_DIR"
uv sync --locked --quiet
