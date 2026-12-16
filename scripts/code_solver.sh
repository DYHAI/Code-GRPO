#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
uv run python -m cha.code_solver --config configs/default.json "$@"
