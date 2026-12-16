#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
policy="${1:-runs/code-solver/best_policy.py}"
shift || true
uv run python -m cha.evaluate_code --policy "$policy" "$@"
