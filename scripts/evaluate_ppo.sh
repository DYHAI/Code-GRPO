#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
checkpoint="${1:-runs/ppo-montezuma/best.pt}"
shift || true
uv run python -m cha.evaluate --checkpoint "$checkpoint" "$@"
