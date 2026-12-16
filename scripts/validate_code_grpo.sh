#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
uv sync --extra grpo
uv run python -m cha.train_code_grpo \
  --config configs/grpo_qwen25_1_5b_mps.json \
  --validate-only
