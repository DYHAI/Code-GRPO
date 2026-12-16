#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
config="${1:-configs/grpo_qwen25_1_5b_cuda.json}"
shift || true
uv run --extra grpo python -m cha.train_code_grpo --config "$config" "$@"
