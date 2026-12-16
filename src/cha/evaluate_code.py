"""Evaluate a saved Code-as-Solver policy file."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cha.code_solver import evaluate_policy
from cha.config import TrainConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a generated Python policy")
    parser.add_argument("--policy", required=True)
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--seeds", default="100,101,102,103,104")
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--target-score", type=float, default=100.0)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    seeds = [int(value.strip()) for value in args.seeds.split(",") if value.strip()]
    source = Path(args.policy).read_text()
    result = evaluate_policy(
        source,
        TrainConfig.from_json(args.config),
        seeds=seeds,
        max_steps=args.max_steps,
        target_score=args.target_score,
    )
    payload = result.__dict__
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
