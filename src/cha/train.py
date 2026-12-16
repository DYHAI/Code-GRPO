"""CLI entrypoint for PPO training."""

from __future__ import annotations

import argparse

from cha.config import TrainConfig
from cha.ppo import PPOTrainer


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PPO on Montezuma's Revenge")
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--total-agent-steps", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device")
    parser.add_argument("--checkpoint-dir")
    parser.add_argument("--resume")
    args = parser.parse_args()

    config = TrainConfig.from_json(
        args.config,
        {
            "total_agent_steps": args.total_agent_steps,
            "seed": args.seed,
            "device": args.device,
            "checkpoint_dir": args.checkpoint_dir,
            "resume": args.resume,
        },
    )
    PPOTrainer(config).train()


if __name__ == "__main__":
    main()
