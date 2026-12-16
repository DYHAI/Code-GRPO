"""Evaluate a trained Montezuma agent."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.distributions import Categorical

from cha.config import TrainConfig
from cha.env import make_env
from cha.model import AtariActorCritic


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a Montezuma checkpoint")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--greedy", action="store_true", default=True)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    config = TrainConfig.from_json(args.config)
    device = torch.device(
        "mps"
        if config.device == "auto" and torch.backends.mps.is_available()
        else ("cpu" if config.device == "auto" else config.device)
    )
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    saved_config = checkpoint.get("config") or {}
    action_dim = int(checkpoint.get("action_dim") or saved_config.get("action_dim") or 18)
    model = AtariActorCritic(
        action_dim=action_dim,
        frame_stack=int(saved_config.get("frame_stack", config.frame_stack)),
        hidden_dim=int(saved_config.get("hidden_dim", config.hidden_dim)),
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    env = make_env(config, seed=args.seed)
    scores: list[float] = []
    with torch.no_grad():
        for episode in range(args.episodes):
            observation, _ = env.reset(seed=args.seed + episode)
            done = False
            score = 0.0
            while not done:
                obs_tensor = torch.from_numpy(observation).unsqueeze(0).to(device)
                logits, _ = model(obs_tensor)
                distribution = Categorical(logits=logits)
                action = (
                    int(torch.argmax(logits, dim=-1).item())
                    if args.greedy
                    else int(distribution.sample().item())
                )
                observation, reward, terminated, truncated, info = env.step(action)
                score = float(info.get("game_score", score))
                done = bool(terminated or truncated)
            scores.append(score)
            print(f"episode={episode + 1} score={score:.1f}", flush=True)
    env.close()

    report = {
        "checkpoint": str(Path(args.checkpoint)),
        "episodes": args.episodes,
        "scores": scores,
        "mean": float(np.mean(scores)),
        "median": float(np.median(scores)),
        "min": float(np.min(scores)),
        "max": float(np.max(scores)),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
