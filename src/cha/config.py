"""Training and environment configuration."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any


@dataclass
class TrainConfig:
    env_id: str = "ALE/MontezumaRevenge-v5"
    seed: int = 0
    device: str = "cpu"

    total_agent_steps: int = 100_000
    rollout_steps: int = 256
    ppo_epochs: int = 4
    minibatch_size: int = 64
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    learning_rate: float = 2.5e-4
    max_grad_norm: float = 0.5

    frame_stack: int = 4
    screen_size: int = 84
    frame_skip: int = 4
    sticky_action_prob: float = 0.25
    terminal_on_life_loss: bool = True
    clip_reward: bool = True
    noop_max: int = 30
    max_episode_steps: int = 27_000

    hidden_dim: int = 256
    checkpoint_dir: str = "runs/ppo-montezuma"
    log_every: int = 10_000
    save_every: int = 25_000
    resume: str | None = None

    @classmethod
    def from_json(cls, path: str | Path, overrides: dict[str, Any] | None = None) -> TrainConfig:
        raw = json.loads(Path(path).read_text())
        if not isinstance(raw, dict):
            raise ValueError("Config file must contain a JSON object")
        merged = dict(raw)
        if overrides:
            merged.update({key: value for key, value in overrides.items() if value is not None})
        valid = {field.name for field in fields(cls)}
        unknown = sorted(set(merged) - valid)
        if unknown:
            raise ValueError(f"Unknown config fields: {', '.join(unknown)}")
        return cls(**merged)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
