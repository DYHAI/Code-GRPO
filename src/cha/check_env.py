"""Verify the Atari ROM, observation shape, action space, and stepping."""

from __future__ import annotations

from cha.config import TrainConfig
from cha.env import make_env


def main() -> None:
    config = TrainConfig.from_json("configs/default.json")
    env = make_env(config, seed=config.seed)
    observation, info = env.reset(seed=config.seed)
    print(f"env_id={config.env_id}")
    print(f"observation_shape={observation.shape} dtype={observation.dtype}")
    print(f"action_space={env.action_space}")
    for _ in range(20):
        action = int(env.action_space.sample())
        observation, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            observation, info = env.reset()
    print(f"smoke_steps=20 game_score={float(info.get('game_score', 0.0)):.1f}")
    print("Montezuma environment is ready.")
    env.close()


if __name__ == "__main__":
    main()
