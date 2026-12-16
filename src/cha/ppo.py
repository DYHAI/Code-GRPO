"""A compact PPO baseline for Atari."""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from cha.config import TrainConfig
from cha.env import make_env
from cha.model import AtariActorCritic


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    *,
    next_value: float,
    gamma: float,
    gae_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Generalized advantage estimation for a single-env trajectory."""
    length = len(rewards)
    advantages = np.zeros(length, dtype=np.float32)
    last_advantage = 0.0
    for step in reversed(range(length)):
        next_nonterminal = 1.0 - float(dones[step])
        next_val = next_value if step == length - 1 else float(values[step + 1])
        delta = rewards[step] + gamma * next_val * next_nonterminal - values[step]
        last_advantage = delta + gamma * gae_lambda * next_nonterminal * last_advantage
        advantages[step] = last_advantage
    returns = advantages + values
    return advantages, returns


@dataclass
class UpdateStats:
    policy_loss: float
    value_loss: float
    entropy: float
    approx_kl: float


class PPOTrainer:
    def __init__(self, config: TrainConfig) -> None:
        self.config = config
        set_seed(config.seed)
        self.device = torch.device(
            "mps"
            if config.device == "auto" and torch.backends.mps.is_available()
            else ("cpu" if config.device == "auto" else config.device)
        )
        self.env = make_env(config, seed=config.seed)
        self.model = AtariActorCritic(
            action_dim=int(self.env.action_space.n),
            frame_stack=config.frame_stack,
            hidden_dim=config.hidden_dim,
        ).to(self.device)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=config.learning_rate,
            eps=1e-5,
        )
        self.agent_steps = 0
        self.episodes = 0
        self.best_return = float("-inf")
        self.episode_returns: list[float] = []
        self.checkpoint_dir = Path(config.checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.checkpoint_dir / "metrics.jsonl"

    def _obs_tensor(self, observation: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(observation).unsqueeze(0).to(self.device)

    @torch.no_grad()
    def act(self, observation: np.ndarray) -> tuple[int, float, float]:
        logits, value = self.model(self._obs_tensor(observation))
        distribution = Categorical(logits=logits)
        action = distribution.sample()
        return int(action.item()), float(distribution.log_prob(action).item()), float(value.item())

    def _update(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
        old_log_probs: torch.Tensor,
        advantages: np.ndarray,
        returns: np.ndarray,
    ) -> UpdateStats:
        device_advantages = torch.as_tensor(advantages, dtype=torch.float32)
        device_returns = torch.as_tensor(returns, dtype=torch.float32)
        device_advantages = (device_advantages - device_advantages.mean()) / (
            device_advantages.std(unbiased=False) + 1e-8
        )
        batch_size = observations.shape[0]
        indices = np.arange(batch_size)
        policy_losses: list[float] = []
        value_losses: list[float] = []
        entropies: list[float] = []
        kls: list[float] = []

        for _ in range(self.config.ppo_epochs):
            np.random.shuffle(indices)
            for start in range(0, batch_size, self.config.minibatch_size):
                batch = indices[start : start + self.config.minibatch_size]
                obs = observations[batch].to(self.device)
                act = actions[batch].to(self.device)
                old_log_prob = old_log_probs[batch].to(self.device)
                adv = device_advantages[batch].to(self.device)
                ret = device_returns[batch].to(self.device)

                logits, value = self.model(obs)
                distribution = Categorical(logits=logits)
                new_log_prob = distribution.log_prob(act)
                entropy = distribution.entropy().mean()
                log_ratio = new_log_prob - old_log_prob
                ratio = log_ratio.exp()
                approx_kl = ((ratio - 1.0) - log_ratio).mean()

                policy_loss = -torch.min(
                    ratio * adv,
                    torch.clamp(ratio, 1.0 - self.config.clip_ratio, 1.0 + self.config.clip_ratio)
                    * adv,
                ).mean()
                value_loss = nn.functional.mse_loss(value, ret)
                loss = (
                    policy_loss
                    + self.config.value_coef * value_loss
                    - self.config.entropy_coef * entropy
                )

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
                self.optimizer.step()

                policy_losses.append(float(policy_loss.item()))
                value_losses.append(float(value_loss.item()))
                entropies.append(float(entropy.item()))
                kls.append(float(approx_kl.item()))

        return UpdateStats(
            policy_loss=float(np.mean(policy_losses)),
            value_loss=float(np.mean(value_losses)),
            entropy=float(np.mean(entropies)),
            approx_kl=float(np.mean(kls)),
        )

    def _log(self, payload: dict[str, Any]) -> None:
        with self.log_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def _save(self, name: str) -> Path:
        path = self.checkpoint_dir / name
        torch.save(
            {
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "agent_steps": self.agent_steps,
                "episodes": self.episodes,
                "best_return": self.best_return,
                "action_dim": int(self.env.action_space.n),
                "config": self.config.to_dict(),
            },
            path,
        )
        return path

    def load_checkpoint(self, path: str | Path) -> None:
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint["model"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.agent_steps = int(checkpoint.get("agent_steps", 0))
        self.episodes = int(checkpoint.get("episodes", 0))
        self.best_return = float(checkpoint.get("best_return", float("-inf")))

    def train(self) -> None:
        if self.config.resume:
            self.load_checkpoint(self.config.resume)
            print(
                f"Resumed from {self.config.resume} at {self.agent_steps} agent steps",
                flush=True,
            )

        observation, _ = self.env.reset(seed=self.config.seed)
        episode_return = 0.0
        episode_length = 0
        started = time.monotonic()
        next_log = self.agent_steps + self.config.log_every
        next_save = self.agent_steps + self.config.save_every

        while self.agent_steps < self.config.total_agent_steps:
            rollout_obs: list[np.ndarray] = []
            rollout_actions: list[int] = []
            rollout_log_probs: list[float] = []
            rollout_values: list[float] = []
            rollout_rewards: list[float] = []
            rollout_dones: list[bool] = []

            for _ in range(self.config.rollout_steps):
                action, log_prob, value = self.act(observation)
                next_observation, reward, terminated, truncated, info = self.env.step(action)
                done = bool(terminated or truncated)
                rollout_obs.append(observation)
                rollout_actions.append(action)
                rollout_log_probs.append(log_prob)
                rollout_values.append(value)
                rollout_rewards.append(float(reward))
                rollout_dones.append(done)

                episode_return += float(reward)
                episode_length += 1
                self.agent_steps += 1
                observation = next_observation
                if done:
                    episode_record = info.get("episode")
                    final_return = float(episode_record["r"]) if episode_record else episode_return
                    self.episodes += 1
                    self.episode_returns.append(final_return)
                    if final_return > self.best_return:
                        self.best_return = final_return
                        self._save("best.pt")
                    print(
                        f"episode={self.episodes} return={final_return:.1f} "
                        f"length={episode_length} steps={self.agent_steps}",
                        flush=True,
                    )
                    self._log(
                        {
                            "type": "episode",
                            "agent_steps": self.agent_steps,
                            "episode": self.episodes,
                            "return": final_return,
                            "length": episode_length,
                            "elapsed_sec": time.monotonic() - started,
                        }
                    )
                    observation, _ = self.env.reset()
                    episode_return = 0.0
                    episode_length = 0

            with torch.no_grad():
                _, next_value_tensor = self.model(self._obs_tensor(observation))
                next_value = float(next_value_tensor.item())
            advantages, returns = compute_gae(
                np.asarray(rollout_rewards, dtype=np.float32),
                np.asarray(rollout_values, dtype=np.float32),
                np.asarray(rollout_dones, dtype=np.float32),
                next_value=next_value,
                gamma=self.config.gamma,
                gae_lambda=self.config.gae_lambda,
            )
            stats = self._update(
                torch.from_numpy(np.stack(rollout_obs)),
                torch.as_tensor(rollout_actions, dtype=torch.long),
                torch.as_tensor(rollout_log_probs, dtype=torch.float32),
                advantages,
                returns,
            )

            if self.agent_steps >= next_log:
                recent = self.episode_returns[-20:]
                mean_return = float(np.mean(recent)) if recent else float("nan")
                self._log(
                    {
                        "type": "update",
                        "agent_steps": self.agent_steps,
                        "episodes": self.episodes,
                        "recent20_return": None if np.isnan(mean_return) else mean_return,
                        "best_return": self.best_return,
                        "policy_loss": stats.policy_loss,
                        "value_loss": stats.value_loss,
                        "entropy": stats.entropy,
                        "approx_kl": stats.approx_kl,
                        "elapsed_sec": time.monotonic() - started,
                    }
                )
                print(
                    f"steps={self.agent_steps} updates_episodes={self.episodes} "
                    f"recent20={mean_return:.1f} best={self.best_return:.1f} "
                    f"entropy={stats.entropy:.3f}",
                    flush=True,
                )
                while next_log <= self.agent_steps:
                    next_log += self.config.log_every
            if self.agent_steps >= next_save:
                self._save("latest.pt")
                while next_save <= self.agent_steps:
                    next_save += self.config.save_every

        self._save("latest.pt")
        self.env.close()
