"""Atari environment construction and preprocessing."""

from __future__ import annotations

from collections import deque
from typing import Any

import ale_py
import gymnasium as gym
import numpy as np
from gymnasium import spaces

from cha.config import TrainConfig

gym.register_envs(ale_py)


class FrameStackU8(gym.Wrapper):
    """Stack grayscale uint8 frames channels-first without scaling pixels."""

    def __init__(self, env: gym.Env, stack_size: int = 4) -> None:
        super().__init__(env)
        if stack_size < 1:
            raise ValueError("stack_size must be positive")
        self.stack_size = stack_size
        self.frames: deque[np.ndarray] = deque(maxlen=stack_size)
        old = self.observation_space
        if not isinstance(old, spaces.Box):
            raise TypeError("FrameStackU8 expects a Box observation space")
        self.observation_space = spaces.Box(
            low=0,
            high=255,
            shape=(stack_size, *old.shape),
            dtype=np.uint8,
        )

    def _stacked(self) -> np.ndarray:
        return np.stack(tuple(self.frames), axis=0).astype(np.uint8, copy=False)

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        obs, info = self.env.reset(seed=seed, options=options)
        self.frames.clear()
        for _ in range(self.stack_size):
            self.frames.append(np.asarray(obs, dtype=np.uint8))
        return self._stacked(), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.frames.append(np.asarray(obs, dtype=np.uint8))
        return self._stacked(), reward, terminated, truncated, info


class RawScoreTracker(gym.Wrapper):
    """Preserve the unclipped Atari score in ``info['game_score']``."""

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        self.total_score = 0.0

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        self.total_score = 0.0
        info = dict(info)
        info["raw_reward"] = 0.0
        info["game_score"] = 0.0
        return observation, info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        raw_reward = float(reward)
        self.total_score += raw_reward
        info = dict(info)
        info["raw_reward"] = raw_reward
        info["game_score"] = self.total_score
        return observation, raw_reward, terminated, truncated, info


class EpisodicLifeEnv(gym.Wrapper):
    """Treat each life as an episode while preserving the underlying Atari game."""

    def __init__(self, env: gym.Env) -> None:
        super().__init__(env)
        self.lives = 0
        self.was_real_done = True

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        self.was_real_done = bool(terminated)
        lives = int(self.env.unwrapped.ale.lives())
        if 0 < lives < self.lives:
            terminated = True
        self.lives = lives
        return observation, reward, terminated, truncated, info

    def reset(self, **kwargs):
        if self.was_real_done:
            observation, info = self.env.reset(**kwargs)
        else:
            observation, _, _, _, info = self.env.step(1)
        self.lives = int(self.env.unwrapped.ale.lives())
        return observation, info


def make_env(
    config: TrainConfig,
    *,
    seed: int | None = None,
    render_mode: str | None = None,
) -> gym.Env:
    """Create the standard sticky-action Montezuma environment."""
    env = gym.make(
        config.env_id,
        frameskip=1,
        repeat_action_probability=config.sticky_action_prob,
        full_action_space=False,
        render_mode=render_mode,
        # Prevent the registered frame-level limit from truncating before our
        # agent-level TimeLimit below. AtariPreprocessing performs frame skipping.
        max_episode_steps=1_000_000_000,
    )
    env = gym.wrappers.AtariPreprocessing(
        env,
        noop_max=config.noop_max,
        frame_skip=config.frame_skip,
        screen_size=config.screen_size,
        terminal_on_life_loss=False,
        grayscale_obs=True,
        grayscale_newaxis=False,
        scale_obs=False,
    )
    env = FrameStackU8(env, stack_size=config.frame_stack)
    env = RawScoreTracker(env)
    if config.terminal_on_life_loss:
        env = EpisodicLifeEnv(env)
    if config.clip_reward:
        env = gym.wrappers.ClipReward(env, min_reward=-1.0, max_reward=1.0)
    env = gym.wrappers.RecordEpisodeStatistics(env)
    env = gym.wrappers.TimeLimit(env, max_episode_steps=config.max_episode_steps)
    if seed is not None:
        env.reset(seed=seed)
        env.action_space.seed(seed)
    return env
