from __future__ import annotations

import numpy as np

from cha.ppo import compute_gae


def test_compute_gae_honors_done_boundaries() -> None:
    rewards = np.array([1.0, 1.0], dtype=np.float32)
    values = np.array([0.0, 0.0], dtype=np.float32)
    dones = np.array([0.0, 1.0], dtype=np.float32)
    advantages, returns = compute_gae(
        rewards,
        values,
        dones,
        next_value=10.0,
        gamma=0.9,
        gae_lambda=0.8,
    )
    assert np.allclose(advantages, [1.72, 1.0])
    assert np.allclose(returns, advantages)
