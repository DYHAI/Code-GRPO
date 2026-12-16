from __future__ import annotations

import torch

from cha.model import AtariActorCritic


def test_actor_critic_shapes() -> None:
    model = AtariActorCritic(action_dim=18, frame_stack=4, hidden_dim=64)
    observations = torch.zeros(3, 4, 84, 84, dtype=torch.uint8)
    logits, values = model(observations)
    assert logits.shape == (3, 18)
    assert values.shape == (3,)
    assert torch.isfinite(logits).all()
    assert torch.isfinite(values).all()
