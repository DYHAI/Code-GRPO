from __future__ import annotations

from cha.code_grpo import (
    BehaviorReward,
    CodeVerifier,
    ComplianceReward,
    GameScoreReward,
    VerifierConfig,
)
from cha.config import TrainConfig


def _verifier(max_steps: int = 12) -> CodeVerifier:
    return CodeVerifier(
        VerifierConfig(
            seeds=(0,),
            max_steps=max_steps,
            target_score=100.0,
            timeout_seconds=2.0,
        ),
        TrainConfig.from_json("configs/default.json"),
    )


def test_verifiable_rewards_distinguish_code_quality() -> None:
    verifier = _verifier()
    completions = [
        (
            "def select_action(observation, info, memory):\n"
            "    actions = [0, 2, 3, 4, 5, 1]\n"
            "    return actions[info['step'] % len(actions)]\n"
        ),
        "def select_action(observation, info, memory):\n    return 0\n",
        "import os\ndef select_action(observation, info, memory):\n    return 0\n",
        "this is not valid python",
    ]

    compliance = ComplianceReward(verifier)(completions)
    scores = GameScoreReward(verifier)(completions)
    behavior = BehaviorReward(verifier)(completions)

    assert compliance[0] > compliance[1] > compliance[2]
    assert compliance[0] == 2.5
    assert scores == [0.0, 0.0, 0.0, 0.0]
    assert behavior[0] > behavior[1] == 0.0
    assert behavior[2] == 0.0


def test_random_policy_is_compliance_negative() -> None:
    verifier = _verifier(max_steps=4)
    completion = (
        "import numpy as np\n"
        "def select_action(observation, info, memory):\n"
        "    return np.random.randint(18)\n"
    )
    assert ComplianceReward(verifier)([completion]) == [-2.0]
