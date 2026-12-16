from __future__ import annotations

import pytest

from cha.code_solver import evaluate_policy, extract_python_code, render_ascii
from cha.config import TrainConfig
from cha.sandbox import CodePolicy, PolicyValidationError, validate_policy_source


def test_extract_python_code_from_fence() -> None:
    response = (
        "Analysis...\n```python\n"
        "import numpy as np\n"
        "def helper():\n"
        "    return 3\n"
        "def select_action(observation, info, memory):\n"
        "    return helper()\n```"
    )
    code = extract_python_code(response)
    assert code.startswith("import numpy as np")
    assert "def select_action" in code
    assert "import numpy as np" in code
    assert "def helper" in code
    assert "return helper()" in code


def test_sandbox_allows_safe_numpy_policy() -> None:
    source = """import numpy as np
def select_action(observation, info, memory):
    memory["seen"] = memory.get("seen", 0) + 1
    return int(np.argmax(observation[-1].reshape(-1))) % 18
"""
    policy = CodePolicy(source)
    action = policy.act(
        observation=__import__("numpy").zeros((4, 84, 84), dtype="uint8"),
        info={"step": 0},
        memory={},
    )
    assert 0 <= action < 18


@pytest.mark.parametrize(
    "source",
    [
        "import os\ndef select_action(observation, info, memory): return 0",
        "def select_action(observation, info, memory):\n    open('/tmp/x', 'w')\n    return 0",
        "def select_action(observation, info, memory):\n    return ().__class__\n",
        (
            "import numpy as np\n"
            "def select_action(observation, info, memory):\n"
            "    return np.random.randint(18)\n"
        ),
    ],
)
def test_sandbox_rejects_dangerous_code(source: str) -> None:
    with pytest.raises(PolicyValidationError):
        validate_policy_source(source)


def test_ascii_render_shape() -> None:
    frame = __import__("numpy").zeros((84, 84), dtype="uint8")
    text = render_ascii(frame, width=12, height=6)
    assert len(text.splitlines()) == 6
    assert all(len(line) == 12 for line in text.splitlines())


def test_policy_evaluator_preserves_raw_score_field() -> None:
    source = "def select_action(observation, info, memory): return 0\n"
    config = TrainConfig.from_json("configs/default.json")
    result = evaluate_policy(
        source,
        config,
        seeds=[0],
        max_steps=5,
        target_score=100.0,
    )
    assert result.error is None
    assert result.lengths == [5]
    assert result.scores == [0.0]
    assert result.action_counts == {"NOOP": 5}
