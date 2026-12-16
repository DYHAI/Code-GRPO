"""Verifiable rewards for GRPO fine-tuning of Python Montezuma policies."""

from __future__ import annotations

import hashlib
import json
import math
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from cha.code_solver import (
    SYSTEM_PROMPT,
    PolicyEvaluation,
    evaluate_policy,
    extract_python_code,
)
from cha.config import TrainConfig
from cha.sandbox import PolicyValidationError, validate_policy_source


@dataclass(frozen=True)
class VerifierConfig:
    seeds: tuple[int, ...] = (0,)
    max_steps: int = 256
    target_score: float = 100.0
    timeout_seconds: float = 8.0
    cache_size: int = 256

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> VerifierConfig:
        payload = dict(raw)
        payload["seeds"] = tuple(int(seed) for seed in payload.get("seeds", [0]))
        return cls(**payload)


@dataclass(frozen=True)
class CodeAssessment:
    source: str
    static_ok: bool
    static_error: str | None
    evaluation: PolicyEvaluation | None


def completion_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        last = completion[-1]
        if isinstance(last, dict):
            return str(last.get("content") or "")
    if isinstance(completion, dict):
        return str(completion.get("content") or "")
    return str(completion)


class CodeVerifier:
    """Validate and execute generated code, with LRU caching by source hash."""

    def __init__(self, config: VerifierConfig, env_config: TrainConfig) -> None:
        self.config = config
        self.env_config = env_config
        self._cache: OrderedDict[str, CodeAssessment] = OrderedDict()

    def assess(self, completion: Any) -> CodeAssessment:
        source = extract_python_code(completion_text(completion))
        digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
        if digest in self._cache:
            assessment = self._cache.pop(digest)
            self._cache[digest] = assessment
            return assessment

        try:
            validate_policy_source(source)
        except PolicyValidationError as exc:
            assessment = CodeAssessment(
                source=source,
                static_ok=False,
                static_error=f"{type(exc).__name__}: {exc}",
                evaluation=None,
            )
        else:
            evaluation = evaluate_policy(
                source,
                self.env_config,
                seeds=list(self.config.seeds),
                max_steps=self.config.max_steps,
                target_score=self.config.target_score,
                timeout_seconds=self.config.timeout_seconds,
            )
            assessment = CodeAssessment(
                source=source,
                static_ok=True,
                static_error=None,
                evaluation=evaluation,
            )

        self._cache[digest] = assessment
        while len(self._cache) > self.config.cache_size:
            self._cache.popitem(last=False)
        return assessment

    def assess_batch(self, completions: list[Any]) -> list[CodeAssessment]:
        return [self.assess(completion) for completion in completions]


class ComplianceReward:
    def __init__(self, verifier: CodeVerifier) -> None:
        self.verifier = verifier

    def __call__(self, completions: list[Any], **kwargs: Any) -> list[float]:
        assessments = self.verifier.assess_batch(completions)
        rewards: list[float] = []
        for item in assessments:
            if not item.static_ok:
                rewards.append(-2.0)
                continue
            result = item.evaluation
            if result is None or result.error is not None:
                rewards.append(-0.5)
                continue
            reward = 1.0
            if result.lengths and all(length > 0 for length in result.lengths):
                reward += 0.5
            if result.action_entropy >= 0.05:
                reward += 0.5
            if result.action_entropy >= 0.2:
                reward += 0.3
            if result.screen_change >= 0.5:
                reward += 0.2
            rewards.append(reward)

        log_metric = kwargs.get("log_metric")
        if callable(log_metric):
            valid_rate = float(
                np.mean(
                    [
                        item.static_ok
                        and item.evaluation is not None
                        and item.evaluation.error is None
                        for item in assessments
                    ]
                )
            )
            log_metric("code_grpo/executable_rate", valid_rate)
        return rewards


class GameScoreReward:
    def __init__(self, verifier: CodeVerifier) -> None:
        self.verifier = verifier

    def __call__(self, completions: list[Any], **kwargs: Any) -> list[float]:
        assessments = self.verifier.assess_batch(completions)
        target = max(1.0, self.verifier.config.target_score)
        denominator = math.log1p(target)
        rewards: list[float] = []
        positive_flags: list[float] = []
        for item in assessments:
            result = item.evaluation
            if not item.static_ok or result is None or result.error is not None:
                rewards.append(0.0)
                positive_flags.append(0.0)
                continue
            positive_flags.append(float(result.positive_rate > 0.0))
            progress = math.log1p(max(0.0, result.mean_score)) / denominator
            max_progress = math.log1p(max(0.0, result.max_score)) / denominator
            reward = (
                2.0 * result.target_rate
                + 1.0 * result.positive_rate
                + 0.75 * min(2.0, progress)
                + 0.25 * min(2.0, max_progress)
            )
            rewards.append(float(reward))

        log_metric = kwargs.get("log_metric")
        if callable(log_metric):
            log_metric("code_grpo/positive_score_rate", float(np.mean(positive_flags)))
        return rewards


class BehaviorReward:
    def __init__(self, verifier: CodeVerifier) -> None:
        self.verifier = verifier

    def __call__(self, completions: list[Any], **kwargs: Any) -> list[float]:
        assessments = self.verifier.assess_batch(completions)
        max_steps = max(1, self.verifier.config.max_steps)
        rewards: list[float] = []
        for item in assessments:
            result = item.evaluation
            if (
                not item.static_ok
                or result is None
                or result.error is not None
                or result.action_entropy < 0.05
            ):
                rewards.append(0.0)
                continue
            entropy_term = 0.25 * min(1.0, result.action_entropy / 0.6)
            motion_term = 0.15 * min(1.0, result.screen_change / 3.0)
            survival_term = (
                0.20 * min(1.0, result.mean_length / max_steps)
                if result.screen_change >= 0.5
                else 0.0
            )
            rewards.append(float(entropy_term + motion_term + survival_term))

        log_metric = kwargs.get("log_metric")
        if callable(log_metric):
            entropies = [
                item.evaluation.action_entropy
                for item in assessments
                if item.evaluation is not None
            ]
            if entropies:
                log_metric("code_grpo/action_entropy", float(np.mean(entropies)))
        return rewards


def build_reward_functions(
    verifier: CodeVerifier,
) -> list[ComplianceReward | GameScoreReward | BehaviorReward]:
    return [
        ComplianceReward(verifier),
        GameScoreReward(verifier),
        BehaviorReward(verifier),
    ]


DEFAULT_TASK_INSTRUCTIONS = (
    "Write a complete deterministic policy for Montezuma's Revenge. Maximize raw game score.",
    "Write a policy that finds the first key and earns the first positive score.",
    (
        "Write a pixel-driven policy that explores the starting room systematically "
        "without getting stuck."
    ),
    (
        "Write a policy that detects the player, platforms, ladders, enemies, and exits "
        "from the frames."
    ),
    "Write a finite-state controller with hysteresis and memory to navigate rooms safely.",
    "Write a policy that balances exploration, survival, and progress toward the first room exit.",
)


def load_prompt_instructions(path: str | Path = "configs/grpo_prompts.jsonl") -> list[str]:
    prompt_path = Path(path)
    if not prompt_path.exists():
        return list(DEFAULT_TASK_INSTRUCTIONS)
    instructions = []
    for line in prompt_path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        instructions.append(str(row["instruction"]))
    return instructions or list(DEFAULT_TASK_INSTRUCTIONS)


def build_prompt_dataset(path: str | Path = "configs/grpo_prompts.jsonl"):
    from datasets import Dataset

    rows = []
    for index, instruction in enumerate(load_prompt_instructions(path)):
        rows.append(
            {
                "prompt": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": instruction},
                ],
                "task_id": index,
            }
        )
    return Dataset.from_list(rows)
