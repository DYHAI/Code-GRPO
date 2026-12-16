"""LLM writes a Python policy, evaluates it, and revises it from feedback."""

from __future__ import annotations

import argparse
import ast
import json
import math
import os
import re
import signal
import threading
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from cha.config import TrainConfig
from cha.env import make_env
from cha.llm_client import CodexCLIClient, OpenAICompatibleClient
from cha.sandbox import ACTION_NAMES, CodePolicy


@dataclass
class PolicyEvaluation:
    seeds: list[int]
    scores: list[float]
    lengths: list[int]
    mean_score: float
    median_score: float
    max_score: float
    mean_length: float
    positive_rate: float
    target_rate: float
    action_counts: dict[str, int]
    action_entropy: float
    final_screen: str | None = None
    screen_change: float = 0.0
    error: str | None = None


def extract_python_code(text: str) -> str:
    """Extract the most plausible Python policy block from an LLM response."""
    text = text.strip()
    fenced = re.findall(r"```(?:python|py)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    policy_blocks = [block.strip() for block in fenced if "def select_action" in block]
    if policy_blocks:
        return max(policy_blocks, key=len)
    if "def select_action" not in text:
        return text
    try:
        ast.parse(text)
        return text
    except SyntaxError:
        pass
    lines = text.splitlines()
    start = next(
        (
            index
            for index, line in enumerate(lines)
            if line.lstrip().startswith(("import ", "from ", "def ", "@"))
        ),
        0,
    )
    return "\n".join(lines[start:]).strip()


def render_ascii(frame: np.ndarray, *, width: int = 28, height: int = 18) -> str:
    """Render an 84x84 grayscale frame as compact text for a text-only LLM."""
    frame = np.asarray(frame)
    if frame.ndim == 3:
        frame = frame[-1]
    y_edges = np.linspace(0, frame.shape[0], height + 1).astype(int)
    x_edges = np.linspace(0, frame.shape[1], width + 1).astype(int)
    palette = " .:-=+*#%@"
    lines: list[str] = []
    for row in range(height):
        line = []
        for col in range(width):
            block = frame[y_edges[row] : y_edges[row + 1], x_edges[col] : x_edges[col + 1]]
            value = float(block.mean()) / 255.0
            line.append(palette[min(len(palette) - 1, int(value * len(palette)))])
        lines.append("".join(line))
    return "\n".join(lines)


def initial_frame(config: TrainConfig, seed: int = 0) -> np.ndarray:
    eval_config = replace(
        config,
        terminal_on_life_loss=False,
        clip_reward=True,
        max_episode_steps=1_000,
    )
    env = make_env(eval_config, seed=seed)
    observation, _ = env.reset(seed=seed)
    frame = observation[-1].copy()
    env.close()
    return frame


def initial_ascii(config: TrainConfig, seed: int = 0) -> str:
    return render_ascii(initial_frame(config, seed=seed))


def save_contact_sheet(
    frames: list[tuple[int, float, np.ndarray]],
    path: Path,
) -> None:
    """Save labeled observation frames as an RGB contact sheet for a vision LLM."""
    if not frames:
        return
    tiles = []
    for step, score, raw_frame in frames:
        frame = np.asarray(raw_frame, dtype=np.uint8)
        tile = np.repeat(np.repeat(frame, 2, axis=0), 2, axis=1)
        tile = cv2.cvtColor(tile, cv2.COLOR_GRAY2RGB)
        tile = cv2.copyMakeBorder(tile, 26, 4, 4, 4, cv2.BORDER_CONSTANT, value=(24, 24, 24))
        cv2.putText(
            tile,
            f"step {step} score {score:.0f}",
            (6, 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
        tiles.append(tile)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.concatenate(tiles, axis=1))


@contextmanager
def wall_clock_timeout(seconds: float | None):
    if seconds is None or threading.current_thread() is not threading.main_thread():
        yield
        return

    def raise_timeout(_signum: int, _frame: Any) -> None:
        raise TimeoutError(f"policy exceeded {seconds:.2f}s wall-clock limit")

    previous = signal.getsignal(signal.SIGALRM)
    signal.signal(signal.SIGALRM, raise_timeout)
    signal.setitimer(signal.ITIMER_REAL, max(0.01, seconds))
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, previous)


def evaluate_policy(
    source: str,
    config: TrainConfig,
    *,
    seeds: list[int],
    max_steps: int,
    target_score: float,
    snapshot_path: Path | None = None,
    timeout_seconds: float | None = None,
) -> PolicyEvaluation:
    eval_config = replace(
        config,
        terminal_on_life_loss=False,
        clip_reward=True,
        max_episode_steps=max_steps,
    )
    env = make_env(eval_config, seed=seeds[0])
    scores: list[float] = []
    lengths: list[int] = []
    total_actions: Counter[int] = Counter()
    final_screen: str | None = None
    screen_changes: list[float] = []
    observed_frames: list[tuple[int, float, np.ndarray]] = []
    capture_steps = {
        0,
        max(0, max_steps // 3),
        max(0, (2 * max_steps) // 3),
        max(0, max_steps - 1),
    }
    try:
        policy = CodePolicy(source, action_dim=int(env.action_space.n))
        for seed in seeds:
            with wall_clock_timeout(timeout_seconds):
                observation, _ = env.reset(seed=seed)
                first_frame = observation[-1].astype(np.float32)
                if seed == seeds[0]:
                    observed_frames.append((0, 0.0, observation[-1].copy()))
                memory: dict[str, Any] = {}
                score = 0.0
                length = 0
                for step in range(max_steps):
                    action = policy.act(
                        observation,
                        {"step": step, "seed": seed},
                        memory,
                    )
                    observation, _, terminated, truncated, info = env.step(action)
                    total_actions[action] += 1
                    score = float(info.get("game_score", score))
                    length = step + 1
                    if seed == seeds[0] and (
                        step in capture_steps or terminated or truncated
                    ):
                        observed_frames.append((length, score, observation[-1].copy()))
                    if terminated or truncated:
                        break
            scores.append(score)
            lengths.append(length)
            screen_changes.append(
                float(np.mean(np.abs(observation[-1].astype(np.float32) - first_frame)))
            )
            if final_screen is None:
                final_screen = render_ascii(observation[-1])
        if snapshot_path is not None and observed_frames:
            deduped: list[tuple[int, float, np.ndarray]] = []
            for item in observed_frames:
                if not deduped or deduped[-1][0] != item[0]:
                    deduped.append(item)
            if len(deduped) > 4:
                indices = np.linspace(0, len(deduped) - 1, 4).round().astype(int)
                deduped = [deduped[int(index)] for index in indices]
            save_contact_sheet(deduped, snapshot_path)
    except Exception as exc:  # noqa: BLE001 - policy errors become LLM feedback
        return PolicyEvaluation(
            seeds=seeds,
            scores=scores,
            lengths=lengths,
            mean_score=float(np.mean(scores)) if scores else 0.0,
            median_score=float(np.median(scores)) if scores else 0.0,
            max_score=float(np.max(scores)) if scores else 0.0,
            mean_length=float(np.mean(lengths)) if lengths else 0.0,
            positive_rate=float(np.mean([score > 0 for score in scores])) if scores else 0.0,
            target_rate=0.0,
            action_counts={},
            action_entropy=0.0,
            final_screen=None,
            screen_change=0.0,
            error=f"{type(exc).__name__}: {exc}",
        )
    finally:
        env.close()

    counts_by_name = {
        ACTION_NAMES[action]: int(count)
        for action, count in sorted(total_actions.items(), key=lambda item: -item[1])
    }
    total_actions_n = sum(total_actions.values())
    entropy = 0.0
    for count in total_actions.values():
        probability = count / max(1, total_actions_n)
        entropy -= probability * math.log(probability)
    if len(total_actions) > 1:
        entropy /= math.log(len(ACTION_NAMES))
    return PolicyEvaluation(
        seeds=seeds,
        scores=scores,
        lengths=lengths,
        mean_score=float(np.mean(scores)),
        median_score=float(np.median(scores)),
        max_score=float(np.max(scores)),
        mean_length=float(np.mean(lengths)),
        positive_rate=float(np.mean([score > 0 for score in scores])),
        target_rate=float(np.mean([score >= target_score for score in scores])),
        action_counts=counts_by_name,
        action_entropy=float(entropy),
        final_screen=final_screen,
        screen_change=float(np.mean(screen_changes)) if screen_changes else 0.0,
    )


def evaluation_key(result: PolicyEvaluation) -> tuple[float, ...]:
    nondegenerate = float(result.action_entropy >= 0.05)
    return (
        result.target_rate,
        result.positive_rate,
        result.mean_score,
        result.max_score,
        nondegenerate,
        result.mean_length,
        result.action_entropy,
    )


def compact_feedback(
    iteration: int,
    result: PolicyEvaluation,
    *,
    improved: bool,
    duplicate: bool = False,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "iteration": iteration,
        "error": result.error,
        "positive_rate": result.positive_rate,
        "target_rate": result.target_rate,
        "scores": result.scores,
        "mean_score": result.mean_score,
        "max_score": result.max_score,
        "mean_length": result.mean_length,
        "action_entropy": result.action_entropy,
        "screen_change": result.screen_change,
        "top_actions": dict(list(result.action_counts.items())[:6]),
        "improved_best": improved,
    }
    if result.final_screen:
        payload["final_screen_ascii"] = result.final_screen
    degenerate = result.error is None and result.action_entropy < 0.05
    if duplicate or degenerate or result.error is not None:
        payload["redesign_required"] = True
        payload["reason"] = (
            "identical code"
            if duplicate
            else ("constant/degenerate action distribution" if degenerate else "execution error")
        )
    if duplicate:
        payload["warning"] = (
            "The code was identical to the previous attempt. Change the algorithm materially."
        )
    return payload


def brief_attempt(feedback: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "iteration",
        "error",
        "positive_rate",
        "mean_score",
        "max_score",
        "mean_length",
        "action_entropy",
        "screen_change",
        "improved_best",
    )
    return {key: feedback.get(key) for key in keys if key in feedback}


SYSTEM_PROMPT = """You are a coding agent solving Atari Montezuma's Revenge.
Return ONLY complete Python source code. Do not use Markdown fences.
Required function:
def select_action(observation, info, memory):
    return 0

Inputs:
- observation: numpy uint8 array (4, 84, 84), oldest to newest grayscale frames.
  The newest frame is observation[-1].
- info: {"step": int, "seed": int}
- memory: dict that persists for one episode and starts empty each episode.
Output: one Python int from 0 to 17.

Action IDs:
0 NOOP, 1 FIRE, 2 UP, 3 RIGHT, 4 LEFT, 5 DOWN, 6 UPRIGHT, 7 UPLEFT,
8 DOWNRIGHT, 9 DOWNLEFT, 10 UPFIRE, 11 RIGHTFIRE, 12 LEFTFIRE, 13 DOWNFIRE,
14 UPRIGHTFIRE, 15 UPLEFTFIRE, 16 DOWNRIGHTFIRE, 17 DOWNLEFTFIRE.

Allowed imports: numpy, math, collections, statistics.
No filesystem, network, subprocess, eval, exec, or open.
Write deterministic image-based control: inspect pixels, regions, edges, motion,
or remembered positions.
Use repeat counters, hysteresis, phases, and memory to avoid random flailing. Keep computation fast.
Montezuma has sparse rewards: navigate rooms, avoid enemies/traps, collect keys, and open doors.
Pixels are uint8 in 0..255. Avoid impossible thresholds such as mean > 255.
"""


def build_messages(
    *,
    iteration: int,
    target_score: float,
    episodes: int,
    ascii_screen: str,
    feedback: dict[str, Any] | None,
    base_code: str | None,
    has_image: bool,
) -> list[dict[str, str]]:
    feedback_text = json.dumps(feedback or {"status": "no previous attempt"}, ensure_ascii=False)
    redesign = bool(feedback and feedback.get("redesign_required"))
    code_text = (
        "# Previous code is discarded. Write a brand-new policy from scratch."
        if redesign or not base_code
        else base_code.strip()
    )
    user = f"""Iteration {iteration}. Maximize raw game score on {episodes} fixed seeds.
Success target: score >= {target_score:.0f}.

Initial game screen; characters go from dark to bright: " .:-=+*#%@"
{ascii_screen}
{"A contact-sheet image with actual start/middle/final frames is attached." if has_image else ""}

Previous evaluation:
{feedback_text}

Starting code to revise:
{code_text}

Hard requirements:
- Return an int from 0 to 17 for every input.
- Never return one constant action for the entire episode; use at least 6 action IDs.
- Do not use random choices. Dependence must come from pixels, frame changes, step, and memory.
- Mean brightness is between 0 and 255, so thresholds must be in that range.
- Use observation[-1], frame differences, info["step"], and bounded memory state.
- Keep the code short, deterministic, and terminate all loops quickly.

Analyze the failure mode and write a materially improved COMPLETE implementation of select_action.
Do not copy the previous code when redesign is required.
Return only Python code."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def run_code_solver(
    *,
    client: OpenAICompatibleClient | CodexCLIClient,
    config: TrainConfig,
    iterations: int,
    seeds: list[int],
    max_steps: int,
    target_score: float,
    output_dir: Path,
    temperature: float,
    max_tokens: int,
    resume: bool = False,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    ascii_path = output_dir / "initial_screen.txt"
    if resume and ascii_path.exists():
        ascii_screen = ascii_path.read_text().rstrip("\n")
    else:
        ascii_screen = initial_ascii(config, seed=seeds[0])
        ascii_path.write_text(ascii_screen + "\n")
    initial_image_path = output_dir / "initial_frame.png"
    if not resume or not initial_image_path.exists():
        save_contact_sheet(
            [(0, 0.0, initial_frame(config, seed=seeds[0]))],
            initial_image_path,
        )
    current_image_path: Path | None = (
        initial_image_path if client.supports_images and initial_image_path.exists() else None
    )

    best_key: tuple[float, ...] | None = None
    best_code: str | None = None
    best_feedback: dict[str, Any] | None = None
    best_image_path: Path | None = None
    previous_code: str | None = None
    feedback: dict[str, Any] | None = None
    history: list[dict[str, Any]] = []
    repeat_count = 0
    start_iteration = 0

    if resume:
        existing_dirs = sorted(output_dir.glob("iter_*"))
        history = []
        for iter_dir in existing_dirs:
            code_path = iter_dir / "code.py"
            if not code_path.exists():
                continue
            try:
                iteration_index = int(iter_dir.name.split("_", 1)[1])
            except ValueError:
                continue
            code = code_path.read_text().strip()
            result = evaluate_policy(
                code,
                config,
                seeds=seeds,
                max_steps=max_steps,
                target_score=target_score,
                snapshot_path=iter_dir / "observation.png",
            )
            if (iter_dir / "observation.png").exists() and client.supports_images:
                current_image_path = iter_dir / "observation.png"
            (iter_dir / "evaluation.json").write_text(
                json.dumps(asdict(result), indent=2, ensure_ascii=False) + "\n"
            )
            improved = False
            result_feedback = compact_feedback(iteration_index, result, improved=False)
            if result.error is None:
                key = evaluation_key(result)
                if best_key is None or key > best_key:
                    best_key = key
                    best_code = code
                    improved = True
                    best_feedback = compact_feedback(
                        iteration_index,
                        result,
                        improved=True,
                    )
                    snapshot = iter_dir / "observation.png"
                    best_image_path = snapshot if snapshot.exists() else None
            previous_code = code
            feedback = result_feedback
            if improved:
                feedback = best_feedback
            history.append(feedback)
            start_iteration = max(start_iteration, iteration_index + 1)
        if best_code:
            (output_dir / "best_policy.py").write_text(best_code + "\n")
            best_result = evaluate_policy(
                best_code,
                config,
                seeds=seeds,
                max_steps=max_steps,
                target_score=target_score,
            )
            (output_dir / "best_evaluation.json").write_text(
                json.dumps(asdict(best_result), indent=2, ensure_ascii=False) + "\n"
            )
        if history:
            (output_dir / "history.json").write_text(
                json.dumps(history, indent=2, ensure_ascii=False) + "\n"
            )
    if best_code is not None and best_image_path is not None and client.supports_images:
        current_image_path = best_image_path

    for iteration in range(start_iteration, iterations):
        base_code = best_code or previous_code
        prompt_feedback = dict(best_feedback or feedback or {"status": "no previous attempt"})
        feedback_iteration = feedback.get("iteration") if feedback else None
        best_iteration = best_feedback.get("iteration") if best_feedback else None
        if best_feedback and feedback and feedback_iteration != best_iteration:
            prompt_feedback["last_attempt"] = brief_attempt(feedback)
        messages = build_messages(
            iteration=iteration,
            target_score=target_score,
            episodes=len(seeds),
            ascii_screen=ascii_screen,
            feedback=prompt_feedback,
            base_code=base_code,
            has_image=current_image_path is not None,
        )
        attempt_temperature = min(0.8, temperature + 0.1 * repeat_count)
        raw_response = client.chat(
            messages,
            image_paths=[current_image_path] if current_image_path is not None else None,
            temperature=attempt_temperature,
            max_tokens=max_tokens,
        )
        code = extract_python_code(raw_response)
        iter_dir = output_dir / f"iter_{iteration:02d}"
        iter_dir.mkdir(parents=True, exist_ok=True)
        (iter_dir / "response.txt").write_text(raw_response)
        (iter_dir / "code.py").write_text(code + "\n")

        duplicate = previous_code is not None and code.strip() == previous_code.strip()
        repeat_count = repeat_count + 1 if duplicate else 0
        try:
            result = evaluate_policy(
                code,
                config,
                seeds=seeds,
                max_steps=max_steps,
                target_score=target_score,
                snapshot_path=iter_dir / "observation.png",
            )
        except Exception as exc:  # noqa: BLE001 - malformed LLM code must be reported
            result = PolicyEvaluation(
                seeds=seeds,
                scores=[],
                lengths=[],
                mean_score=0.0,
                median_score=0.0,
                max_score=0.0,
                mean_length=0.0,
                positive_rate=0.0,
                target_rate=0.0,
                action_counts={},
                action_entropy=0.0,
                error=f"{type(exc).__name__}: {exc}",
            )
        if (iter_dir / "observation.png").exists() and client.supports_images:
            current_image_path = iter_dir / "observation.png"

        result_payload = asdict(result)
        (iter_dir / "evaluation.json").write_text(
            json.dumps(result_payload, indent=2, ensure_ascii=False) + "\n"
        )
        improved = False
        result_feedback = compact_feedback(
            iteration,
            result,
            improved=False,
            duplicate=duplicate,
        )
        if result.error is None:
            key = evaluation_key(result)
            if best_key is None or key > best_key:
                best_key = key
                best_code = code
                improved = True
                best_feedback = compact_feedback(
                    iteration,
                    result,
                    improved=True,
                    duplicate=False,
                )
                (output_dir / "best_policy.py").write_text(code + "\n")
                (output_dir / "best_evaluation.json").write_text(
                    json.dumps(result_payload, indent=2, ensure_ascii=False) + "\n"
                )
                snapshot = iter_dir / "observation.png"
                best_image_path = snapshot if snapshot.exists() else None
        feedback = result_feedback
        if improved:
            feedback = best_feedback
        previous_code = code
        history.append(feedback)
        if best_code is not None and best_image_path is not None and client.supports_images:
            current_image_path = best_image_path
        print(
            f"iter={iteration} error={result.error} scores={result.scores} "
            f"mean={result.mean_score:.1f} length={result.mean_length:.1f} "
            f"positive={result.positive_rate:.2f} best={improved}",
            flush=True,
        )
        (output_dir / "history.json").write_text(
            json.dumps(history, indent=2, ensure_ascii=False) + "\n"
        )
        if result.target_rate >= 1.0 and result.mean_score >= target_score:
            break

    summary = {
        "model": client.model,
        "iterations_requested": iterations,
        "iterations_run": len(history),
        "seeds": seeds,
        "max_steps": max_steps,
        "target_score": target_score,
        "best_evaluation": json.loads((output_dir / "best_evaluation.json").read_text())
        if (output_dir / "best_evaluation.json").exists()
        else None,
        "history": history,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Iterative LLM Code-as-Solver for Montezuma")
    parser.add_argument("--config", default="configs/default.json")
    parser.add_argument("--provider", choices=("openai", "codex-cli"), default="openai")
    parser.add_argument(
        "--base-url",
        default=os.environ.get("LLM_BASE_URL", "http://127.0.0.1:8091/v1"),
    )
    parser.add_argument("--model", default=os.environ.get("LLM_MODEL", "joker-zero"))
    parser.add_argument("--api-key", default=os.environ.get("LLM_API_KEY"))
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--target-score", type=float, default=100.0)
    parser.add_argument("--out", default="runs/code-solver")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.35)
    parser.add_argument("--max-tokens", type=int, default=1400)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument(
        "--reasoning-effort",
        choices=("minimal", "low", "medium", "high", "xhigh", "max"),
        default="low",
        help="Reasoning effort for --provider codex-cli",
    )
    args = parser.parse_args()

    seeds = [int(value.strip()) for value in args.seeds.split(",") if value.strip()]
    if not seeds:
        raise ValueError("--seeds must contain at least one integer")
    client: Any
    if args.provider == "codex-cli":
        client = CodexCLIClient(
            model=None if args.model == "codex-default" else args.model,
            cwd=Path.cwd(),
            timeout=args.timeout,
            reasoning_effort=args.reasoning_effort,
        )
    else:
        client = OpenAICompatibleClient(
            base_url=args.base_url,
            model=args.model,
            api_key=args.api_key,
            timeout=args.timeout,
        )
    output_dir = Path(args.out)
    summary = run_code_solver(
        client=client,
        config=TrainConfig.from_json(args.config),
        iterations=args.iterations,
        seeds=seeds,
        max_steps=args.max_steps,
        target_score=args.target_score,
        output_dir=output_dir,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        resume=args.resume,
    )
    print(json.dumps(summary["best_evaluation"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
