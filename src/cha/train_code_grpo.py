"""LoRA GRPO training for Qwen2.5 code policies on Montezuma."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from cha.code_grpo import (
    CodeVerifier,
    VerifierConfig,
    build_prompt_dataset,
    build_reward_functions,
)
from cha.config import TrainConfig


def _dtype_from_name(name: str) -> torch.dtype:
    mapping = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported dtype: {name}")
    return mapping[name]


def main() -> None:
    parser = argparse.ArgumentParser(description="GRPO fine-tune Qwen to write Atari policies")
    parser.add_argument("--config", default="configs/grpo_qwen25_1_5b_mps.json")
    parser.add_argument("--model", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()

    raw = json.loads(Path(args.config).read_text())
    env_config = TrainConfig.from_json(raw.get("env_config", "configs/default.json"))
    verifier = CodeVerifier(VerifierConfig.from_dict(raw["verifier"]), env_config)
    reward_funcs = build_reward_functions(verifier)

    if args.validate_only:
        samples = [
            (
                "def select_action(observation, info, memory):\n"
                "    actions = [0, 2, 3, 4, 5, 1]\n"
                "    return actions[info['step'] % len(actions)]\n"
            ),
            "def select_action(observation, info, memory):\n    return 0\n",
            "import os\ndef select_action(observation, info, memory):\n    return 0\n",
            "not valid python",
        ]
        print("completions:", len(samples))
        for reward_func in reward_funcs:
            values = reward_func(samples)
            print(type(reward_func).__name__, values)
        print("verifier validation passed")
        return

    try:
        from peft import LoraConfig
        from transformers import AutoTokenizer
        from trl import GRPOConfig, GRPOTrainer
    except ImportError as exc:
        raise SystemExit(
            "GRPO dependencies missing. Run: uv sync --extra grpo"
        ) from exc

    model_name = args.model or raw["model"]
    output_dir = Path(args.output_dir or raw.get("output_dir", "runs/code-grpo"))
    output_dir.mkdir(parents=True, exist_ok=True)

    grpo_kwargs: dict[str, Any] = dict(raw.get("grpo", {}))
    if args.max_steps is not None:
        grpo_kwargs["max_steps"] = args.max_steps
    grpo_kwargs["output_dir"] = str(output_dir)

    model_init_kwargs = dict(raw.get("model_init_kwargs", {}))
    dtype_name = model_init_kwargs.pop("dtype", raw.get("dtype", "float16"))
    model_init_kwargs["dtype"] = _dtype_from_name(str(dtype_name))
    grpo_kwargs["model_init_kwargs"] = model_init_kwargs

    grpo_config = GRPOConfig(**grpo_kwargs)
    lora_config = LoraConfig(task_type="CAUSAL_LM", **raw["lora"])
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dataset = build_prompt_dataset(raw.get("prompts", "configs/grpo_prompts.jsonl"))
    trainer = GRPOTrainer(
        model=model_name,
        reward_funcs=reward_funcs,
        args=grpo_config,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=lora_config,
    )
    trainer.train(resume_from_checkpoint=args.resume)
    final_dir = output_dir / "final"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    print(f"Saved GRPO adapter to {final_dir}")


if __name__ == "__main__":
    main()
