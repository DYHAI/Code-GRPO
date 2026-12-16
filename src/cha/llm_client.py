"""Minimal OpenAI-compatible chat client using only the Python standard library."""

from __future__ import annotations

import json
import subprocess
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


class LLMClientError(RuntimeError):
    pass


class OpenAICompatibleClient:
    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout: float = 180.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.supports_images = False

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        image_paths: list[Path] | None = None,  # noqa: ARG002 - text-only endpoint
        temperature: float = 0.3,
        max_tokens: int = 1400,
        top_p: float = 0.9,
    ) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "cache_prompt": True,
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise LLMClientError(f"LLM request failed: {exc}") from exc

        choices = body.get("choices") or []
        if not choices:
            raise LLMClientError(f"LLM returned no choices: {body}")
        message = choices[0].get("message") or {}
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise LLMClientError("LLM returned empty content")
        return content


class CodexCLIClient:
    """Use an installed Codex CLI as the code-writing LLM."""

    def __init__(
        self,
        *,
        model: str | None = None,
        cwd: str | Path = ".",
        timeout: float = 300.0,
        reasoning_effort: str | None = "low",
    ) -> None:
        self.model = model or "codex-default"
        self.cwd = str(Path(cwd).resolve())
        self.timeout = timeout
        self.reasoning_effort = reasoning_effort
        self.supports_images = True

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        image_paths: list[Path] | None = None,
        temperature: float = 0.3,  # noqa: ARG002 - CLI exposes no temperature flag
        max_tokens: int = 1400,  # noqa: ARG002 - CLI exposes no max-token flag
        top_p: float = 0.9,  # noqa: ARG002 - CLI exposes no top-p flag
    ) -> str:
        prompt_parts = []
        for message in messages:
            role = message.get("role", "user").upper()
            prompt_parts.append(f"{role}:\n{message.get('content', '')}")
        prompt = (
            "\n\n".join(prompt_parts)
            + "\n\nDo not run commands or modify files. Return only the requested Python code."
        )
        with tempfile.TemporaryDirectory(prefix="code-grpo-llm-") as temp_dir:
            output_path = Path(temp_dir) / "response.txt"
            command = [
                "codex",
                "exec",
                "--ephemeral",
                "--skip-git-repo-check",
                "--sandbox",
                "read-only",
                "--color",
                "never",
                "-C",
                self.cwd,
                "-o",
                str(output_path),
            ]
            if self.reasoning_effort:
                command.extend(
                    ["-c", f'model_reasoning_effort="{self.reasoning_effort}"']
                )
            if self.model != "codex-default":
                command.extend(["-m", self.model])
            for image_path in image_paths or []:
                if image_path.is_file():
                    command.extend(["-i", str(image_path)])
            command.append("-")
            try:
                completed = subprocess.run(
                    command,
                    input=prompt,
                    text=True,
                    capture_output=True,
                    timeout=self.timeout,
                    check=False,
                )
            except (OSError, subprocess.TimeoutExpired) as exc:
                raise LLMClientError(f"Codex CLI failed: {exc}") from exc
            if completed.returncode != 0:
                detail = (completed.stderr or completed.stdout or "")[-1200:]
                raise LLMClientError(
                    f"Codex CLI exited with {completed.returncode}: {detail}"
                )
            content = output_path.read_text() if output_path.exists() else ""
            if not content.strip():
                content = completed.stdout
            if not content.strip():
                raise LLMClientError("Codex CLI returned empty content")
            return content
