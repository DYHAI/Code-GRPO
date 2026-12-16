"""Validated and restricted execution of LLM-generated Atari policies."""

from __future__ import annotations

import ast
import builtins
import math
from collections.abc import Callable
from typing import Any

import numpy as np

ACTION_NAMES = (
    "NOOP",
    "FIRE",
    "UP",
    "RIGHT",
    "LEFT",
    "DOWN",
    "UPRIGHT",
    "UPLEFT",
    "DOWNRIGHT",
    "DOWNLEFT",
    "UPFIRE",
    "RIGHTFIRE",
    "LEFTFIRE",
    "DOWNFIRE",
    "UPRIGHTFIRE",
    "UPLEFTFIRE",
    "DOWNRIGHTFIRE",
    "DOWNLEFTFIRE",
)

ALLOWED_IMPORTS = frozenset({"numpy", "math", "collections", "statistics"})
FORBIDDEN_CALLS = frozenset(
    {"open", "exec", "eval", "compile", "__import__", "input", "breakpoint", "help"}
)
MAX_SOURCE_CHARS = 60_000


class PolicyValidationError(ValueError):
    """The LLM returned a policy that is unsafe or structurally invalid."""


def validate_policy_source(source: str) -> ast.Module:
    if not source.strip():
        raise PolicyValidationError("policy source is empty")
    if len(source) > MAX_SOURCE_CHARS:
        raise PolicyValidationError(f"policy source exceeds {MAX_SOURCE_CHARS} characters")
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise PolicyValidationError(f"syntax error at line {exc.lineno}: {exc.msg}") from exc

    has_select_action = False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "select_action":
            has_select_action = True
        elif isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root not in ALLOWED_IMPORTS:
                    raise PolicyValidationError(f"import not allowed: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".", 1)[0]
            if node.level != 0 or root not in ALLOWED_IMPORTS:
                raise PolicyValidationError(f"import not allowed: {node.module}")
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise PolicyValidationError(f"private attribute access not allowed: {node.attr}")
        elif isinstance(node, ast.Attribute) and node.attr == "random":
            raise PolicyValidationError("random policies are not allowed; use deterministic code")
        elif isinstance(node, ast.Name):
            if node.id.startswith("__"):
                raise PolicyValidationError(f"private name not allowed: {node.id}")
            if isinstance(node.ctx, ast.Load) and node.id in FORBIDDEN_CALLS:
                raise PolicyValidationError(f"forbidden name: {node.id}")
    if not has_select_action:
        raise PolicyValidationError(
            "source must define def select_action(observation, info, memory)"
        )
    return tree


class CodePolicy:
    """A compiled policy function returning one Atari action per call."""

    def __init__(self, source: str, *, action_dim: int = 18) -> None:
        self.source = source
        self.action_dim = action_dim
        tree = validate_policy_source(source)

        def safe_import(
            name: str,
            globals_: dict[str, Any] | None = None,
            locals_: dict[str, Any] | None = None,
            fromlist: tuple[str, ...] = (),
            level: int = 0,
        ) -> Any:
            root = name.split(".", 1)[0]
            if level != 0 or root not in ALLOWED_IMPORTS:
                raise ImportError(f"import not allowed: {name}")
            return builtins.__import__(name, globals_, locals_, fromlist, level)

        allowed_builtins = {
            name: getattr(builtins, name)
            for name in (
                "abs",
                "all",
                "any",
                "bool",
                "bytearray",
                "bytes",
                "chr",
                "dict",
                "divmod",
                "enumerate",
                "float",
                "frozenset",
                "int",
                "len",
                "list",
                "max",
                "min",
                "ord",
                "pow",
                "range",
                "round",
                "set",
                "sorted",
                "sum",
                "tuple",
                "zip",
                "Exception",
                "ValueError",
                "TypeError",
            )
        }
        allowed_builtins["__import__"] = safe_import
        namespace: dict[str, Any] = {
            "__builtins__": allowed_builtins,
            "np": np,
            "math": math,
            "ACTION_NAMES": ACTION_NAMES,
        }
        exec(compile(tree, "<llm-policy>", "exec"), namespace)
        function = namespace.get("select_action")
        if not callable(function):
            raise PolicyValidationError("select_action is not callable")
        self._function: Callable[[np.ndarray, dict[str, Any], dict[str, Any]], Any] = function

    def act(
        self,
        observation: np.ndarray,
        info: dict[str, Any],
        memory: dict[str, Any],
    ) -> int:
        result = self._function(observation, info, memory)
        if isinstance(result, bool):
            raise PolicyValidationError("select_action must return an int, not bool")
        try:
            action = int(result)
        except (TypeError, ValueError) as exc:
            raise PolicyValidationError(
                f"select_action returned non-integer action: {result!r}"
            ) from exc
        if not 0 <= action < self.action_dim:
            raise PolicyValidationError(
                f"select_action returned action {action}, expected 0..{self.action_dim - 1}"
            )
        return action
