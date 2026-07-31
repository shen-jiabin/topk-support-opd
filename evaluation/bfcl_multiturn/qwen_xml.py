"""Parser for Qwen XML tool-call output."""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass
from typing import Any


TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL | re.IGNORECASE)
FUNCTION_RE = re.compile(
    r"<function=([^>\n]+)>(.*?)</function>", re.DOTALL | re.IGNORECASE
)
PARAMETER_RE = re.compile(
    r"<parameter=([^>\n]+)>(.*?)</parameter>", re.DOTALL | re.IGNORECASE
)


@dataclass
class ParsedToolCall:
    name: str
    arguments: dict[str, Any]
    raw: str
    executable: str


def parse_tool_calls(text: str, allowed_tool_names: set[str]) -> tuple[list[ParsedToolCall], list[str]]:
    errors: list[str] = []
    calls: list[ParsedToolCall] = []
    if "<tool_call" not in text.lower():
        return calls, errors

    blocks = TOOL_CALL_RE.findall(text)
    if not blocks:
        return [], ["Found <tool_call> marker but no complete </tool_call> block"]

    for block in blocks:
        function_matches = FUNCTION_RE.findall(block)
        if not function_matches:
            errors.append("Tool call block has no complete <function=name>...</function>")
            continue

        for raw_name, body in function_matches:
            name = raw_name.strip()
            short_name = name.rsplit(".", 1)[-1]
            if short_name not in allowed_tool_names:
                errors.append(f"Unknown or unavailable tool name: {name}")
                continue

            arguments: dict[str, Any] = {}
            for raw_key, raw_value in PARAMETER_RE.findall(body):
                key = raw_key.strip()
                if not key:
                    errors.append(f"Empty parameter name in call to {name}")
                    continue
                arguments[key] = coerce_parameter_value(raw_value)

            try:
                executable = to_executable_call(short_name, arguments)
            except ValueError as exc:
                errors.append(str(exc))
                continue

            calls.append(
                ParsedToolCall(
                    name=short_name,
                    arguments=arguments,
                    raw=f"<function={raw_name}>{body}</function>",
                    executable=executable,
                )
            )
    return calls, errors


def coerce_parameter_value(value: str) -> Any:
    stripped = value.strip()
    if stripped == "":
        return ""

    for parser in (json.loads, ast.literal_eval):
        try:
            parsed = parser(stripped)
        except Exception:
            continue
        if isinstance(parsed, (str, int, float, bool, list, dict)) or parsed is None:
            return parsed
    return stripped


def to_executable_call(name: str, arguments: dict[str, Any]) -> str:
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
        raise ValueError(f"Invalid tool name after normalization: {name!r}")

    parts = []
    for key, value in arguments.items():
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            raise ValueError(f"Invalid parameter name for {name}: {key!r}")
        parts.append(f"{key}={safe_literal(value)}")
    return f"{name}({', '.join(parts)})"


def safe_literal(value: Any) -> str:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return repr(value)
    if isinstance(value, list):
        return "[" + ", ".join(safe_literal(item) for item in value) + "]"
    if isinstance(value, dict):
        items = []
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"Only string dict keys are supported in tool parameters: {key!r}")
            items.append(f"{safe_literal(key)}: {safe_literal(item)}")
        return "{" + ", ".join(items) + "}"
    raise ValueError(f"Unsupported parameter value type: {type(value).__name__}")
