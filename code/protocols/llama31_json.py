"""Pure JSON helpers for the Llama 3.1 custom-tool protocol."""

from __future__ import annotations

import json
import re
from typing import Any


VALID_TOOL_NAME_RE = re.compile(r'^[A-Za-z_][A-Za-z0-9_.-]*$')
TRAILING_SPECIAL_TOKENS_RE = re.compile(r'(?:<\|eo[mt]_id\|>\s*)+$')


def parse_json_maybe(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


def normalize_tool_call(content: Any) -> dict:
    """Return a canonical ``name + arguments`` tool-call object."""
    tool_call = parse_json_maybe(content)
    if not isinstance(tool_call, dict):
        raise ValueError(f'Tool call is not a JSON object: {content!r}')

    name = tool_call.get('name')
    if not isinstance(name, str) or not VALID_TOOL_NAME_RE.fullmatch(name):
        raise ValueError(f'Invalid tool name: {name!r}')

    arguments = tool_call.get('arguments')
    if arguments is None:
        arguments = tool_call.get('parameters', {})
    arguments = parse_json_maybe(arguments)
    if not isinstance(arguments, dict):
        raise ValueError(f'Tool arguments are not a JSON object: {arguments!r}')
    return {'name': name, 'arguments': arguments}


def render_tool_call(content: Any) -> str:
    """Render canonical data as Llama 3.1 custom-tool assistant JSON."""
    tool_call = normalize_tool_call(content)
    rendered = {
        'name': tool_call['name'],
        'parameters': tool_call['arguments'],
    }
    return json.dumps(rendered, ensure_ascii=False)


def parse_generated_tool_call(response: str) -> list[dict]:
    """Parse strict Llama custom-tool JSON without accepting surrounding prose.

    The native path normally emits one object.  JSON arrays and consecutive
    JSON objects are also accepted so BFCL multiple/parallel outputs are not
    artificially discarded.
    """
    text = TRAILING_SPECIAL_TOKENS_RE.sub('', response.strip()).strip()
    if text.startswith('```') and text.endswith('```'):
        lines = text.splitlines()
        if len(lines) >= 3:
            text = '\n'.join(lines[1:-1]).strip()
    parsed_items = []
    try:
        parsed = json.loads(text)
        parsed_items = parsed if isinstance(parsed, list) else [parsed]
    except (json.JSONDecodeError, TypeError):
        decoder = json.JSONDecoder()
        cursor = 0
        while cursor < len(text):
            while cursor < len(text) and text[cursor].isspace():
                cursor += 1
            if cursor == len(text):
                break
            try:
                parsed, cursor = decoder.raw_decode(text, cursor)
            except json.JSONDecodeError:
                return []
            parsed_items.append(parsed)

    tool_calls = []
    for parsed in parsed_items:
        try:
            tool_calls.append(normalize_tool_call(parsed))
        except ValueError:
            return []
    return tool_calls


def render_qwen_xml(tool_call: dict) -> str:
    """Render one canonical call for the existing Qwen-oriented evaluator."""
    normalized = normalize_tool_call(tool_call)
    parts = [f'<tool_call>\n<function={normalized["name"]}>']
    for name, value in normalized['arguments'].items():
        if isinstance(value, (dict, list, bool)) or value is None:
            value = json.dumps(value, ensure_ascii=False)
        parts.append(f'<parameter={name}>\n{value}\n</parameter>')
    parts.append('</function>\n</tool_call>')
    return '\n'.join(parts)
