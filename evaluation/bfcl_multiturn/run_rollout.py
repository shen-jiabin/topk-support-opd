"""Run BFCL v4 multi-turn rollout diagnostics against an existing server."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from bfcl_data import BFCLTask, allowed_tool_names_for_turn, load_function_docs, load_tasks, tool_docs_for_turn
    from metrics import write_summary_files
    from official_backends import OfficialBFCLUnavailable, load_official_backend
    from local_strict_client import LocalStrictChatClient
    from openai_client import OpenAIChatClient
    from qwen_xml import ParsedToolCall, parse_tool_calls
else:
    from .bfcl_data import BFCLTask, allowed_tool_names_for_turn, load_function_docs, load_tasks, tool_docs_for_turn
    from .metrics import write_summary_files
    from .official_backends import OfficialBFCLUnavailable, load_official_backend
    from .local_strict_client import LocalStrictChatClient
    from .openai_client import OpenAIChatClient
    from .qwen_xml import ParsedToolCall, parse_tool_calls


TOOL_PROMPT_PREFIX = """# Tools

You have access to the following functions:

<tools>
{tools_json}
</tools>

If you choose to call a function ONLY reply in the following format with NO suffix:

<tool_call>
<function=example_function_name>
<parameter=example_parameter_1>
value_1
</parameter>
<parameter=example_parameter_2>
This is the value for the second parameter
that can span
multiple lines
</parameter>
</function>
</tool_call>

<IMPORTANT>
Reminder:
- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags
- Required parameters MUST be specified
- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after
- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls
</IMPORTANT>"""


def project_root_from_script() -> Path:
    return Path(__file__).resolve().parents[2]


def parse_categories(value: str | None) -> list[str] | None:
    if not value:
        return None
    return [item.strip() for item in value.split(",") if item.strip()]


def build_messages_with_tools(
    history: list[dict[str, str]],
    tools: list[dict[str, Any]],
) -> list[dict[str, str]]:
    tools_json = "\n".join(json.dumps(tool, ensure_ascii=False) for tool in tools)
    system_content = TOOL_PROMPT_PREFIX.format(tools_json=tools_json)
    messages = [{"role": "system", "content": system_content}]
    messages.extend(history)
    return messages


def tool_response_message(observation: Any) -> dict[str, str]:
    if isinstance(observation, str):
        content = observation
    else:
        content = json.dumps(observation, ensure_ascii=False)
    return {"role": "user", "content": f"<tool_response>\n{content}\n</tool_response>"}


def serialize_call(call: ParsedToolCall) -> dict[str, Any]:
    return {
        "name": call.name,
        "arguments": call.arguments,
        "raw": call.raw,
        "executable": call.executable,
    }


def run_task(
    task: BFCLTask,
    all_docs: dict[str, dict[str, Any]],
    client: OpenAIChatClient,
    backend: Any,
    max_tokens: int,
    temperature: float,
    top_p: float,
    max_steps_per_turn: int,
) -> dict[str, Any]:
    history: list[dict[str, str]] = []
    backend_state = backend.new_state(task.initial_config)
    trajectory: dict[str, Any] = {
        "task_id": task.task_id,
        "category": task.category,
        "path": task.path,
        "involved_classes": task.involved_classes,
        "excluded_function": task.excluded_function,
        "missed_function": task.missed_function,
        "ground_truth": task.ground_truth,
        "turns": [],
    }

    for turn_index, user_messages in enumerate(task.question_turns):
        turn_record: dict[str, Any] = {
            "turn_index": turn_index,
            "user_messages": user_messages,
            "steps": [],
            "max_step_hit": False,
            "final_answer": False,
            "skipped_empty_turn": False,
        }
        trajectory["turns"].append(turn_record)

        if not user_messages:
            turn_record["skipped_empty_turn"] = True
            continue

        for message in user_messages:
            history.append(message)

        allowed_tools = allowed_tool_names_for_turn(task, turn_index)
        tools = tool_docs_for_turn(task, all_docs, turn_index)

        for step_index in range(max_steps_per_turn):
            messages = build_messages_with_tools(history, tools)
            step_record: dict[str, Any] = {
                "step_index": step_index,
                "allowed_tools": sorted(allowed_tools),
                "raw_output": "",
                "calls": [],
                "parse_errors": [],
                "execution_results": [],
                "errors": [],
                "invalid_tool_call": False,
            }
            turn_record["steps"].append(step_record)

            try:
                output = client.chat_completion(
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                )
            except Exception as exc:
                step_record["errors"].append(f"model_request_error: {type(exc).__name__}: {exc}")
                break

            step_record["raw_output"] = output
            calls, parse_errors = parse_tool_calls(output, allowed_tools)
            step_record["parse_errors"] = parse_errors
            step_record["calls"] = [serialize_call(call) for call in calls]
            step_record["invalid_tool_call"] = bool(parse_errors)

            if parse_errors or not calls:
                if output.strip():
                    turn_record["final_answer"] = not parse_errors
                    history.append({"role": "assistant", "content": output})
                break

            history.append({"role": "assistant", "content": output})

            for call in calls:
                try:
                    execution = backend.execute(call.executable, task, backend_state)
                    backend_state = execution["state"]
                    observation = execution["observation"]
                    result_record = {
                        "call": call.executable,
                        "observation": observation,
                    }
                    step_record["execution_results"].append(result_record)
                    history.append(tool_response_message(observation))
                except Exception as exc:
                    error = f"execution_error: {type(exc).__name__}: {exc}"
                    step_record["errors"].append(error)
                    history.append(tool_response_message({"error": error}))
                    break
            else:
                continue
            break
        else:
            turn_record["max_step_hit"] = True

    try:
        official_check = backend.check_task(trajectory, task)
    except Exception as exc:
        official_check = {"error": f"{type(exc).__name__}: {exc}"}
    trajectory["official_check"] = official_check
    return trajectory


def write_rollout(path: Path, trajectory: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(trajectory, ensure_ascii=False, default=str) + "\n")


def default_output_dir() -> Path:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    return project_root_from_script() / "outputs" / "bfcl_multiturn" / stamp


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=Path, default=project_root_from_script() / "data/raw/bfcl_v4")
    parser.add_argument("--base_url", help="OpenAI-compatible base URL, e.g. http://127.0.0.1:8721/v1")
    parser.add_argument("--port", type=int, help="OpenAI-compatible server port on 127.0.0.1")
    parser.add_argument("--model", help="Served model id; defaults to /models discovery")
    parser.add_argument("--local_model_path", help="Run a local transformers decoder instead of an OpenAI-compatible server")
    parser.add_argument("--local_dtype", default="bfloat16", choices=["auto", "bfloat16", "float16", "float32"])
    parser.add_argument("--local_device_map", default="auto")
    parser.add_argument("--tool_entry_token_id", type=int, default=248058)
    parser.add_argument("--first_token_tool_bias", type=float, default=0.0)
    parser.add_argument("--output_dir", type=Path, default=None)
    parser.add_argument("--categories", help="Comma-separated categories; defaults to all multi-turn categories")
    parser.add_argument("--limit", type=int, help="Maximum total tasks to run")
    parser.add_argument("--limit_per_category", type=int, help="Maximum tasks to load from each selected category")
    parser.add_argument("--max_tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--max_steps_per_turn", type=int, default=5)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing rollout files")
    args = parser.parse_args()

    if not args.local_model_path and not args.base_url and args.port is None:
        parser.error("Provide --local_model_path, --base_url, or --port")
    if args.local_model_path and (args.base_url or args.port is not None):
        parser.error("--local_model_path cannot be combined with --base_url or --port")

    try:
        backend = load_official_backend(required=True)
    except OfficialBFCLUnavailable as exc:
        raise SystemExit(f"ERROR: {exc}") from exc

    categories = parse_categories(args.categories)
    all_docs = load_function_docs(args.data_root)
    tasks = load_tasks(
        args.data_root,
        categories=categories,
        limit=args.limit,
        limit_per_category=args.limit_per_category,
    )
    output_dir = args.output_dir or default_output_dir()
    output_dir.mkdir(parents=True, exist_ok=True)
    rollout_path = output_dir / "bfcl_multiturn_rollouts.jsonl"
    if rollout_path.exists():
        if not args.overwrite:
            raise SystemExit(f"ERROR: {rollout_path} already exists; pass --overwrite to replace it")
        rollout_path.unlink()

    if args.local_model_path:
        client = LocalStrictChatClient(
            model_path=args.local_model_path,
            dtype=args.local_dtype,
            device_map=args.local_device_map,
            tool_entry_token_id=args.tool_entry_token_id,
            first_token_tool_bias=args.first_token_tool_bias,
        )
    elif args.base_url:
        client = OpenAIChatClient(args.base_url, model=args.model, timeout=args.timeout)
    else:
        client = OpenAIChatClient.from_port(args.port, model=args.model, timeout=args.timeout)

    print(f"Loaded {len(tasks)} BFCL multi-turn tasks")
    if args.local_model_path:
        print(f"Local model: {args.local_model_path}")
        print(f"First-token tool bias: {args.first_token_tool_bias}")
        print(f"Tool-entry token id: {args.tool_entry_token_id}")
    else:
        print(f"Server: {client.base_url}")
        print(f"Model: {client.model}")
    print(f"Output: {output_dir}")

    rollouts: list[dict[str, Any]] = []
    for index, task in enumerate(tasks, start=1):
        print(f"[{index}/{len(tasks)}] {task.category}:{task.task_id}", flush=True)
        trajectory = run_task(
            task=task,
            all_docs=all_docs,
            client=client,
            backend=backend,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            max_steps_per_turn=args.max_steps_per_turn,
        )
        rollouts.append(trajectory)
        write_rollout(rollout_path, trajectory)

    write_summary_files(output_dir, rollouts)
    print(f"Wrote {rollout_path}")
    print(f"Wrote {output_dir / 'bfcl_multiturn_loop_summary.json'}")
    print(f"Wrote {output_dir / 'bfcl_multiturn_loop_report.md'}")


if __name__ == "__main__":
    main()
