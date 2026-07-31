"""Thin adapter around official BFCL multi-turn backend/checker code."""

from __future__ import annotations

import copy
import importlib
import inspect
from dataclasses import dataclass
from typing import Any, Callable


EXECUTOR_MODULE_CANDIDATES = [
    "bfcl_eval.eval_checker.multi_turn_eval.multi_turn_utils",
    "bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker",
    "bfcl_eval.eval_checker.multi_turn_eval.func_source_code",
]

CHECKER_MODULE_CANDIDATES = [
    "bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker",
]

MAPPING_MODULE_CANDIDATES = [
    "bfcl_eval.eval_checker.multi_turn_eval.func_source_code",
    "bfcl_eval.eval_checker.multi_turn_eval.multi_turn_utils",
    "bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker",
]


class OfficialBFCLUnavailable(RuntimeError):
    pass


@dataclass
class OfficialBFCLBackend:
    execute_multi_turn_func_call: Callable[..., Any]
    multi_turn_checker: Callable[..., Any] | None
    multi_turn_irrelevance_checker: Callable[..., Any] | None
    class_file_path_mapping: Any
    model_name: str = "bfcl_multiturn_diag"

    def new_state(self, initial_config: dict[str, Any]) -> dict[str, Any]:
        return copy.deepcopy(initial_config)

    def execute(self, executable_call: str, task: Any, state: dict[str, Any]) -> dict[str, Any]:
        execution_results, _instances = self.execute_multi_turn_func_call(
            func_call_list=[executable_call],
            initial_config=task.initial_config,
            involved_classes=task.involved_classes,
            model_name=self.model_name,
            test_entry_id=task.task_id,
            long_context=("long_context" in task.category or "composite" in task.category),
            is_evaL_run=False,
        )
        return {"observation": execution_results, "state": state}

    def check_task(self, trajectory: dict[str, Any], task: Any) -> Any:
        if self.multi_turn_checker is None:
            return None
        model_result = decoded_calls_by_turn(trajectory)
        return self.multi_turn_checker(
            multi_turn_model_result_list_decoded=model_result,
            multi_turn_ground_truth_list=task.ground_truth or [],
            test_entry=task.raw,
            test_category=task.category,
            model_name=self.model_name,
        )


def decoded_calls_by_turn(trajectory: dict[str, Any]) -> list[list[list[str]]]:
    decoded: list[list[list[str]]] = []
    for turn in trajectory.get("turns", []):
        turn_steps: list[list[str]] = []
        for step in turn.get("steps", []):
            calls = []
            for call in step.get("calls", []):
                executable = call.get("executable")
                if executable:
                    calls.append(executable)
            if calls:
                turn_steps.append(calls)
        decoded.append(turn_steps)
    return decoded


def load_official_backend(required: bool = True) -> OfficialBFCLBackend | None:
    try:
        importlib.import_module("bfcl_eval")
    except Exception as exc:
        message = (
            "Official BFCL package is not importable as 'bfcl_eval'. "
            "Install the official BFCL evaluator or add it to PYTHONPATH; "
            "this harness does not provide a mock executor/checker."
        )
        if required:
            raise OfficialBFCLUnavailable(message) from exc
        return None

    executor = find_symbol("execute_multi_turn_func_call", EXECUTOR_MODULE_CANDIDATES)
    checker = find_symbol("multi_turn_checker", CHECKER_MODULE_CANDIDATES, required=False)
    irrelevance_checker = find_symbol(
        "multi_turn_irrelevance_checker", CHECKER_MODULE_CANDIDATES, required=False
    )
    mapping = find_symbol("CLASS_FILE_PATH_MAPPING", MAPPING_MODULE_CANDIDATES, required=False)

    if executor is None:
        searched = ", ".join(EXECUTOR_MODULE_CANDIDATES)
        raise OfficialBFCLUnavailable(
            "Could not find official execute_multi_turn_func_call. "
            f"Searched modules: {searched}"
        )

    return OfficialBFCLBackend(
        execute_multi_turn_func_call=executor,
        multi_turn_checker=checker,
        multi_turn_irrelevance_checker=irrelevance_checker,
        class_file_path_mapping=mapping,
    )


def find_symbol(name: str, module_names: list[str], required: bool = True) -> Any:
    errors: list[str] = []
    for module_name in module_names:
        try:
            module = importlib.import_module(module_name)
        except Exception as exc:
            errors.append(f"{module_name}: {type(exc).__name__}: {exc}")
            continue
        if hasattr(module, name):
            return getattr(module, name)
    if required:
        raise OfficialBFCLUnavailable(f"Missing official BFCL symbol {name}; import errors: {errors}")
    return None


def call_with_supported_kwargs(func: Callable[..., Any], kwargs: dict[str, Any]) -> Any:
    signature = inspect.signature(func)
    parameters = signature.parameters
    accepts_var_kwargs = any(
        param.kind == inspect.Parameter.VAR_KEYWORD for param in parameters.values()
    )

    if accepts_var_kwargs:
        return func(**kwargs)

    positional_args = []
    keyword_args = {}
    missing = []
    for name, param in parameters.items():
        if param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            if name in kwargs:
                if param.kind == inspect.Parameter.POSITIONAL_ONLY:
                    positional_args.append(kwargs[name])
                else:
                    keyword_args[name] = kwargs[name]
            elif param.default is inspect.Parameter.empty:
                missing.append(name)
        elif param.kind == inspect.Parameter.KEYWORD_ONLY:
            if name in kwargs:
                keyword_args[name] = kwargs[name]
            elif param.default is inspect.Parameter.empty:
                missing.append(name)

    if missing:
        raise OfficialBFCLUnavailable(
            f"Cannot bind official BFCL function {func.__module__}.{func.__name__}"
            f"{signature}; missing required parameters: {missing}"
        )
    return func(*positional_args, **keyword_args)


def normalize_execution_result(result: Any, state: dict[str, Any]) -> dict[str, Any]:
    if isinstance(result, dict):
        next_state = result.get("state") or result.get("config") or result.get("initial_config") or state
        return {"observation": result, "state": next_state}
    if isinstance(result, tuple):
        observation = result[0] if result else None
        next_state = result[1] if len(result) > 1 and isinstance(result[1], dict) else state
        return {"observation": observation, "state": next_state}
    return {"observation": result, "state": state}
