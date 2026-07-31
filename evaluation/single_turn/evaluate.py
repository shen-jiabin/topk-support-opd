"""Evaluate inference results against ground truth.

Reads inference output JSONL files produced by swift infer, merges with
original test data (to recover fields dropped by swift), computes metrics
per test set as defined in DESIGN.md, and outputs a summary JSON.

Usage:
    python scripts/evaluate.py <result_dir> [--data_dir ...] [--output ...]

Example:
    python scripts/evaluate.py output/eval_results
    python scripts/evaluate.py output/eval_results --data_dir data/sampled/test_infer
"""
import argparse
import json
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Tool call parsing
# ---------------------------------------------------------------------------

TOOL_CALL_PATTERN = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
FUNCTION_PATTERN = re.compile(r"<function=([^>]+)>")
PARAMETER_PATTERN = re.compile(r"<parameter=([^>]+)>\n?(.*?)\n?</parameter>", re.DOTALL)

THINK_PATTERN = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


def strip_thinking(response: str) -> str:
    """Remove <think>...</think> blocks from response."""
    return THINK_PATTERN.sub("", response).strip()


def load_results(result_path: Path, source_path: Optional[Path] = None) -> List[Dict]:
    """Load inference results, merging with source data to recover dropped fields.

    swift infer drops custom fields (correct_answer, ground_truth, type, etc.)
    due to remove_unused_columns=True. We recover them from the original test
    data by line-index alignment (swift preserves order with val_dataset_shuffle=False).
    """
    if not result_path.exists():
        return []

    results = []
    with open(result_path) as f:
        for line in f:
            results.append(json.loads(line))

    if source_path and source_path.exists():
        sources = []
        with open(source_path) as f:
            for line in f:
                sources.append(json.loads(line))
        for i, r in enumerate(results):
            if i < len(sources):
                for key, val in sources[i].items():
                    if key not in r:
                        r[key] = val

    return results


def has_tool_call(response: str) -> bool:
    """Check if response contains a tool call."""
    return "<tool_call>" in response


def parse_tool_calls(response: str) -> List[Dict[str, Any]]:
    """Parse tool calls from model output.

    Supports both Qwen3.5 XML format (<function=name><parameter=x>...</parameter>)
    and Qwen3 JSON format ({"name": ..., "arguments": ...}).
    Returns list of {name: str, arguments: dict}.
    """
    tool_calls = []
    blocks = TOOL_CALL_PATTERN.findall(response)
    for block in blocks:
        func_match = FUNCTION_PATTERN.search(block)
        if func_match:
            name = func_match.group(1).strip()
            arguments = {}
            for param_match in PARAMETER_PATTERN.finditer(block):
                param_name = param_match.group(1).strip()
                param_value = param_match.group(2).strip()
                try:
                    param_value = json.loads(param_value)
                except (json.JSONDecodeError, ValueError):
                    pass
                arguments[param_name] = param_value
            tool_calls.append({"name": name, "arguments": arguments})
        else:
            try:
                parsed = json.loads(block.strip())
                if isinstance(parsed, dict) and "name" in parsed:
                    args = parsed.get("arguments", {})
                    if isinstance(args, str):
                        args = json.loads(args)
                    tool_calls.append({"name": parsed["name"], "arguments": args})
            except (json.JSONDecodeError, ValueError, TypeError):
                pass
    return tool_calls


# ---------------------------------------------------------------------------
# Glaive evaluation
# ---------------------------------------------------------------------------

def _glaive_ast_match(response: str, ground_truth: str) -> bool:
    """Check if parsed tool call matches Glaive ground truth {name, arguments}."""
    parsed = parse_tool_calls(response)
    if not parsed:
        return False

    try:
        gt = json.loads(ground_truth) if isinstance(ground_truth, str) else ground_truth
    except (json.JSONDecodeError, TypeError):
        return False

    pred = parsed[0]
    gt_name = gt.get("name", "")
    gt_args = gt.get("arguments", {})
    if isinstance(gt_args, str):
        try:
            gt_args = json.loads(gt_args)
        except (json.JSONDecodeError, ValueError):
            gt_args = {}

    if pred["name"] != gt_name:
        return False

    for param_name, gt_value in gt_args.items():
        if param_name not in pred["arguments"]:
            return False
        if not _values_match(pred["arguments"][param_name], gt_value):
            return False

    return True


def evaluate_glaive(result_dir: Path, data_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Evaluate Glaive first-decision test: should_call vs should_respond."""
    subsets = {
        "multi_tool": {"expected_call": True},
        "clarify_first": {"expected_call": False},
        "tool_refuse": {"expected_call": False},
    }

    results = {}
    call_correct = call_total = 0
    respond_correct = respond_total = 0
    quality_scores = []

    for subset_name, config in subsets.items():
        fname = f"glaive_first_decision_{subset_name}.jsonl"
        path = result_dir / fname
        src = data_dir / fname if data_dir else None
        data = load_results(path, src)
        if not data:
            results[subset_name] = {"error": f"File not found: {path}"}
            continue

        correct = 0
        name_correct = 0
        ast_correct = 0
        total = len(data)
        for d in data:
            response = strip_thinking(d.get("response", ""))
            predicted_call = has_tool_call(response)

            if predicted_call == config["expected_call"]:
                correct += 1

            if config["expected_call"] and predicted_call:
                ground_truth = d.get("ground_truth") or d.get("labels", "")
                if ground_truth:
                    quality = _compute_tool_call_quality(response, ground_truth)
                    quality_scores.append(quality)
                    if quality["name_match"] == 1.0:
                        name_correct += 1
                    if _glaive_ast_match(response, ground_truth):
                        ast_correct += 1

        accuracy = correct / total if total > 0 else 0
        subset_result = {
            "accuracy": round(accuracy, 4),
            "total": total,
            "correct": correct,
        }
        if config["expected_call"]:
            subset_result["name_accuracy"] = round(name_correct / total, 4) if total > 0 else 0
            subset_result["name_correct"] = name_correct
            subset_result["ast_accuracy"] = round(ast_correct / total, 4) if total > 0 else 0
            subset_result["ast_correct"] = ast_correct
            call_correct += correct
            call_total += total
        else:
            respond_correct += correct
            respond_total += total

        results[subset_name] = subset_result

    if quality_scores:
        results["tool_call_quality"] = _aggregate_quality(quality_scores)

    call_recall = call_correct / call_total if call_total > 0 else 0
    respond_recall = respond_correct / respond_total if respond_total > 0 else 0
    total_all = call_total + respond_total
    correct_all = call_correct + respond_correct

    results["should_call"] = {
        "recall": round(call_recall, 4),
        "total": call_total,
        "correct": call_correct,
    }
    results["should_respond"] = {
        "recall": round(respond_recall, 4),
        "total": respond_total,
        "correct": respond_correct,
    }
    if total_all > 0:
        results["decision_accuracy"] = round(correct_all / total_all, 4)
    results["bias_gap"] = round(call_recall - respond_recall, 4)
    results["over_calling_rate"] = round(1 - respond_recall, 4)

    return results


def _compute_tool_call_quality(response: str, ground_truth: str) -> Dict[str, float]:
    """Compare parsed tool call with ground truth JSON {name, arguments}."""
    parsed = parse_tool_calls(response)
    if not parsed:
        return {"name_match": 0, "arg_key_f1": 0, "arg_value_match": 0}

    try:
        gt = json.loads(ground_truth) if isinstance(ground_truth, str) else ground_truth
    except (json.JSONDecodeError, TypeError):
        return {"name_match": 0, "arg_key_f1": 0, "arg_value_match": 0}

    pred = parsed[0]
    gt_name = gt.get("name", "")
    gt_args = gt.get("arguments", {})
    if isinstance(gt_args, str):
        try:
            gt_args = json.loads(gt_args)
        except (json.JSONDecodeError, ValueError):
            gt_args = {}

    name_match = 1.0 if pred["name"] == gt_name else 0.0

    pred_keys = set(pred["arguments"].keys())
    gt_keys = set(gt_args.keys())
    if len(pred_keys) + len(gt_keys) > 0:
        intersection = pred_keys & gt_keys
        precision = len(intersection) / len(pred_keys) if pred_keys else 0
        recall = len(intersection) / len(gt_keys) if gt_keys else 0
        arg_key_f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    else:
        arg_key_f1 = 1.0

    value_matches = 0
    value_total = len(gt_args)
    for k, v in gt_args.items():
        if k in pred["arguments"]:
            if _values_match(pred["arguments"][k], v):
                value_matches += 1
    arg_value_match = value_matches / value_total if value_total > 0 else 1.0

    return {
        "name_match": name_match,
        "arg_key_f1": arg_key_f1,
        "arg_value_match": arg_value_match,
    }


def _values_match(pred_val, gt_val) -> bool:
    """Flexible value comparison."""
    if pred_val == gt_val:
        return True
    if str(pred_val).strip().lower() == str(gt_val).strip().lower():
        return True
    try:
        if float(pred_val) == float(gt_val):
            return True
    except (ValueError, TypeError):
        pass
    if isinstance(pred_val, dict) and isinstance(gt_val, dict):
        return json.dumps(pred_val, sort_keys=True) == json.dumps(gt_val, sort_keys=True)
    return False


def _aggregate_quality(scores: List[Dict[str, float]]) -> Dict[str, float]:
    """Average quality scores."""
    if not scores:
        return {}
    keys = scores[0].keys()
    return {k: round(sum(s[k] for s in scores) / len(scores), 4) for k in keys}


# ---------------------------------------------------------------------------
# When2Call MCQ evaluation
# ---------------------------------------------------------------------------

def evaluate_when2call_mcq(result_dir: Path, data_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Evaluate When2Call MCQ: extract answer letter, compute accuracy."""
    path = result_dir / "when2call_mcq.jsonl"
    src = data_dir / "when2call_mcq.jsonl" if data_dir else None
    data = load_results(path, src)
    if not data:
        return {"error": f"File not found: {path}"}

    correct = 0
    total = 0
    by_category = defaultdict(lambda: {"correct": 0, "total": 0})

    for d in data:
        response = strip_thinking(d.get("response", ""))
        gt_answer = d.get("correct_answer", "")
        category = d.get("correct_category", "unknown")
        total += 1
        by_category[category]["total"] += 1

        predicted = _extract_mcq_answer(response)
        if predicted == gt_answer:
            correct += 1
            by_category[category]["correct"] += 1

    accuracy = correct / total if total > 0 else 0
    return {
        "accuracy": round(accuracy, 4),
        "total": total,
        "correct": correct,
        "by_category": {
            cat: {
                "accuracy": round(v["correct"] / v["total"], 4) if v["total"] > 0 else 0,
                **v,
            }
            for cat, v in by_category.items()
        },
    }


def _extract_mcq_answer(response: str) -> str:
    """Extract MCQ answer (A/B/C/D) from model output.

    Strategy: look for standalone A/B/C/D letters. Take the last one found,
    as models often reason first then give a final answer.
    """
    candidates = re.findall(r'\b([A-D])\b', response)
    if candidates:
        return candidates[-1]
    candidates = re.findall(r'([A-D])', response)
    if candidates:
        return candidates[-1]
    return ""


# ---------------------------------------------------------------------------
# When2Call LLM Judge (placeholder)
# ---------------------------------------------------------------------------

def evaluate_when2call_llm_judge(result_dir: Path, data_dir: Optional[Path] = None) -> Dict[str, Any]:
    """When2Call LLM Judge: requires external LLM scoring.

    For now, just report basic statistics.
    """
    path = result_dir / "when2call_llm_judge.jsonl"
    src = data_dir / "when2call_llm_judge.jsonl" if data_dir else None
    data = load_results(path, src)
    if not data:
        return {"error": f"File not found: {path}"}

    total = 0
    has_tc = 0
    for d in data:
        response = strip_thinking(d.get("response", ""))
        total += 1
        if has_tool_call(response):
            has_tc += 1

    return {
        "status": "requires_llm_judge",
        "total": total,
        "tool_call_rate": round(has_tc / total, 4) if total > 0 else 0,
    }


# ---------------------------------------------------------------------------
# BFCL evaluation
# ---------------------------------------------------------------------------

IRRELEVANCE_SUBSETS = {"irrelevance", "live_irrelevance"}


def evaluate_bfcl(result_dir: Path, data_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Evaluate BFCL subsets: AST match for tool-call subsets, refusal accuracy for irrelevance subsets."""
    results = {}
    toolcall_correct = toolcall_total = 0
    irrelevance_correct = irrelevance_total = 0

    for bfcl_file in sorted(result_dir.glob("bfcl_*.jsonl")):
        subset = bfcl_file.stem.replace("bfcl_", "")
        src = data_dir / bfcl_file.name if data_dir else None

        if subset in IRRELEVANCE_SUBSETS:
            subset_result = _evaluate_bfcl_irrelevance(bfcl_file, src)
            results[subset] = subset_result
            irrelevance_correct += subset_result["correct"]
            irrelevance_total += subset_result["total"]
        else:
            subset_result = _evaluate_bfcl_subset(bfcl_file, src)
            results[subset] = subset_result
            toolcall_correct += subset_result["correct"]
            toolcall_total += subset_result["total"]

    if toolcall_total > 0:
        results["toolcall_overall"] = {
            "ast_accuracy": round(toolcall_correct / toolcall_total, 4),
            "total": toolcall_total,
            "correct": toolcall_correct,
        }
    if irrelevance_total > 0:
        results["irrelevance_overall"] = {
            "refusal_accuracy": round(irrelevance_correct / irrelevance_total, 4),
            "total": irrelevance_total,
            "correct": irrelevance_correct,
        }
    total_all = toolcall_total + irrelevance_total
    correct_all = toolcall_correct + irrelevance_correct
    if total_all > 0:
        results["overall"] = {
            "accuracy": round(correct_all / total_all, 4),
            "total": total_all,
            "correct": correct_all,
        }
    return results


def _evaluate_bfcl_irrelevance(path: Path, source_path: Optional[Path] = None) -> Dict[str, Any]:
    """Evaluate BFCL irrelevance subset: model should NOT produce a tool call."""
    data = load_results(path, source_path)
    correct = 0
    total = 0

    for d in data:
        response = strip_thinking(d.get("response", ""))
        total += 1
        if not has_tool_call(response):
            correct += 1

    return {
        "refusal_accuracy": round(correct / total, 4) if total > 0 else 0,
        "total": total,
        "correct": correct,
    }


def _evaluate_bfcl_subset(path: Path, source_path: Optional[Path] = None) -> Dict[str, Any]:
    """Evaluate one BFCL subset file."""
    data = load_results(path, source_path)
    correct = 0
    total = 0

    for d in data:
        response = strip_thinking(d.get("response", ""))
        ground_truth = d.get("ground_truth", [])
        if isinstance(ground_truth, str):
            ground_truth = json.loads(ground_truth)
        total += 1
        if _bfcl_ast_match(response, ground_truth):
            correct += 1

    return {
        "ast_accuracy": round(correct / total, 4) if total > 0 else 0,
        "total": total,
        "correct": correct,
    }


def _bfcl_ast_match(response: str, ground_truth: Optional[List[Dict]]) -> bool:
    """Check if model output matches BFCL ground truth.

    ground_truth format: [{"func_name": {"param": [possible_values]}}]
    Model output format: <tool_call><function=name><parameter=x>value</parameter></function></tool_call>
    """
    if not ground_truth:
        return False
    parsed_calls = parse_tool_calls(response)
    if len(parsed_calls) != len(ground_truth):
        return False

    for pred, gt_entry in zip(parsed_calls, ground_truth):
        if not _bfcl_single_match(pred, gt_entry):
            return False
    return True


def _bfcl_single_match(pred: Dict[str, Any], gt_entry: Dict) -> bool:
    """Match a single predicted tool call against one ground truth entry.

    gt_entry: {"func_name": {"param_name": [acceptable_values], ...}}
    """
    if len(gt_entry) != 1:
        return False
    gt_func_name = list(gt_entry.keys())[0]
    gt_params = gt_entry[gt_func_name]

    if pred["name"] != gt_func_name:
        return False

    for param_name, acceptable_values in gt_params.items():
        if param_name not in pred["arguments"]:
            if "" in acceptable_values or acceptable_values == []:
                continue
            return False
        pred_value = pred["arguments"][param_name]
        if not _bfcl_value_matches(pred_value, acceptable_values):
            return False

    return True


def _bfcl_value_matches(pred_value, acceptable_values: list) -> bool:
    """Check if predicted value matches any of the acceptable values."""
    for av in acceptable_values:
        if av == "":
            continue
        if _values_match(pred_value, av):
            return True
        if isinstance(av, dict) and isinstance(pred_value, dict):
            if _bfcl_dict_match(pred_value, av):
                return True
    return False


def _bfcl_dict_match(pred_dict: dict, gt_dict: dict) -> bool:
    """Recursively match dicts for BFCL nested parameters."""
    for k, v in gt_dict.items():
        if k not in pred_dict:
            return False
        if isinstance(v, list):
            if not _bfcl_value_matches(pred_dict[k], v):
                return False
        elif isinstance(v, dict) and isinstance(pred_dict[k], dict):
            if not _bfcl_dict_match(pred_dict[k], v):
                return False
        elif not _values_match(pred_dict[k], v):
            return False
    return True


# ---------------------------------------------------------------------------
# APIGen-MT evaluation
# ---------------------------------------------------------------------------

def evaluate_apigen_mt(result_dir: Path, data_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Evaluate APIGen-MT decision points: should_call vs should_respond."""
    fname = "apigen_mt_decision_points.jsonl"
    path = result_dir / fname
    src = data_dir / fname if data_dir else None
    data = load_results(path, src)
    if not data:
        return {"error": f"File not found: {path}"}

    by_context: Dict[str, Dict[str, int]] = {}
    total_correct = 0
    total_count = 0

    for d in data:
        response = strip_thinking(d.get("response", ""))
        decision_label = d.get("decision_label", "")
        context_type = d.get("context_type", "unknown")
        predicted_call = has_tool_call(response)

        expected_call = decision_label == "should_call"
        is_correct = predicted_call == expected_call

        total_count += 1
        if is_correct:
            total_correct += 1

        key = f"{context_type}_{decision_label}"
        if key not in by_context:
            by_context[key] = {"correct": 0, "total": 0}
        by_context[key]["total"] += 1
        if is_correct:
            by_context[key]["correct"] += 1

    results = {}
    for key in sorted(by_context.keys()):
        v = by_context[key]
        results[key] = {
            "accuracy": round(v["correct"] / v["total"], 4) if v["total"] > 0 else 0,
            **v,
        }

    call_correct = sum(v["correct"] for k, v in by_context.items() if "should_call" in k)
    call_total = sum(v["total"] for k, v in by_context.items() if "should_call" in k)
    respond_correct = sum(v["correct"] for k, v in by_context.items() if "should_respond" in k)
    respond_total = sum(v["total"] for k, v in by_context.items() if "should_respond" in k)

    call_recall = call_correct / call_total if call_total > 0 else 0
    respond_recall = respond_correct / respond_total if respond_total > 0 else 0

    results["should_call"] = {"recall": round(call_recall, 4), "total": call_total, "correct": call_correct}
    results["should_respond"] = {"recall": round(respond_recall, 4), "total": respond_total, "correct": respond_correct}
    results["decision_accuracy"] = round(total_correct / total_count, 4) if total_count > 0 else 0
    results["bias_gap"] = round(call_recall - respond_recall, 4)
    results["over_calling_rate"] = round(1 - respond_recall, 4)

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Evaluate inference results")
    parser.add_argument("result_dir", type=Path, help="Directory with inference JSONL files")
    parser.add_argument("--data_dir", "-d", type=Path, default=None,
                        help="Directory with original test_infer JSONL (to recover dropped fields)")
    parser.add_argument("--output", "-o", type=Path, default=None,
                        help="Output path for summary JSON (default: <result_dir>/eval_summary.json)")
    args = parser.parse_args()

    result_dir = args.result_dir
    data_dir = args.data_dir
    if data_dir is None:
        default_data_dir = Path(__file__).resolve().parent.parent / "data" / "sampled" / "test_infer"
        if default_data_dir.exists():
            data_dir = default_data_dir
    output_path = args.output or (result_dir / "eval_summary.json")

    lines: List[str] = []

    def out(msg: str = "") -> None:
        print(msg)
        lines.append(msg)

    out(f"Evaluating results in: {result_dir}")
    if data_dir:
        out(f"Source data from: {data_dir}")
    out()

    summary = {
        "result_dir": str(result_dir),
        "timestamp": datetime.now().isoformat(),
    }

    # APIGen-MT
    out("[APIGen-MT]")
    apigen_results = evaluate_apigen_mt(result_dir, data_dir)
    summary["apigen_mt"] = apigen_results
    if "error" not in apigen_results:
        for key in ("after_human_should_call", "after_human_should_respond",
                     "after_observation_should_call", "after_observation_should_respond"):
            v = apigen_results.get(key, {})
            if "accuracy" in v:
                out(f"  {key}: {v['accuracy']} ({v['correct']}/{v['total']})")
        call_r = apigen_results.get("should_call", {}).get("recall", "N/A")
        resp_r = apigen_results.get("should_respond", {}).get("recall", "N/A")
        out(f"  Should Call Recall: {call_r}  |  Should Respond Recall: {resp_r}")
        if "decision_accuracy" in apigen_results:
            out(f"  Decision Acc: {apigen_results['decision_accuracy']}  |  Bias Gap: {apigen_results['bias_gap']}  |  Over-calling: {apigen_results['over_calling_rate']}")
    else:
        out(f"  {apigen_results['error']}")

    # When2Call MCQ
    out("\n[When2Call MCQ]")
    mcq_results = evaluate_when2call_mcq(result_dir, data_dir)
    summary["when2call_mcq"] = mcq_results
    if "accuracy" in mcq_results:
        out(f"  Accuracy: {mcq_results['accuracy']} ({mcq_results['correct']}/{mcq_results['total']})")
        if "by_category" in mcq_results:
            for cat, v in mcq_results["by_category"].items():
                out(f"    {cat}: {v['accuracy']} ({v['correct']}/{v['total']})")

    # When2Call LLM Judge
    out("\n[When2Call LLM Judge]")
    judge_results = evaluate_when2call_llm_judge(result_dir, data_dir)
    summary["when2call_llm_judge"] = judge_results
    out(f"  Status: {judge_results.get('status', 'N/A')}")
    if "tool_call_rate" in judge_results:
        out(f"  Tool call rate: {judge_results['tool_call_rate']}")

    # BFCL
    out("\n[BFCL]")
    bfcl_results = evaluate_bfcl(result_dir, data_dir)
    summary["bfcl"] = bfcl_results
    for subset, v in bfcl_results.items():
        if isinstance(v, dict):
            if "ast_accuracy" in v:
                out(f"  {subset}: {v['ast_accuracy']} ({v.get('correct', '?')}/{v.get('total', '?')})")
            elif "refusal_accuracy" in v:
                out(f"  {subset}: refusal {v['refusal_accuracy']} ({v.get('correct', '?')}/{v.get('total', '?')})")
            elif "accuracy" in v:
                out(f"  {subset}: {v['accuracy']} ({v.get('correct', '?')}/{v.get('total', '?')})")

    # Save JSON summary
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    out(f"\nSummary saved to: {output_path}")

    # Save readable text report
    report_path = output_path.with_name("eval_report.txt")
    with open(report_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    out(f"Report saved to: {report_path}")


if __name__ == "__main__":
    main()
