from __future__ import annotations

import json
from collections import Counter
from typing import Any

from .text import extract_last_number, extract_yes_no, normalize_answer


def target_to_string(target: Any) -> str:
    if target is None:
        return ""
    if isinstance(target, bool):
        return "yes" if target else "no"
    if isinstance(target, (dict, list)):
        return json.dumps(target, ensure_ascii=False, sort_keys=True)
    return str(target)


def exact_match(prediction: str, target: Any, task_type: str) -> bool | None:
    if target is None:
        return None
    target_str = target_to_string(target)
    if task_type in {"math", "math_reasoning"}:
        pred_num = extract_last_number(prediction)
        tgt_num = extract_last_number(target_str)
        if pred_num is None or tgt_num is None:
            return normalize_answer(prediction, task_type) == normalize_answer(target_str, task_type)
        return _to_float(pred_num) == _to_float(tgt_num)
    if task_type in {"commonsense", "multiple_choice"}:
        tgt = normalize_answer(target_str, task_type)
        if tgt.lower() in {"yes", "no"}:
            # Yes/no questions: the option-letter regex in normalize_answer
            # misreads the article "a" in prose responses as option A, so read
            # the final committed yes/no instead.
            pred = extract_yes_no(prediction)
            return pred == tgt.lower() if pred is not None else False
        pred = normalize_answer(prediction, task_type)
        return pred == tgt
    if task_type in {"tool", "tool_calling"}:
        return _tool_call_match(prediction, target)
    return normalize_answer(prediction, task_type) == normalize_answer(target_str, task_type)


def _to_float(text: str) -> float | None:
    try:
        return float(text.replace(",", ""))
    except ValueError:
        return None


def _tool_call_match(prediction: str, target: Any) -> bool:
    """Approximate BFCL-style exactness by checking tool names and required argument values."""
    calls = target if isinstance(target, list) else [target]
    pred = prediction.lower()
    for call in calls:
        if not isinstance(call, dict):
            return normalize_answer(prediction, "tool_calling") == normalize_answer(target_to_string(target), "tool_calling")
        for func_name, args in call.items():
            if str(func_name).lower() not in pred:
                return False
            if not isinstance(args, dict):
                continue
            for arg_name, accepted in args.items():
                accepted_values = accepted if isinstance(accepted, list) else [accepted]
                required_values = [v for v in accepted_values if v not in ("", None)]
                if not required_values:
                    continue
                if str(arg_name).lower() not in pred:
                    return False
                if not any(str(v).lower() in pred for v in required_values):
                    return False
    return True


def summarize_results(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    evaluable = [r for r in rows if r.get("correct") is not None]
    correct = sum(1 for r in evaluable if r.get("correct") is True)
    methods = Counter(r.get("method", "unknown") for r in rows)
    return {
        "total": total,
        "evaluable": len(evaluable),
        "correct": correct,
        "accuracy": correct / len(evaluable) if evaluable else None,
        "methods": dict(methods),
    }
