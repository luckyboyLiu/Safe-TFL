from __future__ import annotations

import re
from collections import Counter

from .llm import ChatClient
from .prompts import faithfulness_prompt
from .text import extract_json, jaccard_tokens, similarity


_NUM_RE = re.compile(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?")
_NUMBER_WORDS = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
    "thirteen": "13",
    "fourteen": "14",
    "fifteen": "15",
    "sixteen": "16",
    "seventeen": "17",
    "eighteen": "18",
    "nineteen": "19",
    "twenty": "20",
    "thirty": "30",
    "forty": "40",
    "fifty": "50",
    "sixty": "60",
    "seventy": "70",
    "eighty": "80",
    "ninety": "90",
    "hundred": "100",
    "thousand": "1000",
    "half": "0.5",
    "quarter": "0.25",
    "quarters": "0.25",
    "twice": "2",
    "double": "2",
    "triple": "3",
}


def _number_counter(text: str) -> Counter[str]:
    nums = Counter(n.replace(",", "") for n in _NUM_RE.findall(text))
    for tok in re.findall(r"[A-Za-z]+", text.replace("-", " ").lower()):
        value = _NUMBER_WORDS.get(tok)
        if value is not None:
            nums[value] += 1
    return nums


def numeric_constraint_score(original: str, candidate: str, task_type: str) -> float:
    orig = _number_counter(original)
    cand = _number_counter(candidate)
    if not orig and not cand:
        return 1.0
    if not orig or not cand:
        return 0.0
    overlap = sum(min(orig[key], cand[key]) for key in orig.keys() | cand.keys())
    f1 = (2.0 * overlap) / (sum(orig.values()) + sum(cand.values()))
    if orig == cand:
        return 1.0
    if task_type in {"math", "math_reasoning"}:
        # In math tasks, dropping or merging a repeated quantity usually
        # changes the computation even if a generic LLM judge calls the
        # paraphrase equivalent. Treat this as severe semantic drift.
        return min(f1, 0.25)
    return f1


def heuristic_faithfulness(original: str, candidate: str) -> float:
    # Mix sequence and token overlap. This is only a cheap guard; use LLM judge for strict experiments.
    return max(0.0, min(1.0, 0.45 * similarity(original, candidate) + 0.55 * jaccard_tokens(original, candidate)))


def judge_faithfulness(client: ChatClient | None, original: str, candidate: str, task_type: str) -> tuple[float, dict]:
    constraint = numeric_constraint_score(original, candidate, task_type)
    if client is None:
        score = min(heuristic_faithfulness(original, candidate), constraint)
        return score, {"mode": "heuristic", "numeric_constraint": constraint}
    messages = [
        {"role": "system", "content": "You judge semantic equivalence conservatively."},
        {"role": "user", "content": faithfulness_prompt(original, candidate, task_type)},
    ]
    try:
        raw = client.chat(messages, temperature=0.0, max_tokens=512)
        payload = extract_json(raw)
        faithful = bool(payload.get("faithful", False))
        score = float(payload.get("score", 0.0))
        if not faithful:
            score = min(score, 0.49)
        score = min(max(0.0, min(1.0, score)), constraint)
        return score, {"mode": "llm", "raw": payload, "numeric_constraint": constraint}
    except Exception as exc:
        score = min(heuristic_faithfulness(original, candidate), constraint)
        return score, {"mode": "heuristic_fallback", "error": str(exc), "numeric_constraint": constraint}
