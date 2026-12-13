from __future__ import annotations

import json
import math
import re
from collections import Counter
from difflib import SequenceMatcher
from typing import Any

_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_'-]*|\d+(?:\.\d+)?")
_NUM_RE = re.compile(r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?")


def normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str) -> list[str]:
    return [m.group(0).lower() for m in _TOKEN_RE.finditer(text)]


def normalize_for_compare(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9.\-+]+", " ", text)
    return normalize_space(text)


def similarity(a: str, b: str) -> float:
    a_norm = normalize_for_compare(a)
    b_norm = normalize_for_compare(b)
    if not a_norm and not b_norm:
        return 1.0
    if not a_norm or not b_norm:
        return 0.0
    return SequenceMatcher(None, a_norm, b_norm).ratio()


def jaccard_tokens(a: str, b: str) -> float:
    sa = set(tokenize(a))
    sb = set(tokenize(b))
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def extract_json(text: str) -> Any:
    """Extract JSON from a model response, accepting fenced JSON blocks."""
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped, flags=re.I)
        stripped = re.sub(r"\s*```$", "", stripped)
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        pass

    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(stripped[start : end + 1])
        except json.JSONDecodeError:
            pass

    start = stripped.find("[")
    end = stripped.rfind("]")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(stripped[start : end + 1])
        except json.JSONDecodeError:
            pass
    raise ValueError("Could not extract JSON from model response")


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def zscore(values: list[float]) -> list[float]:
    if not values:
        return []
    mean = sum(values) / len(values)
    var = sum((x - mean) ** 2 for x in values) / max(len(values), 1)
    std = math.sqrt(var)
    if std < 1e-12:
        return [0.0 for _ in values]
    return [(x - mean) / std for x in values]


def minmax(values: list[float]) -> list[float]:
    if not values:
        return []
    lo = min(values)
    hi = max(values)
    if abs(hi - lo) < 1e-12:
        return [0.5 for _ in values]
    return [(x - lo) / (hi - lo) for x in values]


def extract_last_number(text: str) -> str | None:
    matches = _NUM_RE.findall(text.replace(",", ""))
    if not matches:
        return None
    return matches[-1]


def normalize_answer(text: str, task_type: str = "general") -> str:
    text = text.strip()
    if task_type in {"math", "math_reasoning"}:
        number = extract_last_number(text)
        if number is not None:
            return number.rstrip("0").rstrip(".") if "." in number else number
    if task_type in {"commonsense", "multiple_choice"}:
        m = re.search(r"\b([A-E])\b", text.strip(), flags=re.I)
        if m:
            return m.group(1).upper()
        yn = re.search(r"\b(yes|no|true|false)\b", text.strip(), flags=re.I)
        if yn:
            value = yn.group(1).lower()
            return "yes" if value == "true" else "no" if value == "false" else value
    return normalize_for_compare(text)


def majority_fraction(items: list[str]) -> float:
    if not items:
        return 0.0
    counts = Counter(items)
    return counts.most_common(1)[0][1] / len(items)


_YN_WORD = r"(yes|no|true|false)"
_YN_ANSWER_RE = re.compile(
    r"(?:final answer|answer|conclusion|verdict|final)\s*(?:is|:|=)?\s*[\*\"'`~_\[\(]*\b" + _YN_WORD + r"\b",
    flags=re.I,
)
_YN_BOXED_RE = re.compile(r"\\boxed\{\s*\\?(?:text\{)?\s*" + _YN_WORD, flags=re.I)
_YN_LEAD_RE = re.compile(r"^[\s\*\#>_`~\[\)\.]*" + _YN_WORD + r"\b", flags=re.I)
_YN_ANY_RE = re.compile(r"\b" + _YN_WORD + r"\b", flags=re.I)


def _yn_norm(word: str) -> str:
    word = word.lower()
    return {"true": "yes", "false": "no"}.get(word, word)


def extract_yes_no(text: str) -> str | None:
    """Read the final committed yes/no answer from a model response.

    Resolution order: explicit answer marker (last match), boxed answer,
    leading word, leading word of the last line, then a unique yes/no in the
    whole text or in the final sentence. Returns None when the response never
    commits to yes or no.
    """
    if not text:
        return None
    if "</think>" in text:
        tail = text.rsplit("</think>", 1)[1]
        if tail.strip():
            text = tail
    hits = list(_YN_ANSWER_RE.finditer(text))
    if hits:
        return _yn_norm(hits[-1].group(1))
    hits = list(_YN_BOXED_RE.finditer(text))
    if hits:
        return _yn_norm(hits[-1].group(1))
    lead = _YN_LEAD_RE.match(text)
    if lead:
        return _yn_norm(lead.group(1))
    lines = [line for line in text.strip().splitlines() if line.strip()]
    if lines:
        lead = _YN_LEAD_RE.match(lines[-1])
        if lead:
            return _yn_norm(lead.group(1))
    found = {_yn_norm(m.group(1)) for m in _YN_ANY_RE.finditer(text)}
    if len(found) == 1:
        return found.pop()
    if lines:
        for sentence in reversed(re.split(r"(?<=[.!?])\s+", lines[-1])):
            found = {_yn_norm(m.group(1)) for m in _YN_ANY_RE.finditer(sentence)}
            if len(found) == 1:
                return found.pop()
    return None
