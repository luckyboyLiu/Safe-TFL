from __future__ import annotations

from typing import List

from .llm import ChatClient
from .prompts import candidate_generation_prompt
from .text import extract_json, normalize_space
from .types import Candidate


def heuristic_candidates(input_text: str, task_type: str, n: int = 6, include_original: bool = True) -> list[Candidate]:
    candidates: list[Candidate] = []
    if include_original:
        candidates.append(Candidate(id="original", text=normalize_space(input_text), source="original"))
    normalized = normalize_space(input_text)
    templates = [
        ("plain", f"Answer this {task_type} task: {normalized}"),
        ("structured", f"Task type: {task_type}\nGiven:\n{normalized}\nQuestion: provide the requested answer."),
        ("exam", f"Problem. {normalized}\nFind the answer."),
        ("minimal", normalized),
        ("model_native", f"We need solve the following {task_type} problem.\nInput: {normalized}\nRequired output: final answer only."),
    ]
    seen = {c.text for c in candidates}
    for source, text in templates:
        text = normalize_space(text.replace("\n", "\n"))
        if text in seen:
            continue
        seen.add(text)
        candidates.append(Candidate(id=f"heuristic_{len(candidates)}", text=text, source=source))
        if len(candidates) >= n:
            break
    return candidates[:n]


def generate_candidates(
    client: ChatClient | None,
    input_text: str,
    task_type: str,
    n: int = 8,
    include_original: bool = True,
    temperature: float = 0.7,
    max_tokens: int | None = None,
) -> list[Candidate]:
    if client is None:
        return heuristic_candidates(input_text, task_type, n=n, include_original=include_original)

    messages = [
        {"role": "system", "content": "You generate semantic-preserving input rewrites for LLM inference."},
        {"role": "user", "content": candidate_generation_prompt(input_text, task_type, n=n)},
    ]
    try:
        token_budget = max_tokens if max_tokens is not None else max(512, min(2048, 220 * n))
        raw = client.chat(messages, temperature=temperature, max_tokens=token_budget)
        payload = extract_json(raw)
    except Exception:
        return heuristic_candidates(input_text, task_type, n=n, include_original=include_original)

    rows = payload if isinstance(payload, list) else []
    candidates: List[Candidate] = []
    seen: set[str] = set()
    if include_original:
        original = normalize_space(input_text)
        candidates.append(Candidate(id="original", text=original, source="original"))
        seen.add(original)

    for row in rows:
        if isinstance(row, dict):
            text = str(row.get("text", "")).strip()
            source = str(row.get("transformation", "llm"))
            metadata = {k: v for k, v in row.items() if k not in {"text", "transformation"}}
        else:
            text = str(row).strip()
            source = "llm"
            metadata = {}
        text = normalize_space(text)
        if not text or text in seen:
            continue
        seen.add(text)
        candidates.append(Candidate(id=f"cand_{len(candidates)}", text=text, source=source, metadata=metadata))
        if len(candidates) >= n:
            break

    if len(candidates) < min(n, 3):
        for cand in heuristic_candidates(input_text, task_type, n=n, include_original=include_original):
            if cand.text not in seen:
                candidates.append(cand)
                seen.add(cand.text)
            if len(candidates) >= n:
                break
    return candidates[:n]
