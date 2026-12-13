from __future__ import annotations

from .llm import ChatClient
from .prompts import perturbation_prompt, solve_prompt
from .text import extract_json, majority_fraction, normalize_answer, normalize_space
from .types import StabilityResult


def heuristic_perturbations(text: str, n: int = 3) -> list[str]:
    base = normalize_space(text)
    variants = [
        base,
        f"Please answer this equivalent task: {base}",
        f"Task: {base}\nReturn the requested final answer.",
    ]
    seen: list[str] = []
    for variant in variants:
        if variant not in seen:
            seen.append(variant)
        if len(seen) >= n:
            break
    return seen


def generate_perturbations(
    client: ChatClient | None,
    text: str,
    task_type: str,
    n: int = 3,
    max_tokens: int | None = None,
) -> list[str]:
    if client is None or n <= 0:
        return []
    messages = [
        {"role": "system", "content": "You create semantic-preserving perturbations without solving tasks."},
        {"role": "user", "content": perturbation_prompt(text, task_type, n=n)},
    ]
    try:
        token_budget = max_tokens if max_tokens is not None else max(256, min(1024, 180 * n))
        raw = client.chat(messages, temperature=0.4, max_tokens=token_budget)
        payload = extract_json(raw)
    except Exception:
        return heuristic_perturbations(text, n=n)
    rows = payload if isinstance(payload, list) else []
    perturbations: list[str] = []
    seen: set[str] = set()
    for row in rows:
        variant = normalize_space(str(row))
        if not variant or variant in seen:
            continue
        seen.add(variant)
        perturbations.append(variant)
        if len(perturbations) >= n:
            break
    if len(perturbations) < n:
        for variant in heuristic_perturbations(text, n=n):
            if variant not in seen:
                perturbations.append(variant)
                seen.add(variant)
            if len(perturbations) >= n:
                break
    return perturbations


def perturbation_stability(
    client: ChatClient | None,
    text: str,
    task_type: str,
    choices: list[dict[str, str]] | None = None,
    n: int = 3,
    generation_max_tokens: int | None = None,
    solve_max_tokens: int = 256,
) -> StabilityResult:
    if client is None or n <= 0:
        return StabilityResult(score=0.0, perturbations=[], outputs=[], normalized_outputs=[])
    perturbations = generate_perturbations(client, text, task_type, n=n, max_tokens=generation_max_tokens)
    outputs: list[str] = []
    normalized: list[str] = []
    for variant in perturbations:
        messages = [
            {"role": "system", "content": "You solve tasks accurately and return a clear final answer."},
            {"role": "user", "content": solve_prompt(variant, task_type, choices=choices)},
        ]
        try:
            out = client.chat(messages, temperature=0.0, max_tokens=solve_max_tokens)
        except Exception:
            out = ""
        outputs.append(out)
        normalized.append(normalize_answer(out, task_type=task_type))
    return StabilityResult(
        score=majority_fraction(normalized),
        perturbations=perturbations,
        outputs=outputs,
        normalized_outputs=normalized,
    )
