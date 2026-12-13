from __future__ import annotations

from .llm import ChatClient
from .prompts import canonicalization_prompt
from .text import normalize_space, similarity
from .types import CanonicalizationResult


def fixed_point_canonicalize(
    client: ChatClient | None,
    text: str,
    task_type: str,
    max_iters: int = 2,
    convergence_threshold: float = 0.96,
    max_tokens: int = 384,
) -> CanonicalizationResult:
    trace = [normalize_space(text)]
    if client is None:
        return CanonicalizationResult(final_text=trace[-1], trace=trace, fixed_point_score=0.5, iterations=0)

    current = trace[-1]
    best_sim = 0.0
    for i in range(max_iters):
        messages = [
            {"role": "system", "content": "You canonicalize tasks without solving them."},
            {"role": "user", "content": canonicalization_prompt(current, task_type)},
        ]
        try:
            nxt = normalize_space(client.chat(messages, temperature=0.0, max_tokens=max_tokens))
        except Exception:
            break
        if not nxt:
            break
        sim = similarity(current, nxt)
        best_sim = max(best_sim, sim)
        trace.append(nxt)
        current = nxt
        if sim >= convergence_threshold:
            break
    if len(trace) == 1:
        fixed_score = 0.5
    else:
        fixed_score = similarity(trace[-2], trace[-1])
    return CanonicalizationResult(
        final_text=trace[-1],
        trace=trace,
        fixed_point_score=fixed_score,
        iterations=max(0, len(trace) - 1),
    )
