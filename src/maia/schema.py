from __future__ import annotations

import re


def task_schema_score(text: str, task_type: str) -> float:
    lower = text.lower()
    score = 0.0
    if task_type in {"math", "math_reasoning"}:
        cues = ["given", "find", "let ", "equation", "known", "question", "solve"]
        score += sum(1 for cue in cues if cue in lower) / len(cues)
        if re.search(r"\b[xyn]\b\s*=|let\s+\w+\s+be", lower):
            score += 0.25
        if any(sym in text for sym in ["=", "+", "-", "*", "/"]):
            score += 0.15
    elif task_type in {"tool", "tool_calling"}:
        cues = ["function", "arguments", "parameters", "json", "api", "tool", "schema"]
        score += sum(1 for cue in cues if cue in lower) / len(cues)
        if "{" in text and "}" in text:
            score += 0.2
    elif task_type in {"code", "code_generation"}:
        cues = ["function", "def ", "return", "tests", "input", "output", "write"]
        score += sum(1 for cue in cues if cue in lower) / len(cues)
        if "```" in text or "def " in text:
            score += 0.2
    elif task_type in {"translation", "machine_translation"}:
        cues = ["translate", "source", "target", "sentence", "language"]
        score += sum(1 for cue in cues if cue in lower) / len(cues)
    elif task_type in {"commonsense", "multiple_choice"}:
        cues = ["question", "choose", "option", "answer", "best"]
        score += sum(1 for cue in cues if cue in lower) / len(cues)
        if re.search(r"\b[A-E][\).]", text):
            score += 0.2
    else:
        cues = ["task", "input", "output", "answer", "question"]
        score += sum(1 for cue in cues if cue in lower) / len(cues)
    return max(0.0, min(1.0, score))
