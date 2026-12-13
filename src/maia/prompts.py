from __future__ import annotations

CANDIDATE_STYLES = [
    "plain high-frequency everyday wording",
    "standard exam problem wording",
    "structured known/find/constraints format",
    "minimal unambiguous wording",
    "model-native step-by-step setup without solving",
    "formal task-schema format",
]


def candidate_generation_prompt(input_text: str, task_type: str, n: int) -> str:
    styles = "\n".join(f"- {s}" for s in CANDIDATE_STYLES)
    return f"""
Generate {n} semantically equivalent rewrites of the input for task type: {task_type}.

Requirements:
- Preserve every factual constraint and all numbers, entities, options, and requested output.
- Do not answer or solve the task.
- Vary the expression form, not the meaning.
- Include versions that are high-frequency, structured, and model-native.
- Return strict JSON: a list of objects with keys "text" and "transformation".

Useful transformation styles:
{styles}

Input:
{input_text}
""".strip()


def canonicalization_prompt(input_text: str, task_type: str) -> str:
    return f"""
Rewrite the following {task_type} input into the most standard, unambiguous, model-native form for solving.
Preserve every factual constraint exactly. Do not solve it. Do not add new facts.
Return only the rewritten input.

Input:
{input_text}
""".strip()


def perturbation_prompt(input_text: str, task_type: str, n: int) -> str:
    return f"""
Create {n} small semantic-preserving perturbations of this {task_type} input.
The perturbations may reorder clauses, rename irrelevant surface wording, or alter formatting.
They must preserve all constraints, numbers, entities, answer choices, and requested output.
Return strict JSON: a list of strings. Do not solve it.

Input:
{input_text}
""".strip()


def solve_prompt(input_text: str, task_type: str, choices: list[dict[str, str]] | None = None) -> str:
    if choices:
        options = "\n".join(f"{c.get('label', '')}. {c.get('text', '')}" for c in choices)
        return f"""
Answer the following {task_type} question. Choose exactly one option label.

Question:
{input_text}

Options:
{options}

Return the final answer in the format: Final: <label>
""".strip()
    if task_type in {"math", "math_reasoning"}:
        return f"""
Solve the following math problem. Provide concise reasoning and end with the final numeric answer.

Problem:
{input_text}

Return the final answer in the format: Final: <answer>
""".strip()
    return f"""
Answer the following task. Be concise and end with the final answer.

Task:
{input_text}

Return the final answer in the format: Final: <answer>
""".strip()


def faithfulness_prompt(original: str, candidate: str, task_type: str) -> str:
    return f"""
Judge whether Candidate preserves exactly the same task semantics as Original for task type {task_type}.
Check numbers, constraints, entities, answer choices, and requested output.
Return strict JSON with keys:
- faithful: boolean
- score: number from 0 to 1
- reason: short string

Original:
{original}

Candidate:
{candidate}
""".strip()


def llm_choice_prompt(original: str, candidates: list[str], task_type: str) -> str:
    numbered = "\n\n".join(f"[{i}] {text}" for i, text in enumerate(candidates))
    return f"""
Select the candidate that is clearest and most likely to be solved correctly by an LLM.
Do not solve the task. Return strict JSON with keys "index" and "reason".

Task type: {task_type}
Original:
{original}

Candidates:
{numbered}
""".strip()
