#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from maia.io import load_examples
from maia.llm import build_client


PROMPT = """
Generate target-model-native continuation text for frequency distillation.
Use natural language that you would commonly use when explaining or continuing this task type.
Do not reveal hidden benchmark answers unless they are explicitly present.
Return only useful continuation/explanation-style text, no JSON.

Task type: {task_type}
Input:
{text}
""".strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a TFD-style model-generated frequency corpus.")
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--provider", default="vllm", choices=["heuristic", "mock", "dry-run", "vllm", "vllm-local", "openai", "openai-compatible", "compatible"])
    parser.add_argument("--model", default="qwen3-8b")
    parser.add_argument("--base-url", default="http://127.0.0.1:8006/v1")
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--cache", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--max-tokens", type=int, default=256)
    args = parser.parse_args()

    client = build_client(args.provider, model=args.model, base_url=args.base_url, api_key=args.api_key, cache_path=args.cache)
    examples = load_examples(args.data, limit=args.limit)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for idx, ex in enumerate(examples):
            text = client.chat(
                [
                    {"role": "system", "content": "You generate fluent model-native text for frequency estimation."},
                    {"role": "user", "content": PROMPT.format(task_type=ex.task_type, text=ex.input)},
                ],
                temperature=0.7,
                max_tokens=args.max_tokens,
            )
            f.write(text.replace("\n", " ").strip() + "\n")
            if (idx + 1) % 20 == 0:
                print(f"generated {idx + 1}/{len(examples)}", flush=True)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
