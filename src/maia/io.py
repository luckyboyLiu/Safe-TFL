from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional

from .types import BenchmarkExample


def _json_default(obj: Any) -> Any:
    if is_dataclass(obj):
        return asdict(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def read_jsonl(path: str | Path, limit: Optional[int] = None) -> Iterator[dict[str, Any]]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if limit is not None and idx >= limit:
                break
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def write_jsonl(path: str | Path, rows: Iterable[Any]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, default=_json_default) + "\n")
            count += 1
    return count


def load_examples(path: str | Path, limit: Optional[int] = None) -> list[BenchmarkExample]:
    examples: list[BenchmarkExample] = []
    for row in read_jsonl(path, limit=limit):
        examples.append(
            BenchmarkExample(
                id=str(row.get("id", len(examples))),
                benchmark=str(row.get("benchmark", "unknown")),
                split=str(row.get("split", "unknown")),
                task_type=str(row.get("task_type", "general")),
                input=str(row.get("input", "")),
                target=row.get("target"),
                choices=row.get("choices"),
                metadata=dict(row.get("metadata", {})),
            )
        )
    return examples


def atomic_write_text(path: str | Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
