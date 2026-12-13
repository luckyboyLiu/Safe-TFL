from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Iterable, Optional

from .text import tokenize


class FrequencyEstimator:
    def score(self, text: str) -> float:
        raise NotImplementedError


class CorpusFrequencyEstimator(FrequencyEstimator):
    """Simple sentence familiarity estimator from token frequencies.

    Higher scores mean the text is made of more frequent tokens. This is not a
    sentence probability; it is a stable API-only TFL-style proxy.
    """

    def __init__(self, counts: Counter[str], alpha: float = 0.1) -> None:
        self.counts = counts
        self.alpha = alpha
        self.total = sum(counts.values())
        self.vocab = max(len(counts), 1)

    @classmethod
    def from_texts(cls, texts: Iterable[str], alpha: float = 0.1) -> "CorpusFrequencyEstimator":
        counts: Counter[str] = Counter()
        for text in texts:
            counts.update(tokenize(text))
        return cls(counts, alpha=alpha)

    @classmethod
    def from_paths(cls, paths: Iterable[str | Path], alpha: float = 0.1) -> "CorpusFrequencyEstimator":
        def iter_texts() -> Iterable[str]:
            for path in paths:
                path = Path(path)
                if path.is_dir():
                    for child in sorted(path.rglob("*")):
                        if child.suffix.lower() in {".jsonl", ".json", ".txt"}:
                            yield from _texts_from_file(child)
                elif path.exists():
                    yield from _texts_from_file(path)
        return cls.from_texts(iter_texts(), alpha=alpha)

    def score(self, text: str) -> float:
        toks = tokenize(text)
        if not toks:
            return 0.0
        denom = self.total + self.alpha * self.vocab
        log_probs = []
        for tok in toks:
            prob = (self.counts.get(tok, 0) + self.alpha) / denom
            log_probs.append(math.log(prob))
        return sum(log_probs) / len(log_probs)


class WordfreqEstimator(FrequencyEstimator):
    def __init__(self, lang: str = "en") -> None:
        try:
            from wordfreq import zipf_frequency
        except ImportError as exc:
            raise RuntimeError("Install wordfreq to use WordfreqEstimator: pip install wordfreq") from exc
        self._zipf_frequency = zipf_frequency
        self.lang = lang

    def score(self, text: str) -> float:
        toks = tokenize(text)
        if not toks:
            return 0.0
        return sum(self._zipf_frequency(tok, self.lang) for tok in toks) / len(toks)


class MergedFrequencyEstimator(FrequencyEstimator):
    def __init__(self, estimators: list[FrequencyEstimator], weights: Optional[list[float]] = None) -> None:
        if not estimators:
            raise ValueError("At least one estimator is required")
        self.estimators = estimators
        self.weights = weights or [1.0 / len(estimators)] * len(estimators)
        if len(self.weights) != len(self.estimators):
            raise ValueError("weights length must match estimators length")

    def score(self, text: str) -> float:
        return sum(w * est.score(text) for w, est in zip(self.weights, self.estimators))


def _texts_from_file(path: Path) -> Iterable[str]:
    suffix = path.suffix.lower()
    try:
        if suffix == ".jsonl":
            with path.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    for key in ("input", "question", "text", "prompt", "target"):
                        value = row.get(key)
                        if isinstance(value, str):
                            yield value
        elif suffix == ".json":
            obj = json.loads(path.read_text(encoding="utf-8"))
            rows = obj if isinstance(obj, list) else obj.get("examples", []) if isinstance(obj, dict) else []
            for row in rows:
                if isinstance(row, dict):
                    for key in ("input", "question", "text", "prompt", "target"):
                        value = row.get(key)
                        if isinstance(value, str):
                            yield value
                elif isinstance(row, str):
                    yield row
        elif suffix == ".txt":
            yield path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return


def build_frequency_estimator(corpus_paths: list[str] | None = None, prefer_wordfreq: bool = False) -> FrequencyEstimator:
    estimators: list[FrequencyEstimator] = []
    if prefer_wordfreq:
        try:
            estimators.append(WordfreqEstimator())
        except RuntimeError:
            pass
    if corpus_paths:
        estimators.append(CorpusFrequencyEstimator.from_paths(corpus_paths))
    if not estimators:
        # Tiny fallback corpus keeps dry-run paths deterministic.
        estimators.append(CorpusFrequencyEstimator.from_texts([
            "what is the answer solve the problem question given find final",
            "choose the best option answer the following question",
            "translate the sentence into the target language",
            "write a function that passes the tests",
        ]))
    if len(estimators) == 1:
        return estimators[0]
    return MergedFrequencyEstimator(estimators)
