from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List

from .frequency import FrequencyEstimator
from .llm import ChatClient
from .prompts import llm_choice_prompt
from .text import extract_json, minmax
from .types import Candidate, CandidateScore, OptimizationResult


@dataclass
class BaselineConfig:
    seed: int = 13


class BaselineSelector:
    def __init__(self, frequency_estimator: FrequencyEstimator, client: ChatClient | None = None, config: BaselineConfig | None = None) -> None:
        self.frequency_estimator = frequency_estimator
        self.client = client
        self.config = config or BaselineConfig()

    def original(self, original: str, task_type: str) -> OptimizationResult:
        cand = Candidate(id="original", text=original, source="original")
        score = CandidateScore(candidate=cand, total=0.0)
        return OptimizationResult(original=original, task_type=task_type, best_candidate=cand, scores=[score], method="original")

    def random_paraphrase(self, original: str, candidates: List[Candidate], task_type: str) -> OptimizationResult:
        rng = random.Random(self.config.seed)
        cand = rng.choice(candidates) if candidates else Candidate(id="original", text=original, source="original")
        scores = [CandidateScore(candidate=c, total=1.0 if c.id == cand.id else 0.0) for c in candidates]
        return OptimizationResult(original=original, task_type=task_type, best_candidate=cand, scores=scores, method="random_paraphrase")

    def tfl(self, original: str, candidates: List[Candidate], task_type: str) -> OptimizationResult:
        raw = [self.frequency_estimator.score(c.text) for c in candidates]
        norm = minmax(raw)
        scores = [
            CandidateScore(candidate=c, total=s, frequency=s, details={"frequency_raw": r})
            for c, s, r in zip(candidates, norm, raw)
        ]
        scores.sort(key=lambda row: row.total, reverse=True)
        best = scores[0].candidate if scores else Candidate(id="original", text=original, source="original")
        return OptimizationResult(original=original, task_type=task_type, best_candidate=best, scores=scores, method="tfl")

    def llm_clearest(self, original: str, candidates: List[Candidate], task_type: str) -> OptimizationResult:
        if not candidates:
            return self.original(original, task_type)
        index = 0
        details = {}
        if self.client is not None:
            try:
                raw = self.client.chat(
                    [
                        {"role": "system", "content": "You select the clearest input variant without solving it."},
                        {"role": "user", "content": llm_choice_prompt(original, [c.text for c in candidates], task_type)},
                    ],
                    temperature=0.0,
                    max_tokens=512,
                )
                payload = extract_json(raw)
                index = int(payload.get("index", 0))
                details = {"raw": payload}
            except Exception as exc:
                details = {"error": str(exc)}
        index = max(0, min(index, len(candidates) - 1))
        best = candidates[index]
        scores = [CandidateScore(candidate=c, total=1.0 if i == index else 0.0, details=details if i == index else {}) for i, c in enumerate(candidates)]
        scores.sort(key=lambda row: row.total, reverse=True)
        return OptimizationResult(original=original, task_type=task_type, best_candidate=best, scores=scores, method="llm_clearest")
