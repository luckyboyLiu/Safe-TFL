from __future__ import annotations

from dataclasses import dataclass
from typing import List

from .baselines import BaselineSelector
from .candidates import generate_candidates
from .frequency import FrequencyEstimator
from .llm import ChatClient
from .scoring import CandidateScorer, ScoringConfig
from .types import Candidate, OptimizationResult


@dataclass
class OptimizerConfig:
    candidates: int = 8
    method: str = "maia"
    scoring: ScoringConfig | None = None


class MAIAOptimizer:
    def __init__(
        self,
        client: ChatClient | None,
        frequency_estimator: FrequencyEstimator,
        config: OptimizerConfig | None = None,
    ) -> None:
        self.client = client
        self.frequency_estimator = frequency_estimator
        self.config = config or OptimizerConfig()

    def optimize(
        self,
        original: str,
        task_type: str,
        choices: list[dict[str, str]] | None = None,
        candidates: List[Candidate] | None = None,
    ) -> OptimizationResult:
        method = self.config.method.lower()
        baselines = BaselineSelector(self.frequency_estimator, client=self.client)
        if method == "original":
            return baselines.original(original, task_type)
        if candidates is None:
            candidates = generate_candidates(self.client, original, task_type, n=self.config.candidates, include_original=True)
        if method in {"random", "random_paraphrase"}:
            return baselines.random_paraphrase(original, candidates, task_type)
        if method == "tfl":
            return baselines.tfl(original, candidates, task_type)
        if method in {"llm_clearest", "clearest"}:
            return baselines.llm_clearest(original, candidates, task_type)
        if method in {"maia", "maia_no_frequency", "maia_fast"}:
            scoring_config = self.config.scoring or ScoringConfig()
            if method == "maia_no_frequency":
                scoring_config.include_frequency = False
                scoring_config.weight_frequency = 0.0
            if method == "maia_fast":
                scoring_config.perturbations = 0
                scoring_config.weight_perturbation_stability = 0.0
                scoring_config.weight_frequency = 0.20
                scoring_config.weight_fixed_point = 0.35
                scoring_config.weight_task_schema = 0.25
                scoring_config.weight_faithfulness = 0.20
            scorer = CandidateScorer(self.client, self.frequency_estimator, config=scoring_config)
            scores = scorer.score_candidates(original, candidates, task_type, choices=choices)
            best = scores[0].candidate if scores else Candidate(id="original", text=original, source="original")
            return OptimizationResult(
                original=original,
                task_type=task_type,
                best_candidate=best,
                scores=scores,
                method=method,
                metadata={"candidate_count": len(candidates)},
            )
        raise ValueError(f"Unknown method: {method}")
