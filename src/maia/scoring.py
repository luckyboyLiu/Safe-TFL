from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

from .canonicalize import fixed_point_canonicalize
from .faithfulness import judge_faithfulness
from .frequency import FrequencyEstimator
from .llm import ChatClient
from .perturb import perturbation_stability
from .schema import task_schema_score
from .text import minmax
from .types import Candidate, CandidateScore


@dataclass
class ScoringConfig:
    weight_frequency: float = 0.10
    weight_fixed_point: float = 0.25
    weight_perturbation_stability: float = 0.35
    weight_task_schema: float = 0.15
    weight_faithfulness: float = 0.15
    weight_answerability: float = 0.0
    faithfulness_threshold: float = 0.55
    canonical_iters: int = 2
    perturbations: int = 3
    canonical_max_tokens: int = 384
    perturb_generation_max_tokens: int = 384
    perturb_solve_max_tokens: int = 256
    use_llm_faithfulness: bool = False
    include_frequency: bool = True
    details: Dict[str, Any] = field(default_factory=dict)


class CandidateScorer:
    def __init__(
        self,
        client: ChatClient | None,
        frequency_estimator: FrequencyEstimator,
        config: ScoringConfig | None = None,
    ) -> None:
        self.client = client
        self.frequency_estimator = frequency_estimator
        self.config = config or ScoringConfig()

    def score_candidates(
        self,
        original: str,
        candidates: List[Candidate],
        task_type: str,
        choices: list[dict[str, str]] | None = None,
    ) -> list[CandidateScore]:
        raw_frequency = [self.frequency_estimator.score(c.text) for c in candidates]
        norm_frequency = minmax(raw_frequency)
        rows: list[CandidateScore] = []
        for cand, freq_raw, freq_norm in zip(candidates, raw_frequency, norm_frequency):
            can = fixed_point_canonicalize(
                self.client,
                cand.text,
                task_type,
                max_iters=self.config.canonical_iters,
                max_tokens=self.config.canonical_max_tokens,
            )
            stability = perturbation_stability(
                self.client,
                cand.text,
                task_type,
                choices=choices,
                n=self.config.perturbations,
                generation_max_tokens=self.config.perturb_generation_max_tokens,
                solve_max_tokens=self.config.perturb_solve_max_tokens,
            )
            faith_client = self.client if self.config.use_llm_faithfulness else None
            faith, faith_details = judge_faithfulness(faith_client, original, cand.text, task_type)
            schema = task_schema_score(cand.text, task_type)
            drift_penalty = max(0.0, self.config.faithfulness_threshold - faith) / max(
                self.config.faithfulness_threshold, 1e-9
            )
            frequency_component = freq_norm if self.config.include_frequency else 0.0
            total = (
                self.config.weight_frequency * frequency_component
                + self.config.weight_fixed_point * can.fixed_point_score
                + self.config.weight_perturbation_stability * stability.score
                + self.config.weight_task_schema * schema
                + self.config.weight_faithfulness * faith
                + self.config.weight_answerability * 0.0
                - drift_penalty
            )
            if not self.config.include_frequency:
                total += 0.0
            rows.append(
                CandidateScore(
                    candidate=cand,
                    total=total,
                    frequency=frequency_component,
                    fixed_point=can.fixed_point_score,
                    perturbation_stability=stability.score,
                    task_schema=schema,
                    faithfulness=faith,
                    answerability=0.0,
                    semantic_drift_penalty=drift_penalty,
                    cost_calls=can.iterations + (1 if self.config.perturbations > 0 and self.client else 0) + len(stability.outputs),
                    details={
                        "frequency_raw": freq_raw,
                        "canonicalization": {
                            "final_text": can.final_text,
                            "trace": can.trace,
                            "iterations": can.iterations,
                        },
                        "stability": {
                            "perturbations": stability.perturbations,
                            "outputs": stability.outputs,
                            "normalized_outputs": stability.normalized_outputs,
                        },
                        "faithfulness": faith_details,
                    },
                )
            )
        rows.sort(key=lambda row: row.total, reverse=True)
        return rows
