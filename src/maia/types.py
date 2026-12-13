from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class BenchmarkExample:
    id: str
    benchmark: str
    split: str
    task_type: str
    input: str
    target: Any = None
    choices: Optional[List[Dict[str, str]]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Candidate:
    id: str
    text: str
    source: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CanonicalizationResult:
    final_text: str
    trace: List[str]
    fixed_point_score: float
    iterations: int


@dataclass
class StabilityResult:
    score: float
    perturbations: List[str]
    outputs: List[str]
    normalized_outputs: List[str]


@dataclass
class CandidateScore:
    candidate: Candidate
    total: float
    frequency: float = 0.0
    fixed_point: float = 0.0
    perturbation_stability: float = 0.0
    task_schema: float = 0.0
    faithfulness: float = 1.0
    answerability: float = 0.0
    semantic_drift_penalty: float = 0.0
    cost_calls: int = 0
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class OptimizationResult:
    original: str
    task_type: str
    best_candidate: Candidate
    scores: List[CandidateScore]
    method: str
    metadata: Dict[str, Any] = field(default_factory=dict)
