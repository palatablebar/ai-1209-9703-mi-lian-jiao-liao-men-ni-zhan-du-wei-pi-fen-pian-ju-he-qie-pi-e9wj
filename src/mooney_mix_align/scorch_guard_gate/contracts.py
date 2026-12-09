"""Data contracts for scorch-time excursion gating and batch isolation."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ScorchExcursionStats:
    active_count: int
    min_scorch_t5: float
    median_scorch_t5: float
    max_scorch_delta: float
    mean_abs_mooney: float
    long_tail_grades: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ScorchGateVerdict:
    batch_id: str
    policy_version: int
    accepted: bool
    quarantined: bool
    decision: str
    reason: str
    scorch_delta: float
    weight_factor: float
    stats: ScorchExcursionStats
