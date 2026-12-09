"""Data contracts for shadow (dry-run) recipe trial comparison and switch gating.

A shadow trial evaluates a *candidate* recipe policy against the same batches
that the active (incumbent) policy has already booked. Shadow results live in
an in-memory side store only and MUST never be written into the formal WAL
ledger (checkpoints / audit rows / quarantine table / idempotency commits).
"""

from dataclasses import dataclass, field
from typing import Any


class ShadowStateError(RuntimeError):
    """Raised when a shadow trial is evaluated in an invalid lifecycle state."""


class ShadowBudgetExceededError(RuntimeError):
    """Raised when a shadow benchmark breaches the production resource quota."""


# Shadow lifecycle states
STATE_RUNNING = "RUNNING"
STATE_PUBLISHED = "PUBLISHED"
STATE_RETRACTED = "RETRACTED"

# Gate decisions
DECISION_PUBLISH = "PUBLISH"
DECISION_RETRACT = "RETRACT"
DECISION_CONTINUE = "CONTINUE_TRIAL"
DECISION_INSUFFICIENT = "INSUFFICIENT_DATA"

# Per-batch Mooney verdicts
VERDICT_PASS = "PASS"
VERDICT_HOLD = "HOLD"
VERDICT_QUARANTINE = "QUARANTINE"
VERDICT_SKIP_EMPTY = "SKIP_EMPTY"


@dataclass(frozen=True, slots=True)
class ShadowBudget:
    """Production resource quota for a 1000-record shadow dry-run."""

    benchmark_items: int = 1000
    max_elapsed_ms: float = 400.0
    max_peak_memory_kib: float = 64_000.0
    max_misjudge_rate: float = 0.02
    min_trial_batches: int = 3
    confidence_margin: float = 0.005


@dataclass(frozen=True, slots=True)
class ShadowBatchVerdict:
    """Per-batch side-by-side judgment of incumbent vs candidate policy."""

    batch_id: str
    seq_no: int
    incumbent_version: int
    candidate_version: int
    sample_count: int
    active_slots: int
    masked_slots: int
    incumbent_verdict: str
    candidate_verdict: str
    candidate_decision: str
    candidate_reason: str
    incumbent_mse: float
    candidate_mse: float
    mse_delta: float
    mean_mooney_ml: float
    upper_limit_ml: float
    lower_limit_ml: float
    out_of_band: int
    parity_digest: str


@dataclass(frozen=True, slots=True)
class ShadowBenchmark:
    """Timing / tracemalloc measurement of the shadow pipeline at quota scale."""

    items: int
    elapsed_ms: float
    peak_memory_kib: float
    within_budget: bool
    budget: ShadowBudget


@dataclass(frozen=True, slots=True)
class ShadowGateDecision:
    """Final recommendation on whether the floor may switch recipes."""

    trial_id: str
    candidate_version: int
    incumbent_version: int
    decision: str
    reason: str
    batch_count: int
    discordant_batches: int
    misjudge_rate: float
    mse_improvement_rate: float
    benchmark: ShadowBenchmark | None
    limits_ok: bool


@dataclass(frozen=True, slots=True)
class ShadowTrialReport:
    """Serializable snapshot of a shadow trial (never persisted to the WAL)."""

    trial_id: str
    state: str
    incumbent_version: int
    candidate_version: str | int
    batch_count: int
    total_samples: int
    discordant_batches: int
    misjudge_rate: float
    mse_improvement_rate: float
    batches: tuple[ShadowBatchVerdict, ...] = field(default_factory=tuple)
    benchmark: ShadowBenchmark | None = None
    gate: ShadowGateDecision | None = None
    extra: dict[str, Any] = field(default_factory=dict)
