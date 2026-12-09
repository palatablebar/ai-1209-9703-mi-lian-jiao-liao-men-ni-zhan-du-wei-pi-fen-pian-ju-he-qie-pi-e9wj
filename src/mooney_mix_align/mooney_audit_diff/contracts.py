"""Data contracts for pre/post numerical reconciliation and audit snapshots."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ReconciliationSummary:
    batch_id: str
    policy_version: int
    decision: str
    reason: str
    pre_mse: float
    post_mse: float
    drift_norm: float
    active_slots: int
    masked_slots: int
    quarantined: bool
    parity_digest: str
    step_index: int
    torque_coeff: float
    temp_coeff: float
    intercept_bias: float
    rev: int
    ckpt_id: int
    idempotent_replay: bool


@dataclass(frozen=True, slots=True)
class BatchAuditSnapshot:
    summary: ReconciliationSummary
    quarantined_batches: tuple[str, ...]
    recent_entries: int
