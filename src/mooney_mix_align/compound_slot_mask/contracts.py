"""Data contracts for masked and policy-scaled Banbury compound slots."""

from dataclasses import dataclass


class PolicyVersionMismatchError(ValueError):
    """Raised when strict version enforcement detects a stale sample policy version."""


@dataclass(frozen=True, slots=True)
class MaskedCompoundSlot:
    batch_id: str
    shard_id: str
    rubber_grade: str
    policy_version: int
    event_ts: float
    norm_torque: float
    norm_temp: float
    centered_mooney: float
    scorch_t5_min: float
    weight: float
    valid: bool
    mask_reason: str


@dataclass(frozen=True, slots=True)
class SlotMaskReport:
    total_slots: int
    active_slots: int
    padding_masked: int
    sentinel_masked: int
    future_window_masked: int
    version_mismatches: int
    policy_version: int
