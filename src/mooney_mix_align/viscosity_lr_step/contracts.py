"""Data contracts for Mooney viscosity drift model state and step outcomes."""

from dataclasses import dataclass


class StaleStateStepError(ValueError):
    """Raised when applying normal equations from a mismatched policy version."""


@dataclass(frozen=True, slots=True)
class DriftModelState:
    policy_version: int
    step_index: int
    sample_count: int
    torque_coeff: float
    temp_coeff: float
    intercept_bias: float


@dataclass(frozen=True, slots=True)
class DriftStepOutcome:
    state: DriftModelState
    target_torque_coeff: float
    target_temp_coeff: float
    target_intercept_bias: float
    effective_lr: float
    raw_delta_norm: float
    applied_delta_norm: float
    clipped: bool
    step_applied: bool
