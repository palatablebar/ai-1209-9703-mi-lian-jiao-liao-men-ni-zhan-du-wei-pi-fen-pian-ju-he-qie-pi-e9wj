"""Data contracts for recipe policy versions, checkpoints, and audit rows."""

from dataclasses import dataclass


class OptimisticLockError(RuntimeError):
    """Raised when a state update fails an expected revision check."""


class PolicyNotFoundError(KeyError):
    """Raised when a requested policy version does not exist."""


@dataclass(frozen=True, slots=True)
class RecipePolicy:
    version_id: int
    rubber_grade: str
    torque_center: float
    torque_scale: float
    temp_ref_c: float
    temp_scale: float
    viscosity_bias: float
    lr_decay: float
    max_grad_norm: float
    scorch_max_delta: float
    rev: int = 1
    active: bool = True


@dataclass(frozen=True, slots=True)
class MixCheckpoint:
    ckpt_id: int
    policy_version: int
    rev: int
    step_index: int
    sample_count: int
    torque_coeff: float
    temp_coeff: float
    intercept_bias: float
    anchor_t_q: int
    anchor_c_q: int
    anchor_y_q: int
    sum_t_q: int
    sum_c_q: int
    sum_y_q: int
    sum_tt_q: int
    sum_tc_q: int
    sum_cc_q: int
    sum_ty_q: int
    sum_cy_q: int
    status: str = "COMMITTED"


@dataclass(frozen=True, slots=True)
class QuarantineRecord:
    batch_id: str
    policy_version: int
    reason: str
    scorch_delta: float
    retracted: bool = False


@dataclass(frozen=True, slots=True)
class AuditLedgerRow:
    entry_id: int
    batch_id: str
    policy_version: int
    action: str
    pre_mse: float
    post_mse: float
    drift_norm: float
    active_slots: int
    masked_slots: int
    quarantined: bool
    created_at: str
