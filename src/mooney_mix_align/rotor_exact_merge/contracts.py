"""Data contracts for fixed-point exact shard accumulation and centered equations."""

from dataclasses import dataclass


class ShardPolicyConflictError(ValueError):
    """Raised when merging shard states produced under different policy versions."""


@dataclass(frozen=True, slots=True)
class ExactShardState:
    policy_version: int
    sample_count: int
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
    sum_yy_q: int


@dataclass(frozen=True, slots=True)
class CenteredNormalEquations:
    policy_version: int
    sample_count: int
    mean_torque: float
    mean_temp: float
    mean_mooney: float
    s_tt: float
    s_tc: float
    s_cc: float
    s_ty: float
    s_cy: float
    s_yy: float
