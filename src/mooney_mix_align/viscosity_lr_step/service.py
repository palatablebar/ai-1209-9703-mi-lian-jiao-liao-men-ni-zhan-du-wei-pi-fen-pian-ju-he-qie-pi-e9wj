"""Bounded-norm step-wise viscosity drift coefficient update."""

import math

from mooney_mix_align.mix_snapshot_wal.contracts import MixCheckpoint, RecipePolicy
from mooney_mix_align.rotor_exact_merge.contracts import CenteredNormalEquations

from .contracts import DriftModelState, DriftStepOutcome, StaleStateStepError


def initial_drift_state(
    policy_version: int,
    checkpoint: MixCheckpoint | None = None,
) -> DriftModelState:
    if checkpoint is not None and checkpoint.policy_version == policy_version:
        return DriftModelState(
            policy_version=policy_version,
            step_index=checkpoint.step_index,
            sample_count=checkpoint.sample_count,
            torque_coeff=checkpoint.torque_coeff,
            temp_coeff=checkpoint.temp_coeff,
            intercept_bias=checkpoint.intercept_bias,
        )
    return DriftModelState(
        policy_version=policy_version,
        step_index=0,
        sample_count=0,
        torque_coeff=0.0,
        temp_coeff=0.0,
        intercept_bias=0.0,
    )


def solve_centered_ridge(
    eq: CenteredNormalEquations,
    ridge_lambda: float = 1e-6,
) -> tuple[float, float, float]:
    if eq.sample_count == 0:
        return 0.0, 0.0, 0.0
    reg = max(1e-9, ridge_lambda * float(eq.sample_count))
    a11 = eq.s_tt + reg
    a12 = eq.s_tc
    a22 = eq.s_cc + reg
    det = a11 * a22 - a12 * a12
    if abs(det) <= 1e-18 or not math.isfinite(det):
        w_t = eq.s_ty / a11 if abs(a11) > 1e-18 else 0.0
        w_c = eq.s_cy / a22 if abs(a22) > 1e-18 else 0.0
    else:
        w_t = (a22 * eq.s_ty - a12 * eq.s_cy) / det
        w_c = (a11 * eq.s_cy - a12 * eq.s_ty) / det
    bias = eq.mean_mooney - w_t * eq.mean_torque - w_c * eq.mean_temp
    return w_t, w_c, bias


def clip_delta_vector(
    dt: float,
    dc: float,
    db: float,
    max_norm: float,
) -> tuple[float, float, float, float, float, bool]:
    raw_norm = math.sqrt(dt * dt + dc * dc + db * db)
    limit = max(1e-9, max_norm)
    if raw_norm <= limit or raw_norm == 0.0:
        return dt, dc, db, raw_norm, raw_norm, False
    scale = limit / raw_norm
    return dt * scale, dc * scale, db * scale, raw_norm, limit, True


def step_viscosity_weights(
    current: DriftModelState,
    equations: CenteredNormalEquations,
    policy: RecipePolicy,
    base_lr: float = 0.65,
    ridge_lambda: float = 1e-6,
) -> DriftStepOutcome:
    if current.policy_version != policy.version_id or equations.policy_version != policy.version_id:
        raise StaleStateStepError(
            f"Policy mismatch in step: state={current.policy_version}, "
            f"eq={equations.policy_version}, policy={policy.version_id}"
        )
    if equations.sample_count == 0:
        return DriftStepOutcome(
            state=current,
            target_torque_coeff=current.torque_coeff,
            target_temp_coeff=current.temp_coeff,
            target_intercept_bias=current.intercept_bias,
            effective_lr=0.0,
            raw_delta_norm=0.0,
            applied_delta_norm=0.0,
            clipped=False,
            step_applied=False,
        )

    tgt_t, tgt_c, tgt_b = solve_centered_ridge(equations, ridge_lambda=ridge_lambda)
    raw_dt = tgt_t - current.torque_coeff
    raw_dc = tgt_c - current.temp_coeff
    raw_db = tgt_b - current.intercept_bias

    c_dt, c_dc, c_db, raw_norm, app_norm, clipped = clip_delta_vector(
        raw_dt, raw_dc, raw_db, policy.max_grad_norm
    )
    decay = min(1.0, max(0.05, policy.lr_decay))
    eff_lr = max(0.01, min(1.0, base_lr)) * (decay ** current.step_index)

    next_state = DriftModelState(
        policy_version=policy.version_id,
        step_index=current.step_index + 1,
        sample_count=equations.sample_count,
        torque_coeff=current.torque_coeff + eff_lr * c_dt,
        temp_coeff=current.temp_coeff + eff_lr * c_dc,
        intercept_bias=current.intercept_bias + eff_lr * c_db,
    )
    return DriftStepOutcome(
        state=next_state,
        target_torque_coeff=tgt_t,
        target_temp_coeff=tgt_c,
        target_intercept_bias=tgt_b,
        effective_lr=eff_lr,
        raw_delta_norm=raw_norm,
        applied_delta_norm=app_norm * eff_lr,
        clipped=clipped,
        step_applied=True,
    )


def predict_mooney_residual(
    state: DriftModelState,
    norm_torque: float,
    norm_temp: float,
) -> float:
    return (
        state.torque_coeff * norm_torque
        + state.temp_coeff * norm_temp
        + state.intercept_bias
    )
