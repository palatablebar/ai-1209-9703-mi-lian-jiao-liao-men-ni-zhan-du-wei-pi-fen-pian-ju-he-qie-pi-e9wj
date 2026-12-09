"""Exact 1e-9 fixed-point accumulation and centered normal-equation shard merge."""

from decimal import Decimal, ROUND_HALF_EVEN
from typing import Sequence

from mooney_mix_align.compound_slot_mask.contracts import MaskedCompoundSlot
from mooney_mix_align.mix_snapshot_wal.contracts import MixCheckpoint

from .contracts import CenteredNormalEquations, ExactShardState, ShardPolicyConflictError

QUANTUM = 1_000_000_000
QUANTUM_SQ = QUANTUM * QUANTUM


def quantize_scalar(value: float) -> int:
    if -1e15 < value < 1e15:
        return int(round(value * QUANTUM))
    scaled = Decimal(repr(value)).scaleb(9)
    return int(scaled.to_integral_value(rounding=ROUND_HALF_EVEN))


def empty_shard_state(policy_version: int) -> ExactShardState:
    return ExactShardState(
        policy_version=policy_version,
        sample_count=0,
        anchor_t_q=0,
        anchor_c_q=0,
        anchor_y_q=0,
        sum_t_q=0,
        sum_c_q=0,
        sum_y_q=0,
        sum_tt_q=0,
        sum_tc_q=0,
        sum_cc_q=0,
        sum_ty_q=0,
        sum_cy_q=0,
        sum_yy_q=0,
    )


def _rebase(state: ExactShardState, nt: int, nc: int, ny: int) -> tuple[int, ...]:
    n = state.sample_count
    dt = state.anchor_t_q - nt
    dc = state.anchor_c_q - nc
    dy = state.anchor_y_q - ny
    st = state.sum_t_q + n * dt
    sc = state.sum_c_q + n * dc
    sy = state.sum_y_q + n * dy
    stt = state.sum_tt_q + 2 * dt * state.sum_t_q + n * dt * dt
    stc = state.sum_tc_q + dt * state.sum_c_q + dc * state.sum_t_q + n * dt * dc
    scc = state.sum_cc_q + 2 * dc * state.sum_c_q + n * dc * dc
    sty = state.sum_ty_q + dt * state.sum_y_q + dy * state.sum_t_q + n * dt * dy
    scy = state.sum_cy_q + dc * state.sum_y_q + dy * state.sum_c_q + n * dc * dy
    syy = state.sum_yy_q + 2 * dy * state.sum_y_q + n * dy * dy
    return (st, sc, sy, stt, stc, scc, sty, scy, syy)


def accumulate_slots(
    slots: Sequence[MaskedCompoundSlot],
    policy_version: int,
) -> ExactShardState:
    valid_slots = [s for s in slots if s.valid and s.weight > 0.0]
    if not valid_slots:
        return empty_shard_state(policy_version)

    for slot in valid_slots:
        if slot.policy_version != policy_version:
            raise ShardPolicyConflictError(
                f"Slot policy_version={slot.policy_version} conflicts with {policy_version}"
            )

    at = quantize_scalar(valid_slots[0].norm_torque)
    ac = quantize_scalar(valid_slots[0].norm_temp)
    ay = quantize_scalar(valid_slots[0].centered_mooney)
    st = sc = sy = 0
    stt = stc = scc = sty = scy = syy = 0

    for slot in valid_slots:
        tq = quantize_scalar(slot.norm_torque) - at
        cq = quantize_scalar(slot.norm_temp) - ac
        yq = quantize_scalar(slot.centered_mooney) - ay
        st += tq
        sc += cq
        sy += yq
        stt += tq * tq
        stc += tq * cq
        scc += cq * cq
        sty += tq * yq
        scy += cq * yq
        syy += yq * yq

    return ExactShardState(
        policy_version=policy_version,
        sample_count=len(valid_slots),
        anchor_t_q=at,
        anchor_c_q=ac,
        anchor_y_q=ay,
        sum_t_q=st,
        sum_c_q=sc,
        sum_y_q=sy,
        sum_tt_q=stt,
        sum_tc_q=stc,
        sum_cc_q=scc,
        sum_ty_q=sty,
        sum_cy_q=scy,
        sum_yy_q=syy,
    )


def merge_shard_states(left: ExactShardState, right: ExactShardState) -> ExactShardState:
    if left.sample_count == 0:
        return right
    if right.sample_count == 0:
        return left
    if left.policy_version != right.policy_version:
        raise ShardPolicyConflictError(
            f"Cannot merge shards across policy versions {left.policy_version} and {right.policy_version}"
        )
    nt = min(left.anchor_t_q, right.anchor_t_q)
    nc = min(left.anchor_c_q, right.anchor_c_q)
    ny = min(left.anchor_y_q, right.anchor_y_q)
    l_vals = _rebase(left, nt, nc, ny)
    r_vals = _rebase(right, nt, nc, ny)
    merged = tuple(a + b for a, b in zip(l_vals, r_vals))
    return ExactShardState(
        policy_version=left.policy_version,
        sample_count=left.sample_count + right.sample_count,
        anchor_t_q=nt,
        anchor_c_q=nc,
        anchor_y_q=ny,
        sum_t_q=merged[0],
        sum_c_q=merged[1],
        sum_y_q=merged[2],
        sum_tt_q=merged[3],
        sum_tc_q=merged[4],
        sum_cc_q=merged[5],
        sum_ty_q=merged[6],
        sum_cy_q=merged[7],
        sum_yy_q=merged[8],
    )


def reduce_shard_tree(states: Sequence[ExactShardState], policy_version: int) -> ExactShardState:
    if not states:
        return empty_shard_state(policy_version)
    acc = empty_shard_state(policy_version)
    for st in states:
        acc = merge_shard_states(acc, st)
    return acc


def extract_centered_equations(state: ExactShardState) -> CenteredNormalEquations:
    n = state.sample_count
    if n == 0:
        return CenteredNormalEquations(state.policy_version, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    denom_mean = Decimal(n * QUANTUM)
    denom_cov = Decimal(n * QUANTUM_SQ)
    mean_t = float(Decimal(state.anchor_t_q * n + state.sum_t_q) / denom_mean)
    mean_c = float(Decimal(state.anchor_c_q * n + state.sum_c_q) / denom_mean)
    mean_y = float(Decimal(state.anchor_y_q * n + state.sum_y_q) / denom_mean)

    num_tt = max(0, n * state.sum_tt_q - state.sum_t_q * state.sum_t_q)
    num_tc = n * state.sum_tc_q - state.sum_t_q * state.sum_c_q
    num_cc = max(0, n * state.sum_cc_q - state.sum_c_q * state.sum_c_q)
    num_ty = n * state.sum_ty_q - state.sum_t_q * state.sum_y_q
    num_cy = n * state.sum_cy_q - state.sum_c_q * state.sum_y_q
    num_yy = max(0, n * state.sum_yy_q - state.sum_y_q * state.sum_y_q)

    return CenteredNormalEquations(
        policy_version=state.policy_version,
        sample_count=n,
        mean_torque=mean_t,
        mean_temp=mean_c,
        mean_mooney=mean_y,
        s_tt=float(Decimal(num_tt) / denom_cov),
        s_tc=float(Decimal(num_tc) / denom_cov),
        s_cc=float(Decimal(num_cc) / denom_cov),
        s_ty=float(Decimal(num_ty) / denom_cov),
        s_cy=float(Decimal(num_cy) / denom_cov),
        s_yy=float(Decimal(num_yy) / denom_cov),
    )


def from_checkpoint_fields(ckpt: MixCheckpoint) -> ExactShardState:
    return ExactShardState(
        policy_version=ckpt.policy_version,
        sample_count=ckpt.sample_count,
        anchor_t_q=ckpt.anchor_t_q,
        anchor_c_q=ckpt.anchor_c_q,
        anchor_y_q=ckpt.anchor_y_q,
        sum_t_q=ckpt.sum_t_q,
        sum_c_q=ckpt.sum_c_q,
        sum_y_q=ckpt.sum_y_q,
        sum_tt_q=ckpt.sum_tt_q,
        sum_tc_q=ckpt.sum_tc_q,
        sum_cc_q=ckpt.sum_cc_q,
        sum_ty_q=ckpt.sum_ty_q,
        sum_cy_q=ckpt.sum_cy_q,
        sum_yy_q=0,
    )
