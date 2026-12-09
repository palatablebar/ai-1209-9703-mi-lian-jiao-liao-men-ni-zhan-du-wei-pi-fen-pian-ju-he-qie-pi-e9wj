"""Versioned compound scaling, sentinel masking, and zero-contribution padding."""

import math
from typing import Sequence

from mooney_mix_align.banbury_chunk_in.contracts import BanburySample, MicroChunk
from mooney_mix_align.mix_snapshot_wal.contracts import RecipePolicy

from .contracts import MaskedCompoundSlot, PolicyVersionMismatchError, SlotMaskReport

DEFAULT_SENTINELS: frozenset[float] = frozenset({-999.0, -9999.0})
SAFE_SCALE_FLOOR = 1e-12


def is_missing_metric(value: float, sentinels: frozenset[float] = DEFAULT_SENTINELS) -> bool:
    if not math.isfinite(value):
        return True
    return value in sentinels


def _zero_slot(sample: BanburySample, policy_version: int, reason: str) -> MaskedCompoundSlot:
    return MaskedCompoundSlot(
        batch_id=sample.batch_id,
        shard_id=sample.shard_id,
        rubber_grade=sample.rubber_grade,
        policy_version=policy_version,
        event_ts=sample.event_ts,
        norm_torque=0.0,
        norm_temp=0.0,
        centered_mooney=0.0,
        scorch_t5_min=0.0,
        weight=0.0,
        valid=False,
        mask_reason=reason,
    )


def mask_and_scale_sample(
    sample: BanburySample,
    policy: RecipePolicy,
    cutoff_ts: float | None = None,
    sentinels: frozenset[float] = DEFAULT_SENTINELS,
    strict_version: bool = False,
) -> MaskedCompoundSlot:
    if sample.is_padding:
        return _zero_slot(sample, policy.version_id, "PADDING")

    if sample.policy_version != policy.version_id:
        if strict_version:
            raise PolicyVersionMismatchError(
                f"Sample {sample.batch_id} policy_version={sample.policy_version} != active {policy.version_id}"
            )
        return _zero_slot(sample, sample.policy_version, "STALE_POLICY_VERSION")

    eff_cutoff = sample.window_end_ts if cutoff_ts is None else min(cutoff_ts, sample.window_end_ts)
    if sample.event_ts > eff_cutoff:
        return _zero_slot(sample, policy.version_id, "FUTURE_WINDOW")

    metrics = (sample.rotor_torque_nm, sample.chamber_temp_c, sample.mooney_ml, sample.scorch_t5_min)
    if any(is_missing_metric(m, sentinels) for m in metrics) or sample.scorch_t5_min < 0.0:
        return _zero_slot(sample, policy.version_id, "SENTINEL_OR_NONFINITE")

    t_scale = policy.torque_scale if abs(policy.torque_scale) >= SAFE_SCALE_FLOOR else SAFE_SCALE_FLOOR
    c_scale = policy.temp_scale if abs(policy.temp_scale) >= SAFE_SCALE_FLOOR else SAFE_SCALE_FLOOR

    norm_torque = (sample.rotor_torque_nm - policy.torque_center) * t_scale
    norm_temp = (sample.chamber_temp_c - policy.temp_ref_c) / c_scale
    centered_mooney = sample.mooney_ml - policy.viscosity_bias
    if not (math.isfinite(norm_torque) and math.isfinite(norm_temp) and math.isfinite(centered_mooney)):
        return _zero_slot(sample, policy.version_id, "SCALE_OVERFLOW")

    return MaskedCompoundSlot(
        batch_id=sample.batch_id,
        shard_id=sample.shard_id,
        rubber_grade=sample.rubber_grade,
        policy_version=policy.version_id,
        event_ts=sample.event_ts,
        norm_torque=norm_torque,
        norm_temp=norm_temp,
        centered_mooney=centered_mooney,
        scorch_t5_min=sample.scorch_t5_min,
        weight=1.0,
        valid=True,
        mask_reason="ACTIVE",
    )


def mask_and_scale_chunk(
    chunk: MicroChunk,
    policy: RecipePolicy,
    cutoff_ts: float | None = None,
    sentinels: frozenset[float] = DEFAULT_SENTINELS,
    strict_version: bool = False,
) -> tuple[list[MaskedCompoundSlot], SlotMaskReport]:
    eff_cutoff = chunk.cutoff_ts if cutoff_ts is None else cutoff_ts
    slots: list[MaskedCompoundSlot] = []
    active = padding = sentinel = future_win = ver_err = 0
    for sample in chunk.samples:
        slot = mask_and_scale_sample(
            sample,
            policy,
            cutoff_ts=eff_cutoff,
            sentinels=sentinels,
            strict_version=strict_version,
        )
        slots.append(slot)
        if slot.valid:
            active += 1
        elif slot.mask_reason == "PADDING":
            padding += 1
        elif slot.mask_reason == "FUTURE_WINDOW":
            future_win += 1
        elif slot.mask_reason == "STALE_POLICY_VERSION":
            ver_err += 1
        else:
            sentinel += 1
    report = SlotMaskReport(
        total_slots=len(slots),
        active_slots=active,
        padding_masked=padding,
        sentinel_masked=sentinel,
        future_window_masked=future_win,
        version_mismatches=ver_err,
        policy_version=policy.version_id,
    )
    return slots, report


def mask_and_scale_chunks(
    chunks: Sequence[MicroChunk],
    policy: RecipePolicy,
    cutoff_ts: float | None = None,
    sentinels: frozenset[float] = DEFAULT_SENTINELS,
    strict_version: bool = False,
) -> tuple[list[MaskedCompoundSlot], SlotMaskReport]:
    all_slots: list[MaskedCompoundSlot] = []
    active = padding = sentinel = future_win = ver_err = 0
    for chunk in chunks:
        c_slots, rep = mask_and_scale_chunk(
            chunk,
            policy,
            cutoff_ts=cutoff_ts,
            sentinels=sentinels,
            strict_version=strict_version,
        )
        all_slots.extend(c_slots)
        active += rep.active_slots
        padding += rep.padding_masked
        sentinel += rep.sentinel_masked
        future_win += rep.future_window_masked
        ver_err += rep.version_mismatches
    return all_slots, SlotMaskReport(
        total_slots=len(all_slots),
        active_slots=active,
        padding_masked=padding,
        sentinel_masked=sentinel,
        future_window_masked=future_win,
        version_mismatches=ver_err,
        policy_version=policy.version_id,
    )
