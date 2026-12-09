"""Scorch-time anomaly gate, long-tail compound preservation, and parity guard."""

import statistics
from typing import Iterable, Sequence

from mooney_mix_align.compound_slot_mask.contracts import MaskedCompoundSlot, SlotMaskReport
from mooney_mix_align.mix_snapshot_wal.contracts import RecipePolicy
from mooney_mix_align.rotor_exact_merge.contracts import CenteredNormalEquations
from mooney_mix_align.viscosity_lr_step.contracts import DriftStepOutcome

from .contracts import ScorchExcursionStats, ScorchGateVerdict

BASELINE_SCORCH_T5_MIN = 12.0
PREMATURE_SCORCH_MIN = 3.5
LONG_TAIL_GRADES = frozenset({"EPDM-4045", "FKM-V20", "HNBR-3620", "IIR-268"})


def compute_scorch_stats(
    slots: Sequence[MaskedCompoundSlot],
    baseline_scorch: float = BASELINE_SCORCH_T5_MIN,
) -> ScorchExcursionStats:
    valid = [s for s in slots if s.valid and s.weight > 0.0]
    if not valid:
        return ScorchExcursionStats(0, 0.0, 0.0, 0.0, 0.0, ())
    scorch_vals = [s.scorch_t5_min for s in valid]
    med = float(statistics.median(scorch_vals))
    min_scorch = min(scorch_vals)
    max_delta = max(abs(v - baseline_scorch) for v in scorch_vals)
    mean_abs_y = sum(abs(s.centered_mooney) for s in valid) / len(valid)
    tail_grades = tuple(sorted({s.rubber_grade for s in valid if s.rubber_grade in LONG_TAIL_GRADES}))
    return ScorchExcursionStats(
        active_count=len(valid),
        min_scorch_t5=min_scorch,
        median_scorch_t5=med,
        max_scorch_delta=max_delta,
        mean_abs_mooney=mean_abs_y,
        long_tail_grades=tail_grades,
    )


def verify_cross_batch_parity(
    ref_eq: CenteredNormalEquations,
    candidate_eq: CenteredNormalEquations,
    tol: float = 1e-8,
) -> tuple[bool, float]:
    if ref_eq.sample_count != candidate_eq.sample_count:
        return False, float("inf")
    diffs = (
        abs(ref_eq.mean_torque - candidate_eq.mean_torque),
        abs(ref_eq.mean_temp - candidate_eq.mean_temp),
        abs(ref_eq.mean_mooney - candidate_eq.mean_mooney),
        abs(ref_eq.s_tt - candidate_eq.s_tt),
        abs(ref_eq.s_tc - candidate_eq.s_tc),
        abs(ref_eq.s_cc - candidate_eq.s_cc),
        abs(ref_eq.s_ty - candidate_eq.s_ty),
        abs(ref_eq.s_cy - candidate_eq.s_cy),
    )
    max_diff = max(diffs)
    return max_diff <= tol, max_diff


def evaluate_scorch_gate(
    batch_id: str,
    slots: Sequence[MaskedCompoundSlot],
    mask_report: SlotMaskReport,
    policy: RecipePolicy,
    step_outcome: DriftStepOutcome,
    retracted_batches: Iterable[str] = (),
    baseline_scorch: float = BASELINE_SCORCH_T5_MIN,
) -> ScorchGateVerdict:
    retracted_set = set(retracted_batches)
    stats = compute_scorch_stats(slots, baseline_scorch=baseline_scorch)

    if batch_id in retracted_set:
        return ScorchGateVerdict(
            batch_id=batch_id,
            policy_version=policy.version_id,
            accepted=False,
            quarantined=True,
            decision="QUARANTINE",
            reason="RETRACTED_BATCH",
            scorch_delta=stats.max_scorch_delta,
            weight_factor=0.0,
            stats=stats,
        )

    if mask_report.version_mismatches > 0:
        return ScorchGateVerdict(
            batch_id=batch_id,
            policy_version=policy.version_id,
            accepted=False,
            quarantined=True,
            decision="QUARANTINE",
            reason="STALE_POLICY_VERSION",
            scorch_delta=stats.max_scorch_delta,
            weight_factor=0.0,
            stats=stats,
        )

    if mask_report.active_slots == 0:
        return ScorchGateVerdict(
            batch_id=batch_id,
            policy_version=policy.version_id,
            accepted=False,
            quarantined=False,
            decision="SKIP_EMPTY",
            reason="NO_ACTIVE_SLOTS",
            scorch_delta=0.0,
            weight_factor=0.0,
            stats=stats,
        )

    if stats.min_scorch_t5 < PREMATURE_SCORCH_MIN:
        return ScorchGateVerdict(
            batch_id=batch_id,
            policy_version=policy.version_id,
            accepted=False,
            quarantined=True,
            decision="QUARANTINE",
            reason="PREMATURE_SCORCH_EXCURSION",
            scorch_delta=stats.max_scorch_delta,
            weight_factor=0.0,
            stats=stats,
        )

    med_delta = abs(stats.median_scorch_t5 - baseline_scorch)
    if med_delta > policy.scorch_max_delta and not stats.long_tail_grades:
        return ScorchGateVerdict(
            batch_id=batch_id,
            policy_version=policy.version_id,
            accepted=False,
            quarantined=True,
            decision="QUARANTINE",
            reason="SCORCH_DRIFT_LIMIT_EXCEEDED",
            scorch_delta=med_delta,
            weight_factor=0.0,
            stats=stats,
        )

    if stats.long_tail_grades or (
        step_outcome.clipped and stats.mean_abs_mooney > policy.scorch_max_delta * 3.0
    ):
        return ScorchGateVerdict(
            batch_id=batch_id,
            policy_version=policy.version_id,
            accepted=True,
            quarantined=False,
            decision="ACCEPT_LONG_TAIL",
            reason="LONG_TAIL_GRADE_PRESERVED",
            scorch_delta=med_delta,
            weight_factor=0.5,
            stats=stats,
        )

    return ScorchGateVerdict(
        batch_id=batch_id,
        policy_version=policy.version_id,
        accepted=True,
        quarantined=False,
        decision="ACCEPT",
        reason="WITHIN_SCORCH_BAND",
        scorch_delta=med_delta,
        weight_factor=1.0,
        stats=stats,
    )
