"""Reconciliation digest, residual verification, and WAL audit integration."""

import hashlib
from datetime import datetime, timezone
from typing import Any, Sequence

from mooney_mix_align.compound_slot_mask.contracts import MaskedCompoundSlot, SlotMaskReport
from mooney_mix_align.mix_snapshot_wal.contracts import (
    AuditLedgerRow,
    MixCheckpoint,
    QuarantineRecord,
)
from mooney_mix_align.mix_snapshot_wal.service import MixSnapshotWal
from mooney_mix_align.rotor_exact_merge.contracts import CenteredNormalEquations, ExactShardState
from mooney_mix_align.scorch_guard_gate.contracts import ScorchGateVerdict
from mooney_mix_align.viscosity_lr_step.contracts import DriftModelState, DriftStepOutcome
from mooney_mix_align.viscosity_lr_step.service import predict_mooney_residual

from .contracts import BatchAuditSnapshot, ReconciliationSummary


def compute_slot_mse(
    slots: Sequence[MaskedCompoundSlot],
    state: DriftModelState,
) -> float:
    valid = [s for s in slots if s.valid and s.weight > 0.0]
    if not valid:
        return 0.0
    total = 0.0
    for slot in valid:
        pred = predict_mooney_residual(state, slot.norm_torque, slot.norm_temp)
        err = slot.centered_mooney - pred
        total += err * err
    return total / len(valid)


def build_parity_digest(
    eq: CenteredNormalEquations,
    state: DriftModelState,
) -> str:
    payload = (
        f"v={eq.policy_version}|n={eq.sample_count}|"
        f"mt={eq.mean_torque:.9f}|mc={eq.mean_temp:.9f}|my={eq.mean_mooney:.9f}|"
        f"wt={state.torque_coeff:.9f}|wc={state.temp_coeff:.9f}|b={state.intercept_bias:.9f}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def reconcile_and_record(
    wal: MixSnapshotWal,
    batch_id: str,
    idempotency_key: str,
    slots: Sequence[MaskedCompoundSlot],
    mask_report: SlotMaskReport,
    merged_state: ExactShardState,
    equations: CenteredNormalEquations,
    prior_model: DriftModelState,
    step_outcome: DriftStepOutcome,
    verdict: ScorchGateVerdict,
    expected_rev: int | None = None,
) -> BatchAuditSnapshot:
    pre_mse = compute_slot_mse(slots, prior_model)
    candidate_model = step_outcome.state if verdict.accepted else prior_model
    post_mse = compute_slot_mse(slots, candidate_model)
    digest = build_parity_digest(equations, candidate_model)
    masked_total = mask_report.total_slots - mask_report.active_slots

    ckpt: MixCheckpoint | None = None
    if verdict.accepted and step_outcome.step_applied:
        ckpt = MixCheckpoint(
            ckpt_id=0,
            policy_version=verdict.policy_version,
            rev=0,
            step_index=candidate_model.step_index,
            sample_count=merged_state.sample_count,
            torque_coeff=candidate_model.torque_coeff,
            temp_coeff=candidate_model.temp_coeff,
            intercept_bias=candidate_model.intercept_bias,
            anchor_t_q=merged_state.anchor_t_q,
            anchor_c_q=merged_state.anchor_c_q,
            anchor_y_q=merged_state.anchor_y_q,
            sum_t_q=merged_state.sum_t_q,
            sum_c_q=merged_state.sum_c_q,
            sum_y_q=merged_state.sum_y_q,
            sum_tt_q=merged_state.sum_tt_q,
            sum_tc_q=merged_state.sum_tc_q,
            sum_cc_q=merged_state.sum_cc_q,
            sum_ty_q=merged_state.sum_ty_q,
            sum_cy_q=merged_state.sum_cy_q,
            status="COMMITTED",
        )

    quarantine_rec: QuarantineRecord | None = None
    if verdict.quarantined:
        quarantine_rec = QuarantineRecord(
            batch_id=batch_id,
            policy_version=verdict.policy_version,
            reason=verdict.reason,
            scorch_delta=verdict.scorch_delta,
            retracted=False,
        )

    audit_row = AuditLedgerRow(
        entry_id=0,
        batch_id=batch_id,
        policy_version=verdict.policy_version,
        action=verdict.decision,
        pre_mse=pre_mse,
        post_mse=post_mse,
        drift_norm=step_outcome.applied_delta_norm if verdict.accepted else 0.0,
        active_slots=mask_report.active_slots,
        masked_slots=masked_total,
        quarantined=verdict.quarantined,
        created_at=datetime.now(timezone.utc).isoformat(),
    )

    base_payload = {
        "batch_id": batch_id,
        "policy_version": verdict.policy_version,
        "decision": verdict.decision,
        "reason": verdict.reason,
        "pre_mse": pre_mse,
        "post_mse": post_mse,
        "drift_norm": audit_row.drift_norm,
        "active_slots": mask_report.active_slots,
        "masked_slots": masked_total,
        "quarantined": verdict.quarantined,
        "parity_digest": digest,
        "step_index": candidate_model.step_index,
        "torque_coeff": candidate_model.torque_coeff,
        "temp_coeff": candidate_model.temp_coeff,
        "intercept_bias": candidate_model.intercept_bias,
    }
    replay, committed = wal.commit_batch_atomic(
        idempotency_key=idempotency_key,
        batch_id=batch_id,
        checkpoint=ckpt,
        audit_row=audit_row,
        expected_rev=expected_rev,
        quarantine=quarantine_rec,
        summary_payload=base_payload,
    )

    summary = ReconciliationSummary(
        batch_id=str(committed["batch_id"]),
        policy_version=int(committed["policy_version"]),
        decision=str(committed["decision"]),
        reason=str(committed["reason"]),
        pre_mse=float(committed["pre_mse"]),
        post_mse=float(committed["post_mse"]),
        drift_norm=float(committed["drift_norm"]),
        active_slots=int(committed["active_slots"]),
        masked_slots=int(committed["masked_slots"]),
        quarantined=bool(committed["quarantined"]),
        parity_digest=str(committed["parity_digest"]),
        step_index=int(committed["step_index"]),
        torque_coeff=float(committed["torque_coeff"]),
        temp_coeff=float(committed["temp_coeff"]),
        intercept_bias=float(committed["intercept_bias"]),
        rev=int(committed["rev"]),
        ckpt_id=int(committed["ckpt_id"]),
        idempotent_replay=replay,
    )
    q_list = tuple(q.batch_id for q in wal.list_quarantined())
    return BatchAuditSnapshot(
        summary=summary,
        quarantined_batches=q_list,
        recent_entries=len(wal.list_audit(limit=20)),
    )


def fetch_audit_feed(wal: MixSnapshotWal, limit: int = 50) -> dict[str, Any]:
    entries = wal.list_audit(limit=limit)
    quarantined = wal.list_quarantined()
    return {
        "audit_count": len(entries),
        "quarantine_count": len(quarantined),
        "quarantined_batches": [
            {
                "batch_id": q.batch_id,
                "policy_version": q.policy_version,
                "reason": q.reason,
                "scorch_delta": q.scorch_delta,
                "retracted": q.retracted,
            }
            for q in quarantined
        ],
        "entries": [
            {
                "entry_id": e.entry_id,
                "batch_id": e.batch_id,
                "policy_version": e.policy_version,
                "action": e.action,
                "pre_mse": e.pre_mse,
                "post_mse": e.post_mse,
                "drift_norm": e.drift_norm,
                "active_slots": e.active_slots,
                "masked_slots": e.masked_slots,
                "quarantined": e.quarantined,
                "created_at": e.created_at,
            }
            for e in entries
        ],
    }
