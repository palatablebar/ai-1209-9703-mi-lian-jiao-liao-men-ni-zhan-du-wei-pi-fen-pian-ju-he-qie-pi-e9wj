"""Pipeline runner, 5-way cut-batch parity checks, linear bench, and fault replay."""

import math
import random
import time
import tracemalloc
from typing import Any, Sequence

from mooney_mix_align.banbury_chunk_in.service import (
    canonical_sort,
    ingest_batch,
    split_micro_chunks,
)
from mooney_mix_align.compound_slot_mask.service import mask_and_scale_chunks
from mooney_mix_align.mix_snapshot_wal.contracts import OptimisticLockError, RecipePolicy
from mooney_mix_align.mix_snapshot_wal.service import MixSnapshotWal
from mooney_mix_align.mooney_audit_diff.contracts import BatchAuditSnapshot
from mooney_mix_align.mooney_audit_diff.service import build_parity_digest, reconcile_and_record
from mooney_mix_align.rotor_exact_merge.service import (
    accumulate_slots,
    extract_centered_equations,
    from_checkpoint_fields,
    merge_shard_states,
    reduce_shard_tree,
)
from mooney_mix_align.scorch_guard_gate.service import evaluate_scorch_gate
from mooney_mix_align.viscosity_lr_step.service import (
    initial_drift_state,
    step_viscosity_weights,
)

from .contracts import FiveWayParityReport, LinearBenchReport, ParityModeResult


def process_mix_batch(
    wal: MixSnapshotWal,
    batch_id: str,
    records: Sequence[dict[str, Any]],
    idempotency_key: str | None = None,
    chunk_size: int = 32,
    cutoff_ts: float | None = None,
    expected_rev: int | None = None,
    by_shard: bool = False,
) -> BatchAuditSnapshot:
    policy = wal.get_active_policy()
    prior_ckpt = wal.get_latest_checkpoint(policy.version_id)
    prior_model = initial_drift_state(policy.version_id, prior_ckpt)

    samples = ingest_batch(records)
    chunks = split_micro_chunks(samples, chunk_size=chunk_size, cutoff_ts=cutoff_ts, by_shard=by_shard)
    all_slots, mask_report = mask_and_scale_chunks(chunks, policy, cutoff_ts=cutoff_ts)

    chunk_states = []
    pos = 0
    for ch in chunks:
        n = len(ch.samples)
        chunk_states.append(accumulate_slots(all_slots[pos : pos + n], policy.version_id))
        pos += n

    batch_state = reduce_shard_tree(chunk_states, policy.version_id)
    if prior_ckpt is not None and prior_ckpt.policy_version == policy.version_id:
        merged_state = merge_shard_states(from_checkpoint_fields(prior_ckpt), batch_state)
    else:
        merged_state = batch_state

    equations = extract_centered_equations(merged_state)
    step_outcome = step_viscosity_weights(prior_model, equations, policy)
    retracted = [q.batch_id for q in wal.list_quarantined() if q.retracted]
    verdict = evaluate_scorch_gate(
        batch_id=batch_id,
        slots=all_slots,
        mask_report=mask_report,
        policy=policy,
        step_outcome=step_outcome,
        retracted_batches=retracted,
    )

    idem = idempotency_key or f"{batch_id}:v{policy.version_id}"
    return reconcile_and_record(
        wal=wal,
        batch_id=batch_id,
        idempotency_key=idem,
        slots=all_slots,
        mask_report=mask_report,
        merged_state=merged_state,
        equations=equations,
        prior_model=prior_model,
        step_outcome=step_outcome,
        verdict=verdict,
        expected_rev=expected_rev,
    )


def _eval_mode(
    mode: str,
    records: Sequence[dict[str, Any]],
    policy: RecipePolicy,
    chunk_size: int,
    cutoff_ts: float | None,
    by_shard: bool,
    shuffle_seed: int | None = None,
) -> ParityModeResult:
    samples = ingest_batch(records)
    if shuffle_seed is not None:
        rng = random.Random(shuffle_seed)
        samples = list(samples)
        rng.shuffle(samples)
    else:
        samples = canonical_sort(samples)
    chunks = split_micro_chunks(samples, chunk_size=chunk_size, cutoff_ts=cutoff_ts, by_shard=by_shard)
    slots, _ = mask_and_scale_chunks(chunks, policy, cutoff_ts=cutoff_ts)
    states = []
    idx = 0
    for ch in chunks:
        n = len(ch.samples)
        states.append(accumulate_slots(slots[idx : idx + n], policy.version_id))
        idx += n
    merged = reduce_shard_tree(states, policy.version_id)
    eq = extract_centered_equations(merged)
    prior = initial_drift_state(policy.version_id)
    out = step_viscosity_weights(prior, eq, policy)
    digest = build_parity_digest(eq, out.state)
    return ParityModeResult(
        mode=mode,
        sample_count=eq.sample_count,
        torque_coeff=out.state.torque_coeff,
        temp_coeff=out.state.temp_coeff,
        intercept_bias=out.state.intercept_bias,
        parity_digest=digest,
    )


def run_five_way_parity(
    records: Sequence[dict[str, Any]],
    policy: RecipePolicy,
    chunk_size: int = 16,
    cutoff_ts: float | None = None,
) -> FiveWayParityReport:
    n_total = max(1, len(records))
    modes = (
        _eval_mode("single_item", records, policy, 1, cutoff_ts, False),
        _eval_mode("micro_batch", records, policy, max(2, chunk_size), cutoff_ts, False),
        _eval_mode("full_batch", records, policy, n_total, cutoff_ts, False),
        _eval_mode("shuffled", records, policy, 7, cutoff_ts, False, shuffle_seed=202611),
        _eval_mode("sharded", records, policy, 5, cutoff_ts, True),
    )
    ref = modes[0]
    max_diff = 0.0
    for item in modes[1:]:
        diff = max(
            abs(item.torque_coeff - ref.torque_coeff),
            abs(item.temp_coeff - ref.temp_coeff),
            abs(item.intercept_bias - ref.intercept_bias),
        )
        max_diff = max(max_diff, diff)
    passed = max_diff <= 1e-9 and all(m.sample_count == ref.sample_count for m in modes)
    return FiveWayParityReport(passed=passed, max_coeff_diff=max_diff, modes=modes)


def generate_banbury_corpus(
    items: int,
    policy_version: int = 1,
    batch_id: str = "mix-b001",
    seed: int = 42,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    grades = ("NR-SMR20", "SBR-1502", "BR-9000", "EPDM-4045")
    shards = ("banbury-A", "banbury-B", "banbury-C", "banbury-D")
    rows: list[dict[str, Any]] = []
    for idx in range(items):
        is_pad = (idx % 37 == 36)
        torque = 115.0 + (idx % 25) * 2.1 + rng.uniform(-1.5, 1.5)
        temp = 105.0 + (idx % 17) * 1.4 + rng.uniform(-0.8, 0.8)
        mooney = 61.5 + 0.045 * (torque - 120.0) - 0.18 * (temp - 110.0) + rng.uniform(-0.2, 0.2)
        rows.append(
            {
                "batch_id": batch_id,
                "shard_id": shards[idx % len(shards)],
                "rubber_grade": grades[idx % len(grades)],
                "event_ts": float(idx) * 0.5,
                "window_end_ts": float(items) * 0.6,
                "rotor_torque_nm": 9999.0 if is_pad else torque,
                "chamber_temp_c": -999.0 if is_pad else temp,
                "mooney_ml": 999.0 if is_pad else mooney,
                "scorch_t5_min": 11.8 + rng.uniform(-1.0, 1.0),
                "policy_version": policy_version,
                "is_padding": is_pad,
                "sample_seq": idx,
            }
        )
    return rows


def run_linear_bench(items: int = 1500, batch_size: int = 50) -> LinearBenchReport:
    policy = MixSnapshotWal(":memory:").get_active_policy()
    quarter_items = max(50, items // 4)
    q_corpus = generate_banbury_corpus(quarter_items, policy_version=policy.version_id, batch_id="bench-q")
    f_corpus = generate_banbury_corpus(items, policy_version=policy.version_id, batch_id="bench-f")

    t0 = time.perf_counter()
    _eval_mode("quarter", q_corpus, policy, batch_size, None, True)
    q_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    _eval_mode("full", f_corpus, policy, batch_size, None, True)
    f_ms = (time.perf_counter() - t1) * 1000.0

    tracemalloc.start()
    _eval_mode("mem", f_corpus, policy, batch_size, None, True)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    ratio = f_ms / max(q_ms, 0.05)
    throughput = items / max(f_ms / 1000.0, 1e-6)
    return LinearBenchReport(
        items=items,
        batch_size=batch_size,
        elapsed_ms=round(f_ms, 3),
        throughput_items_per_sec=round(throughput, 1),
        peak_memory_kib=round(peak / 1024.0, 2),
        quarter_elapsed_ms=round(q_ms, 3),
        scaling_ratio=round(ratio, 2),
        linear_ok=ratio < 10.0 and math.isfinite(throughput),
    )


def run_fault_replay() -> dict[str, Any]:
    wal = MixSnapshotWal(":memory:")
    pol_v1 = wal.get_active_policy()

    offset_rows = [
        {
            "batch_id": "offset-b1",
            "shard_id": "s1",
            "rubber_grade": "NR-SMR20",
            "event_ts": float(i),
            "window_end_ts": 100.0,
            "rotor_torque_nm": 1_000_000_000.0 + 10.0 * i,
            "chamber_temp_c": 110.0 + 0.5 * i,
            "mooney_ml": 62.0 + 0.1 * i,
            "scorch_t5_min": 12.0,
            "policy_version": 1,
        }
        for i in range(12)
    ]
    offset_pol = RecipePolicy(1, "NR-SMR20", 1_000_000_000.0, 0.01, 110.0, 25.0, 62.0, 0.92, 0.5, 4.5, 1, True)
    offset_parity = run_five_way_parity(offset_rows, offset_pol, chunk_size=4)

    mixed_rows = generate_banbury_corpus(40, policy_version=1, batch_id="replay-mixed")
    mixed_rows.append(
        {
            "batch_id": "replay-mixed",
            "shard_id": "s1",
            "rubber_grade": "NR-SMR20",
            "event_ts": 9999.0,
            "window_end_ts": 100.0,
            "rotor_torque_nm": 500.0,
            "chamber_temp_c": 180.0,
            "mooney_ml": 120.0,
            "scorch_t5_min": 12.0,
            "policy_version": 1,
        }
    )
    snap_ok = process_mix_batch(wal, "replay-mixed", mixed_rows, chunk_size=10, cutoff_ts=100.0)

    pol_v2 = RecipePolicy(2, "SBR-1502", 125.0, 0.01, 112.0, 25.0, 64.0, 0.9, 0.5, 4.0)
    wal.publish_policy(pol_v2, expected_rev=snap_ok.summary.rev)
    stale_snap = process_mix_batch(wal, "stale-v1", generate_banbury_corpus(10, policy_version=1, batch_id="stale-v1"))

    lock_conflict_caught = False
    try:
        process_mix_batch(wal, "lock-err", generate_banbury_corpus(10, policy_version=2, batch_id="lock-err"), expected_rev=1)
    except OptimisticLockError:
        lock_conflict_caught = True

    v2_snap = process_mix_batch(wal, "valid-v2", generate_banbury_corpus(16, policy_version=2, batch_id="valid-v2"))
    rb_res = wal.rollback_policy(1, expected_rev=v2_snap.summary.rev)
    wal.close()
    return {
        "offset_parity_passed": offset_parity.passed,
        "offset_max_diff": offset_parity.max_coeff_diff,
        "mixed_masked_slots": snap_ok.summary.masked_slots,
        "stale_batch_quarantined": stale_snap.summary.quarantined,
        "optimistic_lock_caught": lock_conflict_caught,
        "rollback_isolated_batches": rb_res["isolated_batches"],
        "restored_policy_version": rb_res["active_policy_version"],
        "base_policy_version": pol_v1.version_id,
    }
