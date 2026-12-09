"""Shadow recipe trial: side-by-side dry-run judgments without ledger writes.

The shadow gate re-interprets the *same* raw Banbury telemetry under both the
incumbent policy and a candidate recipe policy. Every reported result is held
in an in-memory :class:`ShadowTrialStore`; nothing in this module ever mutates
the formal :class:`MixSnapshotWal` (checkpoints, audit ledger, quarantine
table, idempotency commits). The single exception is the explicit
:meth:`ShadowTrialStore.publish_candidate` hand-off, which an operator/API
caller invokes only after the gate returns ``PUBLISH``.

Out-of-order concurrency safety
--------------------------------
Batches may arrive from multiple mixer trucks concurrently and in any order.
The store keeps the raw records and *rebuilds* every trial state through a
canonical replay on each ingest (batches ordered by their first observation
timestamp, samples via :func:`canonical_sort`). Replay is a pure function of
the retained record set, so the per-batch verdict sequence and parity digests
are identical regardless of arrival order — each batch is always judged as if
the whole recipe batch set had been computed in canonical order.
"""

import threading
import time
import tracemalloc
from collections.abc import Iterable, Sequence
from typing import Any

from mooney_mix_align.banbury_chunk_in.service import canonical_sort, ingest_batch, split_micro_chunks
from mooney_mix_align.compound_slot_mask.service import mask_and_scale_chunks
from mooney_mix_align.mix_snapshot_wal.contracts import RecipePolicy
from mooney_mix_align.mix_snapshot_wal.service import MixSnapshotWal
from mooney_mix_align.mooney_audit_diff.service import build_parity_digest, compute_slot_mse
from mooney_mix_align.rotor_exact_merge.contracts import CenteredNormalEquations, ExactShardState
from mooney_mix_align.rotor_exact_merge.service import (
    accumulate_slots,
    empty_shard_state,
    extract_centered_equations,
    merge_shard_states,
    reduce_shard_tree,
)
from mooney_mix_align.scorch_guard_gate.service import evaluate_scorch_gate
from mooney_mix_align.viscosity_lr_step.contracts import DriftModelState, DriftStepOutcome
from mooney_mix_align.viscosity_lr_step.service import initial_drift_state, step_viscosity_weights

from .contracts import (
    DECISION_CONTINUE,
    DECISION_INSUFFICIENT,
    DECISION_PUBLISH,
    DECISION_RETRACT,
    ShadowBatchVerdict,
    ShadowBenchmark,
    ShadowBudget,
    ShadowGateDecision,
    ShadowStateError,
    ShadowTrialReport,
    STATE_PUBLISHED,
    STATE_RETRACTED,
    STATE_RUNNING,
    VERDICT_HOLD,
    VERDICT_PASS,
    VERDICT_QUARANTINE,
    VERDICT_SKIP_EMPTY,
)

DEFAULT_MOONEY_BAND_ML = 5.0
_DIGEST_TOL = 1e-9


def rebrand_records(records: Sequence[dict[str, Any]], policy_version: int) -> list[dict[str, Any]]:
    """Return record copies bound to ``policy_version`` for one trial arm.

    The shadow trial compares the same physical rubber under two recipes, so
    each arm reinterprets the raw telemetry as valid for its own policy while
    padding / sentinel / window masking still applies unchanged.
    """
    rebranded: list[dict[str, Any]] = []
    for raw in records:
        item = dict(raw)
        item["policy_version"] = policy_version
        rebranded.append(item)
    return rebranded


class _ArmState:
    """Mutable per-policy replay state (model + exact accumulator)."""

    __slots__ = ("policy", "model", "shard")

    def __init__(self, policy: RecipePolicy) -> None:
        self.policy = policy
        self.model: DriftModelState = initial_drift_state(policy.version_id)
        self.shard: ExactShardState = empty_shard_state(policy.version_id)


def _classify_verdict(
    gate_decision: str,
    quarantined: bool,
    active_slots: int,
    mean_mooney_ml: float,
    lower_limit_ml: float,
    upper_limit_ml: float,
    out_of_band: int,
) -> str:
    if active_slots == 0:
        return VERDICT_SKIP_EMPTY
    if quarantined:
        return VERDICT_QUARANTINE
    if out_of_band > 0 or not (lower_limit_ml <= mean_mooney_ml <= upper_limit_ml):
        return VERDICT_HOLD
    if gate_decision in {"ACCEPT", "ACCEPT_LONG_TAIL"}:
        return VERDICT_PASS
    return VERDICT_HOLD


def _run_arm_batch(
    arm: _ArmState,
    records: Sequence[dict[str, Any]],
    batch_id: str,
    chunk_size: int,
    cutoff_ts: float | None,
    mooney_band_ml: float,
) -> dict[str, Any]:
    samples = canonical_sort(ingest_batch(rebrand_records(records, arm.policy.version_id)))
    chunks = split_micro_chunks(samples, chunk_size=chunk_size, cutoff_ts=cutoff_ts)
    slots, mask_report = mask_and_scale_chunks(chunks, arm.policy, cutoff_ts=cutoff_ts)

    chunk_states: list[ExactShardState] = []
    pos = 0
    for chunk in chunks:
        n = len(chunk.samples)
        chunk_states.append(accumulate_slots(slots[pos : pos + n], arm.policy.version_id))
        pos += n
    batch_state = reduce_shard_tree(chunk_states, arm.policy.version_id)
    arm.shard = merge_shard_states(arm.shard, batch_state)
    equations: CenteredNormalEquations = extract_centered_equations(arm.shard)
    prior_model = arm.model
    step_outcome: DriftStepOutcome = step_viscosity_weights(prior_model, equations, arm.policy)
    verdict = evaluate_scorch_gate(
        batch_id=batch_id,
        slots=slots,
        mask_report=mask_report,
        policy=arm.policy,
        step_outcome=step_outcome,
    )
    if verdict.accepted and step_outcome.step_applied:
        arm.model = step_outcome.state

    valid_slots = [s for s in slots if s.valid and s.weight > 0.0]
    raw_mooney = [s.centered_mooney + arm.policy.viscosity_bias for s in valid_slots]
    mean_mooney = sum(raw_mooney) / len(raw_mooney) if raw_mooney else 0.0
    upper = arm.policy.viscosity_bias + mooney_band_ml
    lower = arm.policy.viscosity_bias - mooney_band_ml
    out_of_band = sum(1 for value in raw_mooney if value < lower or value > upper)
    label = _classify_verdict(
        verdict.decision,
        verdict.quarantined,
        mask_report.active_slots,
        mean_mooney,
        lower,
        upper,
        out_of_band,
    )
    mse = compute_slot_mse(slots, arm.model)
    digest = build_parity_digest(equations, arm.model)
    return {
        "label": label,
        "gate_decision": verdict.decision,
        "gate_reason": verdict.reason,
        "mse": mse,
        "mean_mooney_ml": mean_mooney,
        "upper_limit_ml": upper,
        "lower_limit_ml": lower,
        "out_of_band": out_of_band,
        "active_slots": mask_report.active_slots,
        "masked_slots": mask_report.total_slots - mask_report.active_slots,
        "sample_count": equations.sample_count,
        "digest": digest,
    }


class ShadowTrialStore:
    """Thread-safe in-memory holder of one candidate-recipe shadow trial."""

    def __init__(
        self,
        trial_id: str,
        incumbent: RecipePolicy,
        candidate: RecipePolicy,
        budget: ShadowBudget | None = None,
        mooney_band_ml: float = DEFAULT_MOONEY_BAND_ML,
        chunk_size: int = 32,
    ) -> None:
        if not trial_id or not trial_id.strip():
            raise ValueError("trial_id must be a non-empty string")
        if candidate.version_id == incumbent.version_id:
            raise ValueError("Candidate policy must differ from incumbent version")
        if mooney_band_ml <= 0.0:
            raise ValueError("mooney_band_ml must be positive")
        self.trial_id = trial_id.strip()
        self.incumbent = incumbent
        self.candidate = candidate
        self.budget = budget or ShadowBudget()
        self.mooney_band_ml = float(mooney_band_ml)
        self.chunk_size = int(chunk_size)
        self._lock = threading.RLock()
        self._raw_batches: dict[str, list[dict[str, Any]]] = {}
        self._state: str = STATE_RUNNING
        self._benchmark: ShadowBenchmark | None = None
        self._gate: ShadowGateDecision | None = None

    # ------------------------------------------------------------------ state
    @property
    def state(self) -> str:
        return self._state

    def _require_running(self) -> None:
        if self._state == STATE_PUBLISHED:
            raise ShadowStateError(f"Trial {self.trial_id} already published")
        if self._state == STATE_RETRACTED:
            raise ShadowStateError(f"Trial {self.trial_id} has been retracted")

    # ----------------------------------------------------------------- ingest
    def ingest_batch(
        self,
        batch_id: str,
        records: Sequence[dict[str, Any]],
        cutoff_ts: float | None = None,
    ) -> ShadowTrialReport:
        if not isinstance(batch_id, str) or not batch_id.strip():
            raise ValueError("batch_id must be a non-empty string")
        if not records:
            raise ValueError("records must be a non-empty list")
        with self._lock:
            self._require_running()
            self._raw_batches[batch_id.strip()] = [dict(r) for r in records]
            self._benchmark = None
            self._gate = None
            return self._replay(cutoff_ts=cutoff_ts)

    def _canonical_batch_order(self) -> list[str]:
        def first_ts(batch_id: str) -> float:
            return min(float(r.get("event_ts", 0.0)) for r in self._raw_batches[batch_id])

        return sorted(self._raw_batches, key=lambda bid: (first_ts(bid), bid))

    def _replay(self, cutoff_ts: float | None = None) -> ShadowTrialReport:
        """Pure rebuild of every arm state from the retained raw batches."""
        inc_arm = _ArmState(self.incumbent)
        cand_arm = _ArmState(self.candidate)
        verdicts: list[ShadowBatchVerdict] = []
        total_samples = 0
        discordant = 0
        improved = 0

        for seq_no, batch_id in enumerate(self._canonical_batch_order()):
            records = self._raw_batches[batch_id]
            inc_res = _run_arm_batch(
                inc_arm, records, batch_id, self.chunk_size, cutoff_ts, self.mooney_band_ml
            )
            cand_res = _run_arm_batch(
                cand_arm, records, batch_id, self.chunk_size, cutoff_ts, self.mooney_band_ml
            )
            total_samples += max(inc_res["sample_count"], cand_res["sample_count"])
            if inc_res["label"] != cand_res["label"]:
                discordant += 1
            if cand_res["mse"] + _DIGEST_TOL < inc_res["mse"]:
                improved += 1
            verdicts.append(
                ShadowBatchVerdict(
                    batch_id=batch_id,
                    seq_no=seq_no,
                    incumbent_version=self.incumbent.version_id,
                    candidate_version=self.candidate.version_id,
                    sample_count=max(inc_res["sample_count"], cand_res["sample_count"]),
                    active_slots=max(inc_res["active_slots"], cand_res["active_slots"]),
                    masked_slots=max(inc_res["masked_slots"], cand_res["masked_slots"]),
                    incumbent_verdict=inc_res["label"],
                    candidate_verdict=cand_res["label"],
                    candidate_decision=cand_res["gate_decision"],
                    candidate_reason=cand_res["gate_reason"],
                    incumbent_mse=inc_res["mse"],
                    candidate_mse=cand_res["mse"],
                    mse_delta=cand_res["mse"] - inc_res["mse"],
                    mean_mooney_ml=cand_res["mean_mooney_ml"],
                    upper_limit_ml=cand_res["upper_limit_ml"],
                    lower_limit_ml=cand_res["lower_limit_ml"],
                    out_of_band=cand_res["out_of_band"],
                    parity_digest=cand_res["digest"],
                )
            )

        batch_count = len(verdicts)
        misjudge_rate = discordant / batch_count if batch_count else 0.0
        improvement_rate = improved / batch_count if batch_count else 0.0
        return ShadowTrialReport(
            trial_id=self.trial_id,
            state=self._state,
            incumbent_version=self.incumbent.version_id,
            candidate_version=self.candidate.version_id,
            batch_count=batch_count,
            total_samples=total_samples,
            discordant_batches=discordant,
            misjudge_rate=misjudge_rate,
            mse_improvement_rate=improvement_rate,
            batches=tuple(verdicts),
            benchmark=self._benchmark,
            gate=self._gate,
        )

    def get_report(self) -> ShadowTrialReport:
        with self._lock:
            return self._replay()

    # -------------------------------------------------------------- benchmark
    def measure_shadow_pipeline(
        self,
        synthetic_records: Sequence[dict[str, Any]],
        cutoff_ts: float | None = None,
    ) -> ShadowBenchmark:
        """Time and tracemalloc a full two-arm replay at the quota scale."""
        with self._lock:
            self._require_running()
            started_tracing = not tracemalloc.is_tracing()
            if started_tracing:
                tracemalloc.start()
            t0 = time.perf_counter()
            inc_arm = _ArmState(self.incumbent)
            cand_arm = _ArmState(self.candidate)
            _run_arm_batch(
                inc_arm, synthetic_records, "shadow-bench",
                self.chunk_size, cutoff_ts, self.mooney_band_ml,
            )
            _run_arm_batch(
                cand_arm, synthetic_records, "shadow-bench",
                self.chunk_size, cutoff_ts, self.mooney_band_ml,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            _, peak = tracemalloc.get_traced_memory()
            if started_tracing:
                tracemalloc.stop()

            budget = self.budget
            within = (
                elapsed_ms <= budget.max_elapsed_ms
                and peak / 1024.0 <= budget.max_peak_memory_kib
            )
            benchmark = ShadowBenchmark(
                items=len(synthetic_records),
                elapsed_ms=round(elapsed_ms, 3),
                peak_memory_kib=round(peak / 1024.0, 2),
                within_budget=within,
                budget=budget,
            )
            self._benchmark = benchmark
            self._gate = None
            return benchmark

    # ------------------------------------------------------------------- gate
    def evaluate_gate(self) -> ShadowGateDecision:
        """Decide PUBLISH / CONTINUE_TRIAL / RETRACT / INSUFFICIENT_DATA."""
        with self._lock:
            report = self._replay()
            budget = self.budget

            if self._benchmark is not None and not self._benchmark.within_budget:
                decision = self._build_gate(
                    report, DECISION_RETRACT, "BUDGET_EXCEEDED", limits_ok=False
                )
                self._gate = decision
                return decision

            limits_ok = self._benchmark is not None and self._benchmark.within_budget
            if report.batch_count < budget.min_trial_batches:
                decision = self._build_gate(
                    report, DECISION_INSUFFICIENT, "NOT_ENOUGH_TRIAL_BATCHES", limits_ok
                )
                self._gate = decision
                return decision

            if report.misjudge_rate > budget.max_misjudge_rate:
                decision = self._build_gate(
                    report, DECISION_RETRACT, "JUDGMENT_FLIP_RATE_EXCEEDED", limits_ok
                )
                self._gate = decision
                return decision

            if report.mse_improvement_rate + budget.confidence_margin < 0.5:
                decision = self._build_gate(
                    report, DECISION_RETRACT, "NO_MSE_IMPROVEMENT", limits_ok
                )
                self._gate = decision
                return decision

            if report.mse_improvement_rate < 0.5:
                decision = self._build_gate(
                    report, DECISION_CONTINUE, "INCONCLUSIVE_NEED_MORE_BATCHES", limits_ok
                )
                self._gate = decision
                return decision

            if not limits_ok:
                decision = self._build_gate(
                    report, DECISION_INSUFFICIENT, "BENCHMARK_MISSING", limits_ok
                )
                self._gate = decision
                return decision

            decision = self._build_gate(report, DECISION_PUBLISH, "GATE_PASSED", limits_ok)
            self._gate = decision
            return decision

    def _build_gate(
        self,
        report: ShadowTrialReport,
        decision: str,
        reason: str,
        limits_ok: bool,
    ) -> ShadowGateDecision:
        return ShadowGateDecision(
            trial_id=self.trial_id,
            candidate_version=self.candidate.version_id,
            incumbent_version=self.incumbent.version_id,
            decision=decision,
            reason=reason,
            batch_count=report.batch_count,
            discordant_batches=report.discordant_batches,
            misjudge_rate=report.misjudge_rate,
            mse_improvement_rate=report.mse_improvement_rate,
            benchmark=self._benchmark,
            limits_ok=limits_ok,
        )

    # ------------------------------------------------------- hand-off / abort
    def publish_candidate(
        self,
        wal: MixSnapshotWal,
        expected_rev: int | None = None,
    ) -> dict[str, Any]:
        """Switch the formal ledger to the candidate recipe.

        This is the only method allowed to touch the WAL. It requires the gate
        to have returned ``PUBLISH``; otherwise the trial stays running and the
        incumbent recipe keeps booking.
        """
        with self._lock:
            self._require_running()
            gate = self._gate or self.evaluate_gate()
            if gate.decision != DECISION_PUBLISH:
                raise ShadowStateError(
                    f"Cannot publish: gate decision is {gate.decision} ({gate.reason})"
                )
            active = wal.get_active_policy()
            if active.version_id != self.incumbent.version_id:
                raise ShadowStateError(
                    f"Incumbent changed: ledger active v{active.version_id}, "
                    f"trial baseline v{self.incumbent.version_id}"
                )
            wal.publish_policy(self.candidate, expected_rev=expected_rev)
            self._state = STATE_PUBLISHED
            return {
                "trial_id": self.trial_id,
                "published_version": self.candidate.version_id,
                "previous_version": self.incumbent.version_id,
                "rev": wal.get_active_policy().rev,
            }

    def retract(self, reason: str = "MANUAL_RETRACT") -> dict[str, Any]:
        """Abandon the candidate. The formal ledger is deliberately untouched."""
        with self._lock:
            self._require_running()
            self._state = STATE_RETRACTED
            self._gate = self._gate or self._build_gate(
                self._replay(), DECISION_RETRACT, reason,
                limits_ok=bool(self._benchmark and self._benchmark.within_budget),
            )
            return {
                "trial_id": self.trial_id,
                "state": STATE_RETRACTED,
                "reason": reason,
                "incumbent_kept_version": self.incumbent.version_id,
            }


class ShadowTrialRegistry:
    """Process-wide collection of shadow trials, guarded by its own lock."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._trials: dict[str, ShadowTrialStore] = {}

    def create(
        self,
        trial_id: str,
        incumbent: RecipePolicy,
        candidate: RecipePolicy,
        budget: ShadowBudget | None = None,
        mooney_band_ml: float = DEFAULT_MOONEY_BAND_ML,
        chunk_size: int = 32,
    ) -> ShadowTrialStore:
        with self._lock:
            if trial_id in self._trials:
                raise ShadowStateError(f"Shadow trial {trial_id} already exists")
            store = ShadowTrialStore(
                trial_id=trial_id,
                incumbent=incumbent,
                candidate=candidate,
                budget=budget,
                mooney_band_ml=mooney_band_ml,
                chunk_size=chunk_size,
            )
            self._trials[trial_id] = store
            return store

    def get(self, trial_id: str) -> ShadowTrialStore:
        with self._lock:
            try:
                return self._trials[trial_id]
            except KeyError:
                raise ShadowStateError(f"Shadow trial {trial_id} not found") from None

    def list_trial_ids(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self._trials))


def report_to_dict(report: ShadowTrialReport) -> dict[str, Any]:
    """Dataclass-free JSON serializer for the HTTP/CLI layer."""
    return {
        "trial_id": report.trial_id,
        "state": report.state,
        "incumbent_version": report.incumbent_version,
        "candidate_version": report.candidate_version,
        "batch_count": report.batch_count,
        "total_samples": report.total_samples,
        "discordant_batches": report.discordant_batches,
        "misjudge_rate": report.misjudge_rate,
        "mse_improvement_rate": report.mse_improvement_rate,
        "benchmark": None if report.benchmark is None else {
            "items": report.benchmark.items,
            "elapsed_ms": report.benchmark.elapsed_ms,
            "peak_memory_kib": report.benchmark.peak_memory_kib,
            "within_budget": report.benchmark.within_budget,
            "budget": {
                "benchmark_items": report.benchmark.budget.benchmark_items,
                "max_elapsed_ms": report.benchmark.budget.max_elapsed_ms,
                "max_peak_memory_kib": report.benchmark.budget.max_peak_memory_kib,
                "max_misjudge_rate": report.benchmark.budget.max_misjudge_rate,
                "min_trial_batches": report.benchmark.budget.min_trial_batches,
                "confidence_margin": report.benchmark.budget.confidence_margin,
            },
        },
        "gate": None if report.gate is None else {
            "decision": report.gate.decision,
            "reason": report.gate.reason,
            "batch_count": report.gate.batch_count,
            "discordant_batches": report.gate.discordant_batches,
            "misjudge_rate": report.gate.misjudge_rate,
            "mse_improvement_rate": report.gate.mse_improvement_rate,
            "limits_ok": report.gate.limits_ok,
        },
        "batches": [
            {
                "seq_no": b.seq_no,
                "batch_id": b.batch_id,
                "sample_count": b.sample_count,
                "active_slots": b.active_slots,
                "masked_slots": b.masked_slots,
                "incumbent_verdict": b.incumbent_verdict,
                "candidate_verdict": b.candidate_verdict,
                "candidate_decision": b.candidate_decision,
                "candidate_reason": b.candidate_reason,
                "incumbent_mse": b.incumbent_mse,
                "candidate_mse": b.candidate_mse,
                "mse_delta": b.mse_delta,
                "mean_mooney_ml": b.mean_mooney_ml,
                "mooney_band": [b.lower_limit_ml, b.upper_limit_ml],
                "out_of_band": b.out_of_band,
                "parity_digest": b.parity_digest,
            }
            for b in report.batches
        ],
    }


def candidate_policy_from_payload(payload: dict[str, Any], version_id: int) -> RecipePolicy:
    """Build a candidate :class:`RecipePolicy` from an HTTP/CLI JSON payload."""
    required = (
        "rubber_grade", "torque_center", "torque_scale", "temp_ref_c", "temp_scale",
        "viscosity_bias", "lr_decay", "max_grad_norm", "scorch_max_delta",
    )
    missing = [key for key in required if key not in payload]
    if missing:
        raise ValueError(f"Candidate policy missing fields: {', '.join(missing)}")
    return RecipePolicy(
        version_id=int(version_id),
        rubber_grade=str(payload["rubber_grade"]),
        torque_center=float(payload["torque_center"]),
        torque_scale=float(payload["torque_scale"]),
        temp_ref_c=float(payload["temp_ref_c"]),
        temp_scale=float(payload["temp_scale"]),
        viscosity_bias=float(payload["viscosity_bias"]),
        lr_decay=float(payload["lr_decay"]),
        max_grad_norm=float(payload["max_grad_norm"]),
        scorch_max_delta=float(payload["scorch_max_delta"]),
    )


def budget_from_payload(payload: dict[str, Any] | None) -> ShadowBudget | None:
    if not payload:
        return None
    fields = {
        "benchmark_items": int,
        "max_elapsed_ms": float,
        "max_peak_memory_kib": float,
        "max_misjudge_rate": float,
        "min_trial_batches": int,
        "confidence_margin": float,
    }
    kwargs = {key: cast(payload[key]) for key, cast in fields.items() if key in payload}
    return ShadowBudget(**kwargs)


def run_concurrent_ingest(
    store: ShadowTrialStore,
    batches: Iterable[tuple[str, list[dict[str, Any]]]],
    cutoff_ts: float | None = None,
) -> ShadowTrialReport:
    """Stress helper: ingest batches from parallel threads (truck concurrency)."""
    barrier: threading.Barrier | None = None
    materialized = list(batches)
    if materialized:
        barrier = threading.Barrier(len(materialized))

    def worker(batch_id: str, records: list[dict[str, Any]]) -> None:
        assert barrier is not None
        barrier.wait()
        store.ingest_batch(batch_id, records, cutoff_ts=cutoff_ts)

    threads = [
        threading.Thread(target=worker, args=(batch_id, records), daemon=True)
        for batch_id, records in materialized
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return store.get_report()
