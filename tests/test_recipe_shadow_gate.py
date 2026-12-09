"""Unit tests for recipe_shadow_gate (shadow trial, ordering, budget, gate)."""

import json
import threading
import unittest

from mooney_mix_align.mix_parity_runner import generate_banbury_corpus
from mooney_mix_align.mix_snapshot_wal import MixSnapshotWal, RecipePolicy
from mooney_mix_align.recipe_shadow_gate import (
    DECISION_CONTINUE,
    DECISION_INSUFFICIENT,
    DECISION_PUBLISH,
    DECISION_RETRACT,
    STATE_PUBLISHED,
    STATE_RETRACTED,
    ShadowBudget,
    ShadowStateError,
    ShadowTrialRegistry,
    ShadowTrialStore,
    candidate_policy_from_payload,
    report_to_dict,
    run_concurrent_ingest,
)


def make_candidate(incumbent: RecipePolicy, version_id: int = 2, **overrides) -> RecipePolicy:
    params = {
        "version_id": version_id,
        "rubber_grade": incumbent.rubber_grade,
        "torque_center": incumbent.torque_center,
        "torque_scale": incumbent.torque_scale,
        "temp_ref_c": incumbent.temp_ref_c,
        "temp_scale": incumbent.temp_scale,
        "viscosity_bias": incumbent.viscosity_bias,
        "lr_decay": incumbent.lr_decay,
        "max_grad_norm": incumbent.max_grad_norm,
        "scorch_max_delta": incumbent.scorch_max_delta,
    }
    params.update(overrides)
    return RecipePolicy(**params)


def trial_batches(incumbent_version: int = 1, count: int = 4, items: int = 40):
    return [
        (f"truck-{idx}", generate_banbury_corpus(
            items, policy_version=incumbent_version, batch_id=f"truck-{idx}", seed=50 + idx
        ))
        for idx in range(count)
    ]


class TestShadowTrialBasics(unittest.TestCase):
    def setUp(self) -> None:
        self.wal = MixSnapshotWal(":memory:")
        self.incumbent = self.wal.get_active_policy()
        self.candidate = make_candidate(
            self.incumbent, viscosity_bias=61.5, lr_decay=0.95, max_grad_norm=1.0
        )

    def tearDown(self) -> None:
        self.wal.close()

    def test_rejects_same_version_and_blank_id(self) -> None:
        with self.assertRaises(ValueError):
            ShadowTrialStore("t", self.incumbent, make_candidate(self.incumbent, version_id=1))
        with self.assertRaises(ValueError):
            ShadowTrialStore("  ", self.incumbent, self.candidate)

    def test_ingest_idempotent_replace_keeps_deterministic_report(self) -> None:
        store = ShadowTrialStore("t1", self.incumbent, self.candidate)
        batches = trial_batches()
        for batch_id, records in batches:
            store.ingest_batch(batch_id, records)
        first = report_to_dict(store.get_report())
        # Re-ingest the same batch (retransmission) must not duplicate it.
        store.ingest_batch(batches[0][0], batches[0][1])
        second = report_to_dict(store.get_report())
        self.assertEqual(second["batch_count"], first["batch_count"])
        self.assertEqual(
            [b["parity_digest"] for b in first["batches"]],
            [b["parity_digest"] for b in second["batches"]],
        )
        self.assertEqual(second["batch_count"], 4)

    def test_formal_ledger_is_never_mutated_by_shadow(self) -> None:
        store = ShadowTrialStore("t2", self.incumbent, self.candidate)
        for batch_id, records in trial_batches():
            store.ingest_batch(batch_id, records)
        store.measure_shadow_pipeline(
            generate_banbury_corpus(300, policy_version=2, batch_id="bench")
        )
        store.evaluate_gate()
        self.assertEqual(self.wal.count_checkpoints(), 0)
        self.assertEqual(self.wal.list_audit(limit=100), [])
        self.assertEqual(self.wal.list_quarantined(), [])


class TestOutOfOrderParity(unittest.TestCase):
    def setUp(self) -> None:
        self.wal = MixSnapshotWal(":memory:")
        self.incumbent = self.wal.get_active_policy()
        self.candidate = make_candidate(self.incumbent, viscosity_bias=61.5)
        self.batches = trial_batches(count=5, items=36)

    def tearDown(self) -> None:
        self.wal.close()

    def _digests(self, store: ShadowTrialStore) -> list[str]:
        return [b.parity_digest for b in store.get_report().batches]

    def test_concurrent_shuffled_arrival_matches_canonical_replay(self) -> None:
        ordered = ShadowTrialStore("ord", self.incumbent, self.candidate)
        for batch_id, records in self.batches:
            ordered.ingest_batch(batch_id, records)
        ordered_digests = self._digests(ordered)
        ordered_verdicts = [
            (b.batch_id, b.incumbent_verdict, b.candidate_verdict, b.seq_no)
            for b in ordered.get_report().batches
        ]

        shuffled_store = ShadowTrialStore("shuf", self.incumbent, self.candidate)
        shuffled = [self.batches[4], self.batches[1], self.batches[3], self.batches[0], self.batches[2]]
        report = run_concurrent_ingest(shuffled_store, shuffled)
        self.assertEqual(self._digests(shuffled_store), ordered_digests)
        concurrent_verdicts = [
            (b.batch_id, b.incumbent_verdict, b.candidate_verdict, b.seq_no)
            for b in report.batches
        ]
        self.assertEqual(concurrent_verdicts, ordered_verdicts)

    def test_repeated_concurrent_runs_are_stable(self) -> None:
        digests_set: set[tuple[str, ...]] = set()
        for _ in range(3):
            store = ShadowTrialStore(f"rep-{threading.get_ident()}", self.incumbent, self.candidate)
            reversed_batches = list(reversed(self.batches))
            report = run_concurrent_ingest(store, reversed_batches)
            digests_set.add(tuple(b.parity_digest for b in report.batches))
        self.assertEqual(len(digests_set), 1)


class TestBudgetAndGate(unittest.TestCase):
    def setUp(self) -> None:
        self.wal = MixSnapshotWal(":memory:")
        self.incumbent = self.wal.get_active_policy()
        self.good_candidate = make_candidate(
            self.incumbent, viscosity_bias=61.5, lr_decay=0.95, max_grad_norm=1.0
        )

    def tearDown(self) -> None:
        self.wal.close()

    def _fill(self, store: ShadowTrialStore, count: int = 4) -> None:
        for batch_id, records in trial_batches(count=count):
            store.ingest_batch(batch_id, records)

    def test_budget_breach_forces_retract_even_when_fit_is_better(self) -> None:
        budget = ShadowBudget(max_elapsed_ms=0.0, max_peak_memory_kib=1.0)
        store = ShadowTrialStore("tight", self.incumbent, self.good_candidate, budget=budget)
        self._fill(store)
        bench = store.measure_shadow_pipeline(
            generate_banbury_corpus(200, policy_version=2, batch_id="bench")
        )
        self.assertFalse(bench.within_budget)
        gate = store.evaluate_gate()
        self.assertEqual(gate.decision, DECISION_RETRACT)
        self.assertEqual(gate.reason, "BUDGET_EXCEEDED")

    def test_insufficient_batches_blocks_publish(self) -> None:
        store = ShadowTrialStore(
            "few", self.incumbent, self.good_candidate,
            budget=ShadowBudget(min_trial_batches=3),
        )
        for batch_id, records in trial_batches(count=2):
            store.ingest_batch(batch_id, records)
        store.measure_shadow_pipeline(
            generate_banbury_corpus(300, policy_version=2, batch_id="bench")
        )
        gate = store.evaluate_gate()
        self.assertEqual(gate.decision, DECISION_INSUFFICIENT)
        self.assertEqual(gate.reason, "NOT_ENOUGH_TRIAL_BATCHES")

    def test_misjudge_rate_exceeded_retracts(self) -> None:
        # A large viscosity_bias shift pushes means outside the Mooney band.
        bad_candidate = make_candidate(self.incumbent, viscosity_bias=90.0)
        store = ShadowTrialStore(
            "flip", self.incumbent, bad_candidate,
            budget=ShadowBudget(max_misjudge_rate=0.0),
        )
        self._fill(store)
        store.measure_shadow_pipeline(
            generate_banbury_corpus(300, policy_version=2, batch_id="bench")
        )
        gate = store.evaluate_gate()
        self.assertGreater(gate.misjudge_rate, 0.0)
        self.assertEqual(gate.decision, DECISION_RETRACT)
        self.assertEqual(gate.reason, "JUDGMENT_FLIP_RATE_EXCEEDED")

    def test_publish_path_then_ledger_switch(self) -> None:
        store = ShadowTrialStore("good", self.incumbent, self.good_candidate)
        self._fill(store)
        store.measure_shadow_pipeline(
            generate_banbury_corpus(500, policy_version=2, batch_id="bench")
        )
        gate = store.evaluate_gate()
        self.assertEqual(gate.decision, DECISION_PUBLISH)
        result = store.publish_candidate(self.wal)
        self.assertEqual(result["published_version"], 2)
        self.assertEqual(self.wal.get_active_policy().version_id, 2)
        self.assertEqual(store.state, STATE_PUBLISHED)
        # A published trial refuses further ingestion.
        with self.assertRaises(ShadowStateError):
            store.ingest_batch("late", trial_batches(count=1)[0][1])

    def test_publish_blocked_until_gate_passes(self) -> None:
        bad_candidate = make_candidate(self.incumbent, viscosity_bias=90.0)
        store = ShadowTrialStore("blocked", self.incumbent, bad_candidate)
        self._fill(store)
        with self.assertRaises(ShadowStateError):
            store.publish_candidate(self.wal)
        # Ledger stays on the incumbent.
        self.assertEqual(self.wal.get_active_policy().version_id, self.incumbent.version_id)

    def test_retract_keeps_incumbent_booking(self) -> None:
        bad_candidate = make_candidate(self.incumbent, viscosity_bias=90.0)
        store = ShadowTrialStore("abort", self.incumbent, bad_candidate)
        self._fill(store)
        outcome = store.retract("FLOOR_REJECTED")
        self.assertEqual(outcome["state"], STATE_RETRACTED)
        self.assertEqual(self.wal.get_active_policy().version_id, self.incumbent.version_id)
        with self.assertRaises(ShadowStateError):
            store.ingest_batch("late", trial_batches(count=1)[0][1])

    def test_continue_trial_when_inconclusive(self) -> None:
        # Identical parameters => per-batch MSE essentially tied, not improved.
        twin = make_candidate(self.incumbent, version_id=2)
        store = ShadowTrialStore(
            "twin", self.incumbent, twin,
            budget=ShadowBudget(confidence_margin=0.005),
        )
        self._fill(store)
        store.measure_shadow_pipeline(
            generate_banbury_corpus(300, policy_version=2, batch_id="bench")
        )
        gate = store.evaluate_gate()
        self.assertIn(gate.decision, (DECISION_CONTINUE, DECISION_RETRACT))
        if gate.decision == DECISION_CONTINUE:
            self.assertEqual(gate.reason, "INCONCLUSIVE_NEED_MORE_BATCHES")


class TestRegistryAndSerialization(unittest.TestCase):
    def test_registry_lifecycle_and_json_serialization(self) -> None:
        wal = MixSnapshotWal(":memory:")
        incumbent = wal.get_active_policy()
        candidate = make_candidate(incumbent, viscosity_bias=61.5)
        registry = ShadowTrialRegistry()
        store = registry.create("r1", incumbent, candidate)
        self.assertEqual(registry.list_trial_ids(), ("r1",))
        with self.assertRaises(ShadowStateError):
            registry.create("r1", incumbent, candidate)
        store.ingest_batch("b", trial_batches(count=1)[0][1])
        payload = report_to_dict(store.get_report())
        json.dumps(payload)  # must be JSON serializable
        self.assertIn("batches", payload)
        self.assertIs(registry.get("r1"), store)
        with self.assertRaises(ShadowStateError):
            registry.get("missing")
        wal.close()

    def test_candidate_policy_from_payload_validation(self) -> None:
        with self.assertRaises(ValueError):
            candidate_policy_from_payload({"rubber_grade": "NR-SMR20"}, version_id=3)
        policy = candidate_policy_from_payload(
            {
                "rubber_grade": "NR-SMR20",
                "torque_center": 120.0,
                "torque_scale": 0.01,
                "temp_ref_c": 110.0,
                "temp_scale": 25.0,
                "viscosity_bias": 62.0,
                "lr_decay": 0.9,
                "max_grad_norm": 0.5,
                "scorch_max_delta": 4.0,
            },
            version_id=3,
        )
        self.assertEqual(policy.version_id, 3)


if __name__ == "__main__":
    unittest.main()
