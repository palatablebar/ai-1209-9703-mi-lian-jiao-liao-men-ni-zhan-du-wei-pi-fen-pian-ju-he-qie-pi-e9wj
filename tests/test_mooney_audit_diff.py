"""Unit tests for mooney_audit_diff."""

import unittest

from mooney_mix_align.compound_slot_mask import MaskedCompoundSlot, SlotMaskReport
from mooney_mix_align.mix_snapshot_wal import MixSnapshotWal
from mooney_mix_align.mooney_audit_diff import (
    build_parity_digest,
    compute_slot_mse,
    fetch_audit_feed,
    reconcile_and_record,
)
from mooney_mix_align.rotor_exact_merge import accumulate_slots, extract_centered_equations
from mooney_mix_align.scorch_guard_gate import ScorchExcursionStats, ScorchGateVerdict
from mooney_mix_align.viscosity_lr_step import initial_drift_state, step_viscosity_weights


class TestMooneyAuditDiff(unittest.TestCase):
    def _slots(self) -> list[MaskedCompoundSlot]:
        return [
            MaskedCompoundSlot("b1", "s1", "NR-SMR20", 1, 1.0, 0.0, 0.0, 0.0, 12.0, 1.0, True, "ACTIVE"),
            MaskedCompoundSlot("b1", "s1", "NR-SMR20", 1, 2.0, 1.0, 0.5, 0.8, 12.0, 1.0, True, "ACTIVE"),
            MaskedCompoundSlot("b1", "s1", "NR-SMR20", 1, 3.0, 2.0, 1.0, 1.6, 12.0, 1.0, True, "ACTIVE"),
            MaskedCompoundSlot("b1", "s1", "NR-SMR20", 1, 4.0, 0.0, 0.0, 999.0, 12.0, 0.0, False, "PADDING"),
        ]

    def test_compute_slot_mse_ignores_masked_slots(self) -> None:
        slots = self._slots()
        state = initial_drift_state(1)
        mse = compute_slot_mse(slots, state)
        expected = (0.0 + 0.64 + 2.56) / 3.0
        self.assertAlmostEqual(mse, expected, places=9)

    def test_parity_digest_deterministic(self) -> None:
        slots = self._slots()
        eq = extract_centered_equations(accumulate_slots(slots, 1))
        st = initial_drift_state(1)
        self.assertEqual(build_parity_digest(eq, st), build_parity_digest(eq, st))

    def test_reconcile_and_record_accepts_and_lowers_mse(self) -> None:
        wal = MixSnapshotWal(":memory:")
        pol = wal.get_active_policy()
        slots = self._slots()
        merged = accumulate_slots(slots, 1)
        eq = extract_centered_equations(merged)
        prior = initial_drift_state(1)
        step_out = step_viscosity_weights(prior, eq, pol)
        verdict = ScorchGateVerdict(
            "b1", 1, True, False, "ACCEPT", "WITHIN_SCORCH_BAND", 0.0, 1.0,
            ScorchExcursionStats(3, 12.0, 12.0, 0.0, 0.8, ()),
        )
        snap = reconcile_and_record(
            wal, "b1", "k1", slots, SlotMaskReport(4, 3, 1, 0, 0, 0, 1),
            merged, eq, prior, step_out, verdict, expected_rev=1,
        )
        self.assertLess(snap.summary.post_mse, snap.summary.pre_mse)
        self.assertEqual(snap.summary.masked_slots, 1)
        self.assertFalse(snap.summary.quarantined)
        wal.close()

    def test_reconcile_quarantines_without_advancing_step(self) -> None:
        wal = MixSnapshotWal(":memory:")
        pol = wal.get_active_policy()
        slots = self._slots()
        merged = accumulate_slots(slots, 1)
        eq = extract_centered_equations(merged)
        prior = initial_drift_state(1)
        step_out = step_viscosity_weights(prior, eq, pol)
        verdict = ScorchGateVerdict(
            "b-bad", 1, False, True, "QUARANTINE", "PREMATURE_SCORCH_EXCURSION", 9.0, 0.0,
            ScorchExcursionStats(3, 2.0, 2.0, 10.0, 0.8, ()),
        )
        snap = reconcile_and_record(
            wal, "b-bad", "k-bad", slots, SlotMaskReport(4, 3, 1, 0, 0, 0, 1),
            merged, eq, prior, step_out, verdict,
        )
        self.assertTrue(snap.summary.quarantined)
        self.assertEqual(snap.summary.step_index, 0)
        self.assertIn("b-bad", snap.quarantined_batches)
        wal.close()

    def test_fetch_audit_feed_returns_entries_and_quarantines(self) -> None:
        wal = MixSnapshotWal(":memory:")
        wal.retract_batch("b-ret")
        feed = fetch_audit_feed(wal, limit=10)
        self.assertEqual(feed["quarantine_count"], 1)
        self.assertGreaterEqual(feed["audit_count"], 1)
        wal.close()


if __name__ == "__main__":
    unittest.main()
