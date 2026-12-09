"""Unit tests for mix_snapshot_wal."""

import tempfile
import unittest
from pathlib import Path

from mooney_mix_align.mix_snapshot_wal import (
    AuditLedgerRow,
    MixCheckpoint,
    MixSnapshotWal,
    OptimisticLockError,
    PolicyNotFoundError,
    RecipePolicy,
)


class TestMixSnapshotWal(unittest.TestCase):
    def _ckpt(self, ver: int = 1, step: int = 1) -> MixCheckpoint:
        return MixCheckpoint(
            ckpt_id=0,
            policy_version=ver,
            rev=1,
            step_index=step,
            sample_count=10,
            torque_coeff=0.25,
            temp_coeff=-0.1,
            intercept_bias=0.05,
            anchor_t_q=100,
            anchor_c_q=200,
            anchor_y_q=300,
            sum_t_q=10**22,
            sum_c_q=50,
            sum_y_q=20,
            sum_tt_q=10**25,
            sum_tc_q=10,
            sum_cc_q=5,
            sum_ty_q=8,
            sum_cy_q=-2,
        )

    def _audit(self, batch_id: str, ver: int = 1) -> AuditLedgerRow:
        return AuditLedgerRow(0, batch_id, ver, "ACCEPT", 2.0, 0.5, 0.2, 10, 0, False, "")

    def test_wal_file_persistence_and_large_int_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = str(Path(tmp) / "wal.sqlite3")
            wal = MixSnapshotWal(db_path)
            replay, payload = wal.commit_batch_atomic("k1", "b1", self._ckpt(), self._audit("b1"), expected_rev=1)
            self.assertFalse(replay)
            self.assertEqual(payload["rev"], 2)
            wal.close()

            wal2 = MixSnapshotWal(db_path)
            loaded = wal2.get_latest_checkpoint(1)
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded.sum_t_q, 10**22)
            self.assertEqual(loaded.sum_tt_q, 10**25)
            wal2.close()

    def test_idempotent_commit_replay_is_noop(self) -> None:
        wal = MixSnapshotWal(":memory:")
        first_replay, first = wal.commit_batch_atomic("idem-1", "b1", self._ckpt(), self._audit("b1"))
        second_replay, second = wal.commit_batch_atomic("idem-1", "b1", self._ckpt(), self._audit("b1"))
        self.assertFalse(first_replay)
        self.assertTrue(second_replay)
        self.assertEqual(first["ckpt_id"], second["ckpt_id"])
        self.assertEqual(wal.count_checkpoints(), 1)
        wal.close()

    def test_optimistic_lock_conflict_raises(self) -> None:
        wal = MixSnapshotWal(":memory:")
        with self.assertRaises(OptimisticLockError):
            wal.commit_batch_atomic("k-err", "b1", self._ckpt(), self._audit("b1"), expected_rev=99)
        wal.close()

    def test_publish_and_rollback_isolates_newer_batches(self) -> None:
        wal = MixSnapshotWal(":memory:")
        wal.commit_batch_atomic("k1", "b1", self._ckpt(1, 1), self._audit("b1", 1), expected_rev=1)
        p2 = RecipePolicy(2, "SBR-1502", 125.0, 0.01, 112.0, 25.0, 64.0, 0.9, 0.5, 4.0)
        pol2 = wal.publish_policy(p2, expected_rev=2)
        wal.commit_batch_atomic("k2", "b2-v2", self._ckpt(2, 1), self._audit("b2-v2", 2), expected_rev=pol2.rev)

        res = wal.rollback_policy(1, expected_rev=pol2.rev + 1)
        self.assertEqual(res["active_policy_version"], 1)
        self.assertIn("b2-v2", res["isolated_batches"])
        self.assertTrue(wal.is_batch_quarantined("b2-v2"))
        self.assertIsNone(wal.get_latest_checkpoint(2))
        self.assertIsNotNone(wal.get_latest_checkpoint(1))
        wal.close()

    def test_rollback_missing_policy_raises(self) -> None:
        wal = MixSnapshotWal(":memory:")
        with self.assertRaises(PolicyNotFoundError):
            wal.rollback_policy(999)
        wal.close()

    def test_retract_batch_records_quarantine_and_audit(self) -> None:
        wal = MixSnapshotWal(":memory:")
        out = wal.retract_batch("late-b9", reason="LATE_BATCH_RETRACTION")
        self.assertTrue(out["retracted"])
        self.assertTrue(wal.is_batch_quarantined("late-b9"))
        self.assertEqual(wal.list_audit(limit=5)[0].action, "RETRACT")
        wal.close()


if __name__ == "__main__":
    unittest.main()
