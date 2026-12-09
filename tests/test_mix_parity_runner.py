"""Unit tests for mix_parity_runner."""

import unittest

from mooney_mix_align.mix_parity_runner import (
    generate_banbury_corpus,
    process_mix_batch,
    run_fault_replay,
    run_five_way_parity,
    run_linear_bench,
)
from mooney_mix_align.mix_snapshot_wal import MixSnapshotWal, RecipePolicy


class TestMixParityRunner(unittest.TestCase):
    def test_five_way_parity_exact_across_cut_sizes_and_shuffle(self) -> None:
        wal = MixSnapshotWal(":memory:")
        pol = wal.get_active_policy()
        corpus = generate_banbury_corpus(90, policy_version=pol.version_id, batch_id="p-test")
        report = run_five_way_parity(corpus, pol, chunk_size=11)
        self.assertTrue(report.passed)
        self.assertLessEqual(report.max_coeff_diff, 1e-12)
        digests = {m.parity_digest for m in report.modes}
        self.assertEqual(len(digests), 1)
        wal.close()

    def test_process_mix_batch_persists_and_replays_idempotently(self) -> None:
        wal = MixSnapshotWal(":memory:")
        corpus = generate_banbury_corpus(40, policy_version=1, batch_id="b-pipe")
        s1 = process_mix_batch(wal, "b-pipe", corpus, idempotency_key="idem-pipe", expected_rev=1)
        s2 = process_mix_batch(wal, "b-pipe", corpus, idempotency_key="idem-pipe", expected_rev=1)
        self.assertFalse(s1.summary.idempotent_replay)
        self.assertTrue(s2.summary.idempotent_replay)
        self.assertEqual(s1.summary.parity_digest, s2.summary.parity_digest)
        wal.close()

    def test_version_propagation_and_rollback_isolation(self) -> None:
        wal = MixSnapshotWal(":memory:")
        c1 = generate_banbury_corpus(30, policy_version=1, batch_id="b-v1")
        s1 = process_mix_batch(wal, "b-v1", c1, expected_rev=1)

        p2 = RecipePolicy(2, "SBR-1502", 125.0, 0.01, 112.0, 25.0, 64.0, 0.9, 0.5, 4.0)
        p2_saved = wal.publish_policy(p2, expected_rev=s1.summary.rev)

        stale = process_mix_batch(wal, "b-stale", generate_banbury_corpus(12, policy_version=1, batch_id="b-stale"))
        self.assertTrue(stale.summary.quarantined)
        self.assertEqual(stale.summary.reason, "STALE_POLICY_VERSION")

        c2 = generate_banbury_corpus(20, policy_version=2, batch_id="b-v2")
        s2 = process_mix_batch(wal, "b-v2", c2, expected_rev=p2_saved.rev + 1)
        rb = wal.rollback_policy(1, expected_rev=s2.summary.rev)
        self.assertIn("b-v2", rb["isolated_batches"])
        wal.close()

    def test_linear_bench_reports_bounded_scaling(self) -> None:
        report = run_linear_bench(items=400, batch_size=40)
        self.assertIsInstance(report.linear_ok, bool)
        self.assertGreater(report.throughput_items_per_sec, 0.0)
        self.assertGreater(report.peak_memory_kib, 0.0)

    def test_fault_replay_passes_all_scenarios(self) -> None:
        res = run_fault_replay()
        self.assertTrue(res["offset_parity_passed"])
        self.assertTrue(res["stale_batch_quarantined"])
        self.assertTrue(res["optimistic_lock_caught"])
        self.assertEqual(res["restored_policy_version"], 1)


if __name__ == "__main__":
    unittest.main()
