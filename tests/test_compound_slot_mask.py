"""Unit tests for compound_slot_mask."""

import unittest

from mooney_mix_align.banbury_chunk_in import ingest_batch, split_micro_chunks
from mooney_mix_align.compound_slot_mask import (
    PolicyVersionMismatchError,
    mask_and_scale_chunk,
    mask_and_scale_chunks,
    mask_and_scale_sample,
)
from mooney_mix_align.mix_snapshot_wal import RecipePolicy


class TestCompoundSlotMask(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = RecipePolicy(
            version_id=1,
            rubber_grade="NR-SMR20",
            torque_center=120.0,
            torque_scale=0.01,
            temp_ref_c=110.0,
            temp_scale=25.0,
            viscosity_bias=62.0,
            lr_decay=0.92,
            max_grad_norm=0.5,
            scorch_max_delta=4.5,
        )

    def _rec(self, **overrides) -> dict:
        base = {
            "batch_id": "b-mask",
            "shard_id": "s1",
            "rubber_grade": "NR-SMR20",
            "event_ts": 10.0,
            "window_end_ts": 20.0,
            "rotor_torque_nm": 220.0,
            "chamber_temp_c": 135.0,
            "mooney_ml": 65.0,
            "scorch_t5_min": 12.0,
            "policy_version": 1,
            "is_padding": False,
        }
        base.update(overrides)
        return base

    def test_padding_slot_has_zero_contribution(self) -> None:
        sample = ingest_batch([self._rec(is_padding=True, rotor_torque_nm=99999.0, mooney_ml=9999.0)])[0]
        slot = mask_and_scale_sample(sample, self.policy)
        self.assertFalse(slot.valid)
        self.assertEqual(slot.weight, 0.0)
        self.assertEqual(slot.norm_torque, 0.0)
        self.assertEqual(slot.centered_mooney, 0.0)
        self.assertEqual(slot.mask_reason, "PADDING")

    def test_sentinel_and_nan_cleanup(self) -> None:
        samples = ingest_batch([
            self._rec(rotor_torque_nm=-999.0),
            self._rec(chamber_temp_c=float("nan")),
            self._rec(mooney_ml=-9999.0),
            self._rec(scorch_t5_min=-0.5),
        ])
        chunks = split_micro_chunks(samples, chunk_size=4)
        slots, rep = mask_and_scale_chunks(chunks, self.policy)
        self.assertEqual(rep.active_slots, 0)
        self.assertEqual(rep.sentinel_masked, 4)
        self.assertTrue(all(not s.valid and s.weight == 0.0 for s in slots))

    def test_future_window_leakage_masked(self) -> None:
        samples = ingest_batch([
            self._rec(event_ts=15.0, window_end_ts=20.0),
            self._rec(event_ts=25.0, window_end_ts=20.0),
            self._rec(event_ts=19.0, window_end_ts=30.0),
        ])
        chunk = split_micro_chunks(samples, chunk_size=10, cutoff_ts=18.0)[0]
        slots, rep = mask_and_scale_chunk(chunk, self.policy)
        self.assertEqual(rep.active_slots, 1)
        self.assertEqual(rep.future_window_masked, 2)
        self.assertEqual(slots[0].mask_reason, "ACTIVE")
        self.assertEqual(slots[1].mask_reason, "FUTURE_WINDOW")
        self.assertEqual(slots[2].mask_reason, "FUTURE_WINDOW")

    def test_policy_version_mismatch_strict_and_soft(self) -> None:
        stale = ingest_batch([self._rec(policy_version=2)])[0]
        soft_slot = mask_and_scale_sample(stale, self.policy, strict_version=False)
        self.assertFalse(soft_slot.valid)
        self.assertEqual(soft_slot.mask_reason, "STALE_POLICY_VERSION")
        with self.assertRaises(PolicyVersionMismatchError):
            mask_and_scale_sample(stale, self.policy, strict_version=True)

    def test_zero_temp_scale_protection(self) -> None:
        zero_pol = RecipePolicy(1, "NR-SMR20", 120.0, 0.0, 110.0, 0.0, 62.0, 0.9, 0.5, 4.5)
        sample = ingest_batch([self._rec(chamber_temp_c=110.0, rotor_torque_nm=120.0)])[0]
        slot = mask_and_scale_sample(sample, zero_pol)
        self.assertTrue(slot.valid)
        self.assertEqual(slot.norm_torque, 0.0)
        self.assertEqual(slot.norm_temp, 0.0)

    def test_scaling_values_exact(self) -> None:
        sample = ingest_batch([self._rec()])[0]
        slot = mask_and_scale_sample(sample, self.policy)
        self.assertTrue(slot.valid)
        self.assertAlmostEqual(slot.norm_torque, 1.0, places=9)
        self.assertAlmostEqual(slot.norm_temp, 1.0, places=9)
        self.assertAlmostEqual(slot.centered_mooney, 3.0, places=9)


if __name__ == "__main__":
    unittest.main()
