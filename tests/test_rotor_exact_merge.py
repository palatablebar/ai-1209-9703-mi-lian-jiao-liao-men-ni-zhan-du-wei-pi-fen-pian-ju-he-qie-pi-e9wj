"""Unit tests for rotor_exact_merge."""

import random
import unittest

from mooney_mix_align.compound_slot_mask import MaskedCompoundSlot
from mooney_mix_align.rotor_exact_merge import (
    ShardPolicyConflictError,
    accumulate_slots,
    empty_shard_state,
    extract_centered_equations,
    merge_shard_states,
    reduce_shard_tree,
)


def _slot(t: float, c: float, y: float, valid: bool = True, ver: int = 1) -> MaskedCompoundSlot:
    return MaskedCompoundSlot(
        batch_id="b1",
        shard_id="s1",
        rubber_grade="NR-SMR20",
        policy_version=ver,
        event_ts=1.0,
        norm_torque=t,
        norm_temp=c,
        centered_mooney=y,
        scorch_t5_min=12.0,
        weight=1.0 if valid else 0.0,
        valid=valid,
        mask_reason="ACTIVE" if valid else "PADDING",
    )


class TestRotorExactMerge(unittest.TestCase):
    def test_large_offset_cancellation_immunity(self) -> None:
        base = 1_000_000_000.0
        slots = [_slot(base + 0.01 * i, base - 0.02 * i, 0.5 * i) for i in range(20)]
        state = accumulate_slots(slots, policy_version=1)
        eq = extract_centered_equations(state)
        expected_var_t = sum((0.01 * (i - 9.5)) ** 2 for i in range(20))
        self.assertAlmostEqual(eq.s_tt, expected_var_t, places=8)
        self.assertEqual(eq.sample_count, 20)

    def test_merge_commutativity_and_associativity(self) -> None:
        rng = random.Random(7)
        slots = [_slot(rng.uniform(-5, 5), rng.uniform(-3, 3), rng.uniform(-10, 10)) for _ in range(45)]
        s1 = accumulate_slots(slots[:15], 1)
        s2 = accumulate_slots(slots[15:30], 1)
        s3 = accumulate_slots(slots[30:], 1)

        left_assoc = merge_shard_states(merge_shard_states(s1, s2), s3)
        right_assoc = merge_shard_states(s1, merge_shard_states(s3, s2))
        full = accumulate_slots(slots, 1)

        eq_l = extract_centered_equations(left_assoc)
        eq_r = extract_centered_equations(right_assoc)
        eq_f = extract_centered_equations(full)
        self.assertEqual(eq_l, eq_r)
        self.assertEqual(eq_l, eq_f)

    def test_padding_slots_ignored_in_accumulation(self) -> None:
        valid = [_slot(1.0, 2.0, 3.0), _slot(3.0, 4.0, 5.0)]
        with_pad = valid + [_slot(9999.0, 9999.0, 9999.0, valid=False)] * 5
        eq_clean = extract_centered_equations(accumulate_slots(valid, 1))
        eq_padded = extract_centered_equations(accumulate_slots(with_pad, 1))
        self.assertEqual(eq_clean, eq_padded)

    def test_empty_shard_identity(self) -> None:
        empty = empty_shard_state(1)
        s1 = accumulate_slots([_slot(1.5, -0.5, 2.0)], 1)
        self.assertEqual(merge_shard_states(empty, s1), s1)
        self.assertEqual(merge_shard_states(s1, empty), s1)
        eq_empty = extract_centered_equations(empty)
        self.assertEqual(eq_empty.sample_count, 0)
        self.assertEqual(eq_empty.s_tt, 0.0)

    def test_extreme_scale_quantize_without_overflow(self) -> None:
        slots = [_slot(1e120 * (i + 1), 1e120 * (6 - i), 2.0 * i) for i in range(6)]
        state = accumulate_slots(slots, 1)
        eq = extract_centered_equations(state)
        self.assertEqual(eq.sample_count, 6)
        self.assertGreater(eq.s_tt, 0.0)

    def test_cross_policy_merge_raises(self) -> None:
        s1 = accumulate_slots([_slot(1.0, 1.0, 1.0, ver=1)], 1)
        s2 = accumulate_slots([_slot(2.0, 2.0, 2.0, ver=2)], 2)
        with self.assertRaises(ShardPolicyConflictError):
            reduce_shard_tree([s1, s2], policy_version=1)


if __name__ == "__main__":
    unittest.main()
