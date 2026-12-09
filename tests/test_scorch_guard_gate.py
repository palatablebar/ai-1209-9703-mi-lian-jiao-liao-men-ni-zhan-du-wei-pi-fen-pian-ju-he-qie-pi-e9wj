"""Unit tests for scorch_guard_gate."""

import unittest

from mooney_mix_align.compound_slot_mask import MaskedCompoundSlot, SlotMaskReport
from mooney_mix_align.mix_snapshot_wal import RecipePolicy
from mooney_mix_align.rotor_exact_merge import CenteredNormalEquations
from mooney_mix_align.scorch_guard_gate import (
    evaluate_scorch_gate,
    verify_cross_batch_parity,
)
from mooney_mix_align.viscosity_lr_step import DriftModelState, DriftStepOutcome


class TestScorchGuardGate(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = RecipePolicy(1, "NR-SMR20", 120.0, 0.01, 110.0, 25.0, 62.0, 0.9, 0.5, 4.5)
        self.step_ok = DriftStepOutcome(
            state=DriftModelState(1, 1, 4, 0.2, -0.1, 0.3),
            target_torque_coeff=0.2,
            target_temp_coeff=-0.1,
            target_intercept_bias=0.3,
            effective_lr=0.65,
            raw_delta_norm=0.3,
            applied_delta_norm=0.195,
            clipped=False,
            step_applied=True,
        )

    def _slot(self, scorch: float = 12.0, grade: str = "NR-SMR20", mooney: float = 1.0) -> MaskedCompoundSlot:
        return MaskedCompoundSlot("b1", "s1", grade, 1, 1.0, 0.5, 0.2, mooney, scorch, 1.0, True, "ACTIVE")

    def test_accepts_normal_batch(self) -> None:
        slots = [self._slot(11.8), self._slot(12.2)]
        rep = SlotMaskReport(2, 2, 0, 0, 0, 0, 1)
        verdict = evaluate_scorch_gate("b1", slots, rep, self.policy, self.step_ok)
        self.assertTrue(verdict.accepted)
        self.assertFalse(verdict.quarantined)
        self.assertEqual(verdict.decision, "ACCEPT")

    def test_quarantines_premature_scorch(self) -> None:
        slots = [self._slot(2.1), self._slot(12.0)]
        rep = SlotMaskReport(2, 2, 0, 0, 0, 0, 1)
        verdict = evaluate_scorch_gate("b2", slots, rep, self.policy, self.step_ok)
        self.assertFalse(verdict.accepted)
        self.assertTrue(verdict.quarantined)
        self.assertEqual(verdict.reason, "PREMATURE_SCORCH_EXCURSION")

    def test_preserves_long_tail_compound_grade(self) -> None:
        slots = [self._slot(18.0, grade="EPDM-4045", mooney=18.0)]
        rep = SlotMaskReport(1, 1, 0, 0, 0, 0, 1)
        verdict = evaluate_scorch_gate("b3", slots, rep, self.policy, self.step_ok)
        self.assertTrue(verdict.accepted)
        self.assertFalse(verdict.quarantined)
        self.assertEqual(verdict.decision, "ACCEPT_LONG_TAIL")

    def test_quarantines_stale_policy_and_retracted_batch(self) -> None:
        slots = [self._slot(12.0)]
        rep_stale = SlotMaskReport(2, 1, 0, 0, 0, 1, 1)
        v_stale = evaluate_scorch_gate("b4", slots, rep_stale, self.policy, self.step_ok)
        self.assertTrue(v_stale.quarantined)
        self.assertEqual(v_stale.reason, "STALE_POLICY_VERSION")

        rep_ok = SlotMaskReport(1, 1, 0, 0, 0, 0, 1)
        v_ret = evaluate_scorch_gate("b5", slots, rep_ok, self.policy, self.step_ok, retracted_batches=["b5"])
        self.assertTrue(v_ret.quarantined)
        self.assertEqual(v_ret.reason, "RETRACTED_BATCH")

    def test_skips_when_all_slots_masked(self) -> None:
        rep_empty = SlotMaskReport(3, 0, 3, 0, 0, 0, 1)
        v = evaluate_scorch_gate("b6", [], rep_empty, self.policy, self.step_ok)
        self.assertFalse(v.accepted)
        self.assertFalse(v.quarantined)
        self.assertEqual(v.decision, "SKIP_EMPTY")

    def test_cross_batch_parity_check(self) -> None:
        e1 = CenteredNormalEquations(1, 10, 1.0, 2.0, 3.0, 4.0, 0.5, 5.0, 1.2, -0.4, 2.0)
        e2 = CenteredNormalEquations(1, 10, 1.0, 2.0, 3.0, 4.0 + 1e-11, 0.5, 5.0, 1.2, -0.4, 2.0)
        e3 = CenteredNormalEquations(1, 10, 1.0, 2.0, 3.0, 4.1, 0.5, 5.0, 1.2, -0.4, 2.0)
        self.assertTrue(verify_cross_batch_parity(e1, e2)[0])
        self.assertFalse(verify_cross_batch_parity(e1, e3)[0])


if __name__ == "__main__":
    unittest.main()
