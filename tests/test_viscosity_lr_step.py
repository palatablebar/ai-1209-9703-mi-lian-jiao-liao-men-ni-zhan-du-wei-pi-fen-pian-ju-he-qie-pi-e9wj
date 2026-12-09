"""Unit tests for viscosity_lr_step."""

import math
import unittest

from mooney_mix_align.mix_snapshot_wal import RecipePolicy
from mooney_mix_align.rotor_exact_merge import CenteredNormalEquations
from mooney_mix_align.viscosity_lr_step import (
    DriftModelState,
    StaleStateStepError,
    clip_delta_vector,
    initial_drift_state,
    predict_mooney_residual,
    solve_centered_ridge,
    step_viscosity_weights,
)


class TestViscosityLrStep(unittest.TestCase):
    def setUp(self) -> None:
        self.policy = RecipePolicy(1, "NR-SMR20", 120.0, 0.01, 110.0, 25.0, 62.0, 0.8, 0.5, 4.5)

    def test_zero_variance_collinear_safe(self) -> None:
        eq = CenteredNormalEquations(1, 20, 1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        wt, wc, bias = solve_centered_ridge(eq)
        self.assertEqual(wt, 0.0)
        self.assertEqual(wc, 0.0)
        self.assertAlmostEqual(bias, 3.0)

    def test_empty_equations_noop_step(self) -> None:
        state = initial_drift_state(1)
        eq = CenteredNormalEquations(1, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        out = step_viscosity_weights(state, eq, self.policy)
        self.assertFalse(out.step_applied)
        self.assertEqual(out.state, state)

    def test_gradient_norm_clipping(self) -> None:
        dt, dc, db, raw_n, app_n, clipped = clip_delta_vector(3.0, 4.0, 0.0, max_norm=0.5)
        self.assertTrue(clipped)
        self.assertAlmostEqual(raw_n, 5.0)
        self.assertAlmostEqual(app_n, 0.5)
        self.assertAlmostEqual(math.sqrt(dt * dt + dc * dc + db * db), 0.5, places=9)

    def test_versioned_decay_reduces_step_size(self) -> None:
        eq = CenteredNormalEquations(1, 10, 0.0, 0.0, 0.0, 10.0, 0.0, 10.0, 2.0, -1.0, 1.0)
        s0 = DriftModelState(1, 0, 0, 0.0, 0.0, 0.0)
        s1 = DriftModelState(1, 3, 10, 0.0, 0.0, 0.0)
        out0 = step_viscosity_weights(s0, eq, self.policy)
        out1 = step_viscosity_weights(s1, eq, self.policy)
        self.assertGreater(out0.effective_lr, out1.effective_lr)
        self.assertAlmostEqual(out1.effective_lr / out0.effective_lr, 0.8 ** 3, places=9)

    def test_stale_policy_version_raises(self) -> None:
        state = initial_drift_state(2)
        eq = CenteredNormalEquations(1, 5, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.5, 0.2, 1.0)
        with self.assertRaises(StaleStateStepError):
            step_viscosity_weights(state, eq, self.policy)

    def test_predict_mooney_residual(self) -> None:
        state = DriftModelState(1, 1, 10, 0.4, -0.2, 1.5)
        self.assertAlmostEqual(predict_mooney_residual(state, 2.0, 3.0), 0.4 * 2.0 - 0.2 * 3.0 + 1.5)


if __name__ == "__main__":
    unittest.main()
