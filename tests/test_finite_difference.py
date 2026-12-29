import unittest

import numpy as np

from aerotwin.audit import BAND
from aerotwin.domain import ALPHA, blade
from aerotwin.finite_difference import STEPS, check, inside, interior_points, residual


class FiniteDifferenceAudit(unittest.TestCase):
    def test_section_and_time_limits(self):
        span = np.array([.61, .70, .84, .59, .86, .70, .70, .70])
        xyz = blade(.42, [0., -1.01, 1.01, 0., 0., 0., 0., .99], span)
        q = np.column_stack((xyz, [.5, .5, .5, .5, .5, -.01, 1.01, .5]))
        np.testing.assert_array_equal(inside(q), [True] + [False]*6 + [True])

    def test_stencils_stay_in_held_out_region(self):
        q = interior_points()
        self.assertGreater(len(q), 3000)
        self.assertTrue(np.all(q[:, 2] >= BAND[0] + max(STEPS)))
        self.assertTrue(np.all(q[:, 2] <= BAND[1] - max(STEPS)))
        self.assertTrue(np.all(q[:, 3] >= max(STEPS)))
        self.assertTrue(np.all(q[:, 3] <= 1 - max(STEPS)))
        for h in STEPS:
            for shift in h * np.eye(4):
                self.assertTrue(inside(q + shift).all() and inside(q - shift).all())

    def test_known_solution_and_time_drift(self):
        # Distinct coefficients exercise the three Cartesian second derivatives.
        def solution(p):
            return (p[:, :3]**2 @ np.array([[1.], [2.], [4.]])
                    + 14 * ALPHA * p[:, 3:4])

        q = interior_points()[:64]
        for h in STEPS:
            np.testing.assert_allclose(residual(solution, q, h), 0., atol=1e-9)
            drift = residual(lambda p: solution(p) + .1*p[:, 3:4], q, h)
            np.testing.assert_allclose(drift, .1, rtol=0., atol=1e-9)

    def test_saved_field_converges_at_second_order(self):
        rows = check()['steps']
        self.assertEqual([r['step'] for r in rows], list(STEPS))
        for row in rows[1:]:
            self.assertAlmostEqual(row['order'], 2., delta=.05)
        self.assertLess(rows[-1]['rms'], 5e-7)
        self.assertLess(rows[-1]['max_abs'], 3e-6)
