import json
from pathlib import Path
import unittest

import numpy as np

from aerotwin.audit import TOL, audit_set, blind, training_set
from aerotwin.domain import exact
from aerotwin.robustness import (NOISE_LEVELS_C, SENSOR_SEEDS, breakdown, noise_sweep,
                                saved_model, stratify)


class RobustnessAudit(unittest.TestCase):
    def test_noise_changes_only_probe_labels(self):
        q0, y0, n = training_set(0., 43)
        q1, y1, _ = training_set(1.5, 43)
        q2, y2, _ = training_set(3., 43)
        np.testing.assert_array_equal(q0, q1)
        np.testing.assert_array_equal(q0, q2)
        np.testing.assert_allclose(y0, exact(q0))
        np.testing.assert_array_equal(y0[:n], y1[:n])
        np.testing.assert_allclose(y2-y0, 2*(y1-y0), atol=1e-15)
        self.assertFalse(blind(q0).any())
        _, other, _ = training_set(1.5, 44)
        self.assertFalse(np.array_equal(y1[n:], other[n:]))
        for bad in (-1., float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                training_set(bad)

    def test_bins_include_edges_once(self):
        rows = stratify(np.array([0., .5, 1.]), np.array([1., 2., 3.]), [0., .5, 1.])
        self.assertEqual([row['count'] for row in rows], [1, 2])
        self.assertAlmostEqual(rows[1]['rmse_C'], np.sqrt(6.5))

    def test_saved_breakdown(self):
        q = audit_set()
        report = breakdown(saved_model(), q)
        for name in ('by_span', 'by_time_seconds'):
            bins = report[name]
            self.assertEqual(sum(row['count'] for row in bins), len(q))
            mean_square = sum(row['rmse_C']**2 * row['count'] for row in bins)/len(q)
            self.assertAlmostEqual(mean_square, report['overall']['rmse_C']**2)
        self.assertAlmostEqual(abs(report['worst_point']['signed_error_C']),
                               report['overall']['max_abs_error_C'])

    def test_repeatable_noise_fit(self):
        q = audit_set(512)
        a = noise_sweep(q, (3.,), (43,))[0]
        b = noise_sweep(q, (3.,), (43,))[0]
        self.assertAlmostEqual(a['mean_rmse_C'], b['mean_rmse_C'], places=8)
        self.assertLess(a['worst_max_abs_residual'], TOL)

    def test_committed_report(self):
        report = json.loads(Path('results/noise-robustness.json').read_text())
        self.assertEqual(report['audit_count'], 4096)
        self.assertEqual([row['noise_std_C'] for row in report['noise_sweep']], list(NOISE_LEVELS_C))
        for row in report['noise_sweep']:
            self.assertEqual([t['sensor_seed'] for t in row['trials']], list(SENSOR_SEEDS))
            self.assertLess(row['worst_max_abs_residual'], TOL)
            self.assertAlmostEqual(row['mean_rmse_C'], np.mean([t['rmse_C'] for t in row['trials']]))
            for trial in row['trials']:
                self.assertEqual((trial['initial'], trial['probes'], trial['count']), (585, 54, 4096))
