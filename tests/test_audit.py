import json
from pathlib import Path
import unittest
import numpy as np

from aerotwin.audit import HeatRBF, audit_set, blind, fit, measure, training_set
from aerotwin.model import torch, heat


class PhysicsAudit(unittest.TestCase):
    def test_split(self):
        q, y, n = training_set()
        self.assertFalse(blind(q).any())
        self.assertTrue(blind(audit_set()).all())
        self.assertEqual(len(q), len(y))
        self.assertTrue((q[:n, 3] == 0).all())
        self.assertEqual(len(q)-n, 54)

    def test_invariant_even_before_fit(self):
        q = torch.tensor(audit_set(256), requires_grad=True)
        theta = HeatRBF()(q)
        self.assertLess(heat(q, theta).abs().max().item(), 1e-10)
        # A time-dependent offset must be detected.
        bad = theta + 0.1*q[:, 3:4]
        np.testing.assert_allclose(heat(q, bad).detach().numpy(), 0.1, atol=1e-10)

    def test_saved_weights(self):
        result = json.loads(Path("results/week3.json").read_text())
        model = HeatRBF()
        model.load_state_dict({k: torch.tensor(v,dtype=torch.float64)
                               for k,v in result['weights'].items()})
        m = measure(model, audit_set())
        self.assertLess(m['max_abs_residual'], 1e-10)
        self.assertAlmostEqual(m['rmse_C'], result['metrics']['rmse_C'], places=7)
        self.assertLess(m['rmse_C'], .25)

    def test_refit(self):
        net, n, obs = fit()
        self.assertEqual((n,obs),(585,54))
        self.assertLess(measure(net,audit_set())['rmse_C'], .25)
