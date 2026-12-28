import json
import unittest
from collections import Counter
from pathlib import Path
import numpy as np
from aerotwin.domain import exact, mesh, sample, sensors
from aerotwin.model import torch, flow, heat, network
from aerotwin.fluid import vortex
from aerotwin.export import load, predict


class Checks(unittest.TestCase):
    def test_heat_kernel(self):
        q = torch.rand(32,4,dtype=torch.float64,requires_grad=True)
        x,y,z,t = q.split(1,1)
        w = .065+.072*t
        yhat = .04+.43*z-.135*x+.54*(.065/w)**1.5*torch.exp(
            -((x+.125)**2+(y-.03)**2+(z-.785)**2)/w)
        np.testing.assert_allclose(exact(q.detach().numpy()),yhat.detach().numpy())
        self.assertLess(heat(q,yhat).abs().max().item(),1e-11)

    def test_momentum_and_continuity(self):
        q = torch.rand(40,4,dtype=torch.float64,requires_grad=True)
        self.assertLess(flow(q,vortex(q)).abs().max().item(),1e-12)

    def test_gradients(self):
        q = torch.rand(24,4,requires_grad=True)
        model = network()
        temp = model(q)
        (heat(q,temp).square().mean()+temp.square().mean()).backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_surface_closed(self):
        xyz,faces = mesh()
        counts = Counter(tuple(sorted((a,b))) for face in faces for a,b in zip(face,np.roll(face,1)))
        self.assertEqual(set(counts.values()),{2})
        a,b,c = xyz[faces].transpose(1,0,2)
        self.assertGreater(np.min(np.linalg.norm(np.cross(b-a,c-a),axis=1)),1e-12)

    def test_sampling(self):
        q = sample(np.random.default_rng(42),8192)
        self.assertTrue(((q[:,2:]>=0)&(q[:,2:]<=1)).all())
        np.testing.assert_allclose(q,np.loadtxt('results/collocation.csv',delimiter=',',skiprows=1),atol=1e-9)
        obs,temp = sensors(np.random.default_rng(43))
        self.assertEqual(obs.shape,(72,4))
        self.assertEqual(len(np.unique(obs[:,:3],axis=0)),8)
        self.assertTrue(np.isfinite(temp).all())

    def test_saved_metrics(self):
        m = json.loads(Path('results/metrics.json').read_text())
        test = np.loadtxt('results/test.csv',delimiter=',',skiprows=1)
        self.assertEqual(len(test),m['test_count'])
        e = test[:,4]-test[:,5]
        self.assertAlmostEqual(np.sqrt(np.mean(e*e)),m['pinn']['rmse_C'],places=5)
        self.assertAlmostEqual(np.abs(e).mean(),m['pinn']['mae_C'],places=5)
        q = torch.tensor(test[:,:4],dtype=torch.float32)
        with torch.no_grad():
            result = load()(q).numpy().ravel()*500+400
        np.testing.assert_allclose(result,test[:,5],atol=.002)

    def test_dashboard(self):
        data = json.loads(Path("frontend/src/data.json").read_text())
        net = load()
        self.assertEqual(len(data['times']),41)
        self.assertEqual(len(data['values']),41)
        for i in [0,12,40]:
            temp = predict(net,mesh()[0],data['times'][i])
            np.testing.assert_allclose(temp,np.array(data['values'][i])/10,atol=.052)
