"""Fit a constrained radial-basis network and audit a blind span of the blade."""
import json
from pathlib import Path

import numpy as np
from .domain import ALPHA, BASE, SCALE, SECONDS, blade, exact, sample, sensors
from .model import heat, torch

BAND = (0.60, 0.85)
SEED = 301
TOL = 1e-10


def blind(q):
    return (q[:, 2] >= BAND[0]) & (q[:, 2] <= BAND[1])


def training_set(noise_C=1.5, sensor_seed=43):
    """Mask before generating initial labels. No collocation or boundary data."""
    rng = np.random.default_rng(SEED)
    initial = sample(rng, 768, 'initial')
    initial = initial[~blind(initial)]
    # Same synthetic probe observations as the original experiment.
    obs, readings = sensors(np.random.default_rng(sensor_seed), noise_C=noise_C)
    mask = ~blind(obs)
    q = np.vstack([initial, obs[mask]])
    y = np.vstack([exact(initial), readings[mask]])
    return q, y, len(initial)


def audit_set(n=4096):
    rng = np.random.default_rng(SEED+1)
    s, side, span, t = rng.random((4,n))
    xyz = blade(s, 2*side-1, BAND[0]+span*(BAND[1]-BAND[0]))
    return np.column_stack([xyz, t])


class HeatRBF(torch.nn.Module):
    """An affine skip connection and a trainable diffusing radial basis unit."""
    def __init__(self):
        super().__init__()
        self.affine = torch.nn.Parameter(torch.zeros(4, dtype=torch.float64))
        self.center = torch.nn.Parameter(torch.tensor([0., 0., .6], dtype=torch.float64))
        self.log_width = torch.nn.Parameter(torch.tensor(-2., dtype=torch.float64))
        self.amplitude = torch.nn.Parameter(torch.tensor(.2, dtype=torch.float64))

    def forward(self, q):
        xyz = q[:, :3]
        r2 = (xyz-self.center).square().sum(1, keepdim=True)
        w0 = self.log_width.exp()
        w = w0 + 4*ALPHA*q[:, 3:4]
        ramp = self.affine[0] + (xyz*self.affine[1:]).sum(1, keepdim=True)
        return ramp + self.amplitude*(w0/w).pow(1.5)*(-r2/w).exp()


def fit(noise_C=1.5, sensor_seed=43):
    rows, targets, count = training_set(noise_C, sensor_seed)
    x, y = torch.from_numpy(rows), torch.from_numpy(targets)
    net = HeatRBF()
    optimizer = torch.optim.LBFGS(net.parameters(), max_iter=500, line_search_fn='strong_wolfe',
                                  tolerance_grad=1e-12, tolerance_change=1e-15)

    def closure():
        optimizer.zero_grad()
        loss = (net(x)-y).square().mean()
        loss.backward()
        return loss

    optimizer.step(closure)
    return net.eval(), count, len(x)-count


def measure(net, points):
    q = torch.tensor(points, dtype=torch.float64, requires_grad=True)
    pred = net(q)
    residual = heat(q, pred).detach().numpy().ravel()
    error = (pred.detach().numpy()-exact(points)).ravel()*SCALE
    return dict(count=len(points), rms_residual=float(np.mean(residual**2)**.5),
                max_abs_residual=float(np.max(abs(residual))),
                rmse_C=float(np.mean(error**2)**.5), max_abs_error_C=float(np.max(abs(error))))


def run():
    net, initial, probes = fit()
    metrics = measure(net, audit_set())
    if not metrics['max_abs_residual'] < TOL:
        raise RuntimeError('Blind-band residual exceeds numerical tolerance')
    result = dict(band=BAND, seed=SEED, initial=initial, sensor_readings=probes,
                  alpha=ALPHA, base=BASE, scale=SCALE, seconds=SECONDS, tolerance=TOL,
                  metrics=metrics, weights={k: v.tolist() for k,v in net.state_dict().items()})
    path = Path('results/week3.json')
    path.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(path, metrics)


if __name__ == '__main__':
    run()
