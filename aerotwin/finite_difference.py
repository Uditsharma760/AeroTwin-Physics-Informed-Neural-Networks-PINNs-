"""Check the saved HeatRBF using only forward evaluations in normalized units."""
import json
from pathlib import Path

import numpy as np

from .audit import HeatRBF, audit_set, blind
from .domain import ALPHA, blade
from .model import torch

STEPS = (0.004, 0.002, 0.001, 0.0005)


def inside(q):
    """Test Cartesian points against the twisted section, blind band and time."""
    z = q[:, 2]
    leading = blade(0., 0., z)[:, :2]
    chord = blade(1., 0., z)[:, :2] - leading
    offset = q[:, :2] - leading
    s = (offset * chord).sum(1) / (chord * chord).sum(1)
    # Project onto the chord normal to compare with both curved faces.
    normal = np.column_stack((-chord[:, 1], chord[:, 0]))
    height = (offset * normal).sum(1)

    def face(side):
        edge = blade(s.clip(0., 1.), side, z)[:, :2]
        return ((edge - leading) * normal).sum(1)

    return (blind(q) & (q[:, 3] >= 0) & (q[:, 3] <= 1) &
            (s > 0) & (s < 1) & (height > face(-1.)) & (height < face(1.)))


def interior_points():
    """Retain identical centres at every resolution, including all neighbours."""
    q = audit_set()
    keep = inside(q)
    for h in STEPS:
        for shift in h * np.eye(4):
            keep &= inside(q + shift) & inside(q - shift)
    return q[keep]


def residual(predict, q, h):
    """Central differences of a scalar column. No automatic derivatives."""
    dx, dy, dz, dt = h * np.eye(4)
    rate = (predict(q + dt) - predict(q - dt)) / (2 * h)
    centre = predict(q)
    laplacian = sum((predict(q + d) - centre) + (predict(q - d) - centre)
                    for d in (dx, dy, dz)) / h**2
    return rate - ALPHA * laplacian


def check():
    saved = json.loads(Path('results/week3.json').read_text())
    if saved['alpha'] != ALPHA:
        raise ValueError('Saved diffusivity differs from the audit configuration')
    model = HeatRBF()
    model.load_state_dict({k: torch.tensor(v, dtype=torch.float64)
                           for k, v in saved['weights'].items()})
    model.eval()

    @torch.inference_mode()
    def predict(q):
        return model(torch.from_numpy(q)).numpy()

    q = interior_points()
    if not len(q):
        raise RuntimeError('No complete interior stencils')
    rows = []
    for h in STEPS:
        r = residual(predict, q, h)
        rms = float(np.sqrt(np.mean(r**2)))
        row = dict(step=h, rms=rms, max_abs=float(np.abs(r).max()))
        if not np.isfinite(rms) or rms <= 0:
            raise RuntimeError('Cannot estimate order from a zero or invalid RMS')
        if rows:
            row['order'] = float(np.log2(rows[-1]['rms'] / rms))
        rows.append(row)
    return dict(centres=len(q), steps=rows)


if __name__ == '__main__':
    report = check()
    print(json.dumps(report, indent=2, allow_nan=False))
