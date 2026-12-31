"""Evaluate temperature error by location and sensitivity to synthetic probe noise."""
import json
from pathlib import Path

import numpy as np

from .audit import BAND, SEED, TOL, HeatRBF, audit_set, fit, measure
from .domain import ALPHA, BASE, SCALE, SECONDS, exact
from .model import torch

NOISE_LEVELS_C = (0., 1.5, 3., 6.)
SENSOR_SEEDS = (43, 44, 45, 46, 47)


def error_summary(errors):
    return dict(count=len(errors), bias_C=float(np.mean(errors)),
                rmse_C=float(np.sqrt(np.mean(errors**2))),
                max_abs_error_C=float(np.max(np.abs(errors))))


def stratify(values, errors, edges):
    """Disjoint half-open bins; include the upper endpoint in the final bin."""
    rows = []
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        keep = (values >= lo) & ((values <= hi) if i == len(edges)-2 else (values < hi))
        if not keep.any():
            raise ValueError(f"Empty audit bin [{lo}, {hi}]")
        rows.append(dict(lower=float(lo), upper=float(hi), **error_summary(errors[keep])))
    if sum(row['count'] for row in rows) != len(values):
        raise ValueError("Audit bins do not cover all points")
    return rows


def saved_model():
    result = json.loads(Path('results/week3.json').read_text())
    if result['alpha'] != ALPHA:
        raise ValueError("Saved diffusivity differs from current configuration")
    model = HeatRBF()
    model.load_state_dict({k: torch.tensor(v, dtype=torch.float64)
                           for k, v in result['weights'].items()})
    return model.eval()


def breakdown(net, q):
    with torch.inference_mode():
        predicted = net(torch.from_numpy(q)).numpy().ravel()
    reference = exact(q).ravel()
    errors = SCALE * (predicted - reference)
    if not np.isfinite(errors).all():
        raise RuntimeError("Non-finite baseline prediction")
    i = int(np.argmax(np.abs(errors)))
    return dict(overall=error_summary(errors),
                by_span=stratify(q[:, 2], errors, np.linspace(*BAND, 6)),
                by_time_seconds=stratify(q[:, 3]*SECONDS, errors, np.linspace(0, SECONDS, 5)),
                worst_point=dict(x=float(q[i, 0]), y=float(q[i, 1]), span=float(q[i, 2]),
                                 time_seconds=float(q[i, 3]*SECONDS),
                                 reference_C=float(BASE+SCALE*reference[i]),
                                 prediction_C=float(BASE+SCALE*predicted[i]),
                                 signed_error_C=float(errors[i])))


def noise_sweep(q, levels=NOISE_LEVELS_C, seeds=SENSOR_SEEDS):
    """Hold coordinates, initial labels and audit points fixed across all fits."""
    summaries = []
    for sigma in levels:
        trials = []
        for seed in seeds:
            model, initial, probes = fit(noise_C=sigma, sensor_seed=seed)
            metrics = measure(model, q)
            if not all(np.isfinite(v) for v in metrics.values()):
                raise RuntimeError(f"Non-finite metrics for {sigma} C, seed {seed}")
            if metrics['max_abs_residual'] >= TOL:
                raise RuntimeError("Constrained model exceeds residual tolerance")
            trials.append(dict(sensor_seed=seed, initial=initial, probes=probes, **metrics))
        rmse = np.array([row['rmse_C'] for row in trials])
        summaries.append(dict(noise_std_C=sigma, mean_rmse_C=float(rmse.mean()),
                              std_rmse_C=float(rmse.std()), min_rmse_C=float(rmse.min()),
                              max_rmse_C=float(rmse.max()),
                              worst_max_abs_error_C=max(row['max_abs_error_C'] for row in trials),
                              worst_max_abs_residual=max(row['max_abs_residual'] for row in trials),
                              trials=trials))
    return summaries


def run():
    q = audit_set()
    report = dict(audit_count=len(q), band=BAND, audit_seed=SEED+1,
                  initial_seed=SEED, sensor_seeds=SENSOR_SEEDS,
                  baseline=breakdown(saved_model(), q),
                  noise_sweep=noise_sweep(q))
    path = Path('results/noise-robustness.json')
    path.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(path)
    for row in report['noise_sweep']:
        print(f"Noise {row['noise_std_C']:g} C: mean RMSE {row['mean_rmse_C']:.5f} C; "
              f"largest PDE residual {row['worst_max_abs_residual']:.3e}")


if __name__ == '__main__':
    run()
