# AeroTwin-Physics-Informed-Neural-Networks-PINNs-

A CPU-trained physics-informed neural network (PINN) estimates temperature inside a twisted turbine blade. An interactive React and Three.js dashboard displays its predictions. This is a synthetic research exercise. No proprietary sensor readings or real engineering limits are included.

## Open the demonstration

Double-click **demo/AeroTwin.html** in Chrome or Edge. No build, Python installation or internet connection is needed for replay. Click or tap the blade to inspect its interpolated surface temperature and normalized coordinates; use Inspect peak for keyboard-accessible selection. Drag the blade to rotate it. Use the scroll wheel or zoom buttons, the reset icon and the Mesh switch. Pick a sensor, change the playback speed and press Play. Export CSV saves all 5,472 vertices at the current time. Evaluation shows the held-out errors.

The default **Week 3 · Constrained** view computes the field in the browser from trained HeatRBF weights. Choose **Original PINN** to replay the 41 exported frames or request local inference from the optional server. Rebuild after changing weights or exported data.

## Week 3

Read the [mathematical proof](docs/Physics-audit.md) and [review draft and daily plan](docs/Week-3.md). With dependencies installed, run `python -m aerotwin.audit` to refit and check the constrained model. Run `python -m aerotwin.robustness` for the synthetic noise sweep. Run `node --test frontend/*.test.mjs` from the repository root to check the legend, both models across every exported time, and surface-inspection fixtures.

## Run from source

Use Python 3.11 or 3.12 and Node 22 or 24. From the repository root on Windows PowerShell, run the following commands. The first command assumes Python 3.12 is installed.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
cd frontend
npm.cmd ci
npm.cmd run build
cd ..
.\.venv\Scripts\python.exe -m aerotwin.serve
```

Visit http://127.0.0.1:8765 and select **Original PINN** to check for **Local inference**. Press Ctrl+C to stop. For macOS or Linux, create the environment with `python3 -m venv .venv`, use `.venv/bin/python` instead of the Windows interpreter and use `npm` in place of `npm.cmd`. For a UI development server run `npm run dev` in frontend.

## Reproduce the experiment

Run these from the project root with the virtual environment active. The default training run replaces the saved forward results. To keep the original, pass a new output directory with `--out`.

```bash
python -m aerotwin.sample --count 8192
python -m aerotwin.train --steps 5000 --seed 42
python -m aerotwin.train --steps 5000 --seed 42 --inverse --out inverse_run
python -m aerotwin.fluid
python -m aerotwin.export
cd frontend
npm ci
npm run build
```

Copy frontend/dist/index.html to demo/AeroTwin.html after rebuilding. The independent inverse run writes its own metrics.json. The delivered results/inverse.json is a copy of the reference inverse metrics. Versions tested include Python 3.12, PyTorch 2.6.0 CPU, DeepXDE 1.15.1 and NumPy 2.3.5. Floating point differences may change results. The numerical tests compare the bundled artifacts, including the seed-42 sample.

## Scientific scope

All coordinates share one normalized length scale. Span z ranges from 0 to 1. Normalized time t equals seconds divided by 20. The network maps (x, y, z, t) to θ and temperature is 400 + 500θ in °C. The solid follows

```text
θ_t = α (θ_xx + θ_yy + θ_zz),   α = 0.018
w = 0.065 + 4αt
r² = (x + 0.125)² + (y - 0.03)² + (z - 0.785)²
θ = 0.04 + 0.43z - 0.135x + 0.54 (0.065/w)^1.5 exp(-r²/w)
```

The exact field supplies initial and time-dependent Dirichlet boundary targets and synthetic probe observations. Eight fixed surface locations each provide nine readings with independent Gaussian noise (standard deviation 1.5 °C). The 512 initial and 1,024 boundary labels are noiseless. Collocation sampling is uniform in chord fraction, thickness fraction, span and time. It is nonuniform in physical volume. The dashboard shows the surface, while training and testing also cover the interior.

The DeepXDE tanh network has widths 4, 48, 48, 48 and 1. PyTorch autograd differentiates with respect to the original inputs. The loss sums initial, boundary and sensor mean squared errors plus 0.25 times the mean squared heat residual. Adam uses cosine decay from 0.002 to 0.00008. The baseline has identical labels, initial weights and batches, with zero weight on physics. In history.csv the baseline physics term is zero by construction. The test residual is computed for both networks.

| Test statistic | Baseline | PINN |
|---|---:|---:|
| MAE (°C) | 2.43 | 1.66 |
| RMSE (°C) | 3.35 | 2.38 |
| Absolute error, 95th percentile (°C) | 7.28 | 5.07 |
| Maximum absolute error (°C) | 17.15 | 15.09 |
| Dimensionless residual RMS | 0.07323 | 0.01785 |

All 4,096 test points are independent samples of the **same** scenario. The 29.1% RMSE reduction comes from one run. No claim about new geometries, real turbines or CFD speed follows. The inverse run optimizes log diffusivity and recovers 0.02183, about 21.3% above the known value. A better fit alone cannot establish accurate material identification.

The auxiliary fluid network solves a separate unsteady Taylor–Green vortex benchmark on a unit box. The loss includes incompressible Navier–Stokes momentum and continuity with dimensionless viscosity 0.015. It uses synthetic boundary and initial velocity and pressure. There is no interface coupling to the solid. The dashboard gives an illustrative magnitude of uniaxial thermal stress at the hottest vertex under full restraint, E × expansion coefficient × (T_peak − 400 °C). E = 180 GPa and expansion coefficient = 12 × 10⁻⁶ /°C are assumed. No structural solver or measured material data are present. Do not use these numbers for engineering decisions.

## Files for review

- aerotwin/domain.py defines the blade, reference solution and probes. sample.py produces a reproducible CSV.
- aerotwin/model.py, train.py and fluid.py contain the scientific code. export.py and serve.py connect it to the UI.
- results/ stores training history, sensor values, checkpoints, test predictions and run summaries.
- docs/ contains the audit and weekly drafts. Review and personalize them before any submission.
- tests/ checks both equations, gradients, mesh closure, samples, the checkpoint and the dashboard.
