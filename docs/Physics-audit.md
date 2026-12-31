# Week 3 · Physics audit

Can the predictions satisfy the heat equation in a region that supplied no training labels? The original tanh PINN penalizes residuals. Its measured residual RMS of 0.01785 does not prove exact satisfaction. A second model, HeatRBF, enforces the PDE by its architecture. Both are retained for inspection.

## Derivation for the constrained model

Use normalized Cartesian coordinates $x=(x_1,x_2,x_3)$, time $t$ in $[0,1]$ and constant diffusivity $\alpha=0.018$. Train an affine function and one radial basis unit with learned centre $c$, amplitude $A$ and positive initial width $w_0=\exp(\ell)$. Let $r^2=\|x-c\|^2$ and $w=w_0+4\alpha t$. The output is

$$
\theta=b+v\cdot x+G,\qquad
G=A(w_0/w)^{3/2}\exp(-r^2/w).
$$

Since $w>0$ and $w'=4\alpha$, differentiating in time gives

$$
\partial_tG=4\alpha G\left(-\frac{3}{2w}+\frac{r^2}{w^2}\right).
$$

The second derivative along each spatial axis is

$$
\partial_{x_i}^2G=G\left(-\frac{2}{w}+\frac{4(x_i-c_i)^2}{w^2}\right).
$$

Sum over the three axes. The result is $\Delta G=G(-6/w+4r^2/w^2)$, so $\partial_tG=\alpha\Delta G$. Both derivatives vanish for the affine term. Therefore $\partial_t\theta-\alpha\Delta\theta=0$ everywhere in the continuous domain, for all finite model parameters with positive width. This includes the withheld region. The temperature transformation $T=400+500\theta$ preserves this identity in normalized time. Seconds in the viewer correspond to $20t$.

This proof covers the continuous constrained predictor under these assumptions. It does not extend to the original PINN, rounded exports, interpolated triangles, arbitrary boundary conditions or real turbine performance.

## Blind spatial test

Run the following from the repository root with the README environment active.

```bash
python -m aerotwin.audit
python -m unittest discover -s tests -v
```

The fit excludes **all** observations and initial samples with span $0.60\le z\le0.85$, including the centre of the hot region. The remaining 585 initial values and 54 noisy synthetic readings train nine parameters with double-precision L-BFGS. No boundary or collocation targets enter this fit. A separate random stream samples 4,096 points entirely inside the excluded band over the full time interval. PyTorch autograd computes the differential residual there.

| Check | Measured value |
| --- | ---: |
| Maximum absolute normalized residual | 3.33 × 10⁻¹⁶ |
| Residual RMS | 4.69 × 10⁻¹⁷ |
| Temperature RMSE | 0.03874 °C |
| Maximum absolute temperature error | 0.11842 °C |

The numerical check uses a tolerance of 10⁻¹⁰. Adding a spurious 0.1t term produces a residual of 0.1 in the negative control. The synthetic generator belongs to the fitted function family. That strong prior explains the small temperature error. A vanishing residual alone cannot establish accuracy, and these scores are not a head-to-head comparison with the earlier PINN under a different training split.

See [model and audit](../aerotwin/audit.py), [fitted parameters](../results/week3.json) and [tests](../tests/test_audit.py).

## Independent finite-difference check · 30 December

Run `python -m aerotwin.finite_difference` from the repository root. It loads the saved double-precision HeatRBF weights and evaluates the field with gradients disabled. No reference temperatures enter the calculation.

The check starts with the same 4,096 held-out points. A centred stencil needs samples on both sides of its centre along each Cartesian axis and in normalized time. Near a face, a displaced point can leave the twisted blade. We project each neighbour onto the local chord at its own span and check both curved faces, the withheld band and the time interval. This leaves **3,277 common centres** for all four step sizes.

For each centre, the time derivative uses the difference of the two time samples divided by $2h$. The Laplacian sums the three spatial second differences, each divided by $h^2$. The table reports the normalized residual $D_t\theta-\alpha\Delta_h\theta$. The order estimate is $\log_2(\mathrm{RMS}_{2h}/\mathrm{RMS}_h)$.

| Step $h$ | RMS residual | Maximum absolute residual | Observed order |
| ---: | ---: | ---: | ---: |
| 0.0040 | 2.37422e-5 | 1.27483e-4 | — |
| 0.0020 | 5.93577e-6 | 3.18722e-5 | 1.99995 |
| 0.0010 | 1.48396e-6 | 7.96813e-6 | 1.99999 |
| 0.0005 | 3.70990e-7 | 1.99201e-6 | 1.99999 |

Halving the step reduced RMS residual by about four each time, consistent with second-order truncation error. This is an independent numerical check of the derivatives on the interior subset. The analytical proof above establishes the continuous identity. The [regression tests](../tests/test_finite_difference.py) also check a quadratic solution with known derivatives and detect a deliberately added time drift of $0.1t$.

## Error distribution and sensor-noise sweep · 1 January 2027

Reproduce with `python -m aerotwin.robustness`. The complete [machine-readable report](../results/noise-robustness.json) retains individual trials, bins and worst-point coordinates. For the saved baseline, all 4,096 withheld points are partitioned into five equal span intervals and four equal time intervals. Bins are left-closed/right-open, except the last includes both endpoints.

| Span interval | Points | Temperature RMSE (°C) |
| --- | ---: | ---: |
| 60–65% | 814 | 0.03777 |
| 65–70% | 786 | 0.03854 |
| 70–75% | 805 | 0.04017 |
| 75–80% | 820 | 0.03792 |
| 80–85% | 871 | 0.03922 |

| Time interval | Points | Temperature RMSE (°C) |
| --- | ---: | ---: |
| 0–5 s | 1021 | 0.04173 |
| 5–10 s | 1051 | 0.03682 |
| 10–15 s | 1012 | 0.03776 |
| 15–20 s | 1012 | 0.03851 |

The largest absolute baseline error, 0.11842 °C, occurs at 73.81% span and 0.306 s. The prediction is 828.386 °C versus 828.504 °C in the synthetic reference. This is the largest sampled error, not a continuous-domain bound.

To isolate the effect of measurement noise, the experiment holds the 585 initial samples, 54 retained probe coordinates, initialization, and 4,096 held-out audit points fixed. Each noise level uses seeds 43–47 for Gaussian perturbations of the probe temperatures only. Seed-matched draws across noise levels make the comparisons paired. The initial targets remain exact and the withheld span remains excluded from fitting.

| Sensor noise SD (°C) | Mean test RMSE (°C) | RMSE range (°C) | Largest normalized PDE residual |
| ---: | ---: | ---: | ---: |
| 0 | 0.00001 | 0.00001–0.00001 | 3.33e-16 |
| 1.5 | 0.04553 | 0.03345–0.06737 | 4.44e-16 |
| 3 | 0.09107 | 0.06704–0.13478 | 3.33e-16 |
| 6 | 0.18218 | 0.13468–0.26970 | 3.33e-16 |

Across these 20 fits, mean temperature RMSE approximately doubles as nonzero sensor noise doubles, while the constrained PDE remains satisfied to floating-point accuracy. The zero-noise fits repeat the same data; their tiny residual temperature error reflects numerical optimization. The other five-seed ranges describe this controlled experiment and are not confidence intervals. This benchmark assumes a matched synthetic model family, independent Gaussian sensor noise and exact initial values; it is not evidence of robustness to real-world sensor bias, misplacement, boundary uncertainty or model mismatch.
