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
