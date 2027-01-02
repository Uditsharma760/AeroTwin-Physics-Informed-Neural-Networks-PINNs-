# Week 3 · Physics audit and rendering check

## Review draft

I trained a constrained heat model using 585 initial samples and 54 noisy synthetic sensor readings. I excluded the blade region from 60% to 85% span from the fit. The analytical derivation shows why the constrained model obeys the constant-diffusivity heat equation even in that region. At 4,096 independent points inside it, the temperature RMSE was 0.03874 °C and the largest absolute normalized PDE residual was 3.33 × 10⁻¹⁶. The residual measures consistency with the equation. The temperature error measures agreement with the synthetic reference, which belongs to the same function family as the model.

I independently checked the heat equation using centred finite differences at 3,277 held-out points. Halving the step size three times reduced the RMS residual from 2.37 × 10⁻⁵ to 3.71 × 10⁻⁷, consistent with second-order convergence.

For the saved baseline, the highest sampled absolute temperature error is 0.11842 °C at 73.81% span and 0.306 s. I also repeated the fit across four synthetic sensor-noise levels (0, 1.5, 3 and 6 °C standard deviation) and five sensor seeds. The mean held-out RMSE was 0.00001, 0.04553, 0.09107 and 0.18218 °C respectively, while every fitted model had a maximum normalized residual below 10⁻¹⁰. These are controlled synthetic experiments, not field validation. [Trial-level results](../results/noise-robustness.json).

The viewer computes predictions at 5,472 vertices. WebGL interpolates temperature across each triangle before mapping it to a fixed 380–880 °C colour scale. The legend uses the same eight colours. A fallback without WebGL uses a single average colour per face. Tests check all 41 frames for out-of-range values in both models.

[Derivation and limits](Physics-audit.md) · [Learned weights and metrics](../results/week3.json) · [Colour tests](../frontend/thermal.test.mjs)

The surface inspector picks the nearest triangle hit by a camera ray and uses its barycentric weights to calculate normalized coordinates and temperature from the displayed vertex values. Its selection remains fixed in model coordinates during time playback and model switching. Three independent numerical fixtures, including an end cap, validate the interpolated coordinates and temperature for both models. The 2D fallback still displays face-average colours; its point readout uses the same linear interpolation, not a pixel colour lookup.

## Development plan

| Date | Work | Check |
| --- | --- | --- |
| 29 Dec 2026 | Train HeatRBF, prove the identity and connect the heatmap | Blind residual, temperature error and frame coverage |
| 30 Dec | Independently approximate the PDE derivatives | Step-size convergence |
| 31 Dec | Break down errors by time and span (completed 1 Jan) | Locate the worst sampled prediction |
| 1 Jan 2027 | Vary sensor noise across seeds (completed) | Compare temperature and PDE errors |
| 2 Jan | Inspect selected points on the blade (completed) | Match surface coordinates and temperature to fixtures |
| 3 Jan | Add an accessible palette | Match the legend and colour samples |
| 4 Jan | Run a clean regression and finalize the review | Reproduce the results and check the offline viewer |
