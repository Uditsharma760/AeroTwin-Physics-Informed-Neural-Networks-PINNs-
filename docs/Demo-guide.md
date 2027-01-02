# Two-minute walkthrough

1. Open demo/AeroTwin.html. Start with **Week 3 · Constrained** and open Evaluation to inspect the blind test. Then select **Original PINN** for the values below. Explain that the colour scale covers predicted surface temperature. The dataset is synthetic.
2. Start at zero seconds. The hottest vertex reads 865.9 °C. S06 is nearby but reads 803.5 °C in the prediction. Compare its orange observations with the model curve.
3. Click or tap anywhere on the visible blade to inspect its interpolated temperature, Cartesian coordinates (normalized) and span. Inspect peak selects the current hottest vertex; Clear resets the selection. Scrub time or switch models to see the reading update at the same location. Drag to rotate, toggle Mesh, reset the camera, select 4× and press Play. With Original PINN at 20 s the peak is 705.3 °C. Download a snapshot with Export CSV.
4. Open Evaluation. Explain the 29.1% RMSE reduction using both models and the same test points. Acknowledge the maximum error.
5. Show model.py and sample.py. Explain the extra physics term, then distinguish the separate flow test from a coupled simulation.

## Viva practice

**Collocation point kya hota hai?** Aisi jagah aur samay jahan temperature label ke bina equation ka residual calculate karte hain.

**Autograd kyon use kiya?** Network output ka time derivative aur space ke second derivatives chahiye. Autograd inko input ke respect mein calculate karta hai.

**Kya sirf 72 readings se model train hua?** Nahi. Initial aur boundary ki 1,536 known values bhi training mein thi.

**RMSE ka matlab?** Prediction error ka square lekar average nikalte hain aur uska square root lete hain. Bade errors ko zyada weight milta hai.

**Stress ka result kitna reliable hai?** Yeh ek illustrative estimate hai. Real blade mein mechanical constraints, material properties aur structural analysis ki zarurat hai.

**Kya flow heat equation se connected hai?** Is version mein dono alag benchmarks hain. Real coupling ke liye fluid aur solid ki boundary par heat transfer model karna padega.
