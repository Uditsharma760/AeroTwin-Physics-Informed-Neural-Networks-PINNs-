# Week 2 review draft

## PINN training and collocation points

The DeepXDE network uses PyTorch autograd to compute a time derivative and three second spatial derivatives. The sampler generates 8,192 interior points and saves their coordinates in a CSV. The training loop combines the heat residual with errors at 72 artificial readings, 512 initial samples and 1,024 boundary samples.

After 5,000 optimizer steps, the PINN reached 2.38 °C RMSE on 4,096 new points. A matched network without the residual reached 3.35 °C. The estimated reduction was 29.1% in this run. The largest PINN error was 15.09 °C. This evaluation covers one simulated scenario.

For review, run the tests, open Evaluation and show the two sets of errors. Explain why the initial and boundary values provide additional supervision and why measured data are needed before applying the model to an actual blade.
