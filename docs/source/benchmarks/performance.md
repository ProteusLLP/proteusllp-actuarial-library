# Computational performance

PAL supports NumPy/SciPy computation on CPU and CuPy on CUDA-capable GPUs.
The benchmark suite measures operation-level throughput, end-to-end
simulation and memory requirements. Its results are hardware-specific.

## Core workloads

The core performance runner measures event indexing, stochastic arithmetic,
aggregate and occurrence reductions, percentile estimation, compound
frequency–severity generation, excess-of-loss calculation, Gaussian
copula generation and an end-to-end compound-to-layer-to-quantile workload.
It records warmed median runtime and median absolute deviation.
GPU measurements synchronise around timed operations; initial compilation
and setup are excluded.

## Portfolio scaling

A synthetic portfolio contains 100 independent frequency–severity lines
and a tower of 500 adjacent non-overlapping excess-of-loss layers.
The measured output is the 99.5th percentile of net annual loss.

The standard publication sizes are 10,000 and 100,000 simulations.
One million simulations is an optional stress case for adequately
provisioned hardware. This is a computational workload, not a calibrated
capital model.

The isolated-process memory profile records peak process RSS and, on GPU,
memory-pool observations. GPU pool reservations do not measure total peak
device memory.

## Numerical functions and fitting

Supplemental runs measure vectorised limited expected values and mean
excess, including stressed parameterisations, and compare fitting
optimisers on identical deterministic observations. The independent
high-precision mean-excess sweep supplies numerical validation alongside
throughput.

## Interpreting comparisons

Compare CPU and GPU only for identical workloads, model parameters,
simulation counts and precision. Report the actual hardware and numerical
software stack, the timing boundary and any failed or unavailable cases.
For statistical efficiency, compare estimation error and runtime jointly;
a faster simulation does not necessarily give a more accurate estimate
for the same computational budget.

See [published results](results/index.md) for reviewed measurements and
[reproduction instructions](reproduce.md) for commands.
