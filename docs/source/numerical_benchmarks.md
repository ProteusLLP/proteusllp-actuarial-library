# PAL numerical benchmark

The PAL numerical benchmark (PAL-NB-1) is a fixed, reproducible set of
actuarial calculations for comparing numerical accuracy, simulation error
and computational cost. The underlying models are synthetic and specified
in full; no proprietary data or calibrated insurance portfolio is required.

## Benchmark specification

| Model | Parameters | Quantities measured |
| --- | --- | --- |
| Gamma severity | Shape 2, scale 1,000 | Mean and 99.5th percentile |
| Compound Poisson–Gamma | Annual frequency 3; Gamma severity as above | Mean, variance, 99.5th percentile and exceedance probability at the exact 99.5th percentile |
| Occurrence XoL | 5,000 excess of 3,000, unlimited aggregate recoveries | Expected annual ceded loss |
| Gaussian copula | Two uniform marginals, latent correlation 0.7 | Probability both marginals exceed 0.9 |
| Gamma severity numerical functions | Unit scale, shapes 0.2, 2, 20; thresholds 0.01, 0.1, 1, 10, 50 | Limited expected value and conditional mean excess |

The compound loss is the sum of independent Gamma severities, with an
independent Poisson count. Conditional on count k > 0 the aggregate
is Gamma with shape 2k and scale 1,000. The aggregate has an atom at
zero. The reference CDF is obtained by summing the conditional Gamma
probabilities against Poisson weights; the omitted probability mass is
less than 1e-14. The reference quantile is found by root solving.
The mean and variance are obtained directly from the compound-distribution
moment identities.

The expected annual layer loss is three times the integral of severity
survival between attachment and exhaustion. The Gaussian joint exceedance
is calculated by one-dimensional conditional-normal integration.
Gamma limited expected values are integrated survival probabilities,
and conditional mean excess is obtained by integrating the survival ratio.
These reference paths do not invoke PAL; they use SciPy special functions
and quadrature, so they are not independent of every underlying numerical
dependency. The separate high-precision mean-excess sweep described in the
[benchmark README](https://github.com/ProteusLLP/proteusllp-actuarial-library/tree/main/benchmarks)
complements these comparisons.

## Experimental design

The publication profile uses 4,096, 16,384, 65,536 and 262,144 paths,
with 32 independent randomisations per model, sample size and sampling
method. Both MC and RQMC are run at every size with the same fixed list
of seed integers; the randomisation mechanisms differ. RQMC uses PAL's
default 32 Sobol coordinates. The simulation sizes are powers of two to
preserve Sobol balance. A small smoke profile checks functionality only.

For each estimand, the report includes bias, root mean squared error
(RMSE), relative RMSE, replicate standard deviation and standard error
of the mean estimate. Sample variance uses the usual n−1 denominator;
sample quantiles use NumPy's default linear interpolation. Under RQMC,
neither within-replicate independence nor unbiasedness of the sample
variance or quantile is assumed.

Report MC/RQMC RMSE ratios and ratios of squared RMSE multiplied by
median runtime. The latter is a descriptive work-normalised error
measure, not a guarantee that the same ratio holds at another path
count. Ratios above one favour RQMC. Report adverse results as well as
improvements. Zero observed RMSE gives an undefined ratio rather than
an infinite claimed speedup.

Timing uses warmed, synchronised wall-clock measurements, alternating
MC and RQMC execution order. It includes model construction, stochastic
generation, contract calculation and host-side statistics, but excludes
seed initialisation and reference calculations. The GPU report therefore
includes host transfers. CPU and GPU use different randomisation
implementations; bit-for-bit agreement is not expected.

## Reproducing results

From a clean checkout, install PAL into a fresh Python environment and
run from the repository root. Set numerical library thread counts
consistently, and record the full dependency lock or pip freeze alongside
the result.

<!--pytest-codeblocks:skip-->

```bash
pip install -e .
python -m benchmarks.benchmark_numerical --smoke
python -m benchmarks.benchmark_numerical
```

For GPU measurements, install the GPU extra and set PAL_USE_GPU=1 before
starting Python. Run the existing performance and memory suites on the
same machine for complementary throughput and memory results.

The numerical runner generates a JSON file containing every reference,
deterministic check, seed, replicate estimate, runtime and summary, plus
a Markdown report. The deterministic relative-error tolerance is 1e-8.
Simulation error and timing are descriptive, not CI pass/fail thresholds.
A smoke run is not evidence of statistical performance.

## Publication and interpretation

Archive the full JSON, Markdown, dependency versions, protocol identifier,
PAL commit, hardware, thread configuration and command with each published
result. Use the same machine and software environment for version-to-version
timing comparisons. Include log-log RMSE versus simulation count and RMSE
versus runtime plots for every estimand, with MC and RQMC plotted together.
Report failures, limitations and unfavourable cases. Repeat experiments on
additional machines before generalising hardware speedups.

PAL-NB-1 is the first protocol. Future protocols should add heavy-tailed
severity, likelihood fitting including censoring, correlation repair,
higher-dimensional dependence, and realistic multi-line reinsurance
portfolios. Alternative packages may be compared only where model
definitions, numerical targets and error measures are comparable. FFT
methods and simulation methods should be compared at matched accuracy,
not just at matched numbers of grid points and paths.

No measured results are asserted on this page until a publication-profile
run has been reviewed and archived. See also the existing performance
benchmarks for operation-level timings, portfolio scaling, memory,
fitting and high-precision numerical validation.
