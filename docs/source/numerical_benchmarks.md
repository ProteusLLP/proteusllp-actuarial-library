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
| Pareto severity | Shape 2.5, scale 1,000 | Mean, 99.5th percentile and TVaR |
| Gaussian capital model | 10 normal marginals, means 4 times standard deviations 100, 200, …, 1,000; common correlation 0.35 | Portfolio VaR, TVaR, diversification and each line's TVaR allocation |
| Mata reinstatement example | Poisson frequency 10, Lomax shape 3 and scale 10; one free reinstatement | Capped annual pure premiums of two layers and a combined layer |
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

## Extended validation

**Heavy-tailed severity.** Pareto quantiles and TVaR follow directly from
the survival function. The shape 2.5 gives finite variance but substantial
tail variability. A separate function sweep includes Gamma, LogNormal,
Pareto and positive- and negative-shape GPD distributions. Inverse CDFs
are assessed at probabilities from 1e-10 to 1 − 1e-10. CDF errors are
normalised by the smaller tail probability to avoid masking upper-tail
inaccuracy. LEV and mean-excess checks also include a Pareto with shape 1.2.

**Capital.** Let the vector of normal losses have mean vector $\mu$ and
covariance $\Sigma$. For total loss $S$, its standard deviation is
$s=\sqrt{\mathbf{1}^T\Sigma\mathbf{1}}$. At confidence level $p$ the
portfolio VaR and TVaR are

```{math}
\operatorname{VaR}_p(S) = \mathbf{1}^T\mu + s\Phi^{-1}(p),
\qquad
\operatorname{TVaR}_p(S) = \mathbf{1}^T\mu + s\frac{\phi(\Phi^{-1}(p))}{1-p}.
```

The TVaR allocation to line i is

```{math}
\mu_i + \frac{(\Sigma\mathbf{1})_i}{s}\frac{\phi(\Phi^{-1}(p))}{1-p}.
```

Diversification is the sum of standalone VaRs less portfolio VaR.
The model allows negative losses and is a numerical benchmark, not a
calibrated capital model.

**Reinsurance.** In addition to the unlimited layer, fixed event fixtures
test occurrence limits, aggregate deductibles, aggregate caps, paid
reinstatement premiums and a disjoint tower path by path, including
empty years. A separate experiment reproduces the 10 xs 10, 10 xs 20
and 20 xs 10 pure premiums from Mata (2000), *Pricing Excess of Loss
Reinsurance with Reinstatements*, ASTIN Bulletin 30(2), 349–368, Table 2.
The reference values 6.6128, 2.4103 and 9.2173 are rounded published
values, not exact infinite-precision answers.

**Fitting.** A deterministic quantile-spaced LogNormal sample is fitted
with and without truncation and censoring. The complete-data MLE and
observed-information covariance are available analytically; the
censored likelihood is optimised separately using SciPy. Report
parameter and likelihood errors, convergence and covariance agreement.
This is a CPU numerical check of the asymptotic uncertainty estimate,
not a finite-sample coverage study.

**Correlation repair and completion.** The nearest correlation to an
infeasible negative equicorrelation matrix has off-diagonal entries
−1/(d−1), by symmetry and the PSD constraint. The maximum-determinant
completion of an AR(1) path graph with adjacent correlation 0.6 has
entries 0.6 raised to the index distance. Compare matrix entries and
record elapsed time over increasing dimensions.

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
python -m benchmarks.benchmark_numerical --plots convergence.html
```

For GPU measurements, install the GPU extra and set PAL_USE_GPU=1 before
starting Python. Run the existing performance and memory suites on the
same machine for complementary throughput and memory results.

The numerical runner generates a JSON file containing every reference,
deterministic check, seed, replicate estimate, runtime and summary, plus
a Markdown report and optional standalone HTML convergence charts. Deterministic checks record their declared error scale and tolerance;
the original Gamma LEV and mean-excess checks use relative tolerance 1e-8.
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

PAL-NB-1 is the first protocol. Additional fitting families, alternative
copulas and uncertainty-coverage experiments can be introduced in future
protocol versions. Alternative packages may be compared only where model
definitions, numerical targets and error measures are comparable. FFT
methods and simulation methods should be compared at matched accuracy,
not just at matched numbers of grid points and paths.

## Computational scaling

A manual publication run also archives the existing core CPU/GPU throughput
suite and the supplemental CPU high-precision mean-excess sweep, fitting
optimizer comparisons, LEV and mean-excess timings. These use their own
recorded hardware and dependency metadata; timings on different runners
are not directly comparable.

The existing portfolio workload is a complementary stress test:
100 independent frequency–severity lines and an adjacent 500-layer tower.
It measures an end-to-end net 99.5th percentile and peak process RSS;
GPU results also record memory-pool observations, not total peak VRAM.
The publication workflow can opt into this profile on CPU and optionally
GPU, with 10,000 and 100,000 paths by default. A million paths is available
as a manual choice on adequately provisioned hardware; resource failures
must be retained rather than omitted. The workflow does not claim GPU
speedup until matched profiles have run successfully.

<!--pytest-codeblocks:skip-->

```bash
python -m benchmarks.profile_memory --cases portfolio --sizes 10000,100000 \\
    --portfolio-lobs 100 --portfolio-layers 500
```

No measured results are asserted on this page until a publication-profile
run has been reviewed and archived. See also the existing performance
benchmarks for operation-level timings, portfolio scaling, memory,
fitting and high-precision numerical validation.
