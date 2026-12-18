# Numerical benchmarks

PAL's numerical benchmarks assess the accuracy, statistical efficiency and
computational performance of stochastic actuarial models. The benchmark
specifications, independent reference calculations and experimental code
are public, so results can be independently reproduced.

::::{grid} 1 1 2 2
:gutter: 3

:::{grid-item-card} Numerical accuracy
:link: benchmarks/methodology
:link-type: doc

Compare distribution functions, likelihoods, dependence, reinsurance cash
flows and risk measures with analytical or independent numerical answers.
:::

:::{grid-item-card} Statistical efficiency
:link: benchmarks/methodology
:link-type: doc

Compare Monte Carlo and randomised quasi-Monte Carlo at the same simulation
counts, measuring estimation error and computational cost.
:::

:::{grid-item-card} Computational performance
:link: benchmarks/performance
:link-type: doc

Measure CPU and GPU throughput, memory and end-to-end portfolio scaling.
:::

:::{grid-item-card} Published results
:link: benchmarks/results/index
:link-type: doc

Browse versioned reports, convergence charts and downloadable raw results.
:::
::::

## Reference calculations

The first protocol, PAL-NB-1, includes the following theoretical reference
values. These are **not measured PAL results**; they define the answers
against which simulation estimates are compared.

| Quantity | Reference |
| --- | ---: |
| Gamma severity mean | 2,000 |
| Gamma severity 99.5th percentile | 7,430.13 |
| Compound Poisson–Gamma annual mean | 6,000 |
| Compound annual standard deviation | 4,242.64 |
| Compound annual 99.5th percentile | 20,389.03 |
| Expected annual ceded loss, 5,000 xs 3,000 | 736.742 |
| Gaussian copula joint exceedance above 0.9 | 4.67790% |

The frequency is Poisson with mean 3; the severity is Gamma with shape 2
and scale 1,000. The copula correlation is 0.7. See the methodology for
the full set of models, equations and error measures.

## Reproducibility

Each published result identifies the benchmark protocol, PAL release and
source commit, numerical dependencies, hardware, thread settings and
sampling method. The raw estimates from independent randomisations are
retained alongside the summary and charts.

Published measurements are reviewed separately from development smoke
checks. The benchmarks are evidence for model validation, not a
certification of accuracy for every possible model or parameterisation.

```{toctree}
:maxdepth: 2

benchmarks/methodology
benchmarks/performance
benchmarks/results/index
benchmarks/reproduce
```
