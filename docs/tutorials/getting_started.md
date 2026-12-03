# Getting Started with PAL

This tutorial introduces the core concepts of the Proteus Actuarial
Library through a short, end-to-end example.

## Setup

```python
from pal import FrequencySeverityModel, config, set_random_seed
from pal.copulas import GaussianCopula
from pal.distributions import LogNormal, Poisson

config.n_sims = 10_000
set_random_seed(42)
```

`config.n_sims` controls how many Monte Carlo simulations are generated
globally. `set_random_seed` makes results reproducible.

## Generating Stochastic Variables

Create a loss variable from a LogNormal distribution:

<!--pytest-codeblocks:cont-->

```python
loss = LogNormal(mu=14, sigma=0.5).generate()
```

This returns a `StochasticScalar` — a vector of 10,000 simulated values.
You can inspect it immediately:

<!--pytest-codeblocks:cont-->

```python
print("Mean:", loss.mean())
print("Standard deviation:", loss.std())
print("Median:", loss.percentile(50))
print("99.5th percentile:", loss.percentile(99.5))
```

## Arithmetic on Stochastic Variables

Standard arithmetic works element-wise across simulations:

<!--pytest-codeblocks:cont-->

```python
expenses = loss * 0.10         # 10% expense loading
total = loss + expenses        # gross = loss + expenses

print("Gross expected loss:", total.mean())
```

Because `expenses` and `total` are derived from `loss`, they
automatically join the same **coupling group** — if `loss` is later
reordered by a copula, `expenses` and `total` are reordered in
lockstep.

## Combining Multiple Lines of Business

<!--pytest-codeblocks:cont-->

```python
set_random_seed(42)
motor = LogNormal(mu=14, sigma=0.5).generate()
prop = LogNormal(mu=15, sigma=0.8).generate()

combined = motor + prop
print("Motor mean:", motor.mean())
print("Property mean:", prop.mean())
print("Combined mean:", combined.mean())
print("Combined std:", combined.std())
```

```
Motor mean:      1,358,389
Property mean:   4,545,084
Combined mean:   5,903,473
Combined std:    4,399,880
```

The combined standard deviation reflects the fact that `motor` and
`prop` are **independent** — their peaks and troughs don't coincide.

## Adding Dependencies with Copulas

In reality, lines of business are often correlated (e.g. through
economic conditions). Use a copula to introduce dependence:

<!--pytest-codeblocks:cont-->

```python
set_random_seed(42)
motor = LogNormal(mu=14, sigma=0.5).generate()
prop = LogNormal(mu=15, sigma=0.8).generate()

GaussianCopula([[1, 0.5], [0.5, 1]]).apply([motor, prop])

combined = motor + prop
print("Combined mean:", combined.mean())
print("Combined std:", combined.std())
print("Combined 99.5th:", combined.percentile(99.5))
```

```
Combined mean:        5,903,473    (unchanged)
Combined std:         4,694,549    (higher — dependence adds volatility)
Combined 99.5th:     29,435,135
```

The **mean is unchanged** because copulas only reorder simulations —
they don't change the individual values. But the **standard deviation
increases** because bad years now tend to coincide across both lines.

See the [Coupling Groups, Copulas and Variable Reordering](coupling_groups_and_copulas.md)
tutorial for a deeper treatment.

## Frequency-Severity Models

For compound distributions (random number of random-sized claims):

<!--pytest-codeblocks:cont-->

```python
set_random_seed(42)
model = FrequencySeverityModel(
    freq_dist=Poisson(mean=100),
    sev_dist=LogNormal(mu=10, sigma=1.5),
)
events = model.generate()
```

This generates ~1,000,000 individual events across 10,000 simulations.
Aggregate them to get total loss per simulation:

<!--pytest-codeblocks:cont-->

```python
agg = events.aggregate()
print("Aggregate mean:", agg.mean())
print("Aggregate 99.5th percentile:", agg.percentile(99.5))
```

```
Events generated:   1,000,131
Aggregate mean:     6,783,564
Aggregate 99.5th:  15,098,023
```

See the [Frequency-Severity Modelling](frequency_severity_modelling.md)
tutorial for more detail.

## Visualisation

PAL's stochastic variables include Plotly chart helpers, so a simulation can go
straight from calculation to an interactive figure. For example, a histogram is
a quick way to inspect the shape and skew of the individual loss distribution:

<!--pytest.mark.skip-->

```python
fig = loss.histogram_plot("Loss Distribution")
fig.show()
```

```{only} html
![Histogram of simulated loss values](../_static/generated/distributions_guide_histogram.svg)
```

For aggregate losses, an empirical CDF makes probabilities and tail percentiles
easy to inspect:

<!--pytest.mark.skip-->

```python
fig = agg.cdf_plot("Aggregate Loss")
fig.show()
```

```{only} html
![Aggregate loss empirical CDF](../_static/generated/getting_started_aggregate_cdf.svg)
```

The plotting methods return standard Plotly `Figure` objects. See the
[Plotly Python documentation](https://plotly.com/python/) for the full range of
interactive charting functionality.

PAL also provides `rank_scatter_plot()` and `value_scatter_plot()` on
`ProteusVariable` containers for visualising dependence between stochastic
variables; these are particularly useful when working with copulas. See the
[Coupling Groups, Copulas and Variable Reordering](coupling_groups_and_copulas.md)
tutorial for examples.

Because the plotting methods do not display anything themselves, headless code
can simply avoid calling `.show()`. The older `show_cdf()` and
`show_histogram()` convenience methods remain available for backwards
compatibility.

## Configuration Summary

| Setting | Default | Description |
|---------|---------|-------------|
| `config.n_sims` | 100,000 | Number of Monte Carlo simulations |
| `config.rng` | `numpy.random.default_rng()` | Random number generator |
| `set_random_seed(n)` | — | Set seed for reproducibility |
| `PAL_SUPPRESS_PLOTS` | unset | Set to `true` to suppress plots |
| `PAL_USE_GPU` | unset | Set to `1` for CuPy GPU acceleration |

## Next Steps

- [Distributions Guide](distributions_guide.md) — choosing and fitting
  distributions
- [Monte Carlo and Randomized QMC](randomized_qmc.md) — comparing
  simulation quality and computational cost
- [Frequency-Severity Modelling](frequency_severity_modelling.md) —
  compound models and event-level analysis
- [Coupling Groups, Copulas and Variable Reordering](coupling_groups_and_copulas.md) —
  dependency structures
- [Saving and Sharing PAL Data](data_io.md) —
  CSV/Parquet exchange, snapshots and cloud storage
- [Pricing an XoL Reinsurance Program](xol_reinsurance.md) — layers,
  towers and reinstatements

## Randomized quasi-Monte Carlo sampling

For models where variance reduction is useful, PAL can use independently
scrambled Sobol sequences in place of pseudorandom numbers. Once enabled,
distributions and copulas use Sobol coordinates without changing their usual
generation calls. PAL automatically starts a new, independently scrambled and
shuffled block after the selected number of coordinates has been used.

```python
from pal import set_random_seed
from pal.config import set_sampling_method
from pal.distributions import Normal

set_sampling_method("rqmc", dimensions=32)
set_random_seed(42)
loss_factor = Normal(mu=0, sigma=1).generate(n_sims=1024)
set_sampling_method("mc")  # Return to ordinary Monte Carlo
```

You can also use `start_new_sampling_block()` from `pal.config` to separate
logical parts of a model. The dimension counter then restarts at one with a
fresh randomization. PAL handles the block transitions automatically otherwise.

Powers of two are recommended for the strongest Sobol balance properties;
other simulation counts are supported. See the [MC and RQMC comparison](randomized_qmc.md)
tutorial for copula density plots and accuracy benchmarks. Blocks use independent randomizations,
so the whole model is not a single high-dimensional Sobol design. QMC may help
some models more than others, and uncertainty estimates should be based on
independent randomizations rather than treating the simulated paths as IID.
PAL reconstructs each scrambled Sobol coordinate on demand from direction
numbers and Gray-coded simulation indices, without caching a full design matrix.
On NVIDIA GPUs it obtains direction numbers via cuRAND's `nvmath-python` bindings
(Python 3.10 to 3.14) and performs reconstruction using CuPy operations.
Continuous inverse transforms supported by CuPy stay on the device; other
quantiles may use SciPy on the CPU. CPU and GPU sequences differ.

