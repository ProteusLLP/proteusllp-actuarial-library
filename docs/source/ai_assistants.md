# PAL quick reference for coding assistants

This page is a compact map from common modelling intentions to PAL's public Python API. It is useful for coding assistants and for users who want a terse reminder of the main concepts.

## Install and import

```bash
pip install proteusllp-actuarial-library
```

```python
from pal import FrequencySeverityModel, ProteusVariable, StochasticScalar, config, set_random_seed
from pal.copulas import GaussianCopula
from pal.distributions import Gamma, LogNormal, Poisson
```

The PyPI distribution is `proteusllp-actuarial-library`; the installed Python package is `pal`.

## Configure simulations

<!--pytest-codeblocks:cont-->

```python
config.n_sims = 10_000
set_random_seed(42)
```

`config.n_sims` is the default number of Monte Carlo simulations. Use `set_random_seed` when reproducibility matters.

## Generate a stochastic variable

<!--pytest-codeblocks:cont-->

```python
loss = LogNormal(mu=14, sigma=0.5).generate()
```

`generate()` returns a `StochasticScalar` for an ordinary univariate distribution. A `StochasticScalar` represents one simulated value per simulation.

Use PAL's methods for common simulation statistics:

<!--pytest-codeblocks:cont-->

```python
mean_loss = loss.mean()
standard_deviation = loss.std()
var_995 = loss.percentile(99.5)
```

Prefer `loss.percentile(99.5)` to reaching into `loss.values` and calling `numpy.percentile` unless the raw array is specifically required for another operation.

## Arithmetic and derived variables

Arithmetic is element-wise across simulations:

<!--pytest-codeblocks:cont-->

```python
expenses = 0.10 * loss
gross = loss + expenses
```

Derived variables remain coupled to their inputs. This matters because PAL can later reorder simulations to impose dependence while keeping related quantities aligned.

## Add dependence with a copula

Generate marginal variables first, then apply a copula:

<!--pytest-codeblocks:cont-->

```python
motor = LogNormal(mu=14, sigma=0.5).generate()
property_loss = LogNormal(mu=15, sigma=0.8).generate()

copula = GaussianCopula([[1.0, 0.5], [0.5, 1.0]])
copula.apply([motor, property_loss])

portfolio = motor + property_loss
```

A copula changes dependence by reordering simulations. It should not change either marginal distribution.

Do not manually reorder `.values` when PAL coupling groups should propagate the reordering to related variables.

## Measure and choose dependence

Measure the dependence that simulated variables show, and choose copula parameters from a rank correlation or tail dependence coefficient:

<!--pytest-codeblocks:cont-->

```python
from pal.copulas import GumbelCopula
from pal.dependence import jep, tail_dependence

both_in_worst_1pct = jep([motor, property_loss], tail_probability=0.01)
upper_tail = tail_dependence(motor, property_loss, tail_probability=0.01)

copula = GumbelCopula.from_kendall_tau(0.4, dimension=2)
copula.upper_tail_dependence()
```

`jep` takes two or more variables (all must exceed their thresholds together). `jep_matrix`, `tail_dependence_matrix` and `blomqvist_beta_matrix` evaluate every pair of a `ProteusVariable` at once. Every copula has `kendall_tau()`, `spearman_rho()`, `blomqvist_beta()`, `lower_tail_dependence()`, `upper_tail_dependence()`, their `_matrix()` forms and `cdf()`.

## Frequency-severity models

For a random number of random-sized claims:

<!--pytest-codeblocks:cont-->

```python
model = FrequencySeverityModel(
    freq_dist=Poisson(mean=100),
    sev_dist=LogNormal(mu=10, sigma=1.5),
)

events = model.generate()
aggregate_loss = events.aggregate()
```

Use the event-level result when claim-level information matters. Use `aggregate()` for one total loss per simulation.

## Plot a stochastic result

PAL plotting methods return Plotly figures rather than displaying them automatically:

<!--pytest-codeblocks:cont-->

```python
fig = aggregate_loss.cdf_plot("Aggregate Loss")
```

Call `fig.show()` only in an interactive environment.

## GPU execution

Install PAL with the GPU extra in a compatible CUDA environment:

<!--pytest-codeblocks:skip-->

```bash
pip install "proteusllp-actuarial-library[gpu]"
```

Set `PAL_USE_GPU=1` before importing/running PAL when GPU execution is required. Code using the public PAL API should normally be backend-independent.

Avoid converting PAL/CuPy data to NumPy merely to perform an operation that PAL already supports, because that can introduce expensive device-to-host transfers.

## Find a tested actuarial recipe

Use PAL's built-in cookbook when starting a modelling task. Recipe source is
shipped with the installed Python package and can be retrieved without
internet access or a source checkout:

```python
from pal import api

matches = api.recipes("price excess of loss layer")
code = api.recipe(matches[0]["id"])["code"]
print(code)
```

The search results include relevant caveats (such as how policy limits,
parameter uncertainty and simulation coupling should be handled). The full recipe source is available in the generated `llms-full.txt` file,
and through the runtime API. An optional [PAL coding-agent skill](https://github.com/ProteusLLP/proteusllp-actuarial-library/tree/main/skills/pal-modeling)
provides an agent-independent workflow for discovering and validating PAL
modelling code.

## How to discover an unfamiliar API

Prefer PAL's runtime discovery helpers before guessing a class or parameter name:

```python
from pal import api

api.search("gamma")
api.search("tail dependence")
api.describe("pal.distributions.Gamma")
api.describe("pal.StochasticScalar")
```

For ordinary Python introspection, documented public objects also work naturally:

```python
import inspect

from pal import StochasticScalar
from pal.distributions import Gamma

print(inspect.signature(Gamma))
help(Gamma)
print(inspect.signature(StochasticScalar))
```

The generated [API reference](api/modules.html) is the authoritative browsable catalogue of documented classes and methods.

Useful conceptual guides are:

- [Getting started](tutorials/getting_started.html)
- [Distributions guide](tutorials/distributions_guide.html)
- [Frequency-severity modelling](tutorials/frequency_severity_modelling.html)
- [Coupling groups and copulas](tutorials/coupling_groups_and_copulas.html)
- [XoL reinsurance](tutorials/xol_reinsurance.html)
- [Risk measures and capital allocation](tutorials/risk_measures_and_allocation.html)

## Common mistakes to avoid

- Do not assume similarly named distributions use the same parameterisation as SciPy or another library; inspect PAL's signature and docstring.
- Do not discard coupling relationships by extracting and rebuilding raw arrays without a reason.
- Do not assume two generated risks are dependent until a dependence structure has been applied; derived variables, however, remain aligned with their inputs.
- Do not write CPU-only NumPy conversions into code intended to work on PAL's GPU backend.
- Do not infer undocumented public APIs from internal helper names. Prefer documented imports and classes.
- For percentiles and other operations already exposed by `StochasticScalar`, prefer the PAL method because it expresses the modelling intention directly.
