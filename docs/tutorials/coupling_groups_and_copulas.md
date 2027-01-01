# Coupling Groups, Copulas and Variable Reordering

This guide explains how PAL manages dependencies between stochastic
variables. It covers three interconnected concepts:

1. **Coupling Groups** — automatic tracking of related variables
2. **Copulas** — creating dependency structures between variables
3. **Variable Reordering** — how copulas work under the hood

A runnable version of all examples below is available at
`examples/example_couplings_and_copulas.py`.

## 1. Coupling Groups

### What Is a Coupling Group?

Every `StochasticScalar` in PAL belongs to a **coupling group** — a
set of variables that are linked by computation. When you create an
independent variable, it gets its own coupling group. When you combine
variables in arithmetic, their coupling groups merge.

```python
from pal import config, set_random_seed
from pal.copulas import GaussianCopula, GumbelCopula
from pal.distributions import Gamma, LogNormal, Normal, Pareto, Poisson
from pal.frequency_severity import FrequencySeverityModel
from pal.variables import ProteusVariable

config.n_sims = 10_000
set_random_seed(42)

motor = LogNormal(mu=14, sigma=0.5).generate()
prop = LogNormal(mu=15, sigma=0.8).generate()

# Each starts in its own group
motor.coupled_variable_group is prop.coupled_variable_group
# => False
```

When variables are combined, they become coupled:

<!--pytest-codeblocks:cont-->

```python
total = motor + prop

# Now all three share the same coupling group
motor.coupled_variable_group is prop.coupled_variable_group
# => True

len(motor.coupled_variable_group)
# => 3
```

Derived variables also join automatically:

<!--pytest-codeblocks:cont-->

```python
motor_with_expenses = motor * 1.1

motor_with_expenses.coupled_variable_group is motor.coupled_variable_group
# => True

len(motor.coupled_variable_group)
# => 4
```

### Why Coupling Groups Matter

Coupling groups solve a critical problem: **when a copula reorders one
variable's simulations, all related variables must be reordered in
exactly the same way** to preserve their mathematical relationships.

Consider this scenario:

<!--pytest-codeblocks:cont-->

```python
set_random_seed(42)
loss_a = LogNormal(mu=14, sigma=0.5).generate()
loss_b = LogNormal(mu=15, sigma=0.8).generate()

# Derive a variable from loss_a
loss_a_expenses = loss_a * 1.15  # 15% expense loading
```

Before any copula, `loss_a` and `loss_a_expenses` have a perfect 1.15×
relationship because simulation `i` of both variables corresponds to the
same underlying scenario.

Now apply a copula to correlate `loss_a` with `loss_b`:

<!--pytest-codeblocks:cont-->

```python
GaussianCopula([[1.0, 0.7], [0.7, 1.0]]).apply([loss_a, loss_b])
```

After the copula reorders `loss_a`, the 1.15× ratio is preserved because
PAL's coupling group system automatically reorders `loss_a_expenses` with
the same permutation as `loss_a`.

### NumPy Functions

Elementwise NumPy functions keep coupling on `StochasticScalar`, `FreqSevSims`
and `ProteusVariable`, as arithmetic does. They include `np.where`,
`np.select`, `np.clip` and `np.round`, and lookups such as `np.interp`,
`np.digitize` and `np.isin`:

<!--pytest-codeblocks:cont-->

```python
import numpy as np

# Commission reduces from 30% to 20% as the loss grows, up to a maximum amount
rate = np.interp(loss_a, [0, 1_000_000, 5_000_000], [0.30, 0.25, 0.20])
commission = np.clip(loss_a * rate, None, 500_000)

commission.coupled_variable_group is loss_a.coupled_variable_group
# => True
```

A lookup is coupled to the values being looked up, not to the table. Likewise,
`np.percentile` and `np.quantile` are coupled to the levels if these are
simulated. Functions
which depend on the order of the simulations, such as `np.sort` and
`np.cumsum`, return results which are not coupled. PAL raises a
`NotImplementedError` for any other function which returns one value per
simulation, because it cannot tell whether they are still aligned. To use such
a function without coupling, apply it to `np.asarray(loss_a)`.

### Coupling Imported Simulation Data

When PAL imports a table of stochastic variables, a shared `Simulation`
identifier represents one joint outcome across all columns and dimensions.
`ProteusVariable.from_dataframe`, `from_csv` and `from_parquet` therefore
put all stochastic leaves imported in that call into a single coupling group
by default. A later permutation will move those joint scenario outcomes
together.

This does **not** change the dependence in the imported observations.
Coupling is an instruction about keeping scenarios aligned; it is not a
correlation coefficient or fitted copula. For independently sampled
marginals that you intend to combine using a copula, use
`couple=False` on import. Separate imports do not automatically share
a coupling group.

Ordinary CSV and Parquet tables do not record an original model's
coupling-group boundaries. For exact reconstruction of those boundaries,
including multiple independent groups in one hierarchy, use
`pal.serialization.save` and `load`. The
[Data Interchange and Serialization tutorial](data_io.md) includes working
examples and SQL/cloud storage integration.

### Copying Variables

Python's `copy.deepcopy` creates an independent set of simulations, which is
useful for comparing dependency assumptions without changing the original
model. Variables copied together in one call stay aligned with each other, but
not with the originals. Pickling and unpickling behaves in the same way.

<!--pytest-codeblocks:cont-->

```python
from copy import deepcopy

independent = ProteusVariable(
    "line",
    {
        "Motor": LogNormal(mu=14, sigma=0.5).generate(),
        "Property": LogNormal(mu=15, sigma=0.8).generate(),
    },
)
correlated = deepcopy(independent)
GaussianCopula([[1.0, 0.7], [0.7, 1.0]]).apply(correlated)

print("Original:", independent.correlation_matrix()[0, 1])
print("Copy:", correlated.correlation_matrix()[0, 1])
```

A shallow copy made with `copy.copy` stays in the original's coupling group.

## 2. Copulas

A copula defines a dependency structure (correlation pattern) between
random variables. PAL provides several copula families, each producing
different patterns of dependence, especially in the tails.

### Available Copula Types

| Family | Class | Key Parameters | Tail Dependence |
|--------|-------|----------------|-----------------|
| **Elliptical** | | | |
| Gaussian | `GaussianCopula` | Correlation matrix | None |
| Student's T | `StudentsTCopula` | Correlation matrix, `dof` | Symmetric |
| **Archimedean** | | | |
| Gumbel | `GumbelCopula` | `theta`, `n` | Upper |
| Clayton | `ClaytonCopula` | `theta`, `n` | Lower |
| Frank | `FrankCopula` | `theta`, `n` | None |
| Joe | `JoeCopula` | `theta`, `n` | Upper |
| **Extreme value** | | | |
| MM1 | `MM1Copula` | `delta_matrix`, `theta` | Upper |
| Galambos | `GalambosCopula` | `theta`, `d` | Upper |
| Hüsler-Reiss | `HuslerReissCopula` | `lambda_matrix` | Upper |
| Extremal T | `ExtremalTCopula` | `correlation_matrix`, `nu` | Upper |
| **Other** | | | |
| Plackett | `PlackettCopula` | `delta` | None |

### Comparing Copula Types

<!--pytest-codeblocks:cont-->

```python
import numpy as np

config.n_sims = 10_000
set_random_seed(42)
x = LogNormal(mu=10, sigma=1.0).generate()
y = LogNormal(mu=10, sigma=1.0).generate()
GaussianCopula([[1.0, 0.8], [0.8, 1.0]]).apply([x, y])
np.corrcoef(x.ranks, y.ranks)[0, 1]
```

### Scatter Plots — Rank Space

The best way to understand how copulas differ is to plot the variables in
**rank space** (plotting the ranks rather than the raw values). This removes
the effect of the marginal distributions and isolates the dependency
structure. Simulations with the same value share their average rank, so years
without a loss appear at a single point.

```{only} html
![Copula dependency structures in rank space](../_static/generated/copula_scatter_plots.svg)
```

- **Independent**: uniform scatter with no pattern
- **Gaussian**: elliptical concentration along the diagonal
- **Gumbel**: strong clustering in the upper-right corner (upper tail)
- **Clayton**: strong clustering in the lower-left corner (lower tail)
- **Student's T**: similar to Gaussian but with heavier concentration in
  both corners (both tails)

PAL can also generate all pairwise scatter plots directly from a
`ProteusVariable`:

<!--pytest.mark.skip-->

```python
dependency = ProteusVariable("variable", {"X": x, "Y": y})
dependency.rank_scatter_plot(title="Dependency in rank space").show()
dependency.value_scatter_plot(title="Dependency in value space").show()
```

```{only} html
![Pairwise dependency in rank space](../_static/generated/copula_rank_scatter.svg)

![Pairwise dependency in value space](../_static/generated/copula_value_scatter.svg)
```

For multivariate variables these methods plot every unordered pair. By default
pairs are shown in subplots; pass `frames=True` to show one pair at a time with
a Plotly slider.

### Choosing Parameters from Rank Correlations

Dependence is usually known as a rank correlation or a tail dependence
coefficient rather than as a copula parameter. Each copula can report the
Kendall's tau, Spearman's rho, Blomqvist's beta and tail dependence
coefficients it implies, and the `from_...` constructors find the parameter
that produces a given value:

<!--pytest-codeblocks:cont-->

```python
from pal.copulas import ClaytonCopula, GumbelCopula

clayton = ClaytonCopula.from_kendall_tau(0.4, dimension=2)
clayton.theta                      # theta = 2 tau / (1 - tau)
clayton.lower_tail_dependence()    # 2 ** (-1 / theta)

gumbel = GumbelCopula.from_tail_dependence(0.5)
gumbel.kendall_tau()
```

For the Gaussian and Student's t copulas the constructors take a matrix of rank
correlations, which they convert entry by entry. Rank correlations estimated
pair by pair do not always form a valid correlation matrix, so the usual repair
options apply:

<!--pytest-codeblocks:cont-->

```python
from pal.copulas import GaussianCopula

tau = [[1.0, 0.4, 0.2], [0.4, 1.0, 0.3], [0.2, 0.3, 1.0]]
copula = GaussianCopula.from_kendall_tau_matrix(tau)
print(copula.spearman_rho_matrix())
```

A copula's `cdf` evaluates joint probabilities directly, for example
`ClaytonCopula(2.0, 2).cdf([0.99, 0.99])` is the probability that two
variables are both below their 99th percentiles. See the
[copula reference](../source/api/copulas.rst) for the full list of measures.

### Measuring Dependence in Simulations

The `pal.dependence` module measures the dependence that simulated variables
actually have. This is the check that a copula, once applied, has produced the
intended structure, and it exposes tail behaviour that a correlation coefficient
hides. The Gaussian copula applied above has no tail dependence, so the
probability that `y` is extreme given that `x` is falls as the tail is made
more extreme:

<!--pytest-codeblocks:cont-->

```python
from pal.dependence import blomqvist_beta, jep, tail_dependence

# Probability that both variables are in their largest 1%
jep([x, y], tail_probability=0.01)

# The same at several levels in one call, one value per level
jep([x, y], tail_probability=[0.1, 0.05, 0.01])

# Probability that y is in its largest 1%, 5% and 10% given that x is
tail_dependence(x, y, tail_probability=[0.01, 0.05, 0.1])

blomqvist_beta(x, y)
```

All three accept a whole `ProteusVariable` or list of variables, and the
`jep_matrix`, `tail_dependence_matrix` and `blomqvist_beta_matrix` forms
evaluate every pair at once.

## 3. Variable Reordering

When you call `copula.apply([var_x, var_y])`, PAL generates copula samples,
computes their ranks, reorders existing simulations to match those ranks,
preserves each marginal set of values exactly, and merges the corresponding
coupling groups. Simulations with the same value, such as years without a
catastrophe loss, are ranked in random order, so that sorting an imported table
does not introduce dependence. Use `set_random_seed` for reproducible results.

<!--pytest-codeblocks:cont-->

```python
config.n_sims = 10_000
set_random_seed(42)
var_x = Normal(0, 1).generate()
var_y = Normal(0, 1).generate()

sorted_x = np.sort(var_x.values)
sorted_y = np.sort(var_y.values)

GaussianCopula([[1.0, 0.9], [0.9, 1.0]]).apply([var_x, var_y])

np.allclose(np.sort(var_x.values), sorted_x)  # => True
np.allclose(np.sort(var_y.values), sorted_y)  # => True
```

### Reordering Across a Chain of Derived Variables

Coupling groups enable transitive reordering across chains of derived
variables:

<!--pytest-codeblocks:cont-->

```python
set_random_seed(42)
base_loss = LogNormal(mu=14, sigma=0.5).generate()
gross_loss = base_loss * 1.0
expense_loaded = gross_loss * 1.10
tax = expense_loaded * 0.21
net_loss = expense_loaded - tax

cat_loss = LogNormal(mu=16, sigma=1.2).generate()
GumbelCopula(theta=1.5).apply([base_loss, cat_loss])
```

All variables derived from `base_loss` are reordered together, so their
algebraic relationships remain exact.

## 4. Multivariate Copulas

Elliptical copulas naturally extend to any number of dimensions:

<!--pytest-codeblocks:cont-->

```python
set_random_seed(42)

lobs = {
    "Motor": LogNormal(mu=14, sigma=0.4).generate(),
    "Property": LogNormal(mu=15, sigma=0.6).generate(),
    "Liability": LogNormal(mu=13, sigma=0.5).generate(),
    "Marine": LogNormal(mu=12, sigma=0.7).generate(),
}

corr_matrix = [
    [1.0, 0.6, 0.3, 0.2],
    [0.6, 1.0, 0.4, 0.3],
    [0.3, 0.4, 1.0, 0.5],
    [0.2, 0.3, 0.5, 1.0],
]

GaussianCopula(corr_matrix).apply(list(lobs.values()))
```

For a Gaussian copula, Spearman's rank correlation is related to the
underlying correlation parameter by

```{math}
\rho_S = \frac{6}{\pi}\arcsin\left(\frac{r}{2}\right).
```

## 5. `generate()` vs `apply()`

`generate()` creates correlated uniform samples. `apply()` reorders existing
PAL stochastic variables, and is the usual workflow when marginal distributions
have already been generated.

<!--pytest-codeblocks:cont-->

```python
samples = GaussianCopula([[1.0, 0.8], [0.8, 1.0]]).generate()

v1 = Gamma(alpha=5, theta=1000).generate()
v2 = Pareto(shape=2, scale=10000).generate()
GaussianCopula([[1.0, 0.8], [0.8, 1.0]]).apply([v1, v2])
```

## 6. Frequency-Severity Models with Copulas

After generating event-level simulations, aggregate them to simulation-level
totals and use a copula to impose dependencies between lines of business.

<!--pytest-codeblocks:cont-->

```python
config.n_sims = 10_000
set_random_seed(42)

motor_model = FrequencySeverityModel(
    freq_dist=Poisson(mean=50),
    sev_dist=LogNormal(mu=10, sigma=1.5),
)
motor_events = motor_model.generate()

property_model = FrequencySeverityModel(
    freq_dist=Poisson(mean=20),
    sev_dist=Pareto(shape=2.5, scale=50_000),
)
property_events = property_model.generate()

motor_agg = motor_events.aggregate()
property_agg = property_events.aggregate()
GaussianCopula([[1, 0.6], [0.6, 1]]).apply([motor_agg, property_agg])
```

Because `aggregate()` and `occurrence()` share a coupling group with the
underlying event simulations, reordering one derived quantity also reorders
other coupled quantities consistently.

## Important Constraints

1. Variables must be independent before `apply()`; PAL raises a `ValueError`
   when input variables are already coupled.
2. Once variables are coupled, they remain in the same coupling group for the
   rest of the simulation.
3. The order passed to `apply()` must match the copula's dimension order.

## References

- Nelsen, R. B. (2006). *An Introduction to Copulas*, 2nd ed. Springer.
- McNeil, A. J., Frey, R. & Embrechts, P. (2015). *Quantitative Risk Management:
  Concepts, Techniques and Tools*, 2nd ed. Princeton University Press.
- Iman, R. L. & Conover, W. J. (1982). "A distribution-free approach to inducing
  rank correlation among input variables." *Communications in Statistics —
  Simulation and Computation*, 11(3), 311–334.
- Joe, H. (2014). *Dependence Modeling with Copulas*. CRC Press.
