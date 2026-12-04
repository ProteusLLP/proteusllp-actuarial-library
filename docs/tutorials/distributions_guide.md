# Distributions Guide

PAL provides probability distributions for modelling claim sizes, claim
counts, economic variables, proportions and other uncertain quantities.
This tutorial introduces their parameters, probability functions and
simulation methods, including distributions with stochastic parameters.

## Generating samples

Construct a distribution by specifying its parameters, then call
`generate()` to simulate from it:

```python
from pal import set_random_seed
from pal.distributions import LogNormal

set_random_seed(42)
severity = LogNormal(mu=10, sigma=1.5)
loss = severity.generate()

print("Mean:", loss.mean())
print("Standard deviation:", loss.std())
print("99.5th percentile:", loss.percentile(99.5))
```

The distribution describes the probability law of a claim size. The
`StochasticScalar` returned by `generate()` contains a sample of simulated
claim sizes. By default, PAL generates `config.n_sims` values; use
`generate(n_sims=...)` to specify a different sample size.

## Probability functions and moments

You can calculate probabilities, quantiles and moments of a distribution
directly, without generating a sample.

<!--pytest-codeblocks:cont-->

```python
print("Probability of a loss below 50,000:", severity.cdf(50_000))
print("Median:", severity.invcdf(0.5))
print("99.5th percentile:", severity.invcdf(0.995))

print("Mean:", severity.mean())
print("Variance:", severity.variance())
print("Standard deviation:", severity.sd())
print("Skewness:", severity.skewness())
print("Kurtosis:", severity.kurtosis())
```

The `cdf()` method calculates the cumulative probability at a given
value. Its inverse, `invcdf()`, takes a probability between zero and one.
Kurtosis is defined so that the Normal distribution has kurtosis three.

These calculations give properties of the specified distribution; the
corresponding statistics of a generated sample are simulation estimates.
Some distributions have infinite moments, depending on their parameters.

### Limited expected value and mean excess

Two particularly useful functions in insurance modelling are the limited
expected value and mean excess. For a loss {math}`X` and threshold {math}`d`,
these are

```{math}
\operatorname{LEV}(d)=\mathbb{E}[\min(X,d)],
\qquad
e(d)=\mathbb{E}[X-d\mid X>d].
```

The expected payment on a layer with attachment {math}`d` and limit {math}`l`
is the difference between the limited expected values at the top and
bottom of the layer.

<!--pytest-codeblocks:cont-->

```python
attachment = 100_000
limit = 500_000

print("Expected loss capped at attachment:", severity.lev(attachment))
print("Mean excess above attachment:", severity.mean_excess(attachment))
print("Expected layer loss:", severity.lev(attachment + limit) - severity.lev(attachment))
```

The mean excess is conditional on the loss exceeding the attachment,
whereas the expected layer loss is per ground-up claim, including those
that do not reach the layer. Both methods accept scalar or array arguments
for distributions with fixed numeric parameters.

## Available distributions

The univariate distribution classes are imported from `pal.distributions`.
PAL uses the parameter names shown below. Consult the API reference for
parameter definitions and probability functions.

### Positive continuous distributions

| Distribution | Parameters |
|--------------|------------|
| `LogNormal` | `mu`, `sigma` |
| `Gamma` | `alpha`, `theta`, `loc=0` |
| `TransformedGamma` | `alpha`, `theta`, `tau`, `loc=0` |
| `InverseGamma` | `alpha`, `theta`, `loc=0` |
| `InverseTransformedGamma` | `alpha`, `theta`, `tau`, `loc=0` |
| `LogGamma` | `alpha`, `beta` |
| `InverseGaussian` | `mu`, `lambda_` |
| `GeneralizedInverseGaussian` | `p`, `chi`, `psi`, `loc=0` |
| `Exponential` | `scale`, `loc=0` |
| `InverseExponential` | `scale`, `loc=0` |
| `Weibull` | `shape`, `scale`, `loc=0` |
| `InverseWeibull` (Fréchet) | `shape`, `scale`, `loc=0` |
| `Pareto` | `shape`, `scale` |
| `GPD` | `shape`, `scale`, `loc` |
| `Burr` | `power`, `shape`, `scale`, `loc` |
| `InverseBurr` | `power`, `shape`, `scale`, `loc=0` |
| `LogLogistic` | `shape`, `scale`, `loc=0` |
| `Paralogistic` | `shape`, `scale`, `loc=0` |
| `InverseParalogistic` | `shape`, `scale`, `loc=0` |
| `GeneralizedBetaPrime` | `a`, `b`, `p`, `q` |
| `NonCentralChiSquared` | `df`, `nonc` |

For distributions with a location parameter, the support is shifted
accordingly. The GPD has a finite upper endpoint when its shape is negative.

### Location-scale and extreme value distributions

| Distribution | Parameters |
|--------------|------------|
| `Normal` | `mu`, `sigma` |
| `Logistic` | `mu`, `sigma` |
| `StudentsT` | `nu`, `mu=0`, `sigma=1` |
| `GEV` | `shape`, `scale`, `loc=0` |

The GEV includes the Gumbel case when the shape is zero.

### Bounded and labelled distributions

| Distribution | Parameters |
|--------------|------------|
| `Beta` | `alpha`, `beta`, `scale=1`, `loc=0` |
| `Uniform` | `a`, `b` |
| `MBBEFD` | `g`, `b` |
| `Categorical` | `values`, `probabilities` |

Beta is continuous on a specified interval. MBBEFD combines a continuous
distribution on the unit interval with a probability mass at one, which
is useful for property exposure rating. Uniform also supports calendar
dates, and Categorical generates labels such as regions or claim types.

### Count distributions

| Distribution | Parameters |
|--------------|------------|
| `Poisson` | `mean` |
| `NegBinomial` | `n`, `p` |
| `Binomial` | `n`, `p` |
| `Bernoulli` | `p` |
| `Geometric` | `p` |
| `HyperGeometric` | `ngood`, `nbad`, `n_draws` |

PAL's Geometric distribution counts failures before the first success,
so its support starts at zero. HyperGeometric counts successes in a fixed
number of draws without replacement.

### Multivariate distributions

The multivariate classes are imported from `pal.multivariate_distributions`.

| Distribution | Parameters |
|--------------|------------|
| `MultivariateNormal` | `mean`, `covariance` |
| `MultivariateStudentsT` | `nu`, `mean`, `scale` |
| `Multinomial` | `n`, `p` |
| `Dirichlet` | `alpha` |
| `InvertedDirichlet` | `alpha` |
| `GeneralizedDirichlet` | `alpha`, `beta` |
| `InvertedGeneralizedDirichlet` | `alpha`, `beta` |
| `Wishart` | `df`, `scale` |
| `InverseWishart` | `df`, `scale` |

Multivariate vector distributions generate a `ProteusVariable` containing
one stochastic variable per named component.

```python
from pal.multivariate_distributions import MultivariateStudentsT

economic_factors = MultivariateStudentsT(
    nu=6,
    mean=[0.02, 0.04],
    scale=[[0.0004, 0.0001], [0.0001, 0.0025]],
    component_names=["inflation", "equity_return"],
).generate()

print("Mean inflation:", economic_factors["inflation"].mean())
print("Equity return standard deviation:", economic_factors["equity_return"].std())
```

The Student's t scale matrix is not its covariance matrix. For
{math}`\nu>2`, the covariance is the scale matrix multiplied by
{math}`\nu/(\nu-2)`.

The generalized Dirichlet returns the final unallocated remainder as a
component, so the components sum to one. The inverted Dirichlet uses
the final shape parameter as the common denominator parameter and returns
one fewer component than the number of parameters.

Wishart and inverse Wishart distributions generate random matrices, stored
as nested variables with named rows and columns.

```python
from pal.multivariate_distributions import InverseWishart

covariance = InverseWishart(
    df=10,
    scale=[[0.04, 0.01], [0.01, 0.09]],
    component_names=["property", "casualty"],
).generate()

print("Mean covariance:", covariance["property"]["casualty"].mean())
```

## Comparing loss severity distributions

Different severity models can have the same expected loss but imply quite
different tail probabilities and reinsurance premiums. The choice of
distribution depends on the characteristics of the risk being modelled and
the calculations for which the model will be used.

For example, compare a Gamma, LogNormal and Generalised Pareto distribution,
each with a mean of 100,000:

```python
from math import log

from pal.distributions import GPD, Gamma, LogNormal

models = {
    "Gamma": Gamma(alpha=2, theta=50_000),
    "LogNormal": LogNormal(mu=log(100_000) - 0.5, sigma=1),
    "GPD": GPD(shape=0.4, scale=60_000, loc=0),
}

for name, model in models.items():
    print(name)
    print("Mean:", model.mean())
    print("99.5th percentile:", model.invcdf(0.995))
    print("Expected loss in 500,000 xs 500,000:", model.lev(1_000_000) - model.lev(500_000))
```

Although the distributions have the same mean, their upper tails behave
differently. The Gamma has an exponentially decaying tail, the LogNormal
decays more slowly than any exponential but faster than any power law,
and the GPD with positive shape has a power-law tail. This asymptotic
ordering does not, by itself, determine the ordering of quantiles or layer
premiums at finite thresholds.

The GPD also illustrates why the parameterisation matters: its shape
controls the tail decay and whether the mean and variance exist. A
GPD with shape at least one has an infinite mean; with shape at least
one half it has an infinite variance (or an undefined variance when
the mean is infinite). Finite reinsurance layers still have finite
expected payments.

When using a distribution for claim severity, consider the support of the
underlying ground-up losses, the effect of policy terms, the shape of the
distribution over the observed range and the tail beyond it. The suitability
of a distribution for aggregate loss estimates does not necessarily imply
suitability for estimating the cost of a high-attaching layer.

## Comparing count distributions

A useful distinction between claim count distributions is how their
variance relates to their mean. The Poisson has equal mean and variance.
The negative binomial permits overdispersion, for example when an underlying
claim arrival rate varies, and the binomial describes a fixed number of
independent trials with a common success probability.

The following distributions have the same mean of five but different
variances:

```python
from pal.distributions import Binomial, NegBinomial, Poisson

models = {
    "Poisson": Poisson(mean=5),
    "Negative binomial": NegBinomial(n=5, p=0.5),
    "Binomial": Binomial(n=10, p=0.5),
}

for name, model in models.items():
    print(name)
    print("Mean:", model.mean())
    print("Variance:", model.variance())
    print("99th percentile:", model.invcdf(0.99))
```

When modelling claim frequencies, the distribution should reflect the
exposure basis and the assumptions about claim arrivals. See
[Frequency-Severity Modelling](frequency_severity_modelling.md) for
combining a count distribution with a severity distribution.

## Stochastic parameters

PAL supports stochastic parameters. For example, if the expected annual
claim frequency is uncertain, we can model it as a Gamma-distributed
random variable and generate Poisson claim counts conditional on that rate.

```python
from pal.distributions import Gamma, Poisson

uncertain_rate = Gamma(alpha=25, theta=2).generate()
frequency = Poisson(mean=uncertain_rate)
claims = frequency.generate()

print("Mean claim count:", claims.mean())
print("Claim count variance:", claims.std() ** 2)
```

Each simulation scenario has its own claim rate. Generating from the
Poisson distribution with a Gamma-distributed rate gives a negative
binomial marginal count distribution. The stochastic parameter can also
be reused in other parts of the model to represent a shared source of
uncertainty.

## Working with generated variables

Generated stochastic variables support arithmetic, statistics and
visualisation. For example, we can cap simulated claims at a policy limit.

```python
import numpy as np

from pal.distributions import LogNormal

loss = LogNormal(mu=14, sigma=0.5).generate()
capped = np.minimum(loss, 5_000_000)

print("Mean ground-up loss:", loss.mean())
print("Mean capped loss:", capped.mean())
```

The empirical CDF and histogram of a sample can be plotted using PAL's
charting methods.

<!--pytest-codeblocks:cont-->

```python
cdf_fig = loss.cdf_plot("Loss Distribution")
histogram_fig = loss.histogram_plot("Loss Distribution")
```

Call `cdf_fig.show()` or `histogram_fig.show()` to display the figures
in a Python session.

```{only} html
![Empirical CDF of the simulated loss](../_static/generated/distributions_guide_cdf.svg)

![Histogram of the simulated loss](../_static/generated/distributions_guide_histogram.svg)
```

## Fitting distributions to data

PAL can fit probability distributions to observed data by maximum
likelihood, including estimation of parameter uncertainty and distribution
model uncertainty. See [Fitting Probability Distributions](distribution_fitting.md)
for worked examples, including fitting large losses with reporting
thresholds and policy limits.

## See also

- [Getting Started](getting_started.md)
- [Frequency-Severity Modelling](frequency_severity_modelling.md)
- [Coupling Groups, Copulas and Variable Reordering](coupling_groups_and_copulas.md)
