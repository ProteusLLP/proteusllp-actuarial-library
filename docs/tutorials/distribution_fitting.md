# Fitting Probability Distributions

PAL estimates distribution parameters by **maximum likelihood estimation (MLE)**.
The result is a fitted PAL distribution, together with its estimated parameters
and likelihood diagnostics. You can use the distribution for probability
calculations and simulation just like one constructed with known parameters.

The examples use synthetic data. By default, **a fitted distribution uses
fixed maximum-likelihood parameter estimates**. PAL also offers an optional
joint asymptotic parameter-uncertainty approximation for common severity
families. This matters particularly when estimating rare, large losses.

## 1. Fit a Gamma distribution

Suppose we have claim severity data for a portfolio with positively skewed
losses. We can fit a Gamma distribution and compare its cumulative
distribution function (CDF) with the empirical CDF.

```python
from pal import set_random_seed
from pal.distributions import Gamma

set_random_seed(42)
loss_sample = Gamma(alpha=2.8, theta=35_000).generate(n_sims=500)
losses = loss_sample.tolist()

gamma_fit = Gamma.fit(losses)
print("Maximum-likelihood estimates:", gamma_fit.parameters)
print("Log-likelihood:", gamma_fit.log_likelihood)
print("AIC:", gamma_fit.aic)

print("Converged:", gamma_fit.converged)
```

The `generate()` method returns a PAL stochastic variable. Its `tolist()`
method supplies the simulated claim sizes as ordinary observations for fitting,
which uses the CPU. Lists of actual observed claim sizes can be passed directly
to `Gamma.fit()`.

The Gamma parameters are \(\alpha\) (shape) and \(\theta\) (scale). The
fitting result also provides AICc, the observation count and the convergence
status. Here MLE uses a numerical optimisation; other distributions such as
an unconstrained Normal or a Poisson have analytical MLEs.

### Optional starting values

Numerical fitting uses automatic data-dependent starting estimates. To
investigate a difficult fit, you can supply some or all of the estimated
parameters in their usual distribution units:

<!--pytest-codeblocks:cont-->

```python
custom_fit = Gamma.fit(losses, initial_parameters={"alpha": 2.0, "theta": 40_000.0})
print("Estimates using custom starting values:", custom_fit.parameters)
```

These values are starting points, not fixed parameters. Unspecified
parameters use the automatic estimates. Invalid or infeasible starting
values raise an error. The automatic start remains available for recovery
if the supplied start fails. Analytical estimators do not need initial
values. For model averaging, supply different initial parameters through
`per_family_options`.

### Including parameter uncertainty

The fitted Gamma shape and scale are estimated from the data, so they are
uncertain. PAL can estimate their joint uncertainty using a large-sample
approximation to the likelihood.

<!--pytest-codeblocks:cont-->

```python
fit_with_uncertainty = Gamma.fit(losses, uncertainty_method="asymptotic")

uncertainty = fit_with_uncertainty.uncertainty
if uncertainty is not None:
    print("Parameter standard errors:", uncertainty.standard_errors)

    # An ordinary Gamma distribution with stochastic parameters.
    uncertain_gamma = uncertainty.sample_distribution()
    simulated_losses = uncertain_gamma.generate()
    print("Predictive 99th percentile:", simulated_losses.percentile(99))
```

`uncertain_gamma` is an ordinary PAL `Gamma` instance whose
`alpha` and `theta` parameters are `StochasticScalar` objects.
PAL draws the two parameters **together**, retaining their estimated
correlation. They are **coupled** with the simulated losses, so every
claim within a given scenario can use the same parameter pair in a
frequency-severity model. PAL also keeps parameter draws within their
admissible bounds.

The point-estimate distribution remains available as
`fit_with_uncertainty.distribution`. Calling `Gamma.fit(losses)`
without an uncertainty method continues to use fixed MLE parameters.

The covariance-based approach uses a large-sample approximation.
Alternatives include parameter bootstrapping, Bayesian posterior
prediction, and predictive calibration. For examples, see Jewson and
Sweeting (2026),
[Including parameter uncertainty in loss distributions using calibrating priors](https://doi.org/10.1017/S1748499525100237),
and Norman,
[Exact Frequentist Prediction Intervals for a Gamma Distribution with Unknown Shape and Scale](https://github.com/ProteusLLP/proteus-research/blob/main/gamma_prediction/paper/gamma_prediction_interval_final.tex),
which derives finite-sample prediction intervals using an augmented
sufficient statistic. The latter constructs prediction limits directly
rather than simulating uncertain Gamma parameters.

<!--pytest-codeblocks:cont-->

```python
import numpy as np

from pal.maths import asnumpy

cdf_grid = np.linspace(0, max(losses), 250)

cdf_figure = loss_sample.cdf_plot("Claim sizes: empirical and fitted CDF")
cdf_figure.update_traces(name="Empirical CDF", showlegend=True)
cdf_figure.add_scatter(
    x=cdf_grid,
    y=asnumpy(gamma_fit.distribution.cdf(cdf_grid)),
    mode="lines",
    name="Fitted Gamma CDF",
)
cdf_figure.update_xaxes(title_text="Claim size (£)")
cdf_figure
```

```{raw} html
<iframe src="../_static/fitting-plots/gamma-cdf.html" title="Empirical and fitted Gamma cumulative distributions" style="width:100%; height:420px; border:0;" loading="lazy"></iframe>
```

PAL's `cdf_plot()` returns a Plotly figure. Add the analytical fitted curve
to the same figure to assess how closely the model matches the observations.
`asnumpy()` converts the analytical curve to a host array for Plotly when PAL
runs on a GPU; it also works on the CPU.
Call `cdf_figure.show()` to display it in a Python session.

We can now calculate a tail probability or a percentile using the fitted
distribution:

<!--pytest-codeblocks:cont-->

```python
probability_above_200k = 1 - gamma_fit.distribution.cdf(200_000)
ninety_ninth_percentile = gamma_fit.distribution.invcdf(0.99)

print(f"Probability above £200,000: {probability_above_200k:.2%}")
print(f"99th percentile: £{ninety_ninth_percentile:,.0f}")
```

## 2. Fit large losses with reporting thresholds and policy limits

A large-loss listing often differs from a sample of complete ground-up
claim sizes in two ways:

- **Left truncation:** claims below the reporting threshold are not included.
  The likelihood is conditional on a loss exceeding that threshold.
- **Right censoring:** a loss hits its policy limit, so we observe the payment
  up to that limit, but not the size of the underlying loss beyond it. The
  likelihood uses the probability of exceeding the limit.

The purpose of fitting censored losses is to estimate the **underlying
severity distribution before applying policy limits**. Capped payments
should not be treated as if they were complete ground-up losses.

We will generate a synthetic, heavy-tailed claim sample, select large
reported claims and apply a policy limit.

<!--pytest-codeblocks:cont-->

```python
from math import log

from pal.distributions import GPD, LogNormal

set_random_seed(141)
ultimate_losses = LogNormal(mu=log(90_000), sigma=1.0).generate(n_sims=2_500).tolist()

reporting_threshold = 75_000.0
policy_limit = 300_000.0

reported_losses = [loss for loss in ultimate_losses if loss > reporting_threshold]
censored = [loss >= policy_limit for loss in reported_losses]
observed_losses = [min(loss, policy_limit) for loss in reported_losses]

lognormal_fit = LogNormal.fit(
    observed_losses, threshold=reporting_threshold, censored=censored
)
gpd_fit = GPD.fit(
    observed_losses, threshold=reporting_threshold, censored=censored
)

print("Reported claims:", lognormal_fit.n_observations)
print("Claims hitting the policy limit:", lognormal_fit.n_censored)
print("Lognormal estimates:", lognormal_fit.parameters)
print("GPD estimates:", gpd_fit.parameters)
```

A censored observation records the policy limit, not an estimated ultimate
loss. PAL fits a conditional likelihood for the reporting threshold and uses
the right-censoring indicators for losses reaching the policy limit.

The fitted curves describe **pre-limit claim severity above the reporting
threshold**. They do not identify the distribution below that threshold.
A policy-limited payment distribution must be obtained by applying the
limit to the relevant ground-up severity model.

<!--pytest-codeblocks:cont-->

```python
candidate_fits = {
    LogNormal: lognormal_fit,
    GPD: gpd_fit,
}
preferred_class = min(candidate_fits, key=lambda cls: candidate_fits[cls].aic)
preferred_fit = candidate_fits[preferred_class]

for distribution_class, fit in candidate_fits.items():
    print(distribution_class.__name__, "AIC:", round(fit.aic, 1))
print("Lowest AIC:", preferred_class.__name__)
```

The AIC values are comparable here because each model uses the same
observations, reporting threshold and censoring information. AIC is useful
for comparing candidates but cannot establish whether the tail extrapolation
is reliable.

## 3. Examine the tail with a mean-excess plot

For a pre-limit claim severity \(X\), the theoretical mean excess above
attachment \(d\) is

```{math}
e(d) = \mathbb{E}[X-d \mid X>d].
```

An empirical mean-excess plot compares the average amount by which observed
claims exceed a range of thresholds. A roughly increasing linear trend is
consistent with a heavy-tailed Generalised Pareto model with positive shape,
although sampling variability becomes substantial at high thresholds.

In this *synthetic example*, we have the unobserved ultimate losses, so we
can include their empirical mean excess as a reference. **In real capped
claims data, this reference curve is not available**: simply calculating
mean excess from capped payments or deleting censored claims gives a biased
picture of the underlying tail.

<!--pytest-codeblocks:cont-->

```python
import plotly.graph_objects as go

from pal.fitting import empirical_mean_excess

attachments = np.linspace(reporting_threshold, 380_000, 65)

# Synthetic-data diagnostic only: actual ultimate losses are not normally observed.

empirical_excess = empirical_mean_excess(reported_losses, attachments)

mean_excess_figure = go.Figure()
mean_excess_figure.add_scatter(
    x=attachments,
    y=empirical_excess,
    name="Empirical (uncapped synthetic losses)",
    mode="lines+markers",
)
for distribution_class, fit in candidate_fits.items():
    mean_excess_figure.add_scatter(
        x=attachments,
        y=fit.distribution.mean_excess(attachments),
        name=f"Fitted {distribution_class.__name__}",
        mode="lines",
    )

mean_excess_figure.add_vline(
    x=policy_limit, line_dash="dash",
    annotation_text="Policy limit",
)
mean_excess_figure.update_layout(
    title="Mean excess by attachment",
    xaxis_title="Attachment (£)",
    yaxis_title="Mean excess (£)",
)
mean_excess_figure
```

```{raw} html
<iframe src="../_static/fitting-plots/mean-excess.html" title="Mean excess for uncapped synthetic losses and fitted models" style="width:100%; height:420px; border:0;" loading="lazy"></iframe>
```

*Mean excess in the synthetic example. The vertical dashed line marks the
policy limit; fitted mean excess above it is an extrapolation.*

In practice, use uncensored data where available and techniques that
properly account for censoring. Above the policy limit the fitted mean
excess is model extrapolation, so its sensitivity to the assumed family
and sample size is important.

For a pre-limit loss \(X\), attachment \(d\), and fitted survival probability,
the expected unlimited excess loss **per claim** is

```{math}
\mathbb{E}[(X-d)_+] = \Pr(X>d)\,e(d).
```

<!--pytest-codeblocks:cont-->

```python
attachment = 200_000.0
severity = preferred_fit.distribution

attachment_probability = 1.0 - severity.cdf(attachment)
conditional_mean_excess = severity.mean_excess(attachment)
expected_excess_per_claim = attachment_probability * conditional_mean_excess

print(f"Attachment probability: {attachment_probability:.2%}")
print(f"Mean excess given attachment: £{conditional_mean_excess:,.0f}")
print(f"Expected excess per claim: £{expected_excess_per_claim:,.0f}")
```

This is an unlimited excess calculation. For a finite reinsurance layer,
the expected payment also depends on the layer limit. For a distribution
with an infinite first moment, unlimited mean excess is infinite.

These are **plug-in estimates based on the MLE parameters**. They do not
allow for parameter uncertainty, which can be material for sparse
large-loss data and high attachments.

## 4. Fit claim frequencies

Count distributions are fitted using probability *masses*, not continuous
densities. A Poisson mean has a simple analytical maximum-likelihood estimate.
For a binomial model, the number of trials must be specified.

<!--pytest-codeblocks:cont-->

```python
from pal.distributions import Binomial, Poisson

annual_claim_counts = [1, 0, 3, 2, 1, 4, 2, 0, 2, 3]
poisson_fit = Poisson.fit(annual_claim_counts)

# Number of successes out of eight trials, observed across periods.
successes = [1, 2, 0, 3, 4, 2, 1]
binomial_fit = Binomial.fit(successes, n=8)

print("Estimated annual claim frequency:", poisson_fit.parameters["mean"])
print("Estimated probability of success:", binomial_fit.parameters["p"])
```

Negative binomial fitting estimates its count dispersion using a profile
likelihood. A finite dispersion estimate is not identifiable for data
at the Poisson boundary. Hypergeometric fitting requires a known population
size and number of draws, then estimates the integer number of successes
in the population.

The fitted count and severity distributions can be used in a compound model.
For illustration we use the fitted lognormal severity model from the large-loss
example. The frequency and severity assumptions should each be justified
against the exposure and observation basis of a real portfolio.

<!--pytest-codeblocks:cont-->

```python
from pal import FrequencySeverityModel

set_random_seed(42)

model = FrequencySeverityModel(
    freq_dist=poisson_fit.distribution,
    sev_dist=lognormal_fit.distribution,
)
annual_loss = model.generate(n_sims=10_000).aggregate()

print(f"Expected annual loss: £{annual_loss.mean():,.0f}")
print(f"99th percentile: £{annual_loss.percentile(99):,.0f}")
annual_loss_figure = annual_loss.cdf_plot("Aggregate annual losses")
annual_loss_figure.update_xaxes(title_text="Annual loss (£)")
annual_loss_figure
```

```{raw} html
<iframe src="../_static/fitting-plots/annual-loss-cdf.html" title="Cumulative distribution of simulated annual losses" style="width:100%; height:420px; border:0;" loading="lazy"></iframe>
```


## 5. Fit bounded or labelled distributions

**Beta** can be used to model *recovery rates on defaulted corporate loans*,
measured as the fraction of outstanding principal recovered. These rates
lie between zero and one, making them a standard application of a bounded
continuous distribution. Its two shape parameters are fitted conditional on
the specified `loc` and `scale` (by default 0 and 1).

**Categorical** estimates the probability of each label. **Uniform** uses
the observed interval endpoints, and can fit calendar dates as well as
ordinary numeric values.

<!--pytest-codeblocks:cont-->

```python
import datetime as dt

from pal.distributions import Beta, Categorical, Uniform

# Synthetic realised recovery rates on defaulted corporate loans.
loan_recovery_rates = [0.12, 0.24, 0.31, 0.45, 0.19, 0.37, 0.56, 0.28]
beta_fit = Beta.fit(loan_recovery_rates, loc=0.0, scale=1.0)

claim_types = ["property", "motor", "property", "liability", "property"]
category_fit = Categorical.fit(claim_types)

event_dates = [dt.date(2026, 1, 3), dt.date(2026, 1, 8), dt.date(2026, 1, 12)]
date_fit = Uniform.fit(event_dates)

print("Beta estimates:", beta_fit.parameters)
print("Claim type probabilities:", category_fit.parameters)
print("Earliest fitted date:", date_fit.distribution.invcdf(0.0))
```

The ordinary Beta model has no probability mass at exactly zero or one.
If the portfolio includes loans with zero or full recovery, a mixture model
with point masses at those endpoints may be more appropriate.

A categorical distribution has no numeric mean excess. Calendar dates
likewise do not have a monetary-loss interpretation.

## 6. Special cases and fitting decisions

Some distributions require extra care:

| Distribution | Fitting consideration |
|---|---|
| Generalised Pareto (GPD) | A freely estimated location cannot be identified from a left-truncated sample; use the fixed-threshold fit for exceedances |
| Pareto | The scale/support boundary affects which observed claims are admissible |
| MBBEFD | The likelihood has both a continuous density and a discrete point mass at a total loss; two-parameter fitting needs both types of observation |
| Beta | Fix the support interval before fitting its shape parameters |
| Binomial | Supply the number of trials (`n`) |
| Hypergeometric | Supply `population_size` and `n_draws` |
| Categorical | Optionally supply the full `values` list to preserve categories with no observed cases |

All fitting uses MLE on observed data on the CPU. The resulting distribution can
subsequently be simulated with PAL. Non-negative observation weights are
supported; integer frequency weights represent repeated data points.
For non-integer weights, PAL does not report the usual frequency-sample
interpretation of AICc.

## 7. Distribution model uncertainty with AICc weights

A fitted severity model can be uncertain in two different ways: its *parameters*
are estimated from a finite sample, and the *family* itself may be uncertain.
PAL represents the second uncertainty as a weighted mixture of candidate
distributions:

\[
F(x) = \sum_{j=1}^m w_j F_j(x), \qquad
w_j = \frac{\exp[-(\mathrm{AICc}_j-\min_k\mathrm{AICc}_k)/2]}
           {\sum_\ell \exp[-(\mathrm{AICc}_\ell-\min_k\mathrm{AICc}_k)/2]}.
\]

The following example estimates both sources of uncertainty in one operation.
It uses two families whose likelihoods are comparable on the same severity
observations.

```python
from pal import set_random_seed
from pal.distributions import Gamma, LogNormal, WeightedDistribution

set_random_seed(73)
sample = Gamma(alpha=2.4, theta=25_000).generate(n_sims=600).tolist()
model_fit = WeightedDistribution.fit(
    sample,
    [Gamma, LogNormal],
    uncertainty_method="asymptotic",
)
print(model_fit.model_weights)          # Model family -> AICc weight
print(model_fit.aicc)                   # Model family -> AICc
print(model_fit.fits[0].parameters)     # Individual MLE diagnostics

# An ordinary model-averaged (marginal) CDF and quantile.
model_cdf = model_fit.distribution.cdf(100_000)
model_p99 = model_fit.distribution.invcdf(0.99)

# One model is chosen per simulation scenario; for that model its parameters
# are drawn jointly using the asymptotic covariance from the original fit.
scenario_model = model_fit.sample_distribution(n_sims=10_000)
first_loss = scenario_model.generate(n_sims=10_000)
second_loss = scenario_model.generate(n_sims=10_000)

print(f"Model-averaged probability below £100,000: {model_cdf:.2%}")
print(f"Model-averaged 99th percentile: £{model_p99:,.0f}")
print("Draws share the same scenarios:",
      first_loss.coupled_variable_group is second_loss.coupled_variable_group)
```

The scenario-specific model identity is **retained** across these two draws.
The parameter vector for that scenario is retained as well. This is important
when the modelling question is about uncertainty in the loss-generating model
for an entire portfolio, rather than a different choice of family for each
claim. For one-off predictive draws, using
`model_fit.distribution.generate()` instead draws a model independently
for each observation.

For the same fitted candidate models, you can override AICc weights while
preserving the individual MLE estimates and diagnostics:

```python
from pal import set_random_seed
from pal.distributions import Gamma, LogNormal, WeightedDistribution

set_random_seed(73)
sample = Gamma(alpha=2.4, theta=25_000).generate(n_sims=600).tolist()
manual_fit = WeightedDistribution.fit(
    sample,
    [Gamma, LogNormal],
    model_weights={Gamma: 0.7, LogNormal: 0.3},
)
print(manual_fit.model_weights)
```

Here, `model_weights` refers to distribution-family weights;
`weights` in a family's fitting function continues to mean observation
frequency weights.

Manual weights are also possible when constructing a distribution directly:

```python
from pal.distributions import Gamma, LogNormal, WeightedDistribution

weighted = WeightedDistribution(
    [Gamma(alpha=2.0, theta=5000), LogNormal(mu=8.5, sigma=0.9)],
    weights=[0.7, 0.3],
)
```

PAL requires finite AICc values and matching likelihood conventions for all
candidates. AICc is undefined for insufficient effective sample size or
noninteger frequency weights. Families with incompatible probability measures
must not be compared by AICc. The candidate models are all fitted to the
*same* observations, censoring and truncation specification. Family-specific
options, such as a known Binomial trial count, can be supplied using
`per_family_options`.

AICc weights quantify relative support **within the selected candidate
family set**; they are not posterior probabilities or statistically calibrated
confidence levels for the true data-generating model. PAL currently treats
these weights as fixed. Joint asymptotic parameter uncertainty is conditional
on the chosen family, so this does not include uncertainty in estimated
model weights, structural misspecification shared by all candidates, or
predictive coverage corrections. Parameter fitting remains on CPU; subsequent
scenario sampling follows PAL's NumPy/CuPy and MC/RQMC configuration.

## Further reading

The [Distributions Guide](distributions_guide.md) lists all supported PAL
families and their parameters. [Frequency-Severity Modelling](frequency_severity_modelling.md)
explains how a fitted frequency and severity model can be combined, simulated
and subjected to reinsurance contracts.
