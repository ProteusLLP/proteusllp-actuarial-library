# Tutorials

These tutorials walk through the main features of the Proteus Actuarial
Library (PAL) with worked examples and outputs.

## Getting Started

| Tutorial | Description |
|----------|-------------|
| [Getting Started](getting_started.md) | First steps — distributions, stochastic variables, basic arithmetic and configuration |
| [Distributions Guide](distributions_guide.md) | Choosing and parameterising severity and frequency distributions |
| [Fitting Probability Distributions](distribution_fitting.md) | Maximum-likelihood fitting, parameter and model uncertainty, censored and truncated claims, and mean excess |
| [Frequency-Severity Modelling](frequency_severity_modelling.md) | Compound models, aggregate losses, occurrence maxima and derived statistics |
| [Operational Risk LDA — Böcker & Klüppelberg (2005)](operational_risk_lda.md) | Pareto-Poisson operational risk, high-quantile OpVaR and the single-loss approximation |
| [Coupling Groups, Copulas and Variable Reordering](coupling_groups_and_copulas.md) | Dependency structures, copula families, rank reordering and coupling groups |
| [Saving and Sharing PAL Data](data_io.md) | CSV, Parquet, nested dimensions, claims, PAL snapshots and cloud storage |
| [Randomized Quasi-Monte Carlo](randomized_qmc.md) | Scrambled Sobol sampling, illustrated with a normal CDF and copulas |
| [Pricing an Excess-of-Loss Reinsurance Program](xol_reinsurance.md) | XoL layers, towers, reinstatements, aggregate limits and net loss calculation |
| [Property Reinsurance Exposure Rating with MBBEFD](property_exposure_rating.md) | Infer claim frequency from premium and loss ratio, build an empirical MBBEFD policy severity and compare simulation with exposure rating |
| [XoL Reinstatement Pricing — Mata (2000)](reinstatement_pricing.md) | Reproducing pure premiums and PH transform premiums with reinstatements |
| [Over-Dispersed Poisson Claims Reserving](odp_claims_reserving.md) | Exact Bayesian ODP predictive reserve distribution, chain-ladder mean and origin-period prior extension |
| [Risk Measures and Capital Allocation](risk_measures_and_allocation.md) | Spectral risk measures, standard deviation principle, CAPL and Euler allocation |

## Prerequisites

The tutorials assume PAL is installed and importable. Modelling classes are
imported directly from their public submodules:

```python
from pal import config
from pal.copulas import GaussianCopula
from pal.distributions import Gamma
```

All examples use `set_random_seed(42)` for reproducibility.

## Interactive Notebooks

Jupyter notebook versions of several tutorials are available in the
`examples/` directory for interactive exploration with inline plots.

Runnable Python examples are also importable as `pal.examples` modules after installation.
For example: `from pal.examples.example_odp_reserve_risk import ODPModel`.
