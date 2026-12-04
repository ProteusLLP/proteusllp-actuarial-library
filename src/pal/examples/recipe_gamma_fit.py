"""Fit an uncensored claim-severity Gamma model by maximum likelihood.

Gamma(alpha=shape, theta=scale). Fitted parameters are treated as fixed,
so downstream probabilities do not include parameter uncertainty.
"""

import typing as t

from pal import set_random_seed
from pal.distributions import GPD, Gamma, Normal, Poisson
from pal.maths import asnumpy

if t.TYPE_CHECKING:
    from pal.fitting import FitResult, FitResultWithUncertainty, UncertaintyMethod

    def _check_fitting_types(losses: list[float], method: UncertaintyMethod) -> None:
        t.assert_type(Gamma.fit(losses), FitResult[Gamma])
        t.assert_type(Gamma.fit(losses, uncertainty_method="asymptotic"), FitResultWithUncertainty[Gamma])
        t.assert_type(
            Gamma.fit(losses, uncertainty_method=UncertaintyMethod.ASYMPTOTIC), FitResultWithUncertainty[Gamma]
        )
        t.assert_type(Gamma.fit(losses, uncertainty_method=method), FitResult[Gamma])
        t.assert_type(Gamma.fit(losses, uncertainty_method="asymptotic").uncertainty.sample_distribution(), Gamma)
        t.assert_type(Normal.fit(losses, uncertainty_method="asymptotic"), FitResultWithUncertainty[Normal])
        t.assert_type(Poisson.fit(losses, uncertainty_method="asymptotic"), FitResultWithUncertainty[Poisson])
        t.assert_type(GPD.fit(losses, uncertainty_method="asymptotic", free_location=True), FitResultWithUncertainty[GPD])


def main() -> None:
    """Fit observed claim sizes and inspect a fitted tail probability."""
    set_random_seed(42)
    claim_sizes = asnumpy(Gamma(alpha=2.8, theta=35_000.0).generate(n_sims=500).values)

    fit = Gamma.fit(claim_sizes)
    fitted_severity = fit.distribution

    assert fit.converged
    assert fit.parameters["alpha"] > 0
    assert fit.parameters["theta"] > 0
    assert 0 < fitted_severity.cdf(100_000) < 1

    print("Gamma MLE:", fit.parameters)
    print("AIC:", fit.aic)
    print("Probability of loss above 100,000:", 1 - fitted_severity.cdf(100_000))


if __name__ == "__main__":
    main()
