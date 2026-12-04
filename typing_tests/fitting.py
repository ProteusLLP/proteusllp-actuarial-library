"""Static regression checks for distribution fitting return types."""

from typing import assert_type

from pal.distributions import GPD, Binomial, Gamma, Normal, Pareto, Poisson
from pal.fitting import FitResult, FitResultWithUncertainty, UncertaintyMethod


def check_fitting_types(losses: list[float], method: UncertaintyMethod) -> None:
    """Check concrete distribution types and requested uncertainty."""
    assert_type(Gamma.fit(losses), FitResult[Gamma])
    assert_type(Gamma.fit(losses, uncertainty_method="asymptotic"), FitResultWithUncertainty[Gamma])
    assert_type(Gamma.fit(losses, uncertainty_method=UncertaintyMethod.ASYMPTOTIC), FitResultWithUncertainty[Gamma])
    assert_type(Gamma.fit(losses, uncertainty_method=method), FitResult[Gamma])
    assert_type(Gamma.fit(losses, uncertainty_method="asymptotic").uncertainty.sample_distribution(), Gamma)
    assert_type(Normal.fit(losses, uncertainty_method="asymptotic"), FitResultWithUncertainty[Normal])
    assert_type(Pareto.fit(losses, uncertainty_method="asymptotic", threshold=1), FitResultWithUncertainty[Pareto])
    assert_type(Poisson.fit(losses, uncertainty_method="asymptotic"), FitResultWithUncertainty[Poisson])
    assert_type(GPD.fit(losses, uncertainty_method="asymptotic", free_location=True), FitResultWithUncertainty[GPD])
    assert_type(Binomial.fit(losses, n=10, uncertainty_method="asymptotic"), FitResultWithUncertainty[Binomial])
