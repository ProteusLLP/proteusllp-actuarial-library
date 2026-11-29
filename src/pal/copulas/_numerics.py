"""Numerical helpers shared by the copula implementations."""

from __future__ import annotations

import math
import typing as t

import numpy.typing as npt
from numpy import errstate

from .._beta import betainc
from .._maths import special
from .._maths import xp as np

_FloatArray = t.TypeVar("_FloatArray", bound=npt.NDArray[np.floating])


def _student_t_tail(values: t.Any, dof: float) -> t.Any:
    """Evaluate the smaller Student's t tail probability, min(F(x), 1 - F(x)).

    Args:
        values: Points at which to evaluate the tail probability.
        dof: Degrees of freedom of the Student's t distribution.
    """
    if np.__name__ == "numpy":
        return special.stdtr(dof, -np.abs(values))
    return _student_t_tail_from_beta(values, dof)


def _student_t_tail_from_beta(values: t.Any, dof: float) -> t.Any:
    """Evaluate the smaller Student's t tail probability from the incomplete beta function.

    This is the formulation used on backends without a Student's t CDF.

    Args:
        values: Points at which to evaluate the tail probability.
        dof: Degrees of freedom of the Student's t distribution.
    """
    # The tail beyond |x| is I_z(dof/2, 1/2)/2 with z = dof/(dof + x^2), but z
    # rounds towards one near the centre. There the complementary form
    # 1/2 - I_{1-z}(1/2, dof/2)/2 retains full precision, and the tail is at
    # least 0.15, so the subtraction is harmless.
    squared = values * values
    central = squared < 1
    beta = betainc(
        np.where(central, 0.5, dof / 2),
        np.where(central, dof / 2, 0.5),
        np.where(central, squared, dof) / (dof + squared),
    )
    return np.where(central, 0.5 - beta / 2, beta / 2)


def _student_t_cdf(values: t.Any, dof: float) -> t.Any:
    """Evaluate Student's t CDF without moving backend arrays to the host.

    Args:
        dof: Degrees of freedom of the Student's t distribution.
        values: Values aligned with the simulations or component axis.
    """
    if np.__name__ == "numpy":
        return special.stdtr(dof, values)

    tail_probability = _student_t_tail(values, dof)
    return np.where(values >= 0, 1 - tail_probability, tail_probability)


def _student_t_pdf(values: t.Any, dof: float) -> t.Any:
    """Evaluate Student's t density on the active array backend.

    Args:
        values: Points at which to evaluate the density.
        dof: Degrees of freedom of the Student's t distribution.
    """
    log_normaliser = math.lgamma((dof + 1) / 2) - math.lgamma(dof / 2) - 0.5 * math.log(dof * math.pi)
    return np.exp(log_normaliser - (dof + 1) / 2 * np.log1p(values**2 / dof))


_VineArray = npt.NDArray[np.float64]


def _open_unit(value: _FloatArray) -> _FloatArray:
    """Keep probabilities inside the unit interval for conditional transforms.

    Args:
        value: Uniform probabilities.
    """
    return t.cast(_FloatArray, np.clip(value, np.finfo(float).tiny, 1.0 - np.finfo(float).eps / 2))


def _log_expm1(value: _VineArray) -> _VineArray:
    """Evaluate log(expm1(x)) for non-negative x without overflow.

    Args:
        value: Non-negative arguments.
    """
    return value + np.log(-np.expm1(-value))


def _student_t_ppf_from_beta(probability: _VineArray, dof: float) -> _VineArray:
    """Evaluate Student's t quantiles from the inverse incomplete beta function.

    This is the formulation used on backends without a Student's t quantile
    function. In the tails, P(|T| > x) = I_z(dof/2, 1/2) with z = dof / (dof +
    x^2), which is accurate for tiny probabilities. Near the median z rounds
    to one and 1 - z cancels, so there P(|T| < x) = I_w(1/2, dof/2) with w = x^2 /
    (dof + x^2) is used instead, which retains full precision down to a
    probability of 1/2.

    Args:
        probability: Probabilities in the open unit interval.
        dof: Positive degrees of freedom.
    """
    tail = 2 * np.minimum(probability, 1 - probability)
    central = tail > 0.5
    a = np.where(central, 0.5, dof / 2)
    b = np.where(central, dof / 2, 0.5)
    target = np.where(central, np.abs(2 * probability - 1), tail)
    root = special.betaincinv(a, b, target)
    if np.__name__ != "numpy":
        # CuPy's inverse beta can return a finite but inaccurate root in the
        # tails at large degrees of freedom. Check the probability residual
        # and repair only those entries, keeping all arrays on the device.
        residual = np.abs(special.betainc(a, b, root) - target)
        repair = (target > 0) & (~np.isfinite(residual) | (residual > 1e-10 * target))
        if np.any(repair):
            active_a, active_b, active_target = a[repair], b[repair], target[repair]
            lower = np.full_like(active_target, math.log(np.finfo(float).tiny))
            upper = np.full_like(lower, -math.log(np.finfo(float).eps / 2))
            # Logit coordinates resolve tiny roots as well as roots near one.
            # 56 halvings reach double precision across this finite interval.
            for _ in range(56):
                midpoint = (lower + upper) / 2
                below = special.betainc(active_a, active_b, special.expit(midpoint)) < active_target
                lower = np.where(below, midpoint, lower)
                upper = np.where(below, upper, midpoint)
            root[repair] = special.expit((lower + upper) / 2)
    with errstate(divide="ignore", invalid="ignore"):
        squared_over_dof = np.where(central, root / (1 - root), (1 - root) / root)
    return np.sign(probability - 0.5) * np.sqrt(dof * squared_over_dof)


# SciPy's stdtrit is accurate except in the far tails: it saturates at 1e100 and
# is wrong by large factors for probabilities below about 1e-155.
_STUDENT_T_PPF_FAR_TAIL = 1e-150


def _student_t_ppf(probability: _VineArray, dof: float) -> _VineArray:
    """Evaluate Student's t quantiles on the active array backend.

    Args:
        probability: Probabilities in the open unit interval.
        dof: Positive degrees of freedom.
    """
    if np.__name__ != "numpy":
        return _student_t_ppf_from_beta(probability, dof)
    quantile = np.asarray(special.stdtrit(dof, probability))
    far_tail = np.minimum(probability, 1 - probability) < _STUDENT_T_PPF_FAR_TAIL
    if np.any(far_tail):
        # For dof of about one or less the quantile itself can exceed the range
        # of a double, which the beta formulation then reports as infinite.
        from_beta = _student_t_ppf_from_beta(probability, dof)
        quantile = np.where(far_tail & np.isfinite(from_beta), from_beta, quantile)
    return t.cast(_VineArray, quantile)
