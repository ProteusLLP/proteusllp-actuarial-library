"""Pair copula CDFs keep small probabilities in every rotation and across extreme parameters.

The references use 400-digit decimal arithmetic. A value such as 1 - 1e-100 is not
representable in double precision, so the references take the exact value of each float
input, and the CDFs under test are given the same floats.
"""

import math
import warnings
from decimal import Decimal, localcontext

import numpy as np
import pytest

from pal._maths import asnumpy, xp
from pal.copulas import ClaytonCopula, FrankCopula, GumbelCopula, JoeCopula, PairCopula, PlackettCopula
from tests._assertions import assert_allclose, host_values
from tests._reference_cache import stored_float_reference

PAIR_FAMILIES = [
    PairCopula.Gaussian(0.6),
    PairCopula.StudentsT(0.5, 4.0),
    PairCopula.Clayton(2.0),
    PairCopula.Gumbel(1.8),
    PairCopula.Frank(4.0),
    PairCopula.Joe(2.5),
    PairCopula.Galambos(1.2),
    PairCopula.Plackett(5.0),
    PairCopula.HuslerReiss(0.9),
    PairCopula.ExtremalT(0.5, 3.0),
    PairCopula.MM1(1.3, 1.5),
]


# High-precision references for the small-probability behaviour of the pair CDFs. A value such
# as 1 - 1e-100 is not representable in double precision, so the references use enough
# decimal digits to keep it, and the CDFs under test are given the same float inputs.


def _ln(x: Decimal) -> Decimal:
    return x.ln()


def _pow(x: Decimal, p: Decimal) -> Decimal:
    return (p * x.ln()).exp()


def _clayton_reference(theta: Decimal, u: Decimal, v: Decimal) -> Decimal:
    return _pow(_pow(u, -theta) + _pow(v, -theta) - 1, -1 / theta)


def _gumbel_reference(theta: Decimal, u: Decimal, v: Decimal) -> Decimal:
    return (-_pow(_pow(-_ln(u), theta) + _pow(-_ln(v), theta), 1 / theta)).exp()


def _joe_reference(theta: Decimal, u: Decimal, v: Decimal) -> Decimal:
    a, b = _pow(1 - u, theta), _pow(1 - v, theta)
    return 1 - _pow(a + b - a * b, 1 / theta)


def _galambos_reference(theta: Decimal, u: Decimal, v: Decimal) -> Decimal:
    a, b = -_ln(u), -_ln(v)
    return (-(a + b - _pow(_pow(a, -theta) + _pow(b, -theta), -1 / theta))).exp()


def _frank_reference(theta: Decimal, u: Decimal, v: Decimal) -> Decimal:
    return -_ln(1 + ((-theta * u).exp() - 1) * ((-theta * v).exp() - 1) / ((-theta).exp() - 1)) / theta


def _plackett_reference(delta: Decimal, u: Decimal, v: Decimal) -> Decimal:
    s = 1 + (delta - 1) * (u + v)
    return (s - (s * s - 4 * delta * (delta - 1) * u * v).sqrt()) / (2 * (delta - 1))


_REFERENCES = {
    "clayton": _clayton_reference,
    "gumbel": _gumbel_reference,
    "joe": _joe_reference,
    "galambos": _galambos_reference,
    "frank": _frank_reference,
    "plackett": _plackett_reference,
}


@stored_float_reference
def _rotated_reference(family: str, theta: float, rotation: int, u: float, v: float) -> float:
    cdf = _REFERENCES[family]
    with localcontext() as context:
        context.prec = 420
        t, x, y = Decimal(theta), Decimal(u), Decimal(v)
        if rotation == 0:
            result = cdf(t, x, y)
        elif rotation == 90:
            result = y - cdf(t, 1 - x, y)
        elif rotation == 270:
            result = x - cdf(t, x, 1 - y)
        else:
            result = x + y - 1 + cdf(t, 1 - x, 1 - y)
        return float(result)


_SMALL_PROBABILITIES = [1e-100, 1e-20, 1e-12, 1e-6, 0.01, 0.5, 0.99, 1 - 1e-9, 1 - 1e-15]
_REFERENCE_CASES = [
    ("clayton", 0.3),
    ("clayton", 2.0),
    ("clayton", 15.0),
    ("gumbel", 1.0000001),
    ("gumbel", 1.5),
    ("gumbel", 30.0),
    ("joe", 1.0000001),
    ("joe", 1.5),
    ("joe", 20.0),
    ("galambos", 0.3),
    ("galambos", 6.0),
    ("frank", 0.5),
    ("frank", 30.0),
    ("plackett", 0.01),
    ("plackett", 1e-10),
    ("plackett", 3.0),
    ("plackett", 500.0),
]


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
@pytest.mark.parametrize(("family", "theta"), _REFERENCE_CASES)
def test_pair_copula_cdf_is_accurate_for_small_and_large_probabilities_in_every_rotation(family, theta, rotation):
    """Rotations reflect the margins; reflecting a tiny probability must not cost its precision."""
    pair = PairCopula(family, theta, rotation)  # type: ignore[arg-type]
    u, v = (a.ravel() for a in np.meshgrid(_SMALL_PROBABILITIES, _SMALL_PROBABILITIES))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = host_values(pair.cdf(u, v))
    assert np.all(np.isfinite(result))
    # Machine precision, except for the 180-degree Gumbel and Joe copulas within 1e-6 of independence,
    # where u + v - C is the difference of two nearly equal numbers at any parameter (about 1e-9 there).
    tolerance = 1e-8 if rotation == 180 and family in ("gumbel", "joe") and theta - 1 < 1e-6 else 1e-12
    for value, a, b in zip(result, u, v, strict=True):
        expected = _rotated_reference(family, theta, rotation, float(a), float(b))
        assert value == pytest.approx(expected, rel=tolerance, abs=0), (family, theta, rotation, a, b)


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
@pytest.mark.parametrize("pair", PAIR_FAMILIES, ids=lambda pair: pair.family)
def test_rotated_pair_copula_cdf_is_finite_and_within_bounds_at_tiny_probabilities(pair, rotation):
    """The reflected arguments 1 - 1e-20 round to one, where several families are singular."""
    pair = PairCopula(pair.family, pair.parameter, rotation, pair.parameter2)  # type: ignore[arg-type]
    tiny = np.array([1e-300, 1e-100, 1e-20, 1e-10, 1e-5, 0.5, 1 - 1e-10, 1 - 1e-16, 1.0])
    u, v = (a.ravel() for a in np.meshgrid(tiny, tiny))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = host_values(pair.cdf(u, v))
    assert np.all(np.isfinite(result))
    # u + v - 1 is itself rounded, by up to an ulp of the larger margin.
    assert np.all(result >= np.maximum(u + v - 1, 0) - 2e-16)
    assert np.all(result <= np.minimum(u, v))


@pytest.mark.parametrize("family", ["gumbel", "gaussian", "clayton", "joe", "galambos", "husler_reiss", "extremal_t"])
def test_rotated_cdf_at_tiny_probabilities_is_the_tail_of_the_unrotated_copula(family):
    """For a 180-degree rotation P(U <= u, V <= v) is P(U > 1 - u, V > 1 - v) of the original."""
    parameters = {
        "gumbel": (2.0, None),
        "gaussian": (0.5, None),
        "clayton": (2.0, None),
        "joe": (2.0, None),
        "galambos": (1.0, None),
        "husler_reiss": (1.0, None),
        "extremal_t": (0.5, 3.0),
    }
    theta, second = parameters[family]
    pair = PairCopula(family, theta, 180, second)  # type: ignore[arg-type]
    value = float(pair.cdf(1e-20, 1e-20))
    assert np.isfinite(value)
    assert 0 < value <= 1e-20
    if family == "gumbel":
        assert value == pytest.approx((2 - math.sqrt(2)) * 1e-20, rel=1e-12)  # u + v - (u^2 + v^2)^(1/2)
    if family == "gaussian":
        # Radially symmetric: the rotation is the copula itself, whose lower tail is far smaller.
        assert value == pytest.approx(float(PairCopula(family, theta, 0).cdf(1e-20, 1e-20)), rel=1e-12)


@pytest.mark.parametrize("family", ["gaussian", "students_t", "frank", "plackett"])
def test_radially_symmetric_pair_copulas_rotate_by_symmetry(family):
    """C180 = C, and rotating by 90 or 270 degrees reverses the dependence, for these families."""
    base = {
        "gaussian": (0.6, None),
        "students_t": (0.5, 4.0),
        "frank": (4.0, None),
        "plackett": (5.0, None),
    }[family]
    theta, second = base
    u, v = np.random.default_rng(7).uniform(1e-8, 1 - 1e-8, size=(2, 30))
    plain = PairCopula(family, theta, 0, second)  # type: ignore[arg-type]
    assert_allclose(PairCopula(family, theta, 180, second).cdf(u, v), plain.cdf(u, v), rtol=1e-14)  # type: ignore[arg-type]
    if family == "frank":
        reversed_cdf = FrankCopula(-theta, 2).cdf(np.column_stack([u, v]))
    elif family == "plackett":
        reversed_cdf = PairCopula(family, 1 / theta, 0).cdf(u, v)
    else:
        reversed_cdf = PairCopula(family, -theta, 0, second).cdf(u, v)  # type: ignore[arg-type]
    for rotation in (90, 270):
        assert_allclose(
            PairCopula(family, theta, rotation, second).cdf(u, v),  # type: ignore[arg-type]
            reversed_cdf,
            rtol=1e-13,
        )


@pytest.mark.parametrize("delta", [1e-3, 1e-8, 1e-16, 1e-18, 1e-300])
def test_plackett_cdf_with_strong_negative_dependence_respects_the_frechet_bounds(delta):
    """A tiny odds ratio is almost countermonotonic; 2 delta u v / (S + R) cancels there."""
    u = np.array([0.8, 0.9, 0.3, 0.6, 0.99, 0.5])
    v = np.array([0.9, 0.95, 0.5, 0.4, 0.999, 0.5])
    for cdf in (PairCopula.Plackett(delta).cdf(u, v), PlackettCopula(delta).cdf(np.column_stack([u, v]))):
        cdf = host_values(cdf)
        assert np.all(cdf >= np.maximum(u + v - 1, 0) - 2e-16)  # the bound itself is rounded
        assert np.all(cdf <= np.minimum(u, v))
        # The countermonotonic limit is the lower Frechet bound; the distance from it is of order sqrt(delta).
        assert_allclose(cdf, np.maximum(u + v - 1, 0), atol=math.sqrt(delta) + 1e-12)
    for a, b in zip(u, v, strict=True):
        expected = float(_plackett_reference_high_precision(delta, a, b))
        assert float(PairCopula.Plackett(delta).cdf(a, b)) == pytest.approx(expected, rel=1e-12, abs=1e-300)


@stored_float_reference
def _plackett_reference_high_precision(delta: float, u: float, v: float) -> float:
    with localcontext() as context:
        context.prec = 400
        return float(_plackett_reference(Decimal(delta), Decimal(u), Decimal(v)))


@pytest.mark.parametrize("delta", [0.01, 0.3, 0.5, 0.7, 0.999999, 1.0, 1.000001, 3.0, 500.0])
def test_plackett_cdf_matches_the_high_precision_formula_across_the_odds_ratio(delta):
    u, v = (a.ravel() for a in np.meshgrid([1e-9, 0.01, 0.3, 0.5, 0.8, 0.99], [1e-9, 0.05, 0.4, 0.5, 0.9, 0.999]))
    result = host_values(PairCopula.Plackett(delta).cdf(u, v))
    for value, a, b in zip(result, u, v, strict=True):
        if delta == 1.0:
            expected = a * b
        else:
            expected = float(_plackett_reference_high_precision(delta, a, b))
        assert value == pytest.approx(expected, rel=1e-11, abs=1e-300)


@pytest.mark.parametrize("theta", [100.0, 1000.0, 10000.0])
@pytest.mark.parametrize(("u", "v"), [(0.9, 0.9), (0.99, 0.99), (0.9999, 0.9999), (0.9, 0.9001)])
def test_clayton_survival_keeps_accuracy_when_marginal_powers_underflow(theta, u, v):
    expected = _rotated_reference("clayton", theta, 180, u, v)
    actual = PairCopula.Clayton(theta, rotation=180).cdf(u, v)
    assert actual == pytest.approx(expected, rel=2e-14)


def test_clayton_survival_accepts_extreme_finite_parameters_without_overflow():
    # The diagonal is 2u-1 + (1-u) * (2-(1-u)^theta)^(-1/theta).
    theta, u = 1e308, 0.9
    expected = 2 * u - 1 + (1 - u) * math.exp(-math.log(2) / theta)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        actual = PairCopula.Clayton(theta, rotation=180).cdf(u, u)
    assert actual == pytest.approx(expected, rel=2e-14)


@stored_float_reference
def _archimedean_subnormal_reference(family: str, theta: float, point: tuple[float, ...]) -> float:
    with localcontext() as context:
        context.prec = 400
        values = [Decimal(value) for value in point]
        if min(values) == 0:
            return 0.0
        one, parameter = Decimal(1), Decimal(theta)
        if (family in ("clayton", "frank") and theta == 0) or (family in ("gumbel", "joe") and theta == 1):
            product = one
            for value in values:
                product *= value
            return float(product)
        if family == "clayton":
            return float((sum(value ** (-parameter) for value in values) - len(values) + 1) ** (-one / parameter))
        if family == "gumbel":
            return float((-(sum((-value.ln()) ** parameter for value in values) ** (one / parameter))).exp())
        product = one
        if family == "frank":
            for value in values:
                product *= (-parameter * value).exp() - one
            return float(-(one + product / ((-parameter).exp() - one) ** (len(values) - 1)).ln() / parameter)
        for value in values:
            product *= one - (one - value) ** parameter
        return float(one - (one - product) ** (one / parameter))


@pytest.mark.parametrize(
    ("family", "constructor", "theta"),
    [
        ("clayton", ClaytonCopula, 0.0),
        ("clayton", ClaytonCopula, 2.0),
        ("gumbel", GumbelCopula, 1.0),
        ("gumbel", GumbelCopula, 2.0),
        ("frank", FrankCopula, 0.0),
        ("frank", FrankCopula, 2.0),
        ("joe", JoeCopula, 1.0),
        ("joe", JoeCopula, 2.0),
    ],
)
@pytest.mark.parametrize("probability", [1e-310, 1e-315, 1e-320])
@pytest.mark.parametrize("dimension", [2, 3])
def test_copula_cdf_subnormal_reference(family, constructor, theta, probability, dimension):
    points = np.array([[probability, 0.5], [probability, 1.0], [0.0, 0.5], [probability, 0.0], [1.0, 1.0]])
    if dimension == 3:
        points = np.column_stack([points, [0.75, 1.0, 0.75, 0.75, 1.0]])
    copula = constructor(theta, dimension)
    actual = copula.cdf(xp.asarray(points.reshape(1, 5, dimension)))
    assert isinstance(actual, xp.ndarray)
    assert actual.shape == (1, 5)
    expected = np.array([_archimedean_subnormal_reference(family, theta, tuple(point)) for point in points])
    spacing = np.nextafter(0.0, 1.0)
    np.testing.assert_allclose(asnumpy(actual).ravel(), expected, rtol=2e-12, atol=2 * spacing)
    assert float(copula.cdf(xp.asarray(points[0]))) == pytest.approx(expected[0], rel=2e-12, abs=2 * spacing)
    assert float(copula.cdf(xp.asarray(points[1]))) == pytest.approx(probability, rel=2e-12, abs=2 * spacing)
    assert np.all(asnumpy(actual).ravel() <= points.min(axis=1) + 2 * spacing)
