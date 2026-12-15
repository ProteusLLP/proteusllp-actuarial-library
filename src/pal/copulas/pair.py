"""Bivariate pair copulas and the vine edges that connect them."""

from __future__ import annotations

import math
import typing as t
from dataclasses import dataclass

from numpy import errstate

from .._maths import scalar_or_array, special
from .._maths import xp as np
from ._measures import Measure, PairSpec, pair_measure, pair_parameter
from ._numerics import (
    _bivariate_normal_cdf,
    _bivariate_t_cdf,
    _log_expm1,
    _open_unit,
    _student_t_cdf,
    _student_t_pdf,
    _student_t_ppf,
    _student_t_tail,
    _VineArray,
)
from .archimedean import ClaytonCopula, FrankCopula, GumbelCopula, JoeCopula

# Conditional quantiles without a closed form are found by Newton iteration.
# Quadratic convergence means a step below the tolerance leaves an error far
# below double precision. Most points converge within a few steps and only
# those still unconverged are iterated further; the limit guards against
# pathological inputs.
_INVERSION_MAX_ITERATIONS = 100
_NEWTON_TOLERANCE = 1e-12
_BISECTION_TOLERANCE = 1e-14
_LOGIT_LOWER = math.log(np.finfo(float).tiny)


_LOGIT_UPPER = -math.log(np.finfo(float).eps / 2)


_PairFamily = t.Literal[
    "independence",
    "gaussian",
    "students_t",
    "clayton",
    "gumbel",
    "frank",
    "joe",
    "galambos",
    "plackett",
    "husler_reiss",
    "extremal_t",
    "mm1",
]


_PairRotation = t.Literal[0, 90, 180, 270]


def _one_minus_sum(u: t.Any, v: t.Any) -> t.Any:
    """Evaluate 1 - u - v without losing a small result when one margin is close to one.

    Subtracting the larger margin from one first is exact once that margin is at
    least a half, so only the final subtraction rounds. Written as ``1 - u - v``
    the first step rounds away the small margin's contribution.

    Args:
        u: First margin.
        v: Second margin.

    Returns:
        Elementwise difference of one and the sum of the two margins.
    """
    return (1 - np.maximum(u, v)) - np.minimum(u, v)


@dataclass(frozen=True)
class PairCopula:
    """Bivariate copula specifying one edge of a simplified vine.

    Each edge can have its own family, dependence parameter and rotation.
    The rotation convention is C90(u, v) = v - C(1-u, v) and
    C270(u, v) = u - C(u, 1-v).

    References:
        Aas, K., Czado, C., Frigessi, A., & Bakken, H. (2009). Pair-copula
        constructions of multiple dependence. Insurance: Mathematics and
        Economics, 44(2), 182-198.
        Czado, C. (2019). Analyzing Dependent Data with Vine Copulas: A Practical
        Guide With R. Lecture Notes in Statistics 222. Springer.
        Hüsler, J., & Reiss, R. D. (1989). Maxima of normal random vectors: between
        independence and complete dependence. Statistics & Probability Letters,
        7(4), 283-286.
        Joe, H. (2015). Dependence Modeling with Copulas. Chapman and Hall.
        Johnson, M. E. (1987). Multivariate Statistical Simulation. Wiley.
        Nikoloulopoulos, A. K., Joe, H., & Li, H. (2009). Extreme value properties of
        multivariate t copulas. Extremes, 12(2), 129-148.

    Attributes:
        family: Bivariate copula family. Named constructors are available for every family.
        parameter: Primary dependence parameter in the chosen family's parameterisation.
        parameter2: Degrees of freedom for Student's t and extremal-t, or delta for MM1.
            Unused for single-parameter families.
        rotation: 0, 90, 180 or 270 degrees. A 180-degree rotation interchanges
            upper and lower tail dependence; 90 and 270 allow negative association.
    """

    family: _PairFamily = "independence"
    parameter: float = 0.0
    rotation: _PairRotation = 0
    parameter2: float | None = None

    def __post_init__(self) -> None:
        """Validate the family, dependence parameter and rotation.

        Raises:
            ValueError: If the family, rotation or dependence parameters are invalid.
        """
        theta = self.parameter
        if not math.isfinite(theta):
            raise ValueError("Pair copula parameter must be finite")
        if self.rotation not in (0, 90, 180, 270):
            raise ValueError("Pair copula rotation must be 0, 90, 180 or 270")
        second = self.parameter2
        if self.family in ("students_t", "extremal_t", "mm1"):
            if second is None or not math.isfinite(second) or second <= 0:
                raise ValueError("Pair copula requires a finite positive second parameter")
        elif second is not None:
            raise ValueError("This pair copula does not take a second parameter")
        if self.family in ("gaussian", "students_t", "extremal_t"):
            valid = -1 < theta < 1
        elif self.family in ("clayton", "frank"):
            valid = theta >= 0
        elif self.family in ("gumbel", "joe"):
            valid = theta >= 1
        elif self.family in ("galambos", "plackett", "husler_reiss"):
            valid = theta > 0
        elif self.family == "mm1":
            valid = second is not None and theta >= 1 and second >= 1 and math.isfinite(theta * second)
        elif self.family == "independence":
            valid = theta == 0
        else:
            raise ValueError(f"Unknown pair copula family: {self.family}")
        if not valid:
            raise ValueError(f"Invalid parameter for {self.family} pair copula: {theta}")

    @classmethod
    def Independence(cls) -> PairCopula:  # noqa: N802
        """Create an independent pair.

        Returns:
            Independent bivariate copula.
        """
        return cls()

    @classmethod
    def Gaussian(cls, rho: float, *, rotation: _PairRotation = 0) -> PairCopula:  # noqa: N802
        """Create a Gaussian pair.

        Args:
            rho: Linear correlation, strictly between -1 and 1.
            rotation: Pair copula rotation in degrees.

        Returns:
            Gaussian pair with the specified correlation and rotation.
        """
        return cls("gaussian", rho, rotation)

    @classmethod
    def StudentsT(cls, rho: float, dof: float, *, rotation: _PairRotation = 0) -> PairCopula:  # noqa: N802
        """Create a Student's t pair.

        Args:
            rho: Linear correlation, strictly between -1 and 1.
            dof: Positive degrees of freedom.
            rotation: Pair copula rotation in degrees.

        Returns:
            Student's t pair with the specified correlation, degrees of freedom and
            rotation.
        """
        return cls("students_t", rho, rotation, dof)

    @classmethod
    def Clayton(cls, theta: float, *, rotation: _PairRotation = 0) -> PairCopula:  # noqa: N802
        """Create a Clayton pair.

        Args:
            theta: Nonnegative dependence parameter.
            rotation: Pair copula rotation in degrees.

        Returns:
            Clayton pair with the specified dependence parameter and rotation.
        """
        return cls("clayton", theta, rotation)

    @classmethod
    def Gumbel(cls, theta: float, *, rotation: _PairRotation = 0) -> PairCopula:  # noqa: N802
        """Create a Gumbel pair.

        Args:
            theta: Dependence parameter, at least one.
            rotation: Pair copula rotation in degrees.

        Returns:
            Gumbel pair with the specified dependence parameter and rotation.
        """
        return cls("gumbel", theta, rotation)

    @classmethod
    def Frank(cls, theta: float, *, rotation: _PairRotation = 0) -> PairCopula:  # noqa: N802
        """Create a Frank pair.

        Args:
            theta: Nonnegative dependence parameter.
            rotation: Pair copula rotation in degrees.

        Returns:
            Frank pair with the specified dependence parameter and rotation.
        """
        return cls("frank", theta, rotation)

    @classmethod
    def Joe(cls, theta: float, *, rotation: _PairRotation = 0) -> PairCopula:  # noqa: N802
        """Create a Joe pair.

        Args:
            theta: Dependence parameter, at least one.
            rotation: Pair copula rotation in degrees.

        Returns:
            Joe pair with the specified dependence parameter and rotation.
        """
        return cls("joe", theta, rotation)

    @classmethod
    def Galambos(cls, theta: float, *, rotation: _PairRotation = 0) -> PairCopula:  # noqa: N802
        """Create a Galambos pair.

        Args:
            theta: Positive dependence parameter.
            rotation: Pair copula rotation in degrees.

        Returns:
            Galambos pair with the specified dependence parameter and rotation.
        """
        return cls("galambos", theta, rotation)

    @classmethod
    def Plackett(cls, delta: float, *, rotation: _PairRotation = 0) -> PairCopula:  # noqa: N802
        """Create a Plackett pair.

        Args:
            delta: Positive odds-ratio parameter; one gives independence.
            rotation: Pair copula rotation in degrees.

        Returns:
            Plackett pair with the specified odds ratio and rotation.
        """
        return cls("plackett", delta, rotation)

    @classmethod
    def HuslerReiss(cls, lam: float, *, rotation: _PairRotation = 0) -> PairCopula:  # noqa: N802
        """Create a Hüsler-Reiss pair.

        The copula is C(u, v) = exp{-a Φ(λ + log(a/b)/(2λ)) - b Φ(λ + log(b/a)/(2λ))}
        with a = -log(u) and b = -log(v), as for HuslerReissCopula. Smaller
        values of λ give stronger dependence: the upper tail dependence
        coefficient is 2(1 - Φ(λ)), approaching comonotonicity as λ tends to
        zero and independence as λ grows. Hüsler and Reiss (1989) parameterise
        the same family by the reciprocal of λ.

        Args:
            lam: Positive Hüsler-Reiss parameter λ; smaller values give stronger dependence.
            rotation: Pair copula rotation in degrees.

        Returns:
            Hüsler-Reiss pair with the specified lambda and rotation.
        """
        return cls("husler_reiss", lam, rotation)

    @classmethod
    def ExtremalT(cls, rho: float, nu: float, *, rotation: _PairRotation = 0) -> PairCopula:  # noqa: N802
        """Create an extremal-t pair.

        Args:
            rho: Correlation parameter, strictly between -1 and 1.
            nu: Positive degrees of freedom.
            rotation: Pair copula rotation in degrees.

        Returns:
            Extremal-t pair with the specified correlation, degrees of freedom and
            rotation.
        """
        return cls("extremal_t", rho, rotation, nu)

    @classmethod
    def MM1(cls, theta: float, delta: float, *, rotation: _PairRotation = 0) -> PairCopula:  # noqa: N802
        """Create an MM1 pair, equivalent to Gumbel with parameter theta times delta.

        Args:
            theta: Mixing parameter, at least one.
            delta: Pair dependence parameter, at least one.
            rotation: Pair copula rotation in degrees.

        Returns:
            MM1 pair with the specified mixing and pair dependence parameters and
            rotation.
        """
        return cls("mm1", theta, rotation, delta)

    @classmethod
    def from_kendall_tau(
        cls,
        family: _PairFamily,
        tau: float,
        *,
        parameter2: float | None = None,
        rotation: _PairRotation = 0,
    ) -> PairCopula:
        r"""Create a pair copula with a given Kendall's :math:`\tau`.

        Rotations of 90 and 270 degrees reverse the sign of the association, so
        a negative tau is obtained by rotating a family with positive dependence.

        Args:
            family: Bivariate copula family.
            tau: Kendall's tau of the pair, including the effect of the rotation.
            parameter2: Degrees of freedom for Student's t and extremal-t. These
                are not determined by tau.
            rotation: Pair copula rotation in degrees.

        Returns:
            The pair copula with that rank correlation.

        Raises:
            ValueError: If a nonzero Kendall's tau is requested for independence.

        Notes:
            Parameter inversion may raise ValueError for unattainable coefficients or
            NotImplementedError for families without a Kendall's tau parameterization.
        """
        if family == "independence":
            if tau != 0:
                raise ValueError("The independence copula has Kendall's tau of zero")
            return cls()
        unrotated = -tau if rotation in (90, 270) else tau
        return cls(family, pair_parameter("kendall_tau", unrotated, family, parameter2), rotation, parameter2)

    def _measure(self, measure: Measure) -> float:
        """Evaluate a dependence measure of the unrotated copula.

        Args:
            measure: The measure to evaluate.

        Returns:
            Dependence measure of the unrotated pair.
        """
        return pair_measure(measure, PairSpec(self.family, self.parameter, self.parameter2))

    def _signed_measure(self, measure: Measure) -> float:
        """Evaluate a rank correlation, which reverses sign under 90 and 270 degree rotations.

        Args:
            measure: The measure to evaluate.

        Returns:
            Rank correlation with its sign adjusted for the rotation.
        """
        value = self._measure(measure)
        return -value if self.rotation in (90, 270) else value

    def kendall_tau(self) -> float:
        r"""Kendall's rank correlation :math:`\tau` of the pair.

        Returns:
            Kendall's tau, in :math:`[-1, 1]`.
        """
        return self._signed_measure("kendall_tau")

    def spearman_rho(self) -> float:
        r"""Spearman's rank correlation :math:`\rho_S` of the pair.

        Returns:
            Spearman's rho, in :math:`[-1, 1]`.
        """
        return self._signed_measure("spearman_rho")

    def blomqvist_beta(self) -> float:
        r"""Blomqvist's medial correlation :math:`\beta` of the pair.

        Returns:
            Blomqvist's beta, in :math:`[-1, 1]`.
        """
        return self._signed_measure("blomqvist_beta")

    def lower_tail_dependence(self) -> float:
        r"""Lower tail dependence coefficient :math:`\lambda_L` of the pair.

        A 180-degree rotation interchanges the lower and upper tails. The 90
        and 270 degree rotations have neither.

        Returns:
            The lower tail dependence coefficient, in :math:`[0, 1]`.
        """
        if self.rotation == 0:
            return self._measure("lower_tail_dependence")
        return self._measure("upper_tail_dependence") if self.rotation == 180 else 0.0

    def upper_tail_dependence(self) -> float:
        r"""Upper tail dependence coefficient :math:`\lambda_U` of the pair.

        A 180-degree rotation interchanges the lower and upper tails. The 90
        and 270 degree rotations have neither.

        Returns:
            The upper tail dependence coefficient, in :math:`[0, 1]`.
        """
        if self.rotation == 0:
            return self._measure("upper_tail_dependence")
        return self._measure("lower_tail_dependence") if self.rotation == 180 else 0.0

    def cdf(self, u: t.Any, v: t.Any) -> t.Any:
        r"""Evaluate the pair copula :math:`C(u, v) = P(U \le u, V \le v)`.

        Args:
            u: Probability of the first margin, in the unit interval. Arrays
                are evaluated elementwise.
            v: Probability of the second margin, broadcast against ``u``.

        Returns:
            The copula at each point.

        Raises:
            ValueError: If an argument lies outside the unit interval.
        """
        first, second = np.broadcast_arrays(np.asarray(u, dtype=float), np.asarray(v, dtype=float))
        shape = first.shape
        first, second = first.ravel(), second.ravel()
        if not bool(np.all((first >= 0) & (first <= 1) & (second >= 0) & (second <= 1))):
            raise ValueError("u and v must lie in the unit interval [0, 1]")
        result = np.minimum(first, second)
        interior = (first > 0) & (first < 1) & (second > 0) & (second < 1)
        if np.any(interior):
            x, y = first[interior], second[interior]
            if self._independent:
                values = x * y
            elif self.rotation == 0:
                values = self._cdf_unrotated(x, y)
            elif self.family in ("gaussian", "students_t", "plackett", "frank"):
                # These families are radially symmetric. A single reflection
                # negates rho/theta or reciprocates the Plackett odds ratio.
                if self.rotation == 180:
                    values = self._cdf_unrotated(x, y)
                elif self.family == "frank":
                    values = FrankCopula(-self.parameter)._cdf(np.stack([x, y], axis=1))
                elif self.family == "plackett" and self.parameter < 1:
                    values = self._plackett_cdf_large(x, y, inverse_parameter=self.parameter)
                else:
                    parameter = 1 / self.parameter if self.family == "plackett" else -self.parameter
                    values = PairCopula(self.family, parameter, parameter2=self.parameter2)._cdf_unrotated(x, y)
            elif self.rotation == 180:
                values = self._survival_cdf(x, y)
            else:
                values = self._single_reflection_cdf(x, y) if self.rotation == 90 else self._single_reflection_cdf(y, x)
            # The lower Frechet bound is written without rounding x + y - 1, whose error of
            # about 1e-16 would otherwise move small probabilities near the corner (1, 0).
            result[interior] = np.clip(values, np.maximum(-_one_minus_sum(x, y), 0), np.minimum(x, y))
        return scalar_or_array(result.reshape(shape))

    def _single_reflection_cdf(self, u: t.Any, v: t.Any) -> t.Any:
        """Evaluate v-C(1-u,v) without rounding tiny u out of its complement.

        Args:
            u: First probability in the open unit interval.
            v: Second probability in the open unit interval.

        Returns:
            Joint cumulative probability after reflecting the first margin.
        """
        theta = self.parameter
        if self.family == "mm1":
            theta *= self._second_parameter()
        if self.family == "clayton":
            term = _log_expm1(-theta * np.log1p(-u)) + theta * np.log(v)
            return -v * np.expm1(-np.logaddexp(0, term) / theta)
        if self.family in ("gumbel", "mm1"):
            a, b = -np.log1p(-u), -np.log(v)
            delta = np.logaddexp(0, theta * (np.log(a) - np.log(b))) / theta
            return -v * np.expm1(-b * np.expm1(delta))
        if self.family == "joe":
            log_b = np.log1p(-v)
            term = theta * (np.log(u) - log_b) + np.log(-np.expm1(theta * log_b))
            return np.exp(log_b) * np.expm1(np.logaddexp(0, term) / theta)
        log_scale = self._extreme_value_terms(1 - u, v, log_arguments=(-np.log1p(-u), -np.log(v)))[0]
        return -v * np.expm1(log_scale)

    def _survival_cdf(self, u: t.Any, v: t.Any) -> t.Any:
        """Evaluate P(U>1-u,V>1-v) retaining small upper-tail probabilities.

        Args:
            u: First upper-tail probability.
            v: Second upper-tail probability.

        Returns:
            Joint upper-tail probability for the specified tail widths.
        """
        theta = self.parameter
        if self.family == "mm1":
            theta *= self._second_parameter()
        small, large = np.minimum(u, v), np.maximum(u, v)
        a, b = -np.log1p(-small), -np.log1p(-large)
        if self.family in ("gumbel", "mm1"):
            delta = np.logaddexp(0, theta * (np.log(a) - np.log(b))) / theta
            return small + (1 - large) * np.expm1(-b * np.expm1(delta))
        if self.family == "joe":
            term = theta * (np.log(small) - np.log(large)) + np.log1p(-(large**theta))
            return small - large * np.expm1(np.logaddexp(0, term) / theta)
        if self.family == "clayton":
            # C180 = uv + (1-u)(1-v)*expm1(-log(1-e_u*e_v)/theta),
            # where e_u = 1-(1-u)^theta. For a large product, factor the
            # larger marginal power before taking logs. This avoids forming
            # powers that underflow and keeps the exponent bounded by a.
            with errstate(divide="ignore", over="ignore", invalid="ignore"):
                e_u, e_v = -np.expm1(-theta * a), -np.expm1(-theta * b)
                product = e_u * e_v
                correction = np.log1p(np.exp(-theta * (b - a)) * e_u) / theta
                log_scale = np.where(product <= 0.5, -np.log1p(-product) / theta, a - correction)
                return small * large + (1 - small) * (1 - large) * np.expm1(log_scale)
        ratio = np.log(a) - np.log(b)
        if self.family == "galambos":
            overlap = a * np.exp(-np.logaddexp(0, theta * ratio) / theta)
        elif self.family == "husler_reiss":
            z = ratio / (2 * theta)
            overlap = a * special.ndtr(-theta - z) + b * special.ndtr(-theta + z)
        else:
            nu = self._second_parameter()
            scale = math.sqrt((nu + 1) / ((1 - theta) * (1 + theta)))
            z1 = scale * (np.exp(np.minimum(ratio / nu, 700)) - theta)
            z2 = scale * (np.exp(np.minimum(-ratio / nu, 700)) - theta)
            overlap = a * _student_t_cdf(-z1, nu + 1) + b * _student_t_cdf(-z2, nu + 1)
        # C(1-u,1-v)=(1-u)(1-v)*exp(overlap).
        return u * v + (1 - u) * (1 - v) * np.expm1(overlap)

    def _cdf_unrotated(self, u: t.Any, v: t.Any) -> t.Any:
        """Evaluate the unrotated copula at points in the open unit square.

        Args:
            u: First margin.
            v: Second margin.

        Returns:
            Unrotated joint cumulative probability at each pair of margins.
        """
        theta = self.parameter
        if self._independent:
            return u * v
        if self.family == "gaussian":
            return _bivariate_normal_cdf(special.ndtri(u), special.ndtri(v), theta)
        if self.family == "students_t":
            dof = self._second_parameter()
            return _bivariate_t_cdf(_student_t_ppf(u, dof), _student_t_ppf(v, dof), theta, dof)
        if self.family in ("clayton", "gumbel", "frank", "joe", "mm1"):
            points = np.stack([u, v], axis=1)
            if self.family == "mm1":
                return GumbelCopula(theta * self._second_parameter())._cdf(points)
            archimedean = {"clayton": ClaytonCopula, "gumbel": GumbelCopula, "frank": FrankCopula, "joe": JoeCopula}
            return archimedean[self.family](theta)._cdf(points)
        if self.family == "plackett":
            # Switch rationalisations when S changes sign. The conditional
            # discriminant written as a sum of squares avoids cancellation.
            if theta >= 1:
                return self._plackett_cdf_large(u, v, inverse_parameter=1 / theta)
            slack = _one_minus_sum(u, v)
            s = slack + theta * (u + v)
            root = np.hypot(slack + theta * (v - u), 2 * math.sqrt(theta) * np.sqrt(u * (1 - u)))
            with errstate(divide="ignore", invalid="ignore"):
                return np.where(s >= 0, (2 * u * v / (s + root)) * theta, (s - root) / (2 * (theta - 1)))
        # C = exp(-V) = v exp(b - V) for the extreme-value families.
        log_scale = self._extreme_value_terms(u, v)[0]
        return v * np.exp(log_scale)

    @staticmethod
    def _plackett_cdf_large(u: t.Any, v: t.Any, *, inverse_parameter: float) -> t.Any:
        """Evaluate a Plackett CDF with odds ratio at least one, scaled by its inverse.

        Using the inverse directly also allows reflections of subnormal odds
        ratios without constructing an infinite reciprocal parameter.

        Args:
            u: First margin in the open unit interval.
            v: Second margin in the open unit interval.
            inverse_parameter: Reciprocal odds ratio, between zero and one.

        Returns:
            Plackett joint cumulative probabilities evaluated using the reciprocal odds
            ratio.
        """
        offset = _one_minus_sum(u, v) * inverse_parameter
        s = offset + u + v
        root = np.hypot(offset + v - u, 2 * math.sqrt(inverse_parameter) * np.sqrt(u * (1 - u)))
        return 2 * u * v / (s + root)

    @property
    def _independent(self) -> bool:
        """Whether the pair copula is at its independence limit."""
        if self.family == "mm1":
            return self.parameter == 1 and self.parameter2 == 1
        if self.family in ("gumbel", "joe", "plackett"):
            return self.parameter == 1
        return self.family in ("independence", "gaussian", "clayton", "frank") and self.parameter == 0

    def _reflections(self, first: bool) -> tuple[bool, bool]:
        """Return reflection flags for the target and conditioning margin.

        Args:
            first: Whether the first coordinate is the target.

        Returns:
            Two flags indicating reflection of the target and conditioning margins,
            respectively.
        """
        reflect_first = self.rotation in (90, 180)
        reflect_second = self.rotation in (180, 270)
        return (reflect_first, reflect_second) if first else (reflect_second, reflect_first)

    def _conditional(self, value: _VineArray, given: _VineArray, *, first: bool) -> _VineArray:
        """Evaluate the conditional CDF of a margin given the other margin.

        Args:
            value: Target uniform probabilities.
            given: Conditioning uniform probabilities.
            first: Whether the first coordinate is the target.

        Returns:
            Conditional cumulative probabilities for the target margin, adjusted for
            rotation.
        """
        if self._independent:
            return value
        reflect_target, reflect_given = self._reflections(first)
        u = _open_unit(1 - value if reflect_target else value)
        v = _open_unit(1 - given if reflect_given else given)
        h = self._conditional_unrotated(u, v)
        return _open_unit(1 - h if reflect_target else h)

    def _conditional_unrotated(self, u: _VineArray, v: _VineArray) -> _VineArray:
        """Evaluate the unrotated conditional distribution of u given v.

        Args:
            u: Target uniform probabilities.
            v: Conditioning uniform probabilities.

        Returns:
            Unrotated conditional cumulative probabilities of u given v.
        """
        theta = self.parameter
        if self.family == "gaussian":
            h = special.ndtr((special.ndtri(u) - theta * special.ndtri(v)) / math.sqrt((1 - theta) * (1 + theta)))
        elif self.family == "clayton":
            log_term = _log_expm1(-theta * np.log(u)) + theta * np.log(v)
            h = np.exp(-(1 + 1 / theta) * np.logaddexp(0, log_term))
        elif self.family == "students_t":
            dof = self._second_parameter()
            x, y = _student_t_ppf(u, dof), _student_t_ppf(v, dof)
            scale = np.hypot(math.sqrt(dof), y) * math.sqrt((1 - theta) * (1 + theta) / (dof + 1))
            h = _student_t_cdf((x - theta * y) / scale, dof + 1)
        elif self.family in ("gumbel", "mm1"):
            if self.family == "mm1":
                theta *= self._second_parameter()
            a, b = -np.log(u), -np.log(v)
            delta = np.logaddexp(0, theta * (np.log(a) - np.log(b))) / theta
            h = np.exp(-b * np.expm1(delta) - (theta - 1) * delta)
        elif self.family == "joe":
            log_a = theta * np.log1p(-u)
            log_b = theta * np.log1p(-v)
            log_one_minus_a = np.log(-np.expm1(log_a))
            log_ratio = np.logaddexp(log_a - log_b, log_one_minus_a)
            h = np.exp(log_one_minus_a - (1 - 1 / theta) * log_ratio)
        elif self.family == "plackett":
            # D = (S-2*delta*u)^2 + 4*delta*u*(1-u).
            # Rationalise the lower-tail expression to avoid cancellation.
            diff = (1 - v) + theta * v - (1 + theta) * u
            term = 4 * theta * u * (1 - u)
            root = np.hypot(diff, np.sqrt(term))
            h = np.where(diff > 0, (term / root) / (2 * (root + diff)), (1 - diff / root) / 2)
        elif self.family in ("galambos", "husler_reiss", "extremal_t"):
            log_scale, _, partial_b, _ = self._extreme_value_terms(u, v)
            h = np.exp(log_scale) * partial_b
        else:  # Frank
            log_num = -theta * v + np.log(-np.expm1(-theta * u))
            log_den = np.logaddexp(
                -theta * u + np.log(-np.expm1(-theta * v)),
                -theta * v + np.log(-np.expm1(-theta * (1 - v))),
            )
            h = np.exp(log_num - log_den)
        return h

    def _extreme_value_terms(
        self, u: _VineArray, v: _VineArray, *, log_arguments: tuple[t.Any, t.Any] | None = None
    ) -> tuple[_VineArray, ...]:
        """Evaluate the exponent-function terms of an extreme-value pair copula.

        Writing C(u, v) = exp(-V(a, b)) with a = -log(u) and b = -log(v), the
        conditional CDF of u given v is exp(b - V) V_b and the copula density
        is exp(b - V) (V_a V_b - V_ab) / u.

        Args:
            u: Target uniform probabilities.
            v: Conditioning uniform probabilities.
            log_arguments: Optional negative logarithms, preserving reflected tails.

        Returns:
            The terms b - V, V_a, V_b and -V_ab.
        """
        theta = self.parameter
        a, b = (-np.log(u), -np.log(v)) if log_arguments is None else log_arguments
        log_ratio = np.log(a) - np.log(b)
        if self.family == "galambos":
            # V = a + b - m with m = (a^-theta + b^-theta)^(-1/theta).
            log_m_over_a = -np.logaddexp(0, theta * log_ratio) / theta
            log_m_over_b = -np.logaddexp(0, -theta * log_ratio) / theta
            log_scale = a * np.expm1(log_m_over_a)
            partial_a = -np.expm1((theta + 1) * log_m_over_a)
            partial_b = -np.expm1((theta + 1) * log_m_over_b)
            cross = (theta + 1) * np.exp(theta * log_m_over_a + (theta + 1) * log_m_over_b - np.log(a))
        elif self.family == "husler_reiss":
            z = log_ratio / (2 * theta)
            partial_a = special.ndtr(theta + z)
            partial_b = special.ndtr(theta - z)
            log_scale = np.minimum(0, -a * partial_a + b * special.ndtr(z - theta))
            cross = np.exp(-((theta - z) ** 2) / 2) / (2 * theta * math.sqrt(2 * math.pi) * a)
        else:  # Extremal-t
            nu = self._second_parameter()
            scale = math.sqrt((nu + 1) / ((1 - theta) * (1 + theta)))
            b_over_a = np.exp(np.minimum(-log_ratio / nu, 700))
            z1 = scale * (np.exp(np.minimum(log_ratio / nu, 700)) - theta)
            z2 = scale * (b_over_a - theta)
            partial_a = _student_t_cdf(z1, nu + 1)
            # One tail evaluation gives V_b and its complement, each accurately.
            tail = _student_t_tail(z2, nu + 1)
            partial_b = np.where(z2 >= 0, 1 - tail, tail)
            log_scale = np.minimum(0, -a * partial_a + b * np.where(z2 >= 0, tail, 1 - tail))
            cross = _student_t_pdf(z2, nu + 1) * scale * b_over_a / (nu * a)
        return log_scale, partial_a, partial_b, cross

    def _conditional_and_density(self, u: _VineArray, v: _VineArray) -> tuple[_VineArray, _VineArray]:
        """Evaluate the unrotated conditional CDF and copula density together.

        Args:
            u: Target uniform probabilities.
            v: Conditioning uniform probabilities.

        Returns:
            Conditional cumulative probabilities and joint copula densities,
            respectively.
        """
        log_scale, partial_a, partial_b, cross = self._extreme_value_terms(u, v)
        scale = np.exp(log_scale)
        return scale * partial_b, scale * (partial_a * partial_b + cross) / u

    def _solve_conditional(self, probability: _VineArray, given: _VineArray) -> _VineArray:
        """Invert the unrotated conditional CDF by safeguarded Newton iteration.

        Newton's method is applied to logit(h) - logit(p) as a function of
        logit(u). In both tails this is close to linear, so convergence is fast
        and relative resolution is retained. As in rtsafe (Press et al., 2007,
        Numerical Recipes, section 9.4), a Newton step is replaced by bisection
        when it would leave the bracket known to contain the root, has no
        usable slope, or is more than half the step taken two iterations
        earlier. Where logit(h) has an inflection, Newton's method can otherwise
        alternate between the two sides of the root indefinitely. Points are
        frozen once converged, so later iterations only evaluate the copula
        where a root is still being refined. Any point not converged within the
        iteration limit is finished by bisection, which always converges.

        Args:
            probability: Conditional uniform probabilities.
            given: Conditioning uniform probabilities.

        Returns:
            Target uniform quantiles corresponding to the supplied conditional
            probabilities.
        """
        p = probability.ravel()
        v = given.ravel()
        target = special.logit(p)
        x = np.clip(target, _LOGIT_LOWER, _LOGIT_UPPER)
        lo = np.full_like(x, _LOGIT_LOWER)
        hi = np.full_like(x, _LOGIT_UPPER)
        # The last step and the one before it, initially the bracket width.
        step = hi - lo
        step_before = step.copy()
        active = np.arange(x.size)
        for _ in range(_INVERSION_MAX_ITERATIONS):
            x_active, p_active = x[active], p[active]
            u = special.expit(x_active)
            h, density = self._conditional_and_density(u, v[active])
            below = h < p_active
            lo_active = np.where(below, x_active, lo[active])
            hi_active = np.where(below, hi[active], x_active)
            spread = h * (1 - h)
            usable = spread > 0
            slope = density * u * special.expit(-x_active) / np.where(usable, spread, 1.0)
            usable = usable & np.isfinite(slope) & (slope > 0)
            newton = x_active - (special.logit(h) - target[active]) / np.where(usable, slope, 1.0)
            accepted = (
                usable
                & (newton >= lo_active)
                & (newton <= hi_active)
                & (np.abs(newton - x_active) <= np.abs(step_before[active]) / 2)
            )
            update = np.where(accepted, newton, (lo_active + hi_active) / 2)
            step_before[active] = step[active]
            step[active] = update - x_active
            # Near one, h only resolves steps of one unit in the last place, so
            # a residual at that resolution is also accepted as convergence.
            # Requiring a bracket on both sides keeps the result at the
            # crossing point where h is flat and rounds to p over a wide range.
            resolved = (
                (np.abs(h - p_active) <= np.finfo(float).eps * p_active)
                & (lo_active > _LOGIT_LOWER)
                & (hi_active < _LOGIT_UPPER)
            )
            converged = resolved | np.where(
                accepted,
                np.abs(update - x_active) <= _NEWTON_TOLERANCE,
                hi_active - lo_active <= _BISECTION_TOLERANCE,
            )
            x[active] = np.where(resolved, x_active, update)
            lo[active] = lo_active
            hi[active] = hi_active
            active = active[~converged]
            if active.size == 0:
                break
        # Each bisection halves the bracket, so this terminates well within
        # the bound: the initial logit bracket is under 2^10 wide.
        for _ in range(2 * _INVERSION_MAX_ITERATIONS):
            if active.size == 0:
                break
            mid = (lo[active] + hi[active]) / 2
            h, _ = self._conditional_and_density(special.expit(mid), v[active])
            below = h < p[active]
            lo[active] = np.where(below, mid, lo[active])
            hi[active] = np.where(below, hi[active], mid)
            x[active] = (lo[active] + hi[active]) / 2
            active = active[hi[active] - lo[active] > _BISECTION_TOLERANCE]
        return special.expit(x).reshape(probability.shape)

    def _joe_inverse(self, probability: _VineArray, given: _VineArray) -> _VineArray:
        """Invert the unrotated Joe conditional CDF by monotone Newton iteration.

        With A = (1-u)^theta, B = (1-v)^theta and c = (1-B)/B, the conditional
        CDF is (1-A)(1+cA)^(-k), where k = 1 - 1/theta. In s = log(A), the
        equation f(s) = log(1 - e^s) - k log1p(c e^s) - log(p) = 0 has a
        concave, decreasing left side. A Newton step from any point therefore
        lands at or above the root, and iteration from there decreases
        monotonically to it. Each of the first two terms is at most zero, so
        dropping either one gives an upper bound on the root. When A is close
        to one, -s is approximately p (1+c)^k, and a Newton step from that
        approximation gives a third, much closer, upper bound. The iteration
        starts from the smallest bound. Working in s keeps relative precision
        in u near zero, where -s is small, and in 1-u near one, where s is
        large and negative.

        Args:
            probability: Conditional uniform probabilities.
            given: Conditioning uniform probabilities.

        Returns:
            Joe conditional quantiles for the given conditioning margin.
        """
        theta = self.parameter
        k = 1 - 1 / theta
        log_p = np.log(probability).ravel()
        log_c = _log_expm1(-theta * np.log1p(-given)).ravel()

        def newton_step(s: _VineArray, log_p: _VineArray, log_c: _VineArray) -> _VineArray:
            """Return f(s)/f'(s) for the Joe quantile equation.

            Args:
                s: Logarithms of A = (1-u)^theta.
                log_p: Logarithms of the conditional probabilities.
                log_c: Logarithms of c = (1-B)/B.

            Returns:
                Newton correction to subtract from the current log-coordinate s.
            """
            # Share exponentials between f and f': log1p(e^z) and expit(z) are
            # both formed from exp(-|z|). log(1 - e^s) switches from log(-expm1)
            # to log1p(-exp) below -log(2) to keep relative precision (Mächler,
            # 2012, Accurately Computing log(1 - exp(-|a|)), Rmpfr vignette).
            z = s + log_c
            exp_s, expm1_s, tail = np.exp(s), np.expm1(s), np.exp(-np.abs(z))
            log_one_minus = np.where(s > -math.log(2), np.log(-expm1_s), np.log1p(-exp_s))
            residual = log_one_minus - k * (np.maximum(z, 0) + np.log1p(tail)) - log_p
            logistic = np.where(z >= 0, 1, tail) / (1 + tail)
            return residual / (exp_s / expm1_s - k * logistic)

        near_one = -np.exp(np.minimum(log_p + k * np.logaddexp(0, log_c), 0))
        with errstate(divide="ignore", invalid="ignore", over="ignore"):
            refined = near_one - newton_step(near_one, log_p, log_c)
        flat = np.minimum(np.log1p(-probability.ravel()), _log_expm1(-log_p / k) - log_c)
        flat = np.where(np.isfinite(refined) & (refined < 0), np.minimum(flat, refined), flat)
        active = np.arange(flat.size)
        for _ in range(_INVERSION_MAX_ITERATIONS):
            s_active = flat[active]
            step = newton_step(s_active, log_p[active], log_c[active])
            flat[active] = s_active - step
            active = active[np.abs(step) > _NEWTON_TOLERANCE * np.abs(s_active)]
            if active.size == 0:
                break
        return -np.expm1(flat / theta).reshape(probability.shape)

    def _second_parameter(self) -> float:
        """Return the validated second parameter of a two-parameter family.

        Returns:
            Second dependence parameter as a scalar.

        Raises:
            ValueError: If the second parameter is absent.
        """
        if self.parameter2 is None:
            raise ValueError("Pair copula requires a second parameter")
        return self.parameter2

    def _inverse(self, probability: _VineArray, given: _VineArray, *, first: bool) -> _VineArray:
        """Invert the conditional CDF of a margin given the other margin.

        Args:
            probability: Conditional uniform probabilities.
            given: Conditioning uniform probabilities.
            first: Whether the first coordinate is the target.

        Returns:
            Conditional quantiles of the target margin, adjusted for rotation.
        """
        if self._independent:
            return probability
        reflect_target, reflect_given = self._reflections(first)
        p = _open_unit(1 - probability if reflect_target else probability)
        v = _open_unit(1 - given if reflect_given else given)
        theta = self.parameter
        if self.family == "gaussian":
            u = special.ndtr(theta * special.ndtri(v) + math.sqrt((1 - theta) * (1 + theta)) * special.ndtri(p))
        elif self.family == "clayton":
            log_term = _log_expm1(-(theta / (1 + theta)) * np.log(p)) - theta * np.log(v)
            u = np.exp(-np.logaddexp(0, log_term) / theta)
        elif self.family == "students_t":
            dof = self._second_parameter()
            y = _student_t_ppf(v, dof)
            scale = np.hypot(math.sqrt(dof), y) * math.sqrt((1 - theta) * (1 + theta) / (dof + 1))
            u = _student_t_cdf(theta * y + scale * _student_t_ppf(p, dof + 1), dof)
        elif self.family in ("gumbel", "mm1"):
            if self.family == "mm1":
                theta *= self._second_parameter()
            # Solve b * expm1(delta) + (theta-1)*delta = -log(p).
            # Both terms are increasing; either term alone bounds the root.
            # The left side is also convex, so Newton iteration from this
            # upper bound decreases monotonically to the root.
            # Converged points are frozen so later iterations only refine the rest.
            b, target = -np.log(v).ravel(), -np.log(p).ravel()
            delta = np.minimum(np.log1p(target / b), target / (theta - 1))
            active = np.arange(delta.size)
            for _ in range(_INVERSION_MAX_ITERATIONS):
                b_active, delta_active = b[active], delta[active]
                step = (b_active * np.expm1(delta_active) + (theta - 1) * delta_active - target[active]) / (
                    b_active * np.exp(delta_active) + theta - 1
                )
                delta[active] = delta_active - step
                active = active[np.abs(step) > _NEWTON_TOLERANCE * delta_active]
                if active.size == 0:
                    break
            log_a = (np.log(b) + _log_expm1(theta * delta) / theta).reshape(p.shape)
            u = np.exp(-np.exp(log_a))
        elif self.family == "joe":
            u = self._joe_inverse(p, v)
        elif self.family == "frank":
            log_den = np.logaddexp(-theta * v + np.log1p(-p), -theta + np.log(p))
            log_ratio = np.log(p) + math.log(-math.expm1(-theta)) - log_den
            u = np.logaddexp(0, log_ratio) / theta
        elif self.family == "plackett":
            # Quadratic solution of Johnson (1987). The two roots of the
            # quadratic are rationalised differently so that neither branch
            # subtracts nearly equal terms.
            a = p * (1 - p)
            q = 1 - 2 * p
            if theta > 1:
                # Divide the quadratic coefficients by theta**2 before
                # evaluation, keeping every parameter-dependent factor bounded.
                inverse = 1 / theta
                s = v + (1 - v) * inverse
                c = 2 * a * (v + (1 - v) * inverse**2) + inverse * (1 - 2 * a)
                d = math.sqrt(inverse) * np.sqrt(inverse + 4 * a * v * (1 - v) * (1 - inverse) ** 2)
                b = inverse + a * (1 - inverse) ** 2
            else:
                s = 1 - v + theta * v
                c = 2 * a * (v * theta**2 + 1 - v) + theta * (1 - 2 * a)
                d = math.sqrt(theta) * np.sqrt(theta + 4 * a * v * (1 - v) * (1 - theta) ** 2)
                b = theta + a * (theta - 1) ** 2
            u = np.where(q >= 0, 2 * a * s**2 / (c + q * d), (c - q * d) / (2 * b))
        else:
            u = self._solve_conditional(p, v)
        return _open_unit(1 - u if reflect_target else u)


@dataclass(frozen=True)
class VineEdge:
    """An ordered pair copula and its conditioning variables in a regular vine.

    Variable indices are zero-based. The order of the two variables matters
    for rotated pair copulas; the order of the conditioning variables does not.

    The two variables form the conditioned set and the conditioning variables
    the conditioning set of the edge, in the terminology of Bedford and Cooke
    (2002).

    References:
        Bedford, T., & Cooke, R. M. (2002). Vines - a new graphical model for
        dependent random variables. The Annals of Statistics, 30(4), 1031-1068.

    Attributes:
        first: First variable index.
        second: Second variable index.
        pair: Pair copula connecting the variables.
        conditioning: Indices of the conditioning variables, empty in tree one.
    """

    first: int
    second: int
    pair: PairCopula
    conditioning: tuple[int, ...] = ()

    @property
    def _nodes(self) -> tuple[frozenset[int], frozenset[int]]:
        """The complete variable sets of the two nodes in this tree."""
        given = frozenset(self.conditioning)
        return given | {self.first}, given | {self.second}
