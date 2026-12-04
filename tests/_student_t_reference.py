"""Independent reference for Spearman's rho of the Student's t copula, by quadrature of its CDF."""

from __future__ import annotations

import typing as t

import numpy
import scipy.special

from pal._maths import asnumpy
from pal.copulas._measures import _spearman_from_grid
from pal.copulas._numerics import _bivariate_t_cdf
from tests._reference_cache import stored_float_reference


@stored_float_reference
def student_t_rho_quadrature(rho: float, dof: float) -> float:
    """Spearman's rho of the bivariate Student's t copula by quadrature of its CDF.

    Accurate to about 1e-8 for degrees of freedom above 0.04 and correlations below 0.8 or so.

    Args:
        rho: Correlation parameter.
        dof: Degrees of freedom.
    """
    return _spearman_from_grid(lambda u, v: asnumpy(_cdf_from_uniform(u, v, rho, dof)))


def _cdf_from_uniform(u: t.Any, v: t.Any, rho: float, dof: float) -> t.Any:
    """Evaluate the bivariate Student's t copula at uniform arguments.

    Args:
        u: First margin.
        v: Second margin.
        rho: Correlation parameter.
        dof: Degrees of freedom.
    """
    # Quadrature nodes next to one round to exactly one, where the quantile is infinite.
    upper = 1 - numpy.finfo(float).eps / 2
    x = scipy.special.stdtrit(dof, numpy.minimum(u, upper))
    y = scipy.special.stdtrit(dof, numpy.minimum(v, upper))
    return _bivariate_t_cdf(x, y, rho, dof)
