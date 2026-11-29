"""Independent distribution and extreme-latent checks for Clayton sampling."""

from decimal import Decimal, localcontext

import numpy as np
import pytest

from pal import config, set_random_seed
from pal._maths import asnumpy, xp
from pal.config import set_sampling_method
from pal.copulas import ClaytonCopula


@pytest.mark.parametrize("method", ["mc", "rqmc"])
@pytest.mark.parametrize("theta", [2.0, 100.0, 1000.0, 1e6, 1e300])
def test_clayton_strong_dependence_has_uniform_margins_and_correct_cdf(theta, method):
    """Check uniform margins and the analytic diagonal CDF, including the limiting regime."""
    original = (config.seed, config.rng, config.sampling_method, config.qmc_dimensions)
    try:
        set_sampling_method(method, dimensions=16)
        set_random_seed(714)
        margins = list(ClaytonCopula(theta, dimension=2).generate(32768))
        samples = np.stack([asnumpy(margin.values) for margin in margins])
        assert np.all(np.isfinite(samples) & (samples > 0) & (samples < 1))
        assert not np.any(samples < 1e-100)
        for q in (0.2, 0.5, 0.8):
            np.testing.assert_allclose(np.mean(samples < q, axis=1), q, atol=0.012, rtol=0)
            expected = q * np.exp(-np.log(2 - np.exp(theta * np.log(q))) / theta)
            assert np.mean(np.all(samples < q, axis=0)) == pytest.approx(expected, abs=0.012)
        derived = margins[0] + margins[1]
        assert margins[0].coupled_variable_group is margins[1].coupled_variable_group
        assert derived.coupled_variable_group is margins[0].coupled_variable_group
    finally:
        config.seed, config.rng, config.sampling_method, config.qmc_dimensions = original


@pytest.mark.parametrize("theta", [2.0, 100.0, 1000.0])
def test_clayton_tiny_latents_against_decimal_reference(theta):
    """Tiny gamma mixing values must not create an artificial zero in a uniform margin."""
    uniforms = np.array([[0.2, 0.5, 0.8], [0.8, 0.2, 0.5]])
    gamma = np.array([1.0, 1e-300, 2.0])
    mixing = np.array([1e-300, 0.2, 0.8])

    class FixedDraws:
        def uniform(self, *, size):
            return xp.asarray(uniforms if isinstance(size, tuple) else mixing)

        def gamma(self, shape, *, size):
            return xp.asarray(gamma)

    copula = ClaytonCopula(theta, dimension=2)
    actual = asnumpy(copula._transform_to_uniform(copula._generate_unnormalised(3, FixedDraws())))
    expected = np.empty_like(uniforms)
    with localcontext() as ctx:
        ctx.prec = 80
        power = Decimal(str(theta))
        for i in range(2):
            for j in range(3):
                e = -Decimal(str(uniforms[i, j])).ln()
                s = Decimal(str(gamma[j])) * Decimal(str(mixing[j])) ** power
                expected[i, j] = float((1 + e / s) ** (-1 / power))
    expected = np.clip(expected, np.finfo(float).tiny, 1 - np.finfo(float).eps / 2)
    np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=0)
