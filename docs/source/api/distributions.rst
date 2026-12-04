Distributions
=============

The distributions module provides statistical distributions for generating stochastic variables. Each concrete distribution has its own reference page.

Population moments
------------------

Numeric univariate distributions expose ``mean()``, ``variance()``,
``sd()``, ``skewness()`` and ``kurtosis()``. Kurtosis is the
Pearson fourth standardized moment (normal = 3), rather than excess
kurtosis. With stochastic parameters these are scenario-wise conditional
moments, returned as coupled stochastic scalars. Weighted distributions
include between-component variation unless a component is selected per scenario.

Nonexistent positive means and divergent variances with finite means are
infinite; undefined means, variances without finite means and undefined
standardized moments are NaN. A constant distribution has zero variance
and undefined skewness and kurtosis. String/date categories and date
uniform distributions do not have this numeric moment API. The moment
calculation uses vectorized NumPy/SciPy on the CPU and transfers stochastic
results back to the active backend; MBBEFD higher moments use deterministic
quadrature, including the total-loss atom.

Discrete distributions
----------------------

.. autosummary::
   :toctree: distributions
   :nosignatures:

   pal.distributions.Poisson
   pal.distributions.NegBinomial
   pal.distributions.Binomial
   pal.distributions.HyperGeometric
   pal.distributions.Bernoulli
   pal.distributions.Empirical

   pal.distributions.Categorical

Continuous distributions
------------------------

.. autosummary::
   :toctree: distributions
   :nosignatures:

   pal.distributions.GPD
   pal.distributions.Burr
   pal.distributions.GeneralizedBetaPrime
   pal.distributions.Beta
   pal.distributions.MBBEFD
   pal.distributions.Normal
   pal.distributions.Logistic
   pal.distributions.LogNormal
   pal.distributions.Gamma
   pal.distributions.TransformedGamma
   pal.distributions.InverseTransformedGamma
   pal.distributions.NonCentralChiSquared
   pal.distributions.InverseGamma
   pal.distributions.Pareto
   pal.distributions.Paralogistic
   pal.distributions.InverseBurr
   pal.distributions.InverseParalogistic
   pal.distributions.Weibull
   pal.distributions.InverseWeibull
   pal.distributions.GEV
   pal.distributions.Gumbel
   pal.distributions.StudentsT
   pal.distributions.InverseGaussian
   pal.distributions.GeneralizedInverseGaussian
   pal.distributions.Exponential
   pal.distributions.HyperExponential
   pal.distributions.Uniform
   pal.distributions.InverseExponential

``Frechet`` is an alias of ``InverseWeibull`` with identical parameters.
``Gumbel(scale, loc=0)`` is the maximum-type Gumbel distribution, equivalent
to ``GEV(shape=0, scale=scale, loc=loc)``. Its fit estimates only scale and
location, so its AIC/AICc and parameter uncertainty use two free parameters.
As with GEV, a positive reporting threshold enables left-truncated fitting.

Multivariate distributions
--------------------------

Multivariate samples are returned as a :class:`pal.variables.ProteusVariable`
with one named :class:`pal.variables.StochasticScalar` per component.

Multivariate normal and Student's t models automatically repair invalid
correlations using Higham's algorithm, raising a ``UserWarning`` when repair
is necessary. The marginal variances or scale-matrix diagonal are preserved.
The ``adjusted_correlation_matrix`` property gives the correlations used;
``adjusted_covariance_matrix`` (normal) and ``adjusted_scale_matrix``
(Student's t) give the full adjusted matrices. Valid matrices are unchanged.
Pass ``repair="none"`` to require a valid input, or use Higham's positive
vector ``weights`` and fixed-entry ``pattern`` parameters.

.. autosummary::
   :toctree: distributions
   :nosignatures:

   pal.distributions.MultivariateNormal
   pal.distributions.MultivariateStudentsT
   pal.distributions.Multinomial
   pal.distributions.Dirichlet
   pal.distributions.InvertedDirichlet
   pal.distributions.GeneralizedDirichlet
   pal.distributions.InvertedGeneralizedDirichlet
   pal.distributions.Wishart
   pal.distributions.InverseWishart

Supporting API
--------------

.. autosummary::
   :nosignatures:

   pal.distributions.DistributionBase
   pal.distributions.DiscreteDistributionBase
   pal.distributions.MultivariateDistributionBase
   pal.distributions.MatrixDistributionBase
   pal.distributions.DistributionGeneratorBase
   pal.distributions.DiscreteDistributionGenerator
   pal.distributions.ContinuousDistributionGenerator

All distributions follow the same general API pattern and support the active PAL backend where implemented.
