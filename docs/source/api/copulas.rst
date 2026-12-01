Copulas
=======

The copulas module provides copula models for dependence between stochastic variables. Each concrete copula has its own reference page.

Elliptical copulas
-----------------

Gaussian and Student's t copulas require positive-definite correlation
matrices. By default, PAL repairs invalid matrices with Higham's nearest
correlation algorithm and emits a ``UserWarning`` when an adjustment is
necessary. Valid matrices are used unchanged, without a warning. Inspect
``adjusted_correlation_matrix`` to see the coefficients used in simulation;
``was_repaired`` records whether repair was necessary.

Pass ``repair="none"`` to reject invalid matrices, or ``weights`` (a positive
vector of row/column weights) and ``pattern`` (fixed index pairs) to control
the Higham repair. The ``matrix_type="chol"`` constructor also exposes the
implied correlation matrix.

.. autosummary::
   :toctree: copulas
   :nosignatures:

   pal.copulas.GaussianCopula
   pal.copulas.StudentsTCopula

Archimedean copulas
-------------------

.. autosummary::
   :toctree: copulas
   :nosignatures:

   pal.copulas.ClaytonCopula
   pal.copulas.GumbelCopula
   pal.copulas.FrankCopula
   pal.copulas.JoeCopula

Extreme-value and other copulas
-------------------------------

.. autosummary::
   :toctree: copulas
   :nosignatures:

   pal.copulas.GalambosCopula
   pal.copulas.HuslerReissCopula
   pal.copulas.ExtremalTCopula
   pal.copulas.MM1Copula
   pal.copulas.PlackettCopula

Dependence measures
-------------------

Every copula in this module except the vine copula reports the dependence it
implies between any two of its variables. The measures depend only on the
copula, not on the marginal distributions, so they describe a model before
anything is simulated and can be compared with the same measures estimated
from simulated or historical data (see :doc:`dependence`).

For a pair of variables with copula :math:`C`:

.. math::

    \tau &= 4\,\mathrm{E}[C(U, V)] - 1 \\
    \rho_S &= 12 \int_0^1\!\!\int_0^1 C(u, v)\,du\,dv - 3 \\
    \beta &= 4\,C(\tfrac12, \tfrac12) - 1 \\
    \lambda_L &= \lim_{q \to 0} \frac{C(q, q)}{q}
    \qquad
    \lambda_U = \lim_{q \to 1} \frac{1 - 2q + C(q, q)}{1 - q}

Kendall's :math:`\tau` and Spearman's :math:`\rho_S` are rank correlations,
Blomqvist's :math:`\beta` measures dependence around the median, and
:math:`\lambda_L` and :math:`\lambda_U` are the lower and upper tail dependence
coefficients: the probability that one variable is extreme given that the
other is. A copula can have strong rank correlation and no tail dependence,
as the Gaussian copula does, so the tail coefficients are worth reading
alongside :math:`\tau`.

Each measure is a method of the copula taking the indices of the two variables
(the first two by default), and a ``_matrix`` method evaluates every pair:

.. code-block:: python

   from pal.copulas import ClaytonCopula, GaussianCopula

   clayton = ClaytonCopula(theta=2.0, dimension=3)
   clayton.kendall_tau()               # theta / (theta + 2) = 0.5
   clayton.lower_tail_dependence()     # 2 ** (-1 / theta) = 0.707
   clayton.upper_tail_dependence()     # 0.0

   gaussian = GaussianCopula([[1.0, 0.6, 0.2], [0.6, 1.0, 0.4], [0.2, 0.4, 1.0]])
   gaussian.spearman_rho(0, 2)         # one pair
   gaussian.kendall_tau_matrix()       # every pair

The methods are :meth:`~pal.copulas.Copula.kendall_tau`,
:meth:`~pal.copulas.Copula.spearman_rho`,
:meth:`~pal.copulas.Copula.blomqvist_beta`,
:meth:`~pal.copulas.Copula.lower_tail_dependence` and
:meth:`~pal.copulas.Copula.upper_tail_dependence`, with the matrix forms
:meth:`~pal.copulas.Copula.kendall_tau_matrix`,
:meth:`~pal.copulas.Copula.spearman_rho_matrix`,
:meth:`~pal.copulas.Copula.blomqvist_beta_matrix`,
:meth:`~pal.copulas.Copula.lower_tail_dependence_matrix` and
:meth:`~pal.copulas.Copula.upper_tail_dependence_matrix`. Kendall's tau,
Blomqvist's beta and the tail coefficients have closed forms or one-dimensional
integrals. Spearman's rho has a closed form for the Gaussian, Frank and
Plackett copulas, a series for the Student's t copula, and is otherwise
evaluated by numerical integration, which is accurate to better than
:math:`10^{-9}` unless the rank correlation is above 0.99.

The pairs of a Gaussian or Student's t copula use the entries of its correlation
matrix, those of a Hüsler-Reiss or extremal-t copula use the entries of its
matrix, and those of an MM1 copula use its pairwise ``delta_matrix``. For the
Archimedean and Galambos copulas every pair has the same dependence, so the
methods do not need a dimension. The matrix methods do.

Kendall's tau and Blomqvist's beta of the Gaussian and Student's t copulas are
:math:`\tfrac{2}{\pi}\arcsin\rho` for every degrees of freedom, and the lower
and upper tail dependence of the Student's t copula are equal. Spearman's rho
of the Gaussian copula is :math:`\tfrac{6}{\pi}\arcsin\tfrac{\rho}{2}`. For the
Student's t copula it depends on the degrees of freedom :math:`\nu`:

.. math::

    \rho_S = \frac{6}{\pi}\, E[\arcsin(\rho T)]
        = \frac{6}{\pi} \sum_{n=0}^{\infty}
          \frac{\binom{2n}{n}}{4^n (2n + 1)}\, E[T^{2n+1}]\, \rho^{2n+1},

where :math:`T^2 = A_1 A_2` and :math:`A_i = G_i / (G_i + G_0)` for independent
Gamma(:math:`\nu/2`) variables :math:`G_0, G_1, G_2`. The coefficients depend only
on :math:`\nu`, so they are computed once and then every correlation costs a
dot product. As :math:`\nu \to \infty`, :math:`T \to \tfrac12` and the series is the
Gaussian formula.

The series converges like :math:`\rho^{2n}`, which is slow for correlations near one.
There an exact expansion in :math:`w = 1 - \rho^2` is used instead. It rests on a
simpler description of :math:`T`: with :math:`a = \nu/2` and independent
:math:`B \sim \mathrm{Beta}(a, a)` and :math:`S \sim \mathrm{Beta}(2a, a)`,

.. math::

    T^2 = \frac{B (1 - S)}{1 - S B}, \qquad
    \frac{1}{T^2} - 1 = Q = \frac{V}{C}, \quad V = \frac{1 - B}{B}, \quad C = 1 - S,

so :math:`Q` is a ratio of two independent variables. Because
:math:`d\rho_S/d\rho = \tfrac{6}{\pi} E[(Q + w)^{-1/2}]`, averaging over :math:`V` gives a
Gauss hypergeometric function, and averaging that over :math:`C` term by term gives

.. math::

    \frac{d\rho_S}{d\rho} = \frac{6}{\pi}\Big[ A \sum_k a_k \mu_k\, w^k
        + B'\, w^{a - 1/2} \sum_k b_k \nu_k\, w^k \Big],

with Gamma-function ratios :math:`A, B'`, Pochhammer ratios :math:`a_k, b_k` and moments
:math:`\mu_k, \nu_k` of a Beta distribution. Integrating from :math:`\rho` to 1, where
:math:`\rho_S = 1`, gives :math:`1 - \rho_S` as two power series in :math:`w`, one in integer
powers and one starting at :math:`w^{a + 1/2}`. The series converge geometrically in
:math:`w`, so a correlation of 0.99 needs about ten terms, and the result is exact for
every correlation however close to one. The non-integer power also shows that for
:math:`\nu > 1` the shortfall :math:`1 - \rho_S` is proportional to :math:`1 - \rho` near one,
with a correction of order :math:`(1 - \rho)^{(\nu + 1)/2}`.

The expansion is used for :math:`|\rho| > 0.8` and :math:`\nu \le 100`, and the power series
for smaller correlations and for more degrees of freedom, where its terms decay fast. At an
odd number of degrees of freedom the two parts of the expansion each diverge and combine
into a logarithm, so within 0.02 of an odd integer the value is interpolated in
:math:`\nu` from eight nearby accurate evaluations. The two methods agree to better than
:math:`10^{-12}`, and both agree with the numerical integration of the copula wherever that
integration is accurate.

For few degrees of freedom the shared Gamma variable :math:`G_0` is, in logarithmic
scale, almost always far from the other two, so :math:`T` is one if :math:`G_0` is the
smallest of the three, with probability :math:`\tfrac13`, and zero otherwise. Spearman's rho
therefore tends to Kendall's tau, :math:`\rho_S \to \tfrac{2}{\pi}\arcsin\rho`, as :math:`\nu \to 0`.
The first correction comes from configurations where :math:`G_0` is comparable with one other
variable, and is

.. math::

    \rho_S = \frac{2}{\pi}\arcsin\rho + \frac{\nu}{\pi} J(\rho) + O(\nu^2), \qquad
    J(\rho) = \int_0^1 \frac{\arcsin(\rho\sqrt{a}) - \arcsin(\rho)\, 1_{a > 1/2}}{a (1 - a)}\, da,

which is zero at :math:`\rho = 1`, as it must be. Further terms are not needed, because for
:math:`\nu < 0.2` the moments :math:`E[T^{2n+1}]` are computed exactly rather than by a
truncated series in :math:`\nu`. With :math:`Q = V/C` as above,

.. math::

    E[Q^s] = \frac{\Gamma(a + s)\,\Gamma(a - s)^2\,\Gamma(3a)}{\Gamma(a)^3\,\Gamma(3a - s)},

and writing :math:`(1 + Q)^{-q}`, with :math:`q = n + \tfrac12`, as a Mellin-Barnes integral gives the
moment as an integral along a vertical line. Moving the line past the pole at :math:`s = -a`
leaves that pole's residue, in closed form and tending to :math:`\tfrac13`, plus an integral of order
:math:`a^2` that decays like :math:`e^{-2\pi |t|}` and is evaluated by the trapezoid rule with a few hundred
nodes for all :math:`n` at once. It agrees with the grid computation of the moments to
:math:`10^{-14}`, and a few thousand moments take about a tenth of a second at any
:math:`\nu`, where the grid would need more than a million points. No numerical integration
of the copula is used for any degrees of freedom.

For :math:`\nu \le 10^{-15}` the analytical zero-degree limit is used directly
for Spearman's rho, its derivative, the positive moments and its inversion.
The forward approximation has a uniform absolute error bound

.. math::

    \left|\rho_S(\rho,\nu) - \frac{2}{\pi}\arcsin\rho\right|
        \le \frac{12G}{\pi}\nu < 3.5\nu,

where :math:`G` is Catalan's constant. This follows by bounding the density
of each log Gamma ratio by :math:`\nu/4` and bounding the difference
between the arcsine integrand and its indicator limit by the sum of
:math:`\arctan(e^{-|l|/2})` over the two log ratios. The integral of
this envelope on the positive half-line is :math:`2G`. Thus the approximation
error is below :math:`3.5 \times 10^{-15}` throughout the correlation
range at the switch, independently of floating-point evaluation error.
This avoids ill-conditioned Gamma ratios well before the shape becomes
subnormal. Inversion uses :math:`\sin(\pi\rho_S/2)` within the existing
supported parameter range.

The matrix constructor and :meth:`~pal.copulas.StudentsTCopula.spearman_rho_matrix`
evaluate and invert every pair together, so a 500 by 500 matrix of
124,750 pairs converts in about a second, however strongly its variables are
dependent. Repairing a matrix that is not positive semidefinite then dominates the
time. A Spearman's rho within :math:`10^{-11}` of one is perfect rank correlation for all
practical purposes, and is converted to a correlation of exactly one, the limit of the
correlation. For :math:`\nu` below one, a value closer to one than the correlation can
reach, yet not that close, is reported as not attainable. All extreme-value copulas have :math:`\lambda_L = 0`, and Blomqvist's beta is
:math:`2^{\lambda_U} - 1`.

Choosing parameters from dependence measures
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Dependence is more often known as a rank correlation or a tail dependence
coefficient than as a copula parameter. The constructors below find the
parameter that produces a given value of the measure. Their results satisfy
``Copula.from_kendall_tau(tau).kendall_tau() == tau`` to within the accuracy of
the numerical root finding, about :math:`10^{-9}`.

For the single-parameter copulas (Clayton, Gumbel, Frank, Joe, Galambos and
Plackett) the constructors take one value, which applies to every pair of
variables:

.. code-block:: python

   from pal.copulas import ClaytonCopula, GumbelCopula

   ClaytonCopula.from_kendall_tau(0.5, dimension=3)    # theta = 2
   GumbelCopula.from_tail_dependence(0.5)              # theta = 1.71
   GumbelCopula.from_spearman_rho(0.6)
   GumbelCopula.from_blomqvist_beta(0.4)

These are ``from_kendall_tau``, ``from_spearman_rho``, ``from_blomqvist_beta``
and ``from_tail_dependence``. The tail dependence constructor applies to the
lower tail for the Clayton copula and the upper tail for the Gumbel, Joe and
Galambos copulas, and the Frank and Plackett copulas have none. Only the Frank
and Plackett copulas can have negative dependence among these; for the others,
reverse the sign of the association with a rotated :class:`~pal.copulas.PairCopula`.
Rank correlations very close to one are not supported, because the integrals
that define some of the measures become unreliable: the limit is about 0.99 for
the Gumbel, Joe, Galambos and Plackett copulas, and :math:`\tau \approx 0.994`
for the Frank copula, whose parameter is capped at 700.

For the Gaussian, Student's t, Hüsler-Reiss and extremal-t copulas the
constructors take a symmetric matrix and convert each entry:

.. code-block:: python

   import numpy as np
   from pal.copulas import GaussianCopula, StudentsTCopula

   tau = np.array([[1.0, 0.4, 0.2], [0.4, 1.0, 0.3], [0.2, 0.3, 1.0]])

   # Each correlation is sin(pi * tau / 2)
   gaussian = GaussianCopula.from_kendall_tau_matrix(tau)
   student = StudentsTCopula.from_kendall_tau_matrix(tau, dof=5)

   # Spearman's rho of a Student's t copula depends on dof, so it is inverted numerically
   rho = np.array([[1.0, 0.5, 0.3], [0.5, 1.0, 0.4], [0.3, 0.4, 1.0]])
   student = StudentsTCopula.from_spearman_rho_matrix(rho, dof=5)

Converting rank correlations estimated pair by pair does not always give a
positive semidefinite correlation matrix, so these constructors accept the
``repair``, ``weights`` and ``pattern`` options of the copulas themselves
(see :doc:`correlation`). The constructors are
:meth:`~pal.copulas.GaussianCopula.from_kendall_tau_matrix` and
:meth:`~pal.copulas.GaussianCopula.from_spearman_rho_matrix` for the Gaussian
copula, :meth:`~pal.copulas.StudentsTCopula.from_kendall_tau_matrix`,
:meth:`~pal.copulas.StudentsTCopula.from_spearman_rho_matrix` and
:meth:`~pal.copulas.StudentsTCopula.from_tail_dependence_matrix` for the
Student's t copula, which also needs its degrees of freedom, and
:meth:`~pal.copulas.HuslerReissCopula.from_kendall_tau_matrix` and
:meth:`~pal.copulas.ExtremalTCopula.from_kendall_tau_matrix` for the
extreme-value copulas, in addition to their existing
``from_tail_dependence_matrix``. Demarta and McNeil (2005) recommend Kendall's
tau for the Student's t copula, which does not depend on the degrees of freedom;
Spearman's rho of that copula does, so its inversion needs them.

The CDF
~~~~~~~

:meth:`~pal.copulas.Copula.cdf` evaluates the copula,
:math:`C(u_1, \ldots, u_d) = P(U_1 \le u_1, \ldots, U_d \le u_d)`, at one or
many points. The last axis of its argument has one entry per dimension:

.. code-block:: python

   import numpy as np
   from pal.copulas import ClaytonCopula

   copula = ClaytonCopula(theta=2.0, dimension=2)
   copula.cdf([0.99, 0.99])                      # both variables below their 99th percentiles
   copula.cdf(np.array([[0.5, 0.5], [0.9, 0.9]]))  # two points

   # Joint probability that both variables exceed their 99th percentiles
   1 - 2 * 0.99 + copula.cdf([0.99, 0.99])

The CDF is available for the Gaussian, Student's t, Clayton, Gumbel, Frank,
Joe, MM1, Plackett, Galambos, Hüsler-Reiss and extremal-t copulas in any
dimension the copula supports. The Galambos CDF uses a one-dimensional
spectral integral with independent unit-mean Weibull weights. Its
computational cost grows linearly with dimension for a fixed quadrature
order, and its batched integrands use the active CPU or GPU array backend.
The Hüsler-Reiss and extremal-t CDFs use a sum of conditional multivariate
normal or t probabilities, respectively, each of dimension one less than
the copula. The multivariate integrations use SciPy on the CPU, as do
those of the Gaussian and Student's t copulas in more than two dimensions.
Their accuracy and cost depend on dimension and dependence, and a fixed
absolute error cannot be guaranteed. Bivariate formulas remain available.
A vine copula has no closed-form CDF and does not provide one.

Together with the measures above, :meth:`~pal.copulas.PairCopula.cdf`,
:meth:`~pal.copulas.PairCopula.kendall_tau` and the other measure methods of a
:class:`~pal.copulas.PairCopula` apply to the edges of a vine, including their
rotations, and :meth:`~pal.copulas.PairCopula.from_kendall_tau` creates an edge
with a given rank correlation. Negative Kendall's tau is obtained by rotating
a family with positive dependence by 90 or 270 degrees:

.. code-block:: python

   from pal.copulas import PairCopula

   edge = PairCopula.from_kendall_tau("gumbel", -0.4, rotation=90)
   edge.kendall_tau()    # -0.4

References for dependence measures:

- Demarta, S., & McNeil, A. J. (2005). The t copula and related copulas.
  *International Statistical Review*, 73(1), 111-129.
- Genest, C., & MacKay, J. (1986). The joy of copulas: bivariate distributions
  with uniform marginals. *The American Statistician*, 40(4), 280-283.
- Joe, H. (2015). *Dependence Modeling with Copulas*. Chapman and Hall.
- Nelsen, R. B. (2006). *An Introduction to Copulas*, 2nd ed. Springer.

Vine copulas
------------

A vine copula represents a multivariate dependence structure as a sequence of
bivariate copulas. Each edge can use a different family, dependence parameter
and rotation. Higher trees describe dependence conditional on other risks.
This allows different upper- and lower-tail dependence structures across a
portfolio without requiring all risks to follow the same copula family.

PAL supports regular vines (R-vines), including canonical (C-vine) and
drawable (D-vine) structures, under the simplifying assumption that conditional copula parameters do not vary with
the conditioning variables. The first tree contains d-1 edges, the second
contains d-2, and so on. An independent pair can be used to truncate the vine.
For C-vines, the first margin is the root of the first tree. For D-vines,
the first tree is the chain of adjacent margins.

For example, in a three-risk C-vine, the first risk is a common driver;
the second tree describes the remaining dependence of the other two risks
conditional on that common driver. The following model uses upper-tail
dependence for the first pair, Gaussian dependence for the second pair,
and conditional lower-tail dependence between the other two risks.

.. code-block:: python

   from pal.copulas import PairCopula, VineCopula

   vine = VineCopula(
       [
           [PairCopula.Gumbel(2.0), PairCopula.Gaussian(0.4)],
           [PairCopula.Clayton(1.5)],
       ],
       structure="c",
   )
   uniforms = vine.generate()

The result is a coupled ProteusVariable of uniform margins, in variable
order. As with other PAL copulas, use ``vine.apply(variables)`` to reorder
existing independent marginal simulations while preserving their values.
Both Monte Carlo and randomised quasi-Monte Carlo sampling are supported.
All PAL copula families have a bivariate representation for use in vines.
The named constructors take the dependence parameters of the corresponding
copula family:

.. code-block:: python

   from pal.copulas import PairCopula

   independent = PairCopula.Independence()
   gaussian = PairCopula.Gaussian(0.4)
   student_t = PairCopula.StudentsT(0.4, dof=5)
   clayton = PairCopula.Clayton(1.5)
   gumbel = PairCopula.Gumbel(1.2)
   frank = PairCopula.Frank(3)
   joe = PairCopula.Joe(2)
   galambos = PairCopula.Galambos(1.5)
   plackett = PairCopula.Plackett(2)
   husler_reiss = PairCopula.HuslerReiss(0.75)
   extremal_t = PairCopula.ExtremalT(0.4, nu=3)
   mm1 = PairCopula.MM1(theta=1.2, delta=1.5)

The bivariate MM1 copula is equivalent to a Gumbel copula with the product
of its two parameters. Student's t and extremal-t pair copulas require
both a correlation and a positive degrees-of-freedom parameter.
The Hüsler-Reiss parameter follows ``HuslerReissCopula``: smaller values
give stronger dependence, with upper tail dependence coefficient
:math:`2(1 - \Phi(\lambda))`. Hüsler and Reiss (1989) parameterise the
same family by the reciprocal of :math:`\lambda`.

For each non-independent family, the rotation may be 0, 90, 180 or 270
degrees. For programmatic model construction, the string-based constructor
is also available. Its optional second parameter is named
``parameter2``; it is used for the degrees of freedom or the MM1 delta.

.. code-block:: python

   from pal.copulas import PairCopula

   assert PairCopula.Gumbel(1.2, rotation=180) == PairCopula("gumbel", 1.2, rotation=180)
   assert PairCopula.StudentsT(0.4, 5) == PairCopula("students_t", 0.4, parameter2=5)

Gaussian, Student's t, Clayton, Frank and Plackett use analytical conditional
quantile transformations. Gumbel, MM1 and Joe have no closed form, but each
reduces to a one-dimensional equation with a convex or concave left side.
That equation is solved by Newton iteration from an upper bound, which
converges monotonically to full double precision. Galambos, Hüsler-Reiss
and extremal-t solve for the conditional quantile by Newton iteration,
safeguarded by bisection. All of these run on the active CPU or GPU array
backend and are slower to simulate than the analytical families, particularly the
extremal-t family, whose conditional distribution requires several Student's t
distribution function evaluations.

Regular vines
~~~~~~~~~~~~~

A regular vine allows branching between groups of risks instead of requiring
a single root or a chain. Specify each edge by the two variable indices,
the pair copula and, for higher trees, the conditioning variables.
Indices are zero-based and results are returned in index order.

For example, the first tree below connects two groups of three risks around
risks 0 and 3. The second tree describes their remaining pairwise dependence
conditional on the shared risk. The higher trees are omitted.

.. code-block:: python

   from pal.copulas import PairCopula, VineCopula, VineEdge

   vine = VineCopula.from_edges(
       [
           [
               VineEdge(0, 1, PairCopula.Gumbel(1.5)),
               VineEdge(0, 2, PairCopula.Galambos(2)),
               VineEdge(0, 3, PairCopula.Gaussian(0.4)),
               VineEdge(3, 4, PairCopula.StudentsT(0.5, dof=4)),
               VineEdge(3, 5, PairCopula.Clayton(1.5, rotation=180)),
           ],
           [
               VineEdge(1, 2, PairCopula.Gaussian(0.2), (0,)),
               VineEdge(2, 3, PairCopula.Gaussian(0.1), (0,)),
               VineEdge(0, 4, PairCopula.Independence(), (3,)),
               VineEdge(4, 5, PairCopula.Gaussian(0.3), (3,)),
           ],
       ]
   )
   uniforms = vine.generate()
   assert vine.dimension == 6
   assert vine.truncation_level == 2

Each tree must be connected and acyclic. Two nodes in a higher tree may
only be connected if the corresponding edges of the preceding tree share
a node (the proximity condition). The constructor validates these
requirements and determines a valid simulation order automatically.
The order of edges within a tree is immaterial, but the order of the
two variable indices in an individual edge matters for asymmetric rotations.

The compact C-vine and D-vine syntax also supports truncation by omitting
higher rows. Both forms use the same regular-vine simulation algorithm.

References for vine copulas:

- Aas, K., Czado, C., Frigessi, A., & Bakken, H. (2009). Pair-copula
  constructions of multiple dependence. *Insurance: Mathematics and
  Economics*, 44(2), 182-198.
- Bedford, T., & Cooke, R. M. (2001). Probability density decomposition for
  conditionally dependent random variables modeled by vines. *Annals of
  Mathematics and Artificial Intelligence*, 32, 245-268.
- Bedford, T., & Cooke, R. M. (2002). Vines - a new graphical model for
  dependent random variables. *The Annals of Statistics*, 30(4), 1031-1068.
- Czado, C. (2019). *Analyzing Dependent Data with Vine Copulas: A Practical
  Guide With R*. Lecture Notes in Statistics 222. Springer.
- Dissmann, J., Brechmann, E. C., Czado, C., & Kurowicka, D. (2013).
  Selecting and estimating regular vine copulae and application to financial
  returns. *Computational Statistics & Data Analysis*, 59, 52-69.
- Hüsler, J., & Reiss, R. D. (1989). Maxima of normal random vectors: between
  independence and complete dependence. *Statistics & Probability Letters*,
  7(4), 283-286.
- Joe, H. (2015). *Dependence Modeling with Copulas*. Chapman and Hall.

.. autosummary::
   :toctree: copulas
   :nosignatures:

   pal.copulas.PairCopula
   pal.copulas.VineEdge
   pal.copulas.VineCopula

Supporting API
--------------

.. autosummary::
   :nosignatures:

   pal.copulas.Copula
   pal.copulas.EllipticalCopula
   pal.copulas.ArchimedeanCopula

Usage example
-------------

.. code-block:: python

   from pal import copulas, distributions

   var1 = distributions.Gamma(alpha=2.5, theta=2).generate()
   var2 = distributions.LogNormal(mu=1, sigma=0.5).generate()

   copulas.GumbelCopula(theta=1.2).apply([var1, var2])
