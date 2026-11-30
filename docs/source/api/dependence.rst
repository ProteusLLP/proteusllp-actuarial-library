Dependence measures
===================

The :mod:`pal.dependence` module measures dependence between simulated
variables. Copulas set the dependence in a model; these functions report what
the simulated variables actually show: how often several risks are extreme
together, how much tail dependence a model has produced, or how a simulated
dependence structure compares with the copula that was intended (see
:doc:`copulas` for the measures a copula implies).

Every function accepts a :class:`~pal.ProteusVariable` of stochastic scalars,
a list of :class:`~pal.StochasticScalar` objects or a two-dimensional array
with one row per variable. They do not change the variables or their coupling.
Results are NumPy values on the host, and the calculations run on the GPU when
PAL is configured to use one.

Observations must be finite. NaN and infinite observations raise ``ValueError``;
no simulations are removed automatically. If missing data must be excluded,
apply the same mask to every variable so the remaining observations stay paired.
JEP thresholds may be infinite to express boundary probabilities, but may not
be NaN.

Joint exceedance probabilities
------------------------------

The joint exceedance probability (JEP) of variables :math:`X_1, \ldots, X_d`
at thresholds :math:`t_1, \ldots, t_d` is the proportion of simulations in
which every variable exceeds its threshold:

.. math::

    \mathrm{JEP} = P(X_1 > t_1, \ldots, X_d > t_d).

``jep`` takes the variables as one argument, which must hold at least two: a
``ProteusVariable`` of stochastic scalars, a list of ``StochasticScalar``
objects, or a two-dimensional array with one row per variable. It accepts any
number of variables from two upwards, and the result is the probability that
all of them are in the tail together. ``jep_matrix`` gives the same quantity
for every pair.

Give the thresholds directly, or give a tail probability and each variable's
threshold is set at its own quantile, so that 0.01 means the largest 1% of each
variable. The lower tail, :math:`P(X_i \le t_i \text{ for all } i)`, is
available with ``tail="lower"``.

.. code-block:: python

   from pal.copulas import GumbelCopula
   from pal.dependence import jep, jep_matrix

   uniforms = GumbelCopula(theta=2.0, dimension=3).generate()

   jep(uniforms, thresholds=0.99)               # all three above 0.99
   jep(uniforms, thresholds=[0.9, 0.95, 0.99])  # a threshold for each
   jep([uniforms[0], uniforms[1]], thresholds=0.99)  # just the first two
   jep(uniforms, tail_probability=0.01)         # all three in their worst 1%
   jep_matrix(uniforms, tail_probability=0.01)  # every pair

   # Several levels at once: one result per level, along a leading axis
   levels = [0.1, 0.05, 0.01, 0.001]
   jep(uniforms, tail_probability=levels)         # shape (4,)
   jep_matrix(uniforms, tail_probability=levels)  # shape (4, 3, 3)

The matrix function counts every pair together from the exceedance indicators,
in blocks of simulations, so the cost grows with the square of the number of
variables rather than with one pass through the data per pair. A matrix of 50
variables and a million simulations takes a fraction of a second.

A sequence of tail probabilities, or a two-dimensional array of thresholds with
one row per level, evaluates several levels in one call. Only the simulations in
the tail at the loosest level can contribute, and they are gathered once and
narrowed as the levels tighten, so 20 levels of that matrix cost about four
times a single level rather than twenty times. The result is exactly what one
call per level returns.

For uniform margins, such as the output of ``copula.generate()``, the JEP is the
survival function :math:`1 - u_1 - u_2 + C(u_1, u_2)` of the copula for two
variables, so ``1 - 2 * q + copula.cdf([q, q])`` is the value to expect.

Tail dependence
---------------

The upper tail dependence coefficient is the limiting probability that one
variable is extreme given that another is,

.. math::

    \lambda_U = \lim_{q \to 0} P\left(X_j > F_j^{-1}(1 - q) \mid X_i > F_i^{-1}(1 - q)\right),

with the corresponding limit for the lower tail. At a tail probability :math:`q`
the directional estimate is the proportion of simulations in which :math:`X_i`
is in its tail that are also in the tail of :math:`X_j`, the JEP divided by the
marginal exceedance probability. The default ``normalization="symmetric"`` uses
the geometric mean of the two directional estimates. These coincide for equal
marginal tail masses, but can differ with ties. Use ``normalization="conditional"``
for entry :math:`(i,j)` to condition on variable :math:`i`. Both the estimate and
the copula's own coefficient are available for every pair at once:

.. code-block:: python

   from pal.dependence import tail_dependence, tail_dependence_matrix

   tail_dependence(uniforms[0], uniforms[1], tail_probability=0.01)
   tail_dependence_matrix(uniforms, tail_probability=[0.1, 0.01, 0.001])

A single level can mislead. A large tail probability gives a precise estimate
of the dependence at that level, which can be well above the limit, while a very
small one rests on few simulations. A copula without tail dependence, such as
the Gaussian copula, has an estimate that keeps falling as the tail probability
does; a copula with tail dependence levels off at its coefficient. Pass several
tail probabilities and look for the level at which the estimate stops changing.
The standard error of an estimate is about
:math:`\sqrt{\lambda (1 - \lambda) / (n q)}` for :math:`n` simulations.

Blomqvist's beta
----------------

Blomqvist's beta is the correlation of the indicators that two variables are
above their medians. It is estimated from the signs of the deviations from the
median and, like a rank correlation, does not depend on the marginal
distributions:

.. math::

    \hat\beta = \frac{1}{n} \sum_{k=1}^n
        \operatorname{sign}(x_k - m_x)\,\operatorname{sign}(y_k - m_y).

It equals :math:`4\,C(\tfrac12, \tfrac12) - 1` for the copula :math:`C`, is
robust to outliers and cheap to compute for a whole matrix, and describes only
the dependence around the centre of the distribution.

.. code-block:: python

   from pal.dependence import blomqvist_beta, blomqvist_beta_matrix

   blomqvist_beta(uniforms[0], uniforms[1])
   blomqvist_beta_matrix(uniforms)

Empirical copula
----------------

The empirical copula uses a checkerboard extension of the empirical marginal
CDFs. For each observation and margin, let :math:`L_{ki}` and :math:`H_{ki}`
be the fractions of observations strictly below and at or below that value.
Then

.. math::

    C_n(u_1, \ldots, u_d) = \frac{1}{n} \sum_{k=1}^n \prod_{i=1}^d
        \operatorname{clip}\left(\frac{u_i-L_{ki}}{H_{ki}-L_{ki}},0,1\right).

This gives uniform margins, treats tied observations equally, and is invariant
to permutation of the simulations. Constant margins contribute their evaluation
probability, so two constant variables give :math:`C_n(u,v)=uv`.
Comparing it with a copula's :meth:`~pal.copulas.Copula.cdf` shows whether the
copula reproduces the dependence in the data:

.. code-block:: python

   import numpy as np
   from pal.copulas import GumbelCopula
   from pal.dependence import empirical_copula

   copula = GumbelCopula(theta=2.0, dimension=2)
   uniforms = copula.generate()
   points = np.array([[0.1, 0.1], [0.5, 0.5], [0.9, 0.9]])

   empirical_copula(uniforms, points)
   copula.cdf(points)

Ties
----

All of these measures assume that each variable has few tied values. Tied values
are in or out of a tail together, so with many ties, such as the zero losses of
a frequency-severity model, a tail probability can only be approximate: the
tail estimate is then the conditional probability at the threshold actually
reached. A simulation equal to a variable's median counts as neither above
nor below it in Blomqvist's beta, which pulls the estimate towards zero when much
of the distribution sits at the median.

Functions
---------

.. autofunction:: pal.dependence.jep

.. autofunction:: pal.dependence.jep_matrix

.. autofunction:: pal.dependence.tail_dependence

.. autofunction:: pal.dependence.tail_dependence_matrix

.. autofunction:: pal.dependence.blomqvist_beta

.. autofunction:: pal.dependence.blomqvist_beta_matrix

.. autofunction:: pal.dependence.empirical_copula

References
----------

- Blomqvist, N. (1950). On a measure of dependence between two random
  variables. *The Annals of Mathematical Statistics*, 21(4), 593-600.
- Frahm, G., Junker, M., & Schmidt, R. (2005). Estimating the tail-dependence
  coefficient: properties and pitfalls. *Insurance: Mathematics and Economics*,
  37(1), 80-100.
- Joe, H. (2015). *Dependence Modeling with Copulas*. Chapman and Hall.
