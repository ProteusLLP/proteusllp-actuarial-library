"""Maximum-likelihood fitting for PAL severity distributions.

This module works with observed CPU arrays. Fitted distributions can subsequently
be used for PAL probability calculations and simulation on supported backends.
"""

from __future__ import annotations

from .excess import empirical_mean_excess as empirical_mean_excess
from .excess import mean_excess as mean_excess
from .fit import fit_distribution as fit_distribution
from .results import FitResult as FitResult
from .results import FitResultWithUncertainty as FitResultWithUncertainty
from .results import OptimizerMethod as OptimizerMethod
from .results import UncertaintyMethod as UncertaintyMethod
