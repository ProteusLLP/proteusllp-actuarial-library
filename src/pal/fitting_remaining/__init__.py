"""Maximum-likelihood estimation for non-severity PAL distribution families.

Fitting operates on CPU observation arrays and never consumes PAL random state.
Specialized estimators retain the parameter identifiability requirements of
the underlying probability families.
"""

from __future__ import annotations

from .excess import mean_excess_remaining as mean_excess_remaining
from .fit import fit_remaining as fit_remaining
