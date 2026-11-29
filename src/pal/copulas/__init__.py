"""Copula Module.

This module contains classes for representing and generating samples from various
copulas. It includes both elliptical (Gaussian and Student's T) and Archimedean
copulas.
"""

from __future__ import annotations

from .archimedean import ArchimedeanCopula as ArchimedeanCopula
from .archimedean import ClaytonCopula as ClaytonCopula
from .archimedean import FrankCopula as FrankCopula
from .archimedean import GumbelCopula as GumbelCopula
from .archimedean import JoeCopula as JoeCopula
from .archimedean import levy_stable as levy_stable
from .base import Copula as Copula
from .base import apply_copula as apply_copula
from .elliptical import EllipticalCopula as EllipticalCopula
from .elliptical import GaussianCopula as GaussianCopula
from .elliptical import StudentsTCopula as StudentsTCopula
from .extreme_value import ExtremalTCopula as ExtremalTCopula
from .extreme_value import GalambosCopula as GalambosCopula
from .extreme_value import HuslerReissCopula as HuslerReissCopula
from .fra1 import FRA1Copula as FRA1Copula
from .other import MM1Copula as MM1Copula
from .other import PlackettCopula as PlackettCopula
from .pair import PairCopula as PairCopula
from .pair import VineEdge as VineEdge
from .vine import VineCopula as VineCopula
