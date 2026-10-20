"""Peak finding algorithms and neural peak estimators for DA-MUSIC."""

from .mlp_peak_finder import MLPPeakFinder
from .classical_peaks import ClassicalPeakFinder

__all__ = [
    "MLPPeakFinder",
    "ClassicalPeakFinder",
]
