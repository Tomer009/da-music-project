"""Modern neural architectures and components for Deep Augmented MUSIC (DA-MUSIC)."""

from .covariance import (
    BaseCovarianceEstimator,
    SampleCovarianceEstimator,
    GRUCovarianceEstimator,
    SpatioTemporalAttentionCovariance,
)
from .subspace import StableEVD, SubspaceOutput
from .peak_finders import MLPPeakFinder, ClassicalPeakFinder
from .da_music import DeepAugmentedMUSIC, DAMusicOutput

__all__ = [
    # Covariance
    "BaseCovarianceEstimator",
    "SampleCovarianceEstimator",
    "GRUCovarianceEstimator",
    "SpatioTemporalAttentionCovariance",
    # Subspace
    "StableEVD",
    "SubspaceOutput",
    # Peak finders
    "MLPPeakFinder",
    "ClassicalPeakFinder",
    # Unified Model
    "DeepAugmentedMUSIC",
    "DAMusicOutput",
]
