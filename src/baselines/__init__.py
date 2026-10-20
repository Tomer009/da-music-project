"""Classical signal processing and subspace baseline algorithms for DA-MUSIC.

Provides:
- `ClassicalMUSIC`: Model-based narrowband MUSIC with Hermitian eigensolving and
  vectorized spatial pseudo-spectrum calculation.
- `SpatiallySmoothedMUSIC`: Forward and Forward-Backward Spatial Smoothing (FBSS) for
  coherent source resolution with Uniform Linear Arrays.
- `ConventionalBeamformer`: Classical Bartlett spatial delay-and-sum beamformer.
- `MVDRBeamformer`: Capon's Minimum Variance Distortionless Response beamformer.
- `BroadbandMUSIC`: Incoherent subband MUSIC using exact frequency-dependent steering vectors.
- `extract_spectrum_peaks`: Fast local maxima peak extraction with sub-bin refinement.
"""

from .classical_music import ClassicalMUSIC
from .spatial_smoothing import SpatiallySmoothedMUSIC
from .beamformer import ConventionalBeamformer, MVDRBeamformer, extract_spectrum_peaks
from .broadband_music import BroadbandMUSIC

__all__ = [
    "ClassicalMUSIC",
    "SpatiallySmoothedMUSIC",
    "ConventionalBeamformer",
    "MVDRBeamformer",
    "BroadbandMUSIC",
    "extract_spectrum_peaks",
]
