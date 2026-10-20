"""Signal generation and synthetic waveform modeling for DA-MUSIC.

Provides modular, mathematically rigorous signal synthesis for array signal processing:
- `SignalBatch`: Unified dataclass for batched measurements, ground truth DoAs, source
  waveforms, noise, covariance matrices, and SNR metadata.
- `BaseSignalGenerator`: Base abstraction for signal generation.
- `NarrowbandGenerator`: Narrowband simulator supporting coherent/uncorrelated sources,
  theoretical covariance calculation, and strict SNR scaling.
- `BroadbandGenerator`: Broadband simulator implementing the 3 Merkofer et al. (TVT23)
  scenarios (multi-carrier, OFDM, carrier-modulated OFDM) and unaliased frequency-domain
  delay modeling.
- `BaseNoiseGenerator`, `AWGNGenerator`, `SpatiallyColoredNoiseGenerator`, `DirectionalNoiseGenerator`:
  Noise generators for AWGN, AR(1) spatial decay, and directional jamming.
"""

from .base import SignalBatch, BaseSignalGenerator
from .noise import (
    BaseNoiseGenerator,
    AWGNGenerator,
    SpatiallyColoredNoiseGenerator,
    DirectionalNoiseGenerator,
)
from .narrowband import NarrowbandGenerator
from .broadband import BroadbandGenerator

__all__ = [
    "SignalBatch",
    "BaseSignalGenerator",
    "NarrowbandGenerator",
    "BroadbandGenerator",
    "BaseNoiseGenerator",
    "AWGNGenerator",
    "SpatiallyColoredNoiseGenerator",
    "DirectionalNoiseGenerator",
]
