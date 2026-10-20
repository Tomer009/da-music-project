"""Array geometry and spatial physics module for DA-MUSIC.

Provides modular, mathematically rigorous array definitions with PyTorch tensor broadcasting,
differentiable autograd, and device migration:
- `BaseArray`: Abstract base array class.
- `UniformLinearArray`: ULA with broadside/azimuth domains and configurable spacing.
- `PlanarArray`: Arbitrary 2D/3D planar sensor arrays.
- `UniformCircularArray`: UCA with closed-form azimuth/elevation response.
- `GERESArray`: 25-station canonical German Regional Seismic Array with slowness modeling.
"""

from .base import BaseArray
from .ula import UniformLinearArray
from .planar import PlanarArray, UniformCircularArray
from .geres import GERESArray, GERES_CANONICAL_STATIONS

__all__ = [
    "BaseArray",
    "UniformLinearArray",
    "PlanarArray",
    "UniformCircularArray",
    "GERESArray",
    "GERES_CANONICAL_STATIONS",
]
