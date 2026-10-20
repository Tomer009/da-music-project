"""Base array abstraction for DA-MUSIC.

Provides the foundational `BaseArray` class for spatial sensor geometries in PyTorch,
supporting tensor broadcasting, autograd differentiability, device placement,
and unified delay and steering vector computations.
"""

from abc import ABC, abstractmethod
from typing import Optional, Union, Tuple
import math
import torch
import torch.nn as nn


class BaseArray(nn.Module, ABC):
    """Abstract base class representing an arbitrary spatial sensor array geometry.

    Inherits from `torch.nn.Module` so that sensor positions are registered as buffers,
    supporting automatic device migration (`.to(device)`), precision casting (`.float()`,
    `.double()`), and full autograd tracking for differentiable beamforming and DoA estimation.

    Parameters
    ----------
    positions : torch.Tensor
        Sensor Cartesian coordinates of shape `(M, 3)` or `(M, 2)` in meters.
        If `(M, 2)` is provided, z-coordinates are automatically padded with zeros.
    wavelength : float, default=1.0
        Reference wavelength $\\lambda_0$ in meters.
    c : float, default=343.0
        Medium wave propagation speed in meters per second (e.g., 343 m/s for acoustic waves,
        $3 \\times 10^8$ m/s for electromagnetic/RF waves).
    """

    def __init__(
        self,
        positions: torch.Tensor,
        wavelength: float = 1.0,
        c: float = 343.0,
    ) -> None:
        super().__init__()

        if not isinstance(positions, torch.Tensor):
            positions = torch.tensor(positions, dtype=torch.float32)

        if positions.ndim != 2:
            raise ValueError(
                f"Expected positions to be 2D tensor (M, 3) or (M, 2), got shape {positions.shape}."
            )

        if positions.shape[1] == 2:
            # Pad 2D (x, y) coordinates with z=0
            zeros = torch.zeros((positions.shape[0], 1), dtype=positions.dtype, device=positions.device)
            positions = torch.cat([positions, zeros], dim=1)
        elif positions.shape[1] != 3:
            raise ValueError(
                f"Expected sensor coordinates to have 2 or 3 columns, got {positions.shape[1]}."
            )

        self.register_buffer("positions", positions.to(dtype=torch.float32))
        self.wavelength = float(wavelength)
        self.c = float(c)

    @property
    def num_sensors(self) -> int:
        """Number of array sensor elements $M$."""
        return self.positions.shape[0]

    @property
    def M(self) -> int:
        """Alias for `num_sensors`."""
        return self.num_sensors

    @property
    def aperture(self) -> torch.Tensor:
        """Maximum physical Euclidean distance between any two sensors in meters."""
        if self.num_sensors < 2:
            return torch.tensor(0.0, device=self.positions.device, dtype=self.positions.dtype)
        pairwise_dists = torch.cdist(self.positions, self.positions)
        return pairwise_dists.max()

    @property
    def min_sensor_distance(self) -> torch.Tensor:
        """Minimum physical Euclidean distance between any two distinct sensors in meters."""
        if self.num_sensors < 2:
            return torch.tensor(0.0, device=self.positions.device, dtype=self.positions.dtype)
        pairwise_dists = torch.cdist(self.positions, self.positions)
        mask = pairwise_dists > 1e-7
        if not mask.any():
            return torch.tensor(0.0, device=self.positions.device, dtype=self.positions.dtype)
        return pairwise_dists[mask].min()

    @property
    def center(self) -> torch.Tensor:
        """Centroid (mean Cartesian coordinates) of sensor array `(3,)`."""
        return self.positions.mean(dim=0)

    def delays_from_unit_vectors(self, u: torch.Tensor) -> torch.Tensor:
        """Computes relative propagation time delays for unit direction vectors.

        Given direction of arrival unit vectors $\\mathbf{u}$ pointing towards the source,
        the propagation time delay for sensor $m$ at $\\mathbf{r}_m$ is:
        $$\\tau_m = \\frac{\\mathbf{r}_m \\cdot \\mathbf{u}}{c}$$

        Parameters
        ----------
        u : torch.Tensor
            Incoming wave unit direction vectors of shape `(*batch, 3)`.

        Returns
        -------
        delays : torch.Tensor
            Time delays $\\tau_m$ in seconds with shape `(*batch, M)`.
        """
        # u: (*batch, 3), positions: (M, 3)
        # delays: (*batch, M) = (u @ positions.T) / c
        return torch.matmul(u, self.positions.T) / self.c

    def steering_vector_from_delays(
        self,
        delays: torch.Tensor,
        freqs: Optional[Union[float, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Computes steering vector from propagation delays $\\tau_m$ and frequencies.

        The steering vector element for delay $\\tau_m$ at frequency $f$ is:
        $$a_m = \\exp(-j 2\\pi f \\tau_m)$$

        Parameters
        ----------
        delays : torch.Tensor
            Sensor time delays $\\tau_m$ in seconds with shape `(*batch, M)`.
        freqs : float or torch.Tensor, optional
            Frequency in Hertz.
            - If None, uses narrowband reference frequency $f_0 = c / \\lambda$.
            - If scalar or 0D/1D tensor of shape `(F,)`, broadcasts across frequencies
              producing shape `(*batch, F, M)` (or `(*batch, M)` if scalar/single freq).

        Returns
        -------
        a : torch.Tensor
            Complex steering vector of shape `(*batch, M)` or `(*batch, F, M)`.
        """
        if freqs is None:
            # Narrowband: f0 = c / lambda
            f0 = self.c / self.wavelength
            phase = 2.0 * math.pi * f0 * delays
            return torch.exp(-1j * phase)

        if isinstance(freqs, (int, float)):
            phase = 2.0 * math.pi * float(freqs) * delays
            return torch.exp(-1j * phase)

        if not isinstance(freqs, torch.Tensor):
            freqs = torch.tensor(freqs, dtype=delays.dtype, device=delays.device)

        if freqs.ndim == 0:
            phase = 2.0 * math.pi * freqs * delays
            return torch.exp(-1j * phase)

        if freqs.ndim == 1:
            # delays: (*batch, M) -> (*batch, 1, M)
            # freqs: (F,) -> (1, ..., F, 1)
            f_view = freqs.view(*([1] * delays.ndim[:-1]), -1, 1)
            d_view = delays.unsqueeze(-2)
            phase = 2.0 * math.pi * f_view * d_view
            return torch.exp(-1j * phase)

        # Arbitrary freqs tensor: broadcast against delays
        # We ensure freqs and delays align on the final sensor dimension M
        f_expanded = freqs.unsqueeze(-1)
        d_expanded = delays
        phase = 2.0 * math.pi * f_expanded * d_expanded
        return torch.exp(-1j * phase)

    @abstractmethod
    def steering_vector(
        self,
        *args,
        freqs: Optional[Union[float, torch.Tensor]] = None,
        **kwargs,
    ) -> torch.Tensor:
        """Abstract method to compute array steering vector."""
        pass

    def beam_pattern(
        self,
        steering_vector_steer: torch.Tensor,
        steering_vector_scan: torch.Tensor,
    ) -> torch.Tensor:
        """Computes normalized array beam pattern $|a^H(\\theta_1) a(\\theta_2)|^2 / M^2$.

        Parameters
        ----------
        steering_vector_steer : torch.Tensor
            Steering vector towards steered direction, shape `(*batch_steer, M)`.
        steering_vector_scan : torch.Tensor
            Steering vector towards scanned direction, shape `(*batch_scan, M)`.

        Returns
        -------
        pattern : torch.Tensor
            Real-valued normalized power response in $[0, 1]$.
        """
        # Conjugate transpose product along sensor dimension (-1)
        # Inner product: (steer)^H * scan
        inner_prod = torch.sum(steering_vector_steer.conj() * steering_vector_scan, dim=-1)
        power = (inner_prod.abs() ** 2) / (self.num_sensors ** 2)
        return power

    def extra_repr(self) -> str:
        return (
            f"num_sensors={self.num_sensors}, "
            f"aperture={self.aperture.item():.4f}m, "
            f"wavelength={self.wavelength}m, "
            f"c={self.c}m/s"
        )
