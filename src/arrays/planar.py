"""Planar and Uniform Circular Array (UCA) geometry and steering vector module.

Provides `PlanarArray` for arbitrary 2D/3D planar and volumetric sensor configurations
and `UniformCircularArray` (UCA) for azimuth/elevation DoA estimation with full
autograd differentiability and tensor broadcasting.
"""

from typing import Optional, Union
import math
import torch
from .base import BaseArray


class PlanarArray(BaseArray):
    """General Planar / Arbitrary 3D Array of sensors.

    Supports arbitrary 2D/3D sensor placements with 2D Direction of Arrival (DoA)
    parameterized by azimuth angle $\\psi$ and optional elevation angle $\\alpha$.

    Parameters
    ----------
    positions : torch.Tensor
        Sensor coordinates of shape `(M, 2)` or `(M, 3)` in meters.
        If `(M, 2)` is provided, z-coordinates are set to zero.
    wavelength : float, default=1.0
        Reference wavelength $\\lambda_0$ in meters.
    c : float, default=343.0
        Wave propagation speed in meters per second.

    Coordinate and Angle Conventions
    --------------------------------
    - Azimuth $\\psi \\in [-\\pi, \\pi]$ or $[0, 2\\pi)$:
      Measured in the XY plane counter-clockwise from the +x axis.
    - Elevation $\\alpha \\in [-\\pi/2, \\pi/2]$:
      Measured from the XY plane towards the +z axis (horizontal plane is $\\alpha = 0$).
    - Unit direction vector towards incoming source:
      $$\\mathbf{u}(\\psi, \\alpha) = [\\cos\\alpha \\cos\\psi, \\; \\cos\\alpha \\sin\\psi, \\; \\sin\\alpha]^T$$
    - Sensor delay relative to coordinate origin:
      $$\\tau_m = \\frac{\\mathbf{r}_m \\cdot \\mathbf{u}}{c}$$
    - Steering vector:
      $$a_m(\\psi, \\alpha, f) = \\exp(-j 2\\pi f \\tau_m) = \\exp\\left(-j 2\\pi \\frac{f}{c} \\mathbf{r}_m \\cdot \\mathbf{u}\\right)$$
    """

    def __init__(
        self,
        positions: torch.Tensor,
        wavelength: float = 1.0,
        c: float = 343.0,
    ) -> None:
        super().__init__(positions=positions, wavelength=wavelength, c=c)

    def direction_vector(
        self,
        azimuth: torch.Tensor,
        elevation: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Constructs 3D unit direction vectors $\\mathbf{u}(\\psi, \\alpha)$.

        Parameters
        ----------
        azimuth : torch.Tensor
            Azimuth angle $\\psi$ in radians, shape `(*batch_shape)`.
        elevation : torch.Tensor, optional
            Elevation angle $\\alpha$ in radians, shape broadcastable to `(*batch_shape)`.
            If None, assumed horizontal plane $\\alpha = 0$.

        Returns
        -------
        u : torch.Tensor
            Unit direction vectors of shape `(*batch_shape, 3)`.
        """
        if not isinstance(azimuth, torch.Tensor):
            azimuth = torch.tensor(azimuth, dtype=torch.float32, device=self.positions.device)

        if elevation is None:
            # Elevation = 0 (horizontal plane)
            ux = torch.cos(azimuth)
            uy = torch.sin(azimuth)
            uz = torch.zeros_like(azimuth)
        else:
            if not isinstance(elevation, torch.Tensor):
                elevation = torch.tensor(elevation, dtype=azimuth.dtype, device=azimuth.device)
            cos_el = torch.cos(elevation)
            sin_el = torch.sin(elevation)
            ux = cos_el * torch.cos(azimuth)
            uy = cos_el * torch.sin(azimuth)
            uz = sin_el

            # Ensure broadcasting if azimuth and elevation shapes differ
            ux, uy, uz = torch.broadcast_tensors(ux, uy, uz)

        return torch.stack([ux, uy, uz], dim=-1)

    def steering_vector(
        self,
        azimuth: torch.Tensor,
        elevation: Optional[torch.Tensor] = None,
        freqs: Optional[Union[float, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Computes steering vector for given azimuth, elevation, and frequencies.

        Parameters
        ----------
        azimuth : torch.Tensor
            Azimuth angle in radians of shape `(*batch_shape)`.
        elevation : torch.Tensor, optional
            Elevation angle in radians of shape broadcastable with `azimuth`.
            If None, horizontal plane ($\alpha = 0$) is used.
        freqs : float or torch.Tensor, optional
            Frequency in Hz. If None, narrowband reference frequency is used.
            If 1D tensor `(F,)`, returns broadband tensor of shape `(*batch_shape, F, M)`.

        Returns
        -------
        a : torch.Tensor
            Complex steering vector of shape `(*batch_shape, M)` or `(*batch_shape, F, M)`.
        """
        u = self.direction_vector(azimuth=azimuth, elevation=elevation)
        delays = self.delays_from_unit_vectors(u)
        return self.steering_vector_from_delays(delays=delays, freqs=freqs)


class UniformCircularArray(PlanarArray):
    """Uniform Circular Array (UCA) with $M$ sensors on a ring of radius $R$.

    Sensors are positioned uniformly on a circle in the XY plane:
    $$\\mathbf{r}_m = [R \\cos\\gamma_m, \\; R \\sin\\gamma_m, \\; 0]^T$$
    where $\\gamma_m = \\gamma_0 + \\frac{2\\pi m}{M}$ for $m = 0, \\dots, M-1$.

    Parameters
    ----------
    num_sensors : int
        Number of sensors $M \\ge 3$.
    radius : float
        Radius of the circular array ring $R$ in meters.
    wavelength : float, default=1.0
        Reference wavelength $\\lambda_0$ in meters.
    c : float, default=343.0
        Propagation velocity in meters per second.
    start_angle : float, default=0.0
        Angular offset $\\gamma_0$ of the first sensor in radians.

    Mathematical Properties
    -----------------------
    The distance of sensor $m$ from source at $(\\psi, \\alpha)$ is:
    $$\\mathbf{r}_m \\cdot \\mathbf{u}(\\psi, \\alpha) = R \\cos\\alpha \\cos(\\psi - \\gamma_m)$$
    Narrowband steering vector:
    $$a_m(\\psi, \\alpha) = \\exp\\left(-j 2\\pi \\frac{R}{\\lambda} \\cos\\alpha \\cos(\\psi - \\gamma_m)\\right)$$
    """

    def __init__(
        self,
        num_sensors: int,
        radius: float,
        wavelength: float = 1.0,
        c: float = 343.0,
        start_angle: float = 0.0,
    ) -> None:
        if num_sensors < 3:
            raise ValueError(f"UCA requires at least 3 sensors, got {num_sensors}.")
        if radius <= 0:
            raise ValueError(f"UCA radius must be strictly positive, got {radius}.")

        self.radius = float(radius)
        self.start_angle = float(start_angle)

        m_idx = torch.arange(num_sensors, dtype=torch.float32)
        angles = self.start_angle + (2.0 * math.pi * m_idx / num_sensors)

        x = self.radius * torch.cos(angles)
        y = self.radius * torch.sin(angles)
        z = torch.zeros_like(x)
        positions = torch.stack([x, y, z], dim=-1)

        super().__init__(positions=positions, wavelength=wavelength, c=c)
        self.register_buffer("sensor_angles", angles)

    def steering_vector(
        self,
        azimuth: torch.Tensor,
        elevation: Optional[torch.Tensor] = None,
        freqs: Optional[Union[float, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Fast vectorized UCA steering vector computation.

        Parameters
        ----------
        azimuth : torch.Tensor
            Azimuth angle in radians `(*batch_shape)`.
        elevation : torch.Tensor, optional
            Elevation angle in radians broadcastable with `azimuth`.
        freqs : float or torch.Tensor, optional
            Frequency in Hz.

        Returns
        -------
        a : torch.Tensor
            Complex steering vector of shape `(*batch_shape, M)` or `(*batch_shape, F, M)`.
        """
        if not isinstance(azimuth, torch.Tensor):
            azimuth = torch.tensor(azimuth, dtype=torch.float32, device=self.positions.device)

        gamma = self.sensor_angles  # (M,)

        # azimuth: (*batch, 1), gamma: (M,) -> (*batch, M)
        angle_diff = azimuth.unsqueeze(-1) - gamma
        proj = torch.cos(angle_diff)  # (*batch, M)

        if elevation is not None:
            if not isinstance(elevation, torch.Tensor):
                elevation = torch.tensor(elevation, dtype=azimuth.dtype, device=azimuth.device)
            proj = proj * torch.cos(elevation.unsqueeze(-1))

        # Time delay tau_m = (R / c) * proj
        delays = (self.radius / self.c) * proj
        return self.steering_vector_from_delays(delays=delays, freqs=freqs)
