"""Uniform Linear Array (ULA) geometry and steering vector implementation.

Provides the mathematically rigorous `UniformLinearArray` class with exact phase modeling,
configurable element spacing, support for broadside and azimuth angle domains,
narrowband and broadband steering vectors, and full PyTorch tensor broadcasting and autograd.
"""

from typing import Optional, Union, Literal
import math
import torch
from .base import BaseArray


class UniformLinearArray(BaseArray):
    """Uniform Linear Array (ULA) of $M$ isotropic sensors.

    Sensors are arranged along a straight axis with uniform spacing $d$.
    By default, element spacing is $d = \\lambda_0 / 2$ (the spatial Nyquist limit
    preventing spatial aliasing / grating lobes across the visible angle region).

    Parameters
    ----------
    num_sensors : int
        Number of array elements $M \\ge 2$.
    d : float, optional
        Inter-element spacing in meters. Default is `wavelength / 2`.
    wavelength : float, default=1.0
        Reference wavelength $\\lambda_0$ in meters.
    c : float, default=343.0
        Medium wave propagation speed in meters per second.
    axis : Literal["x", "y", "z"], default="x"
        Cartesian coordinate axis along which the array is aligned.
    center_origin : bool, default=False
        If False, sensor index $m=0$ is placed at the coordinate origin, so sensor $m$
        is at position $m \\cdot d$.
        If True, the array centroid is centered at the coordinate origin, so sensor $m$
        is at position $(m - (M - 1) / 2) d$.

    Mathematical Formulations
    -------------------------
    1. Narrowband Steering Vector:
       $$a_m(\\psi) = \\exp\\left(-j 2\\pi \\frac{d}{\\lambda} m \\sin\\psi\\right), \\quad m = 0, \\dots, M-1$$
       where $\\psi \\in [-\\pi/2, \\pi/2]$ is the broadside angle.
       Adjacent element phase difference:
       $$\\Delta \\phi = 2\\pi \\frac{d}{\\lambda} \\sin\\psi$$

    2. Broadband Steering Vector:
       $$a_m(\\psi, f) = \\exp\\left(-j 2\\pi f \\frac{d}{c} m \\sin\\psi\\right)$$
       where $f$ is frequency in Hz, and $c / f$ is the frequency-dependent wavelength.

    Angle Domains
    -------------
    - **Broadside (`angle_domain="broadside"`)**:
      $\\psi = 0$ is broadside (normal / perpendicular to the array axis).
      $\\psi \\in [-\\pi/2, \\pi/2]$.
      Spatial projection along array axis is $\\sin\\psi$.
    - **Azimuth (`angle_domain="azimuth"`)**:
      $\\theta \\in [0, 2\\pi)$ or $[-\\pi, \\pi]$ is the standard polar angle in the plane
      containing the array, measured from the array axis (+x direction).
      The projection along the array axis is $\\cos\\theta = \\sin(\\pi/2 - \\theta)$.
      $\\theta = \\pi/2$ corresponds to broadside, and $\\theta = 0, \\pi$ to endfire.
    """

    def __init__(
        self,
        num_sensors: int,
        d: Optional[float] = None,
        wavelength: float = 1.0,
        c: float = 343.0,
        axis: Literal["x", "y", "z"] = "x",
        center_origin: bool = False,
    ) -> None:
        if num_sensors < 2:
            raise ValueError(f"ULA requires at least 2 sensors, got {num_sensors}.")

        self.wavelength = float(wavelength)
        self.c = float(c)
        self.d = float(wavelength / 2.0) if d is None else float(d)
        self.axis = axis.lower()
        self.center_origin = center_origin

        if self.axis not in ("x", "y", "z"):
            raise ValueError(f"Invalid axis '{axis}'. Must be 'x', 'y', or 'z'.")

        # Generate sensor coordinates (M, 3)
        m_vals = torch.arange(num_sensors, dtype=torch.float32)
        if center_origin:
            m_vals = m_vals - (num_sensors - 1) / 2.0

        coords = m_vals * self.d
        positions = torch.zeros((num_sensors, 3), dtype=torch.float32)
        axis_idx = {"x": 0, "y": 1, "z": 2}[self.axis]
        positions[:, axis_idx] = coords

        super().__init__(positions=positions, wavelength=wavelength, c=c)

        # Buffer of element indices for fast analytical vectorization
        self.register_buffer("element_indices", m_vals)

    def steering_vector(
        self,
        angles: torch.Tensor,
        freqs: Optional[Union[float, torch.Tensor]] = None,
        angle_domain: Literal["broadside", "azimuth"] = "broadside",
    ) -> torch.Tensor:
        """Computes ULA steering vector with full broadcasting and autograd support.

        Parameters
        ----------
        angles : torch.Tensor
            Angle tensor in radians of arbitrary shape `(*batch_shape)`.
            - If `angle_domain="broadside"`, angles represent $\\psi \\in [-\\pi/2, \\pi/2]$.
            - If `angle_domain="azimuth"`, angles represent $\\theta \\in [0, 2\\pi)$ or $[-\\pi, \\pi]$.
        freqs : float or torch.Tensor, optional
            Frequency in Hertz.
            - If None, evaluates narrowband steering vector at reference wavelength $\\lambda$.
            - If scalar or 0D tensor, evaluates at that single frequency, shape `(*batch_shape, M)`.
            - If 1D tensor of shape `(F,)`, evaluates across $F$ subband frequencies,
              yielding shape `(*batch_shape, F, M)`.
        angle_domain : Literal["broadside", "azimuth"], default="broadside"
            Angle convention to interpret `angles`.

        Returns
        -------
        steering_vec : torch.Tensor
            Complex-valued steering vector of shape `(*batch_shape, M)` or `(*batch_shape, F, M)`.
        """
        if not isinstance(angles, torch.Tensor):
            angles = torch.tensor(angles, dtype=torch.float32, device=self.positions.device)

        # Map angles to directional projection along array axis
        if angle_domain == "broadside":
            proj = torch.sin(angles)
        elif angle_domain == "azimuth":
            proj = torch.cos(angles)
        else:
            raise ValueError(f"Unknown angle_domain '{angle_domain}'. Use 'broadside' or 'azimuth'.")

        m = self.element_indices  # (M,)

        # Narrowband case
        if freqs is None:
            # phase_m = 2 * pi * (d / lambda) * m * proj
            # a_m = exp(-1j * phase_m)
            phase = 2.0 * math.pi * (self.d / self.wavelength) * proj.unsqueeze(-1) * m
            return torch.exp(-1j * phase)

        # Scalar frequency
        if isinstance(freqs, (int, float)):
            f_val = float(freqs)
            phase = 2.0 * math.pi * f_val * (self.d / self.c) * proj.unsqueeze(-1) * m
            return torch.exp(-1j * phase)

        if not isinstance(freqs, torch.Tensor):
            freqs = torch.tensor(freqs, dtype=angles.dtype, device=angles.device)

        if freqs.ndim == 0:
            phase = 2.0 * math.pi * freqs * (self.d / self.c) * proj.unsqueeze(-1) * m
            return torch.exp(-1j * phase)

        if freqs.ndim == 1:
            # angles: (*batch), freqs: (F,), m: (M,)
            # Target output: (*batch, F, M)
            # proj: (*batch, 1, 1)
            # freqs: (1, ..., 1, F, 1)
            # m: (1, ..., 1, 1, M)
            proj_expanded = proj.unsqueeze(-1).unsqueeze(-1)
            f_expanded = freqs.view(*([1] * angles.ndim), -1, 1)
            m_expanded = m.view(*([1] * (angles.ndim + 1)), -1)
            phase = 2.0 * math.pi * f_expanded * (self.d / self.c) * proj_expanded * m_expanded
            return torch.exp(-1j * phase)

        # Arbitrary freqs tensor: broadcast against angles and m
        proj_expanded = proj.unsqueeze(-1)
        f_expanded = freqs.unsqueeze(-1)
        phase = 2.0 * math.pi * f_expanded * (self.d / self.c) * proj_expanded * m
        return torch.exp(-1j * phase)

    def phase_difference(
        self,
        angles: torch.Tensor,
        freqs: Optional[Union[float, torch.Tensor]] = None,
        angle_domain: Literal["broadside", "azimuth"] = "broadside",
    ) -> torch.Tensor:
        """Computes the theoretical phase difference $\\Delta \\phi$ between adjacent sensors.

        $$\\Delta \\phi = 2\\pi \\frac{d}{\\lambda} \\sin\\psi \\quad \\text{(or } 2\\pi f \\frac{d}{c} \\sin\\psi\\text{)}$$

        Parameters
        ----------
        angles : torch.Tensor
            Angles in radians.
        freqs : float or torch.Tensor, optional
            Frequency in Hz (narrowband reference if None).
        angle_domain : Literal["broadside", "azimuth"], default="broadside"
            Angle convention.

        Returns
        -------
        delta_phi : torch.Tensor
            Phase difference in radians.
        """
        if not isinstance(angles, torch.Tensor):
            angles = torch.tensor(angles, dtype=torch.float32, device=self.positions.device)

        proj = torch.sin(angles) if angle_domain == "broadside" else torch.cos(angles)

        if freqs is None:
            return 2.0 * math.pi * (self.d / self.wavelength) * proj
        elif isinstance(freqs, (int, float)):
            return 2.0 * math.pi * float(freqs) * (self.d / self.c) * proj
        else:
            return 2.0 * math.pi * freqs * (self.d / self.c) * proj
