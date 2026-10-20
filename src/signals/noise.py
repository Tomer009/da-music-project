"""Noise generation models for array signal processing in DA-MUSIC.

Provides:
- `BaseNoiseGenerator`: Abstract interface for noise synthesis and spatial covariance modeling.
- `AWGNGenerator`: Circularly symmetric Additive White Gaussian Noise (spatially and temporally white).
- `SpatiallyColoredNoiseGenerator`: Spatially correlated Gaussian noise with arbitrary PSD covariance
  or autoregressive AR(1) spatial decay.
- `DirectionalNoiseGenerator`: Directional jamming/interference modeled via spatial steering vectors
  combined with background thermal noise.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional, Union, Tuple, Sequence
import math
import torch
import torch.nn as nn

from src.arrays.base import BaseArray


class BaseNoiseGenerator(ABC):
    """Abstract base class for array noise generation."""

    @abstractmethod
    def generate(
        self,
        shape: Tuple[int, ...],
        sigma: float = 1.0,
        generator: Optional[torch.Generator] = None,
        dtype: torch.dtype = torch.complex64,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        """Synthesizes a noise tensor of the specified shape.

        Parameters
        ----------
        shape : Tuple[int, ...]
            Target shape, typically `(B, M, T)`.
        sigma : float, default=1.0
            Noise standard deviation (power scaling).
        generator : torch.Generator, optional
            Random number generator for reproducible sampling.
        dtype : torch.dtype, default=torch.complex64
            Target complex precision.
        device : torch.device, optional
            Target device.

        Returns
        -------
        noise : torch.Tensor
            Complex noise tensor.
        """
        pass

    @abstractmethod
    def covariance_matrix(
        self,
        num_sensors: int,
        sigma: float = 1.0,
        dtype: torch.dtype = torch.complex64,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        """Computes the theoretical spatial noise covariance matrix $Q_n$.

        Parameters
        ----------
        num_sensors : int
            Number of array sensors $M$.
        sigma : float, default=1.0
            Noise standard deviation.
        dtype : torch.dtype, default=torch.complex64
            Target complex tensor precision.
        device : torch.device, optional
            Target computation device.

        Returns
        -------
        Q_n : torch.Tensor
            Spatial noise covariance matrix of shape `(M, M)`.
        """
        pass


class AWGNGenerator(BaseNoiseGenerator):
    """Additive White Gaussian Noise (AWGN) generator.

    Generates circularly symmetric complex Gaussian noise $\\mathcal{CN}(0, \\sigma^2 I_M)$,
    where the real and imaginary parts are independent identically distributed:
    $$V_m(t) = \\frac{\\sigma}{\\sqrt{2}} (Z_r + j Z_i), \\quad Z_r, Z_i \\sim \\mathcal{N}(0, 1)$$
    $$\\mathbb{E}[|V_m(t)|^2] = \\sigma^2, \\quad \\mathbb{E}[V(t) V^H(t)] = \\sigma^2 I_M$$
    """

    def generate(
        self,
        shape: Tuple[int, ...],
        sigma: float = 1.0,
        generator: Optional[torch.Generator] = None,
        dtype: torch.dtype = torch.complex64,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        """Synthesizes AWGN tensor of shape `(B, M, T)`.

        Parameters
        ----------
        shape : Tuple[int, ...]
            Output shape `(B, M, T)`.
        sigma : float, default=1.0
            Standard deviation $\\sigma$ where total variance is $\\sigma^2$.
        generator : torch.Generator, optional
            PyTorch random generator.
        dtype : torch.dtype, default=torch.complex64
            Target complex type.
        device : torch.device, optional
            Target device.

        Returns
        -------
        V : torch.Tensor
            Complex AWGN tensor of shape `shape`.
        """
        real_dtype = torch.float32 if dtype == torch.complex64 else torch.float64

        # For reproducibility across device types (CPU/GPU)
        gen_device = generator.device if generator is not None else None
        alloc_device = gen_device if (generator is not None and str(gen_device) != "cpu") else device

        # Generate real and imaginary components
        zr = torch.randn(shape, generator=generator, dtype=real_dtype, device=alloc_device)
        zi = torch.randn(shape, generator=generator, dtype=real_dtype, device=alloc_device)

        scale = float(sigma) / math.sqrt(2.0)
        v = torch.complex(zr * scale, zi * scale)

        if device is not None and v.device != device:
            v = v.to(device=device)
        return v.to(dtype=dtype)

    def covariance_matrix(
        self,
        num_sensors: int,
        sigma: float = 1.0,
        dtype: torch.dtype = torch.complex64,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        """Theoretical AWGN spatial covariance $Q_n = \\sigma^2 I_M$.

        Returns
        -------
        Q_n : torch.Tensor
            Identity matrix scaled by $\\sigma^2$, shape `(num_sensors, num_sensors)`.
        """
        variance = float(sigma) ** 2
        eye = torch.eye(num_sensors, dtype=dtype, device=device)
        return variance * eye


class SpatiallyColoredNoiseGenerator(BaseNoiseGenerator):
    """Spatially colored complex Gaussian noise generator.

    Generates noise vectors $V(t) \\sim \\mathcal{CN}(0, Q_n)$ where $Q_n \\in \\mathbb{C}^{M \\times M}$
    is a Hermitian positive-definite spatial covariance matrix.
    Using Cholesky factorization $Q_n = L L^H$:
    $$V(t) = L W(t), \\quad W(t) \\sim \\mathcal{CN}(0, I_M)$$
    $$\\mathbb{E}[V(t) V^H(t)] = L \\mathbb{E}[W W^H] L^H = L L^H = Q_n$$

    Parameters
    ----------
    covariance : torch.Tensor, optional
        Predefined spatial covariance matrix of shape `(M, M)` or `(B, M, M)`.
    """

    def __init__(self, covariance: Optional[torch.Tensor] = None) -> None:
        self.cov = covariance
        self._chol: Optional[torch.Tensor] = None
        if self.cov is not None:
            self._update_cholesky()

    def _update_cholesky(self) -> None:
        """Computes Cholesky decomposition of covariance matrix with jitter fallback."""
        if self.cov is None:
            return
        # Ensure Hermiticity
        cov_sym = 0.5 * (self.cov + self.cov.mH)
        M = cov_sym.shape[-1]
        eps = 1e-6
        eye = torch.eye(M, dtype=cov_sym.dtype, device=cov_sym.device)
        try:
            self._chol = torch.linalg.cholesky(cov_sym)
        except RuntimeError:
            # Regularize if singular or ill-conditioned
            self._chol = torch.linalg.cholesky(cov_sym + eps * eye)

    @classmethod
    def from_ar1(
        cls,
        num_sensors: int,
        rho: float,
        sigma: float = 1.0,
        dtype: torch.dtype = torch.complex64,
        device: Optional[torch.device] = None,
    ) -> SpatiallyColoredNoiseGenerator:
        """Constructs a spatially colored noise generator with AR(1) exponential spatial decay.

        The spatial covariance between sensor $m_1$ and $m_2$ is:
        $$Q_{m_1, m_2} = \\sigma^2 \\rho^{|m_1 - m_2|}$$

        Parameters
        ----------
        num_sensors : int
            Number of sensors $M$.
        rho : float
            Spatial correlation coefficient in $[0, 1)$.
        sigma : float, default=1.0
            Noise standard deviation.
        dtype : torch.dtype, default=torch.complex64
            Target complex precision.
        device : torch.device, optional
            Target device.

        Returns
        -------
        generator : SpatiallyColoredNoiseGenerator
        """
        if not (0.0 <= rho < 1.0):
            raise ValueError(f"AR(1) correlation coefficient rho must be in [0, 1), got {rho}")

        indices = torch.arange(num_sensors, dtype=torch.float32, device=device)
        dist_matrix = (indices.unsqueeze(0) - indices.unsqueeze(1)).abs()
        q_real = (float(sigma) ** 2) * (rho ** dist_matrix)
        q_cov = q_real.to(dtype=dtype)
        return cls(covariance=q_cov)

    def generate(
        self,
        shape: Tuple[int, ...],
        sigma: float = 1.0,
        generator: Optional[torch.Generator] = None,
        dtype: torch.dtype = torch.complex64,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        """Generates spatially colored noise of shape `(B, M, T)`.

        Parameters
        ----------
        shape : Tuple[int, ...]
            Output shape `(B, M, T)`.
        sigma : float, default=1.0
            Overall standard deviation scaling factor.
        generator : torch.Generator, optional
            PyTorch random generator.
        dtype : torch.dtype, default=torch.complex64
            Complex precision.
        device : torch.device, optional
            Target device.

        Returns
        -------
        V : torch.Tensor
            Spatially colored complex noise of shape `(B, M, T)`.
        """
        B, M, T = shape
        if self._chol is None:
            # Fall back to AWGN if no spatial covariance provided
            awgn = AWGNGenerator()
            return awgn.generate(shape, sigma=sigma, generator=generator, dtype=dtype, device=device)

        L = self._chol.to(dtype=dtype, device=device)  # (M, M) or (B, M, M)

        # Generate standard white complex Gaussian W: (B, M, T)
        awgn = AWGNGenerator()
        w = awgn.generate((B, M, T), sigma=1.0, generator=generator, dtype=dtype, device=device)

        # V = L @ W -> (B, M, T)
        if L.ndim == 2:
            # Broadcast across batch
            v = torch.matmul(L, w)  # (M, M) @ (B, M, T) -> (B, M, T)
        else:
            v = torch.matmul(L, w)  # (B, M, M) @ (B, M, T) -> (B, M, T)

        if sigma != 1.0:
            v = v * float(sigma)

        return v

    def covariance_matrix(
        self,
        num_sensors: int,
        sigma: float = 1.0,
        dtype: torch.dtype = torch.complex64,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        """Returns the theoretical spatial covariance matrix $Q_n$."""
        if self.cov is None:
            return (float(sigma) ** 2) * torch.eye(num_sensors, dtype=dtype, device=device)
        cov = self.cov.to(dtype=dtype, device=device)
        if sigma != 1.0:
            cov = (float(sigma) ** 2) * cov
        return cov


class DirectionalNoiseGenerator(BaseNoiseGenerator):
    """Directional interference and spatial jammer noise generator.

    Simulates directional interference arriving from specified incident angles $\\theta_{j, k}$
    embedded in isotropic background thermal noise:
    $$Q_n = \\sigma_{\\text{thermal}}^2 I_M + \\sum_{k=1}^K \\sigma_{j, k}^2 \\mathbf{a}(\\theta_{j, k}) \\mathbf{a}^H(\\theta_{j, k})$$

    Parameters
    ----------
    array : BaseArray
        Sensor array geometry.
    jammer_angles : torch.Tensor or Sequence[float]
        Jammer DoA angles in radians.
    jammer_powers : torch.Tensor or Sequence[float]
        Jammer powers $\\sigma_{j, k}^2$.
    thermal_power : float, default=1.0
        Background isotropic thermal noise power $\\sigma_{\\text{thermal}}^2$.
    angle_domain : str, default="broadside"
        Angle convention ("broadside" or "azimuth").
    """

    def __init__(
        self,
        array: BaseArray,
        jammer_angles: Union[torch.Tensor, Sequence[float]],
        jammer_powers: Union[torch.Tensor, Sequence[float]],
        thermal_power: float = 1.0,
        angle_domain: str = "broadside",
    ) -> None:
        self.array = array
        self.jammer_angles = (
            jammer_angles
            if isinstance(jammer_angles, torch.Tensor)
            else torch.tensor(jammer_angles, dtype=torch.float32, device=array.positions.device)
        )
        self.jammer_powers = (
            jammer_powers
            if isinstance(jammer_powers, torch.Tensor)
            else torch.tensor(jammer_powers, dtype=torch.float32, device=array.positions.device)
        )
        self.thermal_power = float(thermal_power)
        self.angle_domain = angle_domain

        # Precompute spatial covariance Q_n
        self._q_matrix = self._compute_covariance()
        self._colored_gen = SpatiallyColoredNoiseGenerator(covariance=self._q_matrix)

    def _compute_covariance(self) -> torch.Tensor:
        """Evaluates directional spatial covariance $Q_n = \\sigma_0^2 I + \\sum \\sigma_k^2 a_k a_k^H$."""
        M = self.array.num_sensors
        device = self.array.positions.device
        Q = self.thermal_power * torch.eye(M, dtype=torch.complex64, device=device)

        if self.jammer_angles.ndim == 1:
            angles = self.jammer_angles
            powers = self.jammer_powers
        else:
            angles = self.jammer_angles.view(-1)
            powers = self.jammer_powers.view(-1)

        # Steering vectors: (K, M)
        a_jammers = self.array.steering_vector(angles, angle_domain=self.angle_domain)
        # a_jammers: (K, M)
        for k in range(len(angles)):
            ak = a_jammers[k : k + 1].T  # (M, 1)
            Q = Q + powers[k] * torch.matmul(ak, ak.mH)

        return Q

    def generate(
        self,
        shape: Tuple[int, ...],
        sigma: float = 1.0,
        generator: Optional[torch.Generator] = None,
        dtype: torch.dtype = torch.complex64,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        return self._colored_gen.generate(
            shape, sigma=sigma, generator=generator, dtype=dtype, device=device
        )

    def covariance_matrix(
        self,
        num_sensors: int,
        sigma: float = 1.0,
        dtype: torch.dtype = torch.complex64,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        return self._colored_gen.covariance_matrix(
            num_sensors, sigma=sigma, dtype=dtype, device=device
        )
