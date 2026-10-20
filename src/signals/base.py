"""Base abstractions and data structures for signal generation in DA-MUSIC.

Provides:
- `SignalBatch`: Comprehensive dataclass representing batched sensor array measurements,
  ground truth DoAs, true source signals, additive noise, theoretical and empirical spatial
  covariance matrices, SNR metadata, and helper methods.
- `BaseSignalGenerator`: Abstract base class defining standard signal synthesis interfaces
  conditioned on physical array geometries (`BaseArray`).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional, Union, Sequence, Dict, Any, Tuple
import math
import torch
import torch.nn as nn

from src.arrays.base import BaseArray


@dataclass
class SignalBatch:
    """Batched sensor array signal measurements and spatial ground truth.

    Parameters
    ----------
    X : torch.Tensor
        Array sensor measurements of shape `(B, M, T)` where:
        - `B`: Batch size
        - `M`: Number of array sensor elements
        - `T`: Number of temporal snapshots / time samples
        Values are complex-valued (`torch.complex64` or `torch.complex128`).
    angles : torch.Tensor
        True source Directions of Arrival (DoA) in radians of shape `(B, D)`
        where `D` is the number of incident sources.
    S : Optional[torch.Tensor], default=None
        True source waveforms of shape `(B, D, T)`, complex-valued.
    V : Optional[torch.Tensor], default=None
        Additive noise waveforms of shape `(B, M, T)`, complex-valued.
    R_true : Optional[torch.Tensor], default=None
        Exact theoretical spatial covariance matrix of shape `(B, M, M)`.
        For narrowband signals: $R_{\\text{true}} = A R_s A^H + Q_n$.
    R_sample : Optional[torch.Tensor], default=None
        Empirical sample covariance matrix $\\hat{R} = \\frac{1}{T} X X^H$ of shape `(B, M, M)`.
        If None at initialization, can be computed via `compute_sample_covariance()`.
    snr_db : Optional[Union[float, torch.Tensor]], default=None
        Target signal-to-noise ratio in decibels (scalar or tensor of shape `(B,)`).
    freqs : Optional[Union[float, torch.Tensor]], default=None
        Carrier frequency, center frequency, or subband frequencies in Hertz.
    metadata : Dict[str, Any], default_factory=dict
        Additional metadata describing the generation scenario (e.g. sampling rate,
        modulation scheme, coherence parameters, array type).
    """

    X: torch.Tensor
    angles: torch.Tensor
    S: Optional[torch.Tensor] = None
    V: Optional[torch.Tensor] = None
    R_true: Optional[torch.Tensor] = None
    R_sample: Optional[torch.Tensor] = None
    snr_db: Optional[Union[float, torch.Tensor]] = None
    freqs: Optional[Union[float, torch.Tensor]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate tensor shapes and compute sample covariance if missing."""
        if not isinstance(self.X, torch.Tensor):
            raise TypeError(f"X must be a torch.Tensor, got {type(self.X).__name__}")
        if not isinstance(self.angles, torch.Tensor):
            raise TypeError(f"angles must be a torch.Tensor, got {type(self.angles).__name__}")

        if self.X.ndim != 3:
            raise ValueError(f"Expected X to have shape (B, M, T), got {self.X.shape}")
        if self.angles.ndim != 2:
            raise ValueError(f"Expected angles to have shape (B, D), got {self.angles.shape}")
        if self.X.shape[0] != self.angles.shape[0]:
            raise ValueError(
                f"Batch dimension mismatch: X has {self.X.shape[0]}, angles has {self.angles.shape[0]}"
            )

        if self.S is not None:
            if self.S.ndim != 3 or self.S.shape[0] != self.batch_size or self.S.shape[1] != self.num_sources or self.S.shape[2] != self.num_snapshots:
                raise ValueError(
                    f"Expected S to have shape ({self.batch_size}, {self.num_sources}, {self.num_snapshots}), got {self.S.shape}"
                )

        if self.V is not None:
            if self.V.ndim != 3 or self.V.shape != self.X.shape:
                raise ValueError(f"Expected V to match X shape {self.X.shape}, got {self.V.shape}")

        if self.R_sample is None:
            self.compute_sample_covariance()

    @property
    def batch_size(self) -> int:
        """Number of batches $B$."""
        return self.X.shape[0]

    @property
    def num_sensors(self) -> int:
        """Number of array sensors $M$."""
        return self.X.shape[1]

    @property
    def num_snapshots(self) -> int:
        """Number of temporal snapshots $T$."""
        return self.X.shape[2]

    @property
    def num_sources(self) -> int:
        """Number of incident signal sources $D$."""
        return self.angles.shape[1]

    def compute_sample_covariance(self) -> torch.Tensor:
        """Computes and caches the empirical spatial sample covariance matrix.

        $$\\hat{R} = \\frac{1}{T} X X^H = \\frac{1}{T} \\sum_{t=1}^T X(t) X^H(t)$$

        Returns
        -------
        R_sample : torch.Tensor
            Sample covariance tensor of shape `(B, M, M)`.
        """
        # X: (B, M, T)
        # X.mH: (B, T, M)
        self.R_sample = torch.matmul(self.X, self.X.mH) / float(self.num_snapshots)
        return self.R_sample

    def measured_snr(self) -> torch.Tensor:
        """Computes empirical signal-to-noise ratio in decibels.

        $$\\text{SNR}_{\\text{meas}} = 10 \\log_{10}\\left(\\frac{P_{\\text{signal}}}{P_{\\text{noise}}}\\right)$$

        where:
        $$P_{\\text{signal}} = \\frac{1}{M T} \\|X - V\\|_F^2, \\quad P_{\\text{noise}} = \\frac{1}{M T} \\|V\\|_F^2$$

        Returns
        -------
        snr : torch.Tensor
            Empirical SNR per batch of shape `(B,)` in dB.
        """
        if self.V is None:
            raise ValueError("Cannot calculate measured SNR without true noise tensor V.")

        signal_component = self.X - self.V
        p_signal = torch.sum(signal_component.abs() ** 2, dim=(-2, -1)) / (self.num_sensors * self.num_snapshots)
        p_noise = torch.sum(self.V.abs() ** 2, dim=(-2, -1)) / (self.num_sensors * self.num_snapshots)

        eps = 1e-12
        snr = 10.0 * torch.log10(torch.clamp(p_signal, min=eps) / torch.clamp(p_noise, min=eps))
        return snr

    def to(self, device: Optional[Union[str, torch.device]] = None, dtype: Optional[torch.dtype] = None) -> SignalBatch:
        """Transfers batch tensors to target device and precision.

        Parameters
        ----------
        device : str or torch.device, optional
            Target computation device (e.g. 'cpu', 'cuda', 'mps').
        dtype : torch.dtype, optional
            Target floating/complex precision for measurements.

        Returns
        -------
        self : SignalBatch
            Updated SignalBatch instance.
        """
        def _transfer(t: Optional[torch.Tensor], is_complex: bool = False) -> Optional[torch.Tensor]:
            if t is None:
                return None
            target_dtype = dtype if (dtype is not None and (t.is_complex() == is_complex)) else None
            return t.to(device=device, dtype=target_dtype)

        self.X = _transfer(self.X, is_complex=True)
        self.angles = _transfer(self.angles, is_complex=False)
        self.S = _transfer(self.S, is_complex=True)
        self.V = _transfer(self.V, is_complex=True)
        self.R_true = _transfer(self.R_true, is_complex=True)
        self.R_sample = _transfer(self.R_sample, is_complex=True)
        if isinstance(self.snr_db, torch.Tensor):
            self.snr_db = _transfer(self.snr_db, is_complex=False)
        if isinstance(self.freqs, torch.Tensor):
            self.freqs = _transfer(self.freqs, is_complex=False)
        return self

    def detach(self) -> SignalBatch:
        """Detaches all tensors from autograd computational graphs."""
        def _det(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
            return t.detach() if t is not None else None

        self.X = _det(self.X)
        self.angles = _det(self.angles)
        self.S = _det(self.S)
        self.V = _det(self.V)
        self.R_true = _det(self.R_true)
        self.R_sample = _det(self.R_sample)
        if isinstance(self.snr_db, torch.Tensor):
            self.snr_db = _det(self.snr_db)
        if isinstance(self.freqs, torch.Tensor):
            self.freqs = _det(self.freqs)
        return self


class BaseSignalGenerator(ABC):
    """Abstract base class for array signal and measurement generators.

    Parameters
    ----------
    array : BaseArray
        Sensor array geometry defining element positions, aperture, and propagation speed.
    """

    def __init__(self, array: BaseArray) -> None:
        if not isinstance(array, BaseArray):
            raise TypeError(f"array must be an instance of BaseArray, got {type(array).__name__}")
        self.array = array

    @abstractmethod
    def generate(
        self,
        angles: Union[torch.Tensor, Sequence[float]],
        num_snapshots: int,
        **kwargs: Any,
    ) -> SignalBatch:
        """Synthesizes batched array measurements and ground truth.

        Parameters
        ----------
        angles : torch.Tensor or Sequence[float]
            DoA angles in radians of shape `(B, D)` or `(D,)`.
        num_snapshots : int
            Number of time snapshots $T$.

        Returns
        -------
        batch : SignalBatch
            Synthesized signal batch with measurements and covariance matrices.
        """
        pass

    def _format_angles(
        self,
        angles: Union[torch.Tensor, Sequence[float], Sequence[Sequence[float]]],
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Ensures DoA angles are a 2D float tensor of shape `(B, D)`.

        Parameters
        ----------
        angles : torch.Tensor or array-like
            Angles in radians.
        device : torch.device, optional
            Target device.
        dtype : torch.dtype, default=torch.float32
            Target floating point type.

        Returns
        -------
        angles_tensor : torch.Tensor
            2D tensor of shape `(B, D)`.
        """
        if device is None:
            device = self.array.positions.device

        if not isinstance(angles, torch.Tensor):
            angles = torch.tensor(angles, dtype=dtype, device=device)
        else:
            angles = angles.to(device=device, dtype=dtype)

        if angles.ndim == 1:
            angles = angles.unsqueeze(0)  # (1, D)
        elif angles.ndim != 2:
            raise ValueError(f"angles must have 1 or 2 dimensions (B, D), got shape {angles.shape}")

        return angles

    def _compute_delays(
        self,
        angles: torch.Tensor,
        angle_domain: str = "broadside",
    ) -> torch.Tensor:
        """Computes relative sensor arrival time delays $\\tau_{b, d, m}$ in seconds.

        For each source $d$ at sensor $m$:
        $$\\tau_{m, d} = \\frac{\\mathbf{r}_m \\cdot \\mathbf{u}(\\theta_d)}{c}$$

        Parameters
        ----------
        angles : torch.Tensor
            DoA angles in radians of shape `(B, D)`.
        angle_domain : str, default="broadside"
            Angle convention ("broadside" or "azimuth").

        Returns
        -------
        delays : torch.Tensor
            Delays in seconds of shape `(B, D, M)`.
        """
        B, D = angles.shape
        M = self.array.num_sensors
        c = self.array.c

        # If array is UniformLinearArray:
        if hasattr(self.array, "element_indices") and hasattr(self.array, "d"):
            # ULA axis projection
            if angle_domain == "broadside":
                proj = torch.sin(angles)  # (B, D)
            elif angle_domain == "azimuth":
                proj = torch.cos(angles)  # (B, D)
            else:
                raise ValueError(f"Unknown angle_domain '{angle_domain}'")

            m = self.array.element_indices  # (M,)
            # tau = (d / c) * m * proj
            # proj: (B, D, 1), m: (1, 1, M) -> (B, D, M)
            delays = (self.array.d / c) * (proj.unsqueeze(-1) * m.view(1, 1, M))
            return delays

        # General array: construct unit vector u(theta)
        # Assuming angles in xy-plane:
        if angle_domain == "broadside":
            # Broadside psi=0 is along +y (perpendicular to x-axis)
            ux = torch.sin(angles)
            uy = torch.cos(angles)
        else:
            # Azimuth theta=0 is along +x
            ux = torch.cos(angles)
            uy = torch.sin(angles)

        uz = torch.zeros_like(ux)
        # u: (B, D, 3)
        u = torch.stack([ux, uy, uz], dim=-1)

        # BaseArray.delays_from_unit_vectors takes (*batch, 3) and returns (*batch, M)
        # Here u has shape (B, D, 3), returning (B, D, M)
        return self.array.delays_from_unit_vectors(u)

    def _compute_steering_vector(
        self,
        angles: torch.Tensor,
        freqs: Optional[Union[float, torch.Tensor]] = None,
        angle_domain: str = "broadside",
    ) -> torch.Tensor:
        """Computes array steering vectors adapting to array-specific signatures.

        Parameters
        ----------
        angles : torch.Tensor
            DoA angles in radians.
        freqs : float or torch.Tensor, optional
            Frequency in Hertz.
        angle_domain : str, default="broadside"
            Angle convention ("broadside" or "azimuth").

        Returns
        -------
        steering_vec : torch.Tensor
            Steering vector tensor.
        """
        import inspect
        sig = inspect.signature(self.array.steering_vector)
        kwargs: Dict[str, Any] = {}
        if "freqs" in sig.parameters:
            kwargs["freqs"] = freqs
        if "angle_domain" in sig.parameters:
            kwargs["angle_domain"] = angle_domain
        return self.array.steering_vector(angles, **kwargs)

    def _setup_generator(
        self,
        seed: Optional[int] = None,
        generator: Optional[torch.Generator] = None,
        device: Optional[torch.device] = None,
    ) -> Optional[torch.Generator]:
        """Sets up a PyTorch random number generator for reproducible sampling."""
        if generator is not None:
            return generator
        if seed is not None:
            # PyTorch Generator for CPU or CUDA
            dev_str = "cpu" if device is None or device.type == "mps" else device.type
            gen = torch.Generator(device=dev_str)
            gen.manual_seed(seed)
            return gen
        return None
