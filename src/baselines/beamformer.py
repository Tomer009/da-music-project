"""Classical spatial beamformers: Conventional (Bartlett) and MVDR (Capon).

Provides:
- `ConventionalBeamformer`: Classical Bartlett spatial delay-and-sum beamformer:
  $$P_{\\text{CBF}}(\\psi) = \\frac{a(\\psi)^H R a(\\psi)}{\\|a(\\psi)\\|^2}$$
- `MVDRBeamformer`: Minimum Variance Distortionless Response (Capon) beamformer:
  $$P_{\\text{MVDR}}(\\psi) = \\frac{1}{a(\\psi)^H R_{\\text{reg}}^{-1} a(\\psi)}$$
Both modules are fully vectorized across batch and angular search grids via `torch.einsum`.
"""

from __future__ import annotations

from typing import Optional, Union, Tuple, Literal
import math
import torch
import torch.nn as nn

from src.arrays.base import BaseArray
from src.signals.base import SignalBatch


def extract_spectrum_peaks(
    spectrum: torch.Tensor,
    grid: torch.Tensor,
    num_sources: int,
    refine_peaks: bool = False,
) -> torch.Tensor:
    """Extracts $D$ largest local maxima from spatial spectrum.

    Parameters
    ----------
    spectrum : torch.Tensor
        Spatial spectrum of shape `(B, N_g)`.
    grid : torch.Tensor
        Angular evaluation grid `(N_g,)`.
    num_sources : int
        Number of peaks $D$ to extract.
    refine_peaks : bool, default=False
        Whether to apply parabolic interpolation for sub-bin peak localization.

    Returns
    -------
    estimated_angles : torch.Tensor
        Estimated DoAs of shape `(B, D)`, sorted in ascending order.
    """
    B, N_g = spectrum.shape
    D = num_sources

    is_peak = torch.zeros_like(spectrum, dtype=torch.bool)
    if N_g >= 3:
        is_peak[:, 1:-1] = (spectrum[:, 1:-1] > spectrum[:, :-2]) & (
            spectrum[:, 1:-1] > spectrum[:, 2:]
        )
        is_peak[:, 0] = spectrum[:, 0] > spectrum[:, 1]
        is_peak[:, -1] = spectrum[:, -1] > spectrum[:, -2]
    else:
        is_peak[:] = True

    grid_step = (grid[-1] - grid[0]) / float(N_g - 1) if N_g > 1 else torch.tensor(0.0)
    batch_estimates = []

    for b in range(B):
        peak_indices = torch.nonzero(is_peak[b], as_tuple=True)[0]

        if len(peak_indices) >= D:
            peak_heights = spectrum[b, peak_indices]
            top_peak_order = torch.argsort(peak_heights, descending=True)[:D]
            chosen_indices = peak_indices[top_peak_order]
        elif len(peak_indices) > 0:
            chosen = list(peak_indices.tolist())
            top_all = torch.argsort(spectrum[b], descending=True)
            for idx in top_all.tolist():
                if idx not in chosen:
                    chosen.append(idx)
                if len(chosen) == D:
                    break
            chosen_indices = torch.tensor(chosen, dtype=torch.int64, device=grid.device)
        else:
            chosen_indices = torch.topk(spectrum[b], k=min(D, N_g)).indices

        angles_b = grid[chosen_indices]

        if refine_peaks and N_g >= 3:
            refined = []
            for idx, angle in zip(chosen_indices, angles_b):
                if 1 <= idx.item() < N_g - 1:
                    y0 = torch.log(torch.clamp(spectrum[b, idx - 1], min=1e-12))
                    y1 = torch.log(torch.clamp(spectrum[b, idx], min=1e-12))
                    y2 = torch.log(torch.clamp(spectrum[b, idx + 1], min=1e-12))
                    denom_p = y0 - 2.0 * y1 + y2
                    if torch.abs(denom_p) > 1e-7:
                        delta = 0.5 * (y0 - y2) / denom_p
                        delta = torch.clamp(delta, -0.5, 0.5)
                        refined.append(angle + delta * grid_step)
                    else:
                        refined.append(angle)
                else:
                    refined.append(angle)
            angles_b = torch.stack(refined)

        angles_sorted, _ = torch.sort(angles_b)
        batch_estimates.append(angles_sorted)

    return torch.stack(batch_estimates, dim=0)


class ConventionalBeamformer(nn.Module):
    """Conventional (Bartlett) Beamformer for spatial power spectrum estimation.

    Evaluates the spatial power spectrum:
    $$P_{\\text{CBF}}(\\psi) = \\frac{a(\\psi)^H R a(\\psi)}{\\|a(\\psi)\\|^2}$$
    where $R$ is the spatial covariance matrix and $a(\\psi)$ is the steering vector.

    Parameters
    ----------
    array : BaseArray
        Sensor array geometry.
    num_sources : Optional[int], default=None
        Number of sources $D$ to detect.
    grid : Optional[torch.Tensor], default=None
        Angular evaluation grid in radians.
    num_grid_points : int, default=361
        Default grid resolution.
    angle_domain : Literal["broadside", "azimuth"], default="broadside"
        Angle domain.
    refine_peaks : bool, default=False
        Whether to refine peaks with sub-bin parabolic interpolation.
    """

    def __init__(
        self,
        array: BaseArray,
        num_sources: Optional[int] = None,
        grid: Optional[torch.Tensor] = None,
        num_grid_points: int = 361,
        angle_domain: Literal["broadside", "azimuth"] = "broadside",
        refine_peaks: bool = False,
    ) -> None:
        super().__init__()
        self.array = array
        self.num_sources = num_sources
        self.num_grid_points = num_grid_points
        self.angle_domain = angle_domain
        self.refine_peaks = refine_peaks

        if grid is None:
            if angle_domain == "broadside":
                grid = torch.linspace(-math.pi / 2.0, math.pi / 2.0, self.num_grid_points)
            else:
                grid = torch.linspace(-math.pi, math.pi, self.num_grid_points)
        else:
            if not isinstance(grid, torch.Tensor):
                grid = torch.tensor(grid, dtype=torch.float32)
        self.register_buffer("grid", grid.to(dtype=torch.float32))

    def compute_spectrum(
        self,
        R: torch.Tensor,
        grid: Optional[torch.Tensor] = None,
        freqs: Optional[Union[float, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Computes Bartlett beamformer power spectrum across angular grid."""
        if R.ndim == 2:
            R = R.unsqueeze(0)

        eval_grid = self.grid if grid is None else grid.to(device=R.device, dtype=torch.float32)
        A = self.array.steering_vector(eval_grid, freqs=freqs, angle_domain=self.angle_domain)
        if A.device != R.device:
            A = A.to(device=R.device)

        # quad[b, g] = a(g)^H R[b] a(g)
        quad = torch.einsum("gm, bmn, gn -> bg", A.conj(), R, A).real
        norm_sq = torch.sum(A.real ** 2 + A.imag ** 2, dim=-1)  # (N_g,)

        spectrum = quad / norm_sq.unsqueeze(0)
        return spectrum, eval_grid

    def forward(
        self,
        input_data: Union[torch.Tensor, SignalBatch],
        num_sources: Optional[int] = None,
        grid: Optional[torch.Tensor] = None,
        freqs: Optional[Union[float, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Runs Bartlett beamformer DoA estimation."""
        if isinstance(input_data, SignalBatch):
            num_sources = num_sources or input_data.num_sources
            R = input_data.R_sample if input_data.R_sample is not None else torch.matmul(input_data.X, input_data.X.mH) / input_data.num_snapshots
            freqs = freqs or input_data.freqs
        elif isinstance(input_data, torch.Tensor):
            if input_data.ndim == 2:
                if input_data.shape[0] == input_data.shape[1] == self.array.num_sensors:
                    R = input_data.unsqueeze(0)
                else:
                    R = (torch.matmul(input_data, input_data.mH) / float(input_data.shape[-1])).unsqueeze(0)
            elif input_data.ndim == 3:
                if input_data.shape[1] == input_data.shape[2] == self.array.num_sensors:
                    R = input_data
                else:
                    R = torch.matmul(input_data, input_data.mH) / float(input_data.shape[-1])
            else:
                raise ValueError(f"Unsupported tensor shape {input_data.shape}.")
        else:
            raise TypeError(f"Unsupported input type: {type(input_data).__name__}.")

        D = num_sources or self.num_sources
        if D is None:
            raise ValueError("num_sources must be specified.")

        spectrum, eval_grid = self.compute_spectrum(R, grid=grid, freqs=freqs)
        estimated_angles = extract_spectrum_peaks(
            spectrum=spectrum,
            grid=eval_grid,
            num_sources=D,
            refine_peaks=self.refine_peaks,
        )
        return estimated_angles, spectrum


class MVDRBeamformer(nn.Module):
    """Minimum Variance Distortionless Response (MVDR / Capon) Beamformer.

    Computes Capon's high-resolution beamformer power spectrum:
    $$P_{\\text{MVDR}}(\\psi) = \\frac{1}{a(\\psi)^H R_{\\text{reg}}^{-1} a(\\psi)}$$
    with diagonal loading $R_{\\text{reg}} = R + \\epsilon \\operatorname{Tr}(R) I$
    for numerical invertibility.

    Parameters
    ----------
    array : BaseArray
        Sensor array geometry.
    num_sources : Optional[int], default=None
        Number of sources $D$ to extract.
    diagonal_loading : float, default=1e-4
        Regularization factor added to diagonal of covariance matrix before inversion.
    grid : Optional[torch.Tensor], default=None
        Angular evaluation grid.
    num_grid_points : int, default=361
        Default grid resolution.
    angle_domain : Literal["broadside", "azimuth"], default="broadside"
        Angle domain.
    refine_peaks : bool, default=False
        Whether to refine peaks with sub-bin parabolic interpolation.
    """

    def __init__(
        self,
        array: BaseArray,
        num_sources: Optional[int] = None,
        diagonal_loading: float = 1e-4,
        grid: Optional[torch.Tensor] = None,
        num_grid_points: int = 361,
        angle_domain: Literal["broadside", "azimuth"] = "broadside",
        refine_peaks: bool = False,
    ) -> None:
        super().__init__()
        self.array = array
        self.num_sources = num_sources
        self.diagonal_loading = float(diagonal_loading)
        self.num_grid_points = num_grid_points
        self.angle_domain = angle_domain
        self.refine_peaks = refine_peaks

        if grid is None:
            if angle_domain == "broadside":
                grid = torch.linspace(-math.pi / 2.0, math.pi / 2.0, self.num_grid_points)
            else:
                grid = torch.linspace(-math.pi, math.pi, self.num_grid_points)
        else:
            if not isinstance(grid, torch.Tensor):
                grid = torch.tensor(grid, dtype=torch.float32)
        self.register_buffer("grid", grid.to(dtype=torch.float32))

    def compute_spectrum(
        self,
        R: torch.Tensor,
        grid: Optional[torch.Tensor] = None,
        freqs: Optional[Union[float, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Computes Capon MVDR spatial spectrum."""
        if R.ndim == 2:
            R = R.unsqueeze(0)

        B, M, _ = R.shape
        eval_grid = self.grid if grid is None else grid.to(device=R.device, dtype=torch.float32)

        # Diagonal loading: R_reg = R + delta * I
        eye = torch.eye(M, dtype=R.dtype, device=R.device).unsqueeze(0)
        # Scale loading by trace / M for robustness across SNR levels
        trace = torch.diagonal(R, dim1=-2, dim2=-1).real.sum(dim=-1, keepdim=True).unsqueeze(-1) / float(M)
        delta = torch.clamp(trace * self.diagonal_loading, min=1e-8)
        R_reg = R + delta * eye

        # Inverse of regularized covariance
        R_inv = torch.linalg.inv(R_reg)

        A = self.array.steering_vector(eval_grid, freqs=freqs, angle_domain=self.angle_domain)
        if A.device != R.device:
            A = A.to(device=R.device)

        # Denominator: a^H R^-1 a
        quad = torch.einsum("gm, bmn, gn -> bg", A.conj(), R_inv, A).real
        spectrum = 1.0 / torch.clamp(quad, min=1e-12)
        return spectrum, eval_grid

    def forward(
        self,
        input_data: Union[torch.Tensor, SignalBatch],
        num_sources: Optional[int] = None,
        grid: Optional[torch.Tensor] = None,
        freqs: Optional[Union[float, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Runs MVDR / Capon beamformer DoA estimation."""
        if isinstance(input_data, SignalBatch):
            num_sources = num_sources or input_data.num_sources
            R = input_data.R_sample if input_data.R_sample is not None else torch.matmul(input_data.X, input_data.X.mH) / input_data.num_snapshots
            freqs = freqs or input_data.freqs
        elif isinstance(input_data, torch.Tensor):
            if input_data.ndim == 2:
                if input_data.shape[0] == input_data.shape[1] == self.array.num_sensors:
                    R = input_data.unsqueeze(0)
                else:
                    R = (torch.matmul(input_data, input_data.mH) / float(input_data.shape[-1])).unsqueeze(0)
            elif input_data.ndim == 3:
                if input_data.shape[1] == input_data.shape[2] == self.array.num_sensors:
                    R = input_data
                else:
                    R = torch.matmul(input_data, input_data.mH) / float(input_data.shape[-1])
            else:
                raise ValueError(f"Unsupported tensor shape {input_data.shape}.")
        else:
            raise TypeError(f"Unsupported input type: {type(input_data).__name__}.")

        D = num_sources or self.num_sources
        if D is None:
            raise ValueError("num_sources must be specified.")

        spectrum, eval_grid = self.compute_spectrum(R, grid=grid, freqs=freqs)
        estimated_angles = extract_spectrum_peaks(
            spectrum=spectrum,
            grid=eval_grid,
            num_sources=D,
            refine_peaks=self.refine_peaks,
        )
        return estimated_angles, spectrum
