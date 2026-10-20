"""Classical MUltiple SIgnal Classification (MUSIC) baseline algorithm.

Implements model-based narrowband MUSIC for arbitrary sensor array geometries:
- Exact Hermitian eigendecomposition via `torch.linalg.eigh`.
- Noise subspace projection $E_N = V[:, :, :M-D]$ using ascending eigenvalue ordering.
- Fully vectorized spatial pseudo-spectrum computation across angular grid:
  $$P(\\psi) = \\frac{1}{\\|E_N^H a(\\psi)\\|^2} = \\frac{1}{a(\\psi)^H E_N E_N^H a(\\psi)}$$
  using `torch.einsum` with zero Python loops over angles or batches.
- Robust peak finder extracting the $D$ largest local maxima.
"""

from __future__ import annotations

from typing import Optional, Union, Tuple, Literal
import math
import torch
import torch.nn as nn

from src.arrays.base import BaseArray
from src.signals.base import SignalBatch


class ClassicalMUSIC(nn.Module):
    """Classical Narrowband MUSIC algorithm for Direction of Arrival (DoA) estimation.

    Parameters
    ----------
    array : BaseArray
        Sensor array geometry defining element layout, reference wavelength, and steering vectors.
    num_sources : Optional[int], default=None
        Number of incident signal sources $D$. If None, must be provided in `forward()` or
        inferred from input `SignalBatch`.
    grid : Optional[torch.Tensor], default=None
        Angular evaluation grid in radians. If None, defaults to `num_grid_points`
        linearly spaced points in $[-\\pi/2, \\pi/2]$ for broadside or $[-\\pi, \\pi]$ for azimuth.
    num_grid_points : int, default=361
        Number of points in the default angular search grid if `grid` is None.
    angle_domain : Literal["broadside", "azimuth"], default="broadside"
        Angle convention for steering vector evaluation.
    refine_peaks : bool, default=False
        If True, applies parabolic sub-bin interpolation to refine peak angle estimates.
    eps : float, default=1e-12
        Small denominator regularizer to prevent division by zero in the pseudo-spectrum.
    """

    def __init__(
        self,
        array: BaseArray,
        num_sources: Optional[int] = None,
        grid: Optional[torch.Tensor] = None,
        num_grid_points: int = 361,
        angle_domain: Literal["broadside", "azimuth"] = "broadside",
        refine_peaks: bool = False,
        eps: float = 1e-12,
    ) -> None:
        super().__init__()
        self.array = array
        self.num_sources = num_sources
        self.num_grid_points = int(num_grid_points)
        self.angle_domain = angle_domain
        self.refine_peaks = refine_peaks
        self.eps = float(eps)

        # Register default grid as a buffer
        if grid is None:
            if angle_domain == "broadside":
                grid = torch.linspace(-math.pi / 2.0, math.pi / 2.0, self.num_grid_points)
            else:
                grid = torch.linspace(-math.pi, math.pi, self.num_grid_points)
        else:
            if not isinstance(grid, torch.Tensor):
                grid = torch.tensor(grid, dtype=torch.float32)

        self.register_buffer("grid", grid.to(dtype=torch.float32))

    @staticmethod
    def compute_sample_covariance(X: torch.Tensor) -> torch.Tensor:
        """Computes empirical sample spatial covariance matrix $\\hat{R} = \\frac{1}{T} X X^H$.

        Parameters
        ----------
        X : torch.Tensor
            Sensor array measurements of shape `(B, M, T)` or `(M, T)`.

        Returns
        -------
        R : torch.Tensor
            Hermitian sample covariance matrix of shape `(B, M, M)`.
        """
        if X.ndim == 2:
            X = X.unsqueeze(0)
        elif X.ndim != 3:
            raise ValueError(f"Expected 2D (M, T) or 3D (B, M, T) signal tensor, got {X.shape}.")

        T = X.shape[-1]
        if T == 0:
            raise ValueError("Number of snapshots T must be greater than 0.")

        return torch.matmul(X, X.mH) / float(T)

    def compute_pseudo_spectrum(
        self,
        R: torch.Tensor,
        num_sources: int,
        grid: Optional[torch.Tensor] = None,
        freqs: Optional[Union[float, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Computes spatial pseudo-spectrum $P(\\psi)$ over the angular grid via `torch.einsum`.

        Parameters
        ----------
        R : torch.Tensor
            Spatial covariance matrix of shape `(B, M, M)` or `(M, M)`.
        num_sources : int
            Number of incident sources $D$.
        grid : Optional[torch.Tensor], default=None
            Angular grid. If None, uses `self.grid`.
        freqs : Optional[Union[float, torch.Tensor]], default=None
            Evaluation frequency in Hz. If None, uses array reference wavelength.

        Returns
        -------
        spectrum : torch.Tensor
            Spatial pseudo-spectrum of shape `(B, N_g)`.
        grid : torch.Tensor
            Angular grid tensor of shape `(N_g,)`.
        """
        if R.ndim == 2:
            R = R.unsqueeze(0)
        elif R.ndim != 3:
            raise ValueError(f"Expected 2D (M, M) or 3D (B, M, M) covariance matrix, got {R.shape}.")

        B, M, M_col = R.shape
        if M != M_col:
            raise ValueError(f"Covariance matrix must be square (M, M), got ({M}, {M_col}).")

        if num_sources >= M:
            raise ValueError(
                f"Number of sources D={num_sources} must be strictly less than sensors M={M}."
            )

        if grid is None:
            grid = self.grid
        else:
            grid = grid.to(device=R.device, dtype=torch.float32)

        # Hermitian eigensolver: eigvals ascending, eigvals[0] <= ... <= eigvals[M-1]
        # Noise subspace eigenvectors correspond to the M - D smallest eigenvalues: V[:, :, :M-D]
        eigvals, eigvecs = torch.linalg.eigh(R)
        E_N = eigvecs[..., : M - num_sources]  # (B, M, M - D)

        # Evaluate steering matrix across all grid points: A has shape (N_g, M)
        A = self.array.steering_vector(grid, freqs=freqs, angle_domain=self.angle_domain)
        if A.device != R.device:
            A = A.to(device=R.device)

        # Fully vectorized projection across batch, grid, and noise subspace:
        # proj[b, g, k] = sum_m E_N^*(b, m, k) * A(g, m)
        proj = torch.einsum("bmk, gm -> bgk", E_N.conj(), A)

        # Power in noise subspace: ||E_N^H a(psi)||^2
        denom = torch.sum(proj.real ** 2 + proj.imag ** 2, dim=-1)  # (B, N_g)

        # Pseudo-spectrum P(psi) = 1 / ||E_N^H a(psi)||^2
        spectrum = 1.0 / torch.clamp(denom, min=self.eps)

        return spectrum, grid

    def find_peaks(
        self,
        spectrum: torch.Tensor,
        grid: torch.Tensor,
        num_sources: int,
    ) -> torch.Tensor:
        """Extracts the $D$ largest local maxima from the spatial pseudo-spectrum.

        Parameters
        ----------
        spectrum : torch.Tensor
            Pseudo-spectrum of shape `(B, N_g)`.
        grid : torch.Tensor
            Angular grid of shape `(N_g,)`.
        num_sources : int
            Number of peaks $D$ to extract.

        Returns
        -------
        estimated_angles : torch.Tensor
            Estimated source angles of shape `(B, D)`, sorted in ascending angular order.
        """
        B, N_g = spectrum.shape
        D = num_sources

        # Vectorized internal local maxima detection:
        # S[i] > S[i-1] and S[i] > S[i+1]
        is_peak = torch.zeros_like(spectrum, dtype=torch.bool)
        if N_g >= 3:
            is_peak[:, 1:-1] = (spectrum[:, 1:-1] > spectrum[:, :-2]) & (
                spectrum[:, 1:-1] > spectrum[:, 2:]
            )
            # Boundary peaks
            is_peak[:, 0] = spectrum[:, 0] > spectrum[:, 1]
            is_peak[:, -1] = spectrum[:, -1] > spectrum[:, -2]
        else:
            is_peak[:] = True

        batch_estimates = []
        grid_step = (grid[-1] - grid[0]) / float(N_g - 1) if N_g > 1 else torch.tensor(0.0)

        for b in range(B):
            peak_indices = torch.nonzero(is_peak[b], as_tuple=True)[0]

            if len(peak_indices) >= D:
                # Rank local maxima by pseudo-spectrum peak height
                peak_heights = spectrum[b, peak_indices]
                top_peak_order = torch.argsort(peak_heights, descending=True)[:D]
                chosen_indices = peak_indices[top_peak_order]
            elif len(peak_indices) > 0:
                # Fewer than D local maxima found (e.g. low SNR / coherent collapse).
                # Take all found local maxima, then supplement with global topk values
                chosen = list(peak_indices.tolist())
                top_all = torch.argsort(spectrum[b], descending=True)
                for idx in top_all.tolist():
                    if idx not in chosen:
                        chosen.append(idx)
                    if len(chosen) == D:
                        break
                chosen_indices = torch.tensor(chosen, dtype=torch.int64, device=grid.device)
            else:
                # Fallback: top-D values in entire spectrum
                chosen_indices = torch.topk(spectrum[b], k=min(D, N_g)).indices

            angles_b = grid[chosen_indices]

            if self.refine_peaks and N_g >= 3:
                # Sub-bin parabolic interpolation: delta = 0.5 * (y0 - y2) / (y0 - 2*y1 + y2)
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

            # Sort estimated angles in ascending order
            angles_sorted, _ = torch.sort(angles_b)
            batch_estimates.append(angles_sorted)

        return torch.stack(batch_estimates, dim=0)

    def forward(
        self,
        input_data: Union[torch.Tensor, SignalBatch],
        num_sources: Optional[int] = None,
        grid: Optional[torch.Tensor] = None,
        freqs: Optional[Union[float, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Performs classical MUSIC DoA estimation.

        Parameters
        ----------
        input_data : Union[torch.Tensor, SignalBatch]
            Input data, which can be:
            - `SignalBatch` instance (uses `R_sample` or computes from `X`).
            - Sensor measurement tensor `X` of shape `(B, M, T)` or `(M, T)`.
            - Spatial covariance matrix `R` of shape `(B, M, M)` or `(M, M)`.
        num_sources : Optional[int], default=None
            Number of incident sources $D$. If None, infers from `self.num_sources` or `input_data`.
        grid : Optional[torch.Tensor], default=None
            Custom angular grid. If None, uses `self.grid`.
        freqs : Optional[Union[float, torch.Tensor]], default=None
            Carrier frequency for steering vector computation.

        Returns
        -------
        estimated_angles : torch.Tensor
            Estimated source DoAs in radians of shape `(B, D)`.
        spectrum : torch.Tensor
            Spatial pseudo-spectrum of shape `(B, N_g)`.
        """
        # Parse inputs
        if isinstance(input_data, SignalBatch):
            if num_sources is None:
                num_sources = input_data.num_sources
            if input_data.R_sample is not None:
                R = input_data.R_sample
            else:
                R = self.compute_sample_covariance(input_data.X)
            if freqs is None and input_data.freqs is not None:
                freqs = input_data.freqs
        elif isinstance(input_data, torch.Tensor):
            if input_data.ndim == 2:
                # Shape (M, T) or (M, M)
                if input_data.shape[0] == input_data.shape[1] and input_data.shape[0] == self.array.num_sensors:
                    R = input_data.unsqueeze(0)
                else:
                    R = self.compute_sample_covariance(input_data)
            elif input_data.ndim == 3:
                # Shape (B, M, T) or (B, M, M)
                if input_data.shape[1] == input_data.shape[2] and input_data.shape[1] == self.array.num_sensors:
                    R = input_data
                else:
                    R = self.compute_sample_covariance(input_data)
            else:
                raise ValueError(f"Unsupported tensor shape {input_data.shape}.")
        else:
            raise TypeError(f"Unsupported input type: {type(input_data).__name__}.")

        if num_sources is None:
            if self.num_sources is not None:
                num_sources = self.num_sources
            else:
                raise ValueError(
                    "num_sources must be provided either at initialization, in SignalBatch, or in forward()."
                )

        spectrum, eval_grid = self.compute_pseudo_spectrum(
            R=R,
            num_sources=num_sources,
            grid=grid,
            freqs=freqs,
        )

        estimated_angles = self.find_peaks(
            spectrum=spectrum,
            grid=eval_grid,
            num_sources=num_sources,
        )

        return estimated_angles, spectrum
