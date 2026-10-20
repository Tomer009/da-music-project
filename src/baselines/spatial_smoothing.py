"""Spatially Smoothed MUSIC for coherent source resolution.

Implements Forward Spatial Smoothing (FSS) and Forward-Backward Spatial Smoothing (FBSS)
for Uniform Linear Arrays (ULA). Restores the rank of the signal covariance matrix
when incident sources are coherent or highly correlated (e.g. specular multipath),
enabling MUSIC to resolve up to $D < P$ coherent signals.
"""

from __future__ import annotations

from typing import Optional, Union, Tuple, Literal
import math
import torch
import torch.nn as nn

from src.arrays.ula import UniformLinearArray
from src.signals.base import SignalBatch
from .classical_music import ClassicalMUSIC


class SpatiallySmoothedMUSIC(nn.Module):
    """Spatially Smoothed MUSIC algorithm for coherent source direction finding.

    In the presence of coherent multipath sources, the source covariance matrix $R_s$ drops
    rank, causing standard subspace methods like Classical MUSIC to fail.
    Spatial smoothing partitions an $M$-element ULA into $L = M - P + 1$ overlapping subarrays
    of size $P$. Averaging the subarray covariance matrices restores full rank:

    1. **Forward Spatial Smoothing (FSS)**:
       $$R_f = \\frac{1}{L} \\sum_{l=0}^{L-1} R[l : l+P, l : l+P]$$
       Restores rank for up to $D \\le L$ coherent sources (requires $P > D$).

    2. **Forward-Backward Spatial Smoothing (FBSS)**:
       $$R_b = \\Pi R_f^* \\Pi = \\operatorname{flip}(R_f^*, \\text{dims}=(-2, -1))$$
       $$R_{fb} = \\frac{1}{2} (R_f + R_b)$$
       Restores rank for up to $D \\le 2L$ coherent sources using exchange matrix $\\Pi$.

    Parameters
    ----------
    array : UniformLinearArray
        Uniform Linear Array geometry. Must be a ULA to guarantee spatial shift invariance.
    subarray_size : Optional[int], default=None
        Number of sensors $P$ in each subarray ($D < P \\le M$). If None, defaults to
        $P = M - \\lfloor D / 2 \\rfloor$ for FBSS, or $P = M - D + 1$ for FSS when $D$ is known,
        or $\\lfloor 3M / 4 \\rfloor$.
    mode : Literal["forward", "forward_backward"], default="forward_backward"
        Smoothing strategy: `"forward"` for FSS or `"forward_backward"` for FBSS.
    num_sources : Optional[int], default=None
        Number of incident sources $D$.
    grid : Optional[torch.Tensor], default=None
        Angular evaluation grid in radians.
    num_grid_points : int, default=361
        Default angular grid size if `grid` is None.
    angle_domain : Literal["broadside", "azimuth"], default="broadside"
        Angle convention.
    refine_peaks : bool, default=False
        Whether to refine discrete peaks via parabolic interpolation.
    """

    def __init__(
        self,
        array: UniformLinearArray,
        subarray_size: Optional[int] = None,
        mode: Literal["forward", "forward_backward"] = "forward_backward",
        num_sources: Optional[int] = None,
        grid: Optional[torch.Tensor] = None,
        num_grid_points: int = 361,
        angle_domain: Literal["broadside", "azimuth"] = "broadside",
        refine_peaks: bool = False,
    ) -> None:
        super().__init__()
        if not isinstance(array, UniformLinearArray):
            raise TypeError(
                f"SpatiallySmoothedMUSIC requires a UniformLinearArray, got {type(array).__name__}."
            )

        self.array = array
        self.subarray_size = subarray_size
        if mode not in ("forward", "forward_backward"):
            raise ValueError(f"mode must be 'forward' or 'forward_backward', got '{mode}'.")
        self.mode = mode
        self.num_sources = num_sources
        self.num_grid_points = num_grid_points
        self.angle_domain = angle_domain
        self.refine_peaks = refine_peaks

        # Register default grid
        if grid is None:
            if angle_domain == "broadside":
                grid = torch.linspace(-math.pi / 2.0, math.pi / 2.0, self.num_grid_points)
            else:
                grid = torch.linspace(-math.pi, math.pi, self.num_grid_points)
        else:
            if not isinstance(grid, torch.Tensor):
                grid = torch.tensor(grid, dtype=torch.float32)
        self.register_buffer("grid", grid.to(dtype=torch.float32))

        # Virtual subarray instance cache
        self._virtual_music_cache: dict[int, ClassicalMUSIC] = {}

    def _get_subarray_size(self, num_sources: int) -> int:
        """Determines subarray size P."""
        M = self.array.num_sensors
        if self.subarray_size is not None:
            P = self.subarray_size
        else:
            if self.mode == "forward_backward":
                # For FBSS, L >= ceil(D / 2) is sufficient.
                # Choose P = M - ceil(D / 2) + 1 capped to maintain P > D
                L_min = max(1, math.ceil(num_sources / 2.0))
                P = M - L_min + 1
            else:
                # For forward smoothing, L >= D
                P = M - num_sources + 1

            # Ensure D < P <= M
            P = max(num_sources + 1, min(M, P))

        if P <= num_sources:
            raise ValueError(
                f"Subarray size P={P} must be strictly greater than number of sources D={num_sources}."
            )
        if P > M:
            raise ValueError(
                f"Subarray size P={P} cannot exceed total array sensor elements M={M}."
            )
        return P

    def _get_virtual_music(self, P: int) -> ClassicalMUSIC:
        """Instantiates or retrieves cached ClassicalMUSIC for a P-element subarray."""
        if P not in self._virtual_music_cache:
            sub_ula = UniformLinearArray(
                num_sensors=P,
                d=self.array.d,
                wavelength=self.array.wavelength,
                c=self.array.c,
            ).to(self.grid.device)
            music = ClassicalMUSIC(
                array=sub_ula,
                num_sources=self.num_sources,
                grid=self.grid,
                angle_domain=self.angle_domain,
                refine_peaks=self.refine_peaks,
            ).to(self.grid.device)
            self._virtual_music_cache[P] = music
        else:
            self._virtual_music_cache[P] = self._virtual_music_cache[P].to(self.grid.device)
        return self._virtual_music_cache[P]

    def smooth_covariance(
        self,
        R: torch.Tensor,
        P: int,
        mode: Literal["forward", "forward_backward"] = "forward_backward",
    ) -> torch.Tensor:
        """Applies spatial smoothing to covariance matrix $R$.

        Parameters
        ----------
        R : torch.Tensor
            Spatial covariance matrix of shape `(B, M, M)`.
        P : int
            Subarray size ($P \\le M$).
        mode : Literal["forward", "forward_backward"], default="forward_backward"
            Smoothing mode.

        Returns
        -------
        R_smoothed : torch.Tensor
            Smoothed covariance matrix of shape `(B, P, P)`.
        """
        B, M, _ = R.shape
        L = M - P + 1  # Number of subarrays

        # Forward smoothing: average over all L overlapping subarrays
        blocks = torch.stack([R[:, l : l + P, l : l + P] for l in range(L)], dim=0)
        R_f = torch.mean(blocks, dim=0)  # (B, P, P)

        if mode == "forward":
            return R_f

        # Forward-Backward Spatial Smoothing (FBSS):
        # R_b = Pi @ R_f.conj() @ Pi = torch.flip(R_f.conj(), dims=(-2, -1))
        R_b = torch.flip(R_f.conj(), dims=(-2, -1))
        return 0.5 * (R_f + R_b)

    def forward(
        self,
        input_data: Union[torch.Tensor, SignalBatch],
        num_sources: Optional[int] = None,
        grid: Optional[torch.Tensor] = None,
        subarray_size: Optional[int] = None,
        freqs: Optional[Union[float, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Performs spatially smoothed MUSIC DoA estimation on coherent sources.

        Parameters
        ----------
        input_data : Union[torch.Tensor, SignalBatch]
            Input data (SignalBatch, measurement tensor X, or covariance matrix R).
        num_sources : Optional[int], default=None
            Number of incident sources $D$.
        grid : Optional[torch.Tensor], default=None
            Angular search grid.
        subarray_size : Optional[int], default=None
            Override subarray size $P$.
        freqs : Optional[Union[float, torch.Tensor]], default=None
            Frequency in Hz.

        Returns
        -------
        estimated_angles : torch.Tensor
            Estimated source DoAs of shape `(B, D)`.
        spectrum : torch.Tensor
            Smoothed spatial pseudo-spectrum of shape `(B, N_g)`.
        """
        # Determine num_sources
        if num_sources is None:
            if isinstance(input_data, SignalBatch):
                num_sources = input_data.num_sources
            elif self.num_sources is not None:
                num_sources = self.num_sources
            else:
                raise ValueError("num_sources must be specified.")

        # Extract covariance R
        if isinstance(input_data, SignalBatch):
            if input_data.R_sample is not None:
                R = input_data.R_sample
            else:
                R = ClassicalMUSIC.compute_sample_covariance(input_data.X)
            if freqs is None and input_data.freqs is not None:
                freqs = input_data.freqs
        elif isinstance(input_data, torch.Tensor):
            if input_data.ndim == 2:
                if input_data.shape[0] == input_data.shape[1] and input_data.shape[0] == self.array.num_sensors:
                    R = input_data.unsqueeze(0)
                else:
                    R = ClassicalMUSIC.compute_sample_covariance(input_data)
            elif input_data.ndim == 3:
                if input_data.shape[1] == input_data.shape[2] and input_data.shape[1] == self.array.num_sensors:
                    R = input_data
                else:
                    R = ClassicalMUSIC.compute_sample_covariance(input_data)
            else:
                raise ValueError(f"Unsupported tensor shape {input_data.shape}.")
        else:
            raise TypeError(f"Unsupported input type: {type(input_data).__name__}.")

        P = subarray_size or self._get_subarray_size(num_sources)

        # Apply spatial smoothing
        R_smoothed = self.smooth_covariance(R=R, P=P, mode=self.mode)

        # Run ClassicalMUSIC using the virtual P-element subarray
        virtual_music = self._get_virtual_music(P)
        return virtual_music.forward(
            input_data=R_smoothed,
            num_sources=num_sources,
            grid=grid or self.grid,
            freqs=freqs,
        )
