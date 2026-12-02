"""Block 2.4 — Global 2D argmax peak picker over ``(azimuth, slowness)`` spectra.

Extracts the single dominant ``(az_rad, slow_skm)`` peak from 2D ``(N_az, N_u)`` or
batched 3D ``(B, N_az, N_u)`` spectra without CPU-GPU synchronization.

Public API:
    pick_peak_2d
"""
from __future__ import annotations

import torch

from doa.spectrum.seismic_2d import SteeringGrid


def pick_peak_2d(
    spectrum: torch.Tensor,
    grid: SteeringGrid,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(az_rad, slow_skm)`` at the global maximum of a 2D or batched 3D spectrum.

    Args:
        spectrum: Real-valued spectrum tensor of shape ``(N_az, N_u)`` or ``(B, N_az, N_u)``.
        grid: ``SteeringGrid`` defining the ``(N_az, N_u)`` axis coordinates.

    Returns:
        ``(az_rad, slow_skm)`` on ``spectrum.device`` with shape ``()`` for 2D input
        or ``(B,)`` for 3D input.
    """
    if spectrum.ndim not in (2, 3):
        raise ValueError(f"spectrum must be 2D (N_az, N_u) or 3D (B, N_az, N_u), got {tuple(spectrum.shape)}")
    if not spectrum.is_floating_point():
        raise ValueError(f"spectrum must be a real floating-point tensor, got dtype {spectrum.dtype}")

    n_az = grid.az_rad.numel()
    n_u = grid.slow_skm.numel()
    if spectrum.shape[-2:] != (n_az, n_u):
        raise ValueError(
            f"spectrum trailing shape {tuple(spectrum.shape[-2:])} does not match grid {(n_az, n_u)}"
        )

    flat = spectrum.reshape(*spectrum.shape[:-2], n_az * n_u)
    flat_idx = torch.argmax(flat, dim=-1)
    az_idx = torch.div(flat_idx, n_u, rounding_mode="floor")
    u_idx = flat_idx % n_u

    az_axis = grid.az_rad.to(device=spectrum.device)
    slow_axis = grid.slow_skm.to(device=spectrum.device)
    return az_axis[az_idx], slow_axis[u_idx]
