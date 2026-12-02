"""Block 2.3 — Vectorized 2D (azimuth x slowness) broadband seismic DOA spectra.

Evaluates incoherent broadband MUSIC (arithmetic / harmonic), Bartlett, and diagonally
loaded Capon (MVDR) spectra over a precomputed 2D ``(azimuth, slowness)`` steering grid.

Verified GERES sign convention:
    ``s = u * [sin(az), cos(az)]`` (East, North), ``tau_m = -(s . r_m_EN)``,
    ``a_m(f) = exp(-j 2*pi*f*tau_m) = exp(+j 2*pi*f*(s . r_m_EN))``.

Public API:
    MusicMode, SteeringGrid, build_steering_grid,
    music_spectrum, bartlett_spectrum, capon_spectrum
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch

MusicMode = Literal["arithmetic", "harmonic"]


@dataclass(frozen=True)
class SteeringGrid:
    """Precomputed 2D ``(azimuth, slowness)`` broadband plane-wave steering manifold."""

    freqs_hz: torch.Tensor  # (F,) real
    az_rad: torch.Tensor  # (N_az,) real in [0, 2*pi)
    slow_skm: torch.Tensor  # (N_u,) real
    steering: torch.Tensor  # (F, G, M) complex, row-major over (N_az, N_u), G = N_az * N_u

    def to(self, device: torch.device | str) -> SteeringGrid:
        """Move all grid tensors to ``device``."""
        return SteeringGrid(
            freqs_hz=self.freqs_hz.to(device),
            az_rad=self.az_rad.to(device),
            slow_skm=self.slow_skm.to(device),
            steering=self.steering.to(device),
        )


def build_steering_grid(
    geom_enu_km: torch.Tensor,
    freqs_hz: torch.Tensor,
    az_rad: torch.Tensor | None = None,
    slow_skm: torch.Tensor | None = None,
) -> SteeringGrid:
    """Build a row-major ``(N_az, N_u)`` broadband steering grid from EN(U) geometry.

    Args:
        geom_enu_km: Station coordinates ``(M, 2)`` or ``(M, 3)`` in km (East, North[, Up]).
        freqs_hz: Frequency bin centers ``(F,)`` in Hz.
        az_rad: Optional back-azimuth grid ``(N_az,)`` in radians (default: ``0..359 deg``).
        slow_skm: Optional horizontal slowness grid ``(N_u,)`` in s/km
            (default: ``25`` linearly spaced points over ``[0.02, 0.14]`` s/km).
    """
    if geom_enu_km.ndim != 2 or geom_enu_km.shape[1] not in (2, 3) or geom_enu_km.shape[0] == 0:
        raise ValueError(f"geom_enu_km must have shape (M, 2) or (M, 3) with M > 0, got {tuple(geom_enu_km.shape)}")
    if not geom_enu_km.is_floating_point():
        raise ValueError(f"geom_enu_km must be floating-point, got dtype {geom_enu_km.dtype}")
    if freqs_hz.ndim != 1 or freqs_hz.numel() == 0 or not freqs_hz.is_floating_point():
        raise ValueError(f"freqs_hz must be a non-empty 1D floating-point tensor, got {tuple(freqs_hz.shape)}")

    device, dtype = geom_enu_km.device, geom_enu_km.dtype
    freqs = freqs_hz.to(device=device, dtype=dtype)

    if az_rad is None:
        az = torch.deg2rad(torch.arange(0, 360, 1, dtype=dtype, device=device))
    else:
        if az_rad.ndim != 1 or az_rad.numel() == 0 or not az_rad.is_floating_point():
            raise ValueError(f"az_rad must be a non-empty 1D floating-point tensor, got {tuple(az_rad.shape)}")
        az = az_rad.to(device=device, dtype=dtype)

    if slow_skm is None:
        slow = torch.linspace(0.02, 0.14, 25, dtype=dtype, device=device)
    else:
        if slow_skm.ndim != 1 or slow_skm.numel() == 0 or not slow_skm.is_floating_point():
            raise ValueError(f"slow_skm must be a non-empty 1D floating-point tensor, got {tuple(slow_skm.shape)}")
        slow = slow_skm.to(device=device, dtype=dtype)

    # Row-major (N_az, N_u) slowness vectors s = u * [sin(az), cos(az)] in (East, North).
    az_2d, u_2d = torch.meshgrid(az, slow, indexing="ij")
    s_en = torch.stack(((u_2d * torch.sin(az_2d)).reshape(-1), (u_2d * torch.cos(az_2d)).reshape(-1)), dim=-1)
    s_dot_r = torch.matmul(s_en, geom_enu_km[:, :2].transpose(0, 1))  # (G, M) = -tau_m

    # Use cos/sin -> complex rather than exp(1j * phase) for clean MPS & autograd support.
    phase = (2.0 * math.pi) * freqs[:, None, None] * s_dot_r[None, :, :]  # (F, G, M)
    steering = torch.complex(torch.cos(phase), torch.sin(phase))
    return SteeringGrid(freqs_hz=freqs, az_rad=az, slow_skm=slow, steering=steering)


def _prepare_inputs(
    tensor: torch.Tensor,
    grid: SteeringGrid,
    station_mask: torch.Tensor | None,
    *,
    require_square: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, bool]:
    """Validate 3D/4D complex inputs against ``grid`` and normalize to 4D ``(B, F, M, K)``."""
    if tensor.ndim not in (3, 4):
        raise ValueError(f"Expected 3D (F, M, K) or 4D (B, F, M, K) tensor, got shape {tuple(tensor.shape)}")
    if not tensor.is_complex():
        raise ValueError(f"Expected a complex tensor, got dtype {tensor.dtype}")

    f_grid, _, m_grid = grid.steering.shape
    if tensor.shape[-3] != f_grid or tensor.shape[-2] != m_grid:
        raise ValueError(
            f"Input (F, M)={(tensor.shape[-3], tensor.shape[-2])} does not match "
            f"grid (F, M)={(f_grid, m_grid)}"
        )
    if require_square and tensor.shape[-1] != m_grid:
        raise ValueError(f"Covariance last two dims must be ({m_grid}, {m_grid}), got {tuple(tensor.shape[-2:])}")

    was_3d = tensor.ndim == 3
    t4d = tensor.unsqueeze(0) if was_3d else tensor
    b = t4d.shape[0]

    if station_mask is None:
        return t4d, None, was_3d
    if station_mask.dtype != torch.bool:
        raise ValueError(f"station_mask must be bool, got dtype {station_mask.dtype}")
    if station_mask.shape == (m_grid,):
        mask = station_mask.to(device=t4d.device).unsqueeze(0).expand(b, m_grid)
    elif station_mask.shape == (b, m_grid):
        mask = station_mask.to(device=t4d.device)
    else:
        raise ValueError(
            f"station_mask shape {tuple(station_mask.shape)} must be {(m_grid,)} or {(b, m_grid)}"
        )
    return t4d, mask, was_3d


def _mps_safe_inv(mat: torch.Tensor) -> torch.Tensor:
    """Invert batched complex matrices, falling back to CPU on MPS where complex inv is unsupported."""
    if mat.device.type == "mps":
        return torch.linalg.inv(mat.cpu()).to(mat.device)
    return torch.linalg.inv(mat)


def music_spectrum(
    noise_subspace: torch.Tensor,
    grid: SteeringGrid,
    mode: MusicMode = "arithmetic",
    station_mask: torch.Tensor | None = None,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Evaluate broadband 2D MUSIC pseudospectrum from noise subspace ``E_n``.

    Returns shape ``(N_az, N_u)`` for 3D ``(F, M, K_n)`` or ``(B, N_az, N_u)`` for 4D input.
    """
    if str(mode) not in ("arithmetic", "harmonic"):
        raise ValueError(f"mode must be 'arithmetic' or 'harmonic', got {mode!r}")
    if eps <= 0.0:
        raise ValueError(f"eps must be > 0, got {eps}")

    en, mask, was_3d = _prepare_inputs(noise_subspace, grid, station_mask)
    if mask is not None:
        en = torch.where(mask[:, None, :, None], en, en.new_zeros(()))

    n_freq, n_grid, _ = grid.steering.shape
    acc = en.real.new_zeros((en.shape[0], n_grid))
    # Loop over F so peak intermediate stays (B, K_n, G) instead of (B, F, G, M).
    for fi in range(n_freq):
        a_t = grid.steering[fi].transpose(0, 1)  # (M, G), plain transpose (not conjugate)
        proj = torch.matmul(en[:, fi].conj().transpose(-2, -1), a_t)  # (B, K_n, G) = E_n^H A^T
        # Use re^2 + im^2 rather than abs()^2 to keep gradients smooth when proj == 0.
        denom_f = (proj.real.square() + proj.imag.square()).sum(dim=1)
        acc = acc + (1.0 / denom_f.clamp(min=eps) if mode == "arithmetic" else denom_f)

    mean_val = acc / float(n_freq)
    spec_flat = mean_val if mode == "arithmetic" else 1.0 / mean_val.clamp(min=eps)
    spec = spec_flat.reshape(en.shape[0], grid.az_rad.numel(), grid.slow_skm.numel())
    return spec.squeeze(0) if was_3d else spec


def bartlett_spectrum(
    cov: torch.Tensor,
    grid: SteeringGrid,
    station_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Evaluate broadband 2D Bartlett (delay-and-sum) spectrum ``mean_f Re(a^H R a)``."""
    cov4d, mask, was_3d = _prepare_inputs(cov, grid, station_mask, require_square=True)
    if mask is not None:
        pair_mask = mask[:, None, :, None] & mask[:, None, None, :]
        cov4d = torch.where(pair_mask, cov4d, cov4d.new_zeros(()))

    n_freq, n_grid, _ = grid.steering.shape
    acc = cov4d.real.new_zeros((cov4d.shape[0], n_grid))
    for fi in range(n_freq):
        a_t = grid.steering[fi].transpose(0, 1)  # (M, G)
        ra = torch.matmul(cov4d[:, fi], a_t)  # (B, M, G)
        p_f = (a_t.real * ra.real + a_t.imag * ra.imag).sum(dim=1).clamp(min=0.0)
        acc = acc + p_f

    spec = (acc / float(n_freq)).reshape(cov4d.shape[0], grid.az_rad.numel(), grid.slow_skm.numel())
    return spec.squeeze(0) if was_3d else spec


def capon_spectrum(
    cov: torch.Tensor,
    grid: SteeringGrid,
    station_mask: torch.Tensor | None = None,
    diag_load: float = 1e-2,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Evaluate broadband 2D Capon (MVDR) spectrum with trace-scaled diagonal loading."""
    if diag_load <= 0.0:
        raise ValueError(f"diag_load must be > 0, got {diag_load}")
    if eps <= 0.0:
        raise ValueError(f"eps must be > 0, got {eps}")

    cov4d, mask, was_3d = _prepare_inputs(cov, grid, station_mask, require_square=True)
    r_h = 0.5 * (cov4d + cov4d.conj().transpose(-2, -1))
    n_freq, n_grid, m = grid.steering.shape

    pair_mask: torch.Tensor | None = None
    if mask is not None:
        pair_mask = mask[:, None, :, None] & mask[:, None, None, :]
        r_h = torch.where(pair_mask, r_h, r_h.new_zeros(()))
        n_act = mask.sum(dim=-1, keepdim=True).to(dtype=r_h.real.dtype).clamp(min=1.0)
    else:
        n_act = r_h.real.new_full((r_h.shape[0], 1), float(m))

    tiny = torch.finfo(r_h.real.dtype).tiny * 100.0
    tr = r_h.diagonal(dim1=-2, dim2=-1).real.sum(dim=-1).clamp(min=0.0)  # (B, F)
    # Guard trace == 0 (all-zero waveform) so R_reg stays invertible without NaNs.
    load = torch.where(tr > tiny, diag_load * tr / n_act, tr.new_ones(()))  # (B, F)

    # Block-diagonal dead regularization: active block gets load*I, dead block gets 1*I.
    if mask is not None:
        diag_vec = torch.where(mask[:, None, :], load.unsqueeze(-1), load.new_ones(()))
    else:
        diag_vec = load.unsqueeze(-1).expand(-1, -1, m)
    r_reg = r_h + torch.diag_embed(diag_vec).to(dtype=r_h.dtype)

    r_inv = _mps_safe_inv(r_reg)
    if pair_mask is not None:
        # Zero dead diagonal 1s so a^H R_inv a equals a_act^H R_act_inv a_act identically.
        r_inv = torch.where(pair_mask, r_inv, r_inv.new_zeros(()))

    # Scale-equivariant denominator floor so scaling x preserves peak locations cleanly.
    q_floor = eps * n_act / (tr + load * n_act).clamp(min=tiny)  # (B, F)
    acc = r_h.real.new_zeros((r_h.shape[0], n_grid))
    for fi in range(n_freq):
        a_t = grid.steering[fi].transpose(0, 1)  # (M, G)
        ra = torch.matmul(r_inv[:, fi], a_t)  # (B, M, G)
        q = (a_t.real * ra.real + a_t.imag * ra.imag).sum(dim=1)
        acc = acc + 1.0 / torch.maximum(q, q_floor[:, fi : fi + 1])

    spec = (acc / float(n_freq)).reshape(r_h.shape[0], grid.az_rad.numel(), grid.slow_skm.numel())
    return spec.squeeze(0) if was_3d else spec
