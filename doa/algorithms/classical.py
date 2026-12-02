"""Block 2.5 — Unified ``nn.Module`` classical broadband 2D seismic DOA estimators.

Composes Blocks 2.1-2.4 (Welch CSD -> Hermitian EVD -> 2D spectrum -> 2D argmax) into
clean PyTorch ``nn.Module`` wrappers with the same ``(x, station_mask) -> (az_rad, slow_skm)``
forward contract as Block 3 neural DA-MUSIC models.

Public API:
    BartlettBeamformer, CaponBeamformer, BroadbandMUSIC
"""
from __future__ import annotations

import torch
from numpy.typing import ArrayLike
from torch import nn

from doa.covariance.welch import welch_covariance, welch_freqs
from doa.peaks.argmax import pick_peak_2d
from doa.spectrum.seismic_2d import (
    MusicMode,
    SteeringGrid,
    bartlett_spectrum,
    build_steering_grid,
    capon_spectrum,
    music_spectrum,
)
from doa.subspace.evd import hermitian_evd


class _BaseClassicalDOA(nn.Module):
    """Shared manifold-buffer management and forward pipeline for classical 2D DOA modules."""

    def __init__(
        self,
        geom_enu_km: torch.Tensor | ArrayLike,
        fs: float = 40.0,
        nperseg: int = 96,
        hop: int = 8,
        fmin: float = 1.5,
        fmax: float = 6.0,
        az_rad: torch.Tensor | None = None,
        slow_skm: torch.Tensor | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        if hop < 1:
            raise ValueError(f"hop must be >= 1, got {hop}")

        geom = (
            geom_enu_km.to(dtype=torch.float32, device=device)
            if isinstance(geom_enu_km, torch.Tensor)
            else torch.as_tensor(geom_enu_km, dtype=torch.float32, device=device)
        )
        freqs = welch_freqs(fs, nperseg=nperseg, fmin=fmin, fmax=fmax, device=geom.device, dtype=geom.dtype)
        grid = build_steering_grid(geom, freqs, az_rad=az_rad, slow_skm=slow_skm)

        self.fs = fs
        self.nperseg = nperseg
        self.hop = hop
        self.fmin = fmin
        self.fmax = fmax

        # Register manifold tensors as buffers so module.to(device) relocates them automatically.
        self._freqs_hz: torch.Tensor = nn.Buffer(grid.freqs_hz)
        self._az_rad: torch.Tensor = nn.Buffer(grid.az_rad)
        self._slow_skm: torch.Tensor = nn.Buffer(grid.slow_skm)
        self._steering: torch.Tensor = nn.Buffer(grid.steering)

    @property
    def grid(self) -> SteeringGrid:
        """Zero-copy ``SteeringGrid`` view of the registered manifold buffers."""
        return SteeringGrid(
            freqs_hz=self._freqs_hz,
            az_rad=self._az_rad,
            slow_skm=self._slow_skm,
            steering=self._steering,
        )

    def _spectrum_from_cov(
        self,
        cov: torch.Tensor,
        station_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        raise NotImplementedError

    def compute_spectrum(
        self,
        x: torch.Tensor,
        station_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute the 2D ``(N_az, N_u)`` or batched ``(B, N_az, N_u)`` DOA spectrum."""
        if not x.is_floating_point():
            raise ValueError(f"x must be floating-point, got dtype {x.dtype}")
        cov, _ = welch_covariance(
            x.to(dtype=self._freqs_hz.dtype),
            fs=self.fs,
            nperseg=self.nperseg,
            hop=self.hop,
            fmin=self.fmin,
            fmax=self.fmax,
            station_mask=station_mask,
        )
        return self._spectrum_from_cov(cov, station_mask)

    def forward(
        self,
        x: torch.Tensor,
        station_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Estimate dominant ``(az_rad, slow_skm)`` from 2D ``(M, T)`` or 3D ``(B, M, T)`` waveforms."""
        return pick_peak_2d(self.compute_spectrum(x, station_mask), self.grid)


class BartlettBeamformer(_BaseClassicalDOA):
    """Broadband 2D Bartlett (delay-and-sum) seismic beamformer."""

    def _spectrum_from_cov(
        self,
        cov: torch.Tensor,
        station_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        return bartlett_spectrum(cov, self.grid, station_mask=station_mask)


class CaponBeamformer(_BaseClassicalDOA):
    """Broadband 2D Capon (MVDR) seismic beamformer with trace-scaled diagonal loading."""

    def __init__(
        self,
        geom_enu_km: torch.Tensor | ArrayLike,
        fs: float = 40.0,
        nperseg: int = 96,
        hop: int = 8,
        fmin: float = 1.5,
        fmax: float = 6.0,
        az_rad: torch.Tensor | None = None,
        slow_skm: torch.Tensor | None = None,
        device: torch.device | str | None = None,
        diag_load: float = 1e-2,
        eps: float = 1e-12,
    ) -> None:
        if diag_load <= 0.0:
            raise ValueError(f"diag_load must be > 0, got {diag_load}")
        if eps <= 0.0:
            raise ValueError(f"eps must be > 0, got {eps}")
        super().__init__(
            geom_enu_km,
            fs=fs,
            nperseg=nperseg,
            hop=hop,
            fmin=fmin,
            fmax=fmax,
            az_rad=az_rad,
            slow_skm=slow_skm,
            device=device,
        )
        self.diag_load = diag_load
        self.eps = eps

    def _spectrum_from_cov(
        self,
        cov: torch.Tensor,
        station_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        return capon_spectrum(
            cov,
            self.grid,
            station_mask=station_mask,
            diag_load=self.diag_load,
            eps=self.eps,
        )


class BroadbandMUSIC(_BaseClassicalDOA):
    """Broadband 2D incoherent MUSIC seismic DOA estimator."""

    def __init__(
        self,
        geom_enu_km: torch.Tensor | ArrayLike,
        fs: float = 40.0,
        nperseg: int = 96,
        hop: int = 8,
        fmin: float = 1.5,
        fmax: float = 6.0,
        az_rad: torch.Tensor | None = None,
        slow_skm: torch.Tensor | None = None,
        device: torch.device | str | None = None,
        n_sources: int = 1,
        mode: MusicMode = "arithmetic",
        eps: float = 1e-12,
    ) -> None:
        if str(mode) not in ("arithmetic", "harmonic"):
            raise ValueError(f"mode must be 'arithmetic' or 'harmonic', got {mode!r}")
        if eps <= 0.0:
            raise ValueError(f"eps must be > 0, got {eps}")
        super().__init__(
            geom_enu_km,
            fs=fs,
            nperseg=nperseg,
            hop=hop,
            fmin=fmin,
            fmax=fmax,
            az_rad=az_rad,
            slow_skm=slow_skm,
            device=device,
        )
        m = self._steering.shape[-1]
        if isinstance(n_sources, bool) or not (1 <= n_sources < m):
            raise ValueError(f"n_sources must satisfy 1 <= n_sources < M ({m}), got {n_sources!r}")
        self.n_sources = n_sources
        self.mode: MusicMode = mode
        self.eps = eps

    def _spectrum_from_cov(
        self,
        cov: torch.Tensor,
        station_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        noise_subspace, _ = hermitian_evd(cov, n_sources=self.n_sources, station_mask=station_mask)
        return music_spectrum(
            noise_subspace,
            self.grid,
            mode=self.mode,
            station_mask=station_mask,
            eps=self.eps,
        )
