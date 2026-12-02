"""Block 2.1 — Differentiable Welch cross-spectral density (CSD) covariance estimator.

Computes per-frequency spatial covariance matrices ``R(f) = E[X(f) X(f)^H]`` from
multi-channel time-domain waveforms using overlapping Hann-windowed FFT segments.

Sign convention:
    With ``X_m(f) = rfft(x_m)[f]``, a plane wave arriving at ``tau_m = -(s . r_m_EN)``
    has ``X_m(f) = S(f) * exp(+j 2*pi*f*(s . r_m_EN)) = S(f) * a_m(f)``, so the outer
    product ``X(f) X(f)^H`` aligns directly with ``a(f) a(f)^H``.

Public API:
    welch_freqs, welch_covariance
"""
from __future__ import annotations

import math

import torch


def _validate_inputs(
    x: torch.Tensor,
    fs: float,
    nperseg: int,
    hop: int,
    fmin: float,
    fmax: float,
    station_mask: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor | None, bool]:
    """Validate shapes/parameters and normalize 2D ``(M, T)`` inputs to 3D ``(1, M, T)``."""
    if x.ndim not in (2, 3):
        raise ValueError(f"x must be 2D (M, T) or 3D (B, M, T), got shape {tuple(x.shape)}")
    if not x.is_floating_point():
        raise ValueError(f"x must be floating-point, got dtype {x.dtype}")
    if not math.isfinite(fs) or fs <= 0.0:
        raise ValueError(f"fs must be finite and > 0, got {fs}")
    if nperseg < 2:
        raise ValueError(f"nperseg must be >= 2, got {nperseg}")
    if hop < 1:
        raise ValueError(f"hop must be >= 1, got {hop}")
    if not (math.isfinite(fmin) and math.isfinite(fmax) and 0.0 <= fmin < fmax <= 0.5 * fs):
        raise ValueError(f"Require finite 0 <= fmin < fmax <= fs/2 ({0.5 * fs}), got ({fmin}, {fmax})")
    if x.shape[-1] < nperseg:
        raise ValueError(f"Signal length T={x.shape[-1]} must be >= nperseg={nperseg}")

    if station_mask is not None:
        if station_mask.dtype != torch.bool:
            raise ValueError(f"station_mask must be bool, got dtype {station_mask.dtype}")
        if station_mask.shape != x.shape[:-1]:
            raise ValueError(
                f"station_mask shape {tuple(station_mask.shape)} must match x.shape[:-1] {tuple(x.shape[:-1])}"
            )

    was_2d = x.ndim == 2
    x3d = x.unsqueeze(0) if was_2d else x
    mask2d = station_mask.unsqueeze(0) if (station_mask is not None and was_2d) else station_mask
    if mask2d is not None:
        mask2d = mask2d.to(device=x3d.device)
    return x3d, mask2d, was_2d


def _inband_slice(
    fs: float,
    nperseg: int,
    fmin: float,
    fmax: float,
    device: torch.device | str | None,
    dtype: torch.dtype,
) -> tuple[int, int, torch.Tensor]:
    """Return contiguous rfft bin slice ``[i0, i1)`` and in-band frequency vector."""
    if not math.isfinite(fs) or fs <= 0.0:
        raise ValueError(f"fs must be finite and > 0, got {fs}")
    if nperseg < 2:
        raise ValueError(f"nperseg must be >= 2, got {nperseg}")
    if not (math.isfinite(fmin) and math.isfinite(fmax) and 0.0 <= fmin < fmax <= 0.5 * fs):
        raise ValueError(f"Require finite 0 <= fmin < fmax <= fs/2 ({0.5 * fs}), got ({fmin}, {fmax})")
    if not dtype.is_floating_point:
        raise ValueError(f"dtype must be floating-point, got {dtype}")

    # Compute the 1D rfft grid in float64 on CPU so bin count F is precision-invariant
    # across float32/float64 and locating [i0:i1] avoids MPS-to-CPU sync.
    freqs_all = torch.fft.rfftfreq(nperseg, d=1.0 / fs, dtype=torch.float64)
    idx = torch.nonzero((freqs_all >= fmin) & (freqs_all <= fmax), as_tuple=False).flatten()
    if idx.numel() == 0:
        raise ValueError(f"No rfft bins fall inside [{fmin}, {fmax}] Hz for fs={fs}, nperseg={nperseg}")
    i0 = int(idx[0].item())
    i1 = int(idx[-1].item()) + 1
    return i0, i1, freqs_all[i0:i1].to(device=device, dtype=dtype)


def welch_freqs(
    fs: float,
    nperseg: int = 96,
    fmin: float = 1.5,
    fmax: float = 6.0,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return ``(F,)`` in-band ``rfftfreq`` bin centers inside ``[fmin, fmax]``."""
    _, _, freqs = _inband_slice(fs=fs, nperseg=nperseg, fmin=fmin, fmax=fmax, device=device, dtype=dtype)
    return freqs


def welch_covariance(
    x: torch.Tensor,
    fs: float = 40.0,
    nperseg: int = 96,
    hop: int = 8,
    fmin: float = 1.5,
    fmax: float = 6.0,
    station_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Estimate per-frequency Welch spatial covariance ``R(f) = E[X(f) X(f)^H]``.

    Args:
        x: Real waveform tensor of shape ``(M, T)`` or ``(B, M, T)``.
        fs: Sampling rate in Hz.
        nperseg: Welch segment length in samples.
        hop: Step between consecutive segment starts in samples (``nperseg - noverlap``).
        fmin: Lower passband edge in Hz (inclusive).
        fmax: Upper passband edge in Hz (inclusive).
        station_mask: Optional boolean mask of shape ``(M,)`` or ``(B, M)`` where
            ``False`` marks dead/missing stations (zeroed cleanly without NaN leakage).

    Returns:
        ``(cov, freqs)`` where ``cov`` has shape ``(F, M, M)`` for 2D input or
        ``(B, F, M, M)`` for 3D input (complex dtype matching ``x``), and ``freqs``
        has shape ``(F,)`` on the same device and dtype as ``x``.
    """
    x3d, mask2d, was_2d = _validate_inputs(x, fs, nperseg, hop, fmin, fmax, station_mask)
    i0, i1, freqs = _inband_slice(fs, nperseg, fmin, fmax, device=x3d.device, dtype=x3d.dtype)

    if mask2d is not None:
        # torch.where prevents NaN/Inf on dead channels from leaking in forward or backward passes.
        x3d = torch.where(mask2d.unsqueeze(-1), x3d, x3d.new_zeros(()))

    # Segment -> per-segment demean -> periodic Hann window (matches scipy.signal.csd defaults).
    segs = x3d.unfold(-1, nperseg, hop)  # (B, M, N_seg, nperseg)
    segs = segs - segs.mean(dim=-1, keepdim=True)
    win = torch.hann_window(nperseg, periodic=True, dtype=x3d.dtype, device=x3d.device)
    xf = torch.fft.rfft(segs * win, dim=-1)[..., i0:i1].permute(0, 3, 1, 2)  # (B, F, M, N_seg)

    # Keep normalization scalar on-device to avoid MPS-to-CPU synchronization.
    scale = win.square().sum() * segs.shape[2]
    cov = torch.matmul(xf, xf.conj().transpose(-2, -1)) / scale
    cov = 0.5 * (cov + cov.conj().transpose(-2, -1))  # Exact Hermiticity against float32 rounding.

    if mask2d is not None:
        pair_mask = mask2d[:, None, :, None] & mask2d[:, None, None, :]
        cov = torch.where(pair_mask, cov, cov.new_zeros(()))

    return (cov.squeeze(0), freqs) if was_2d else (cov, freqs)
