"""Block 1 — Pure signal preprocessing, window slicing, station masking, and normalization.

Vectorized NumPy/SciPy DSP core that transforms raw ``[-30 s, +30 s)`` waveforms
from a canonical HDF5 file into clean, bounded signal (and optional noise) arrays
for both classical DOA estimators and neural DA-MUSIC models.

Ordered DSP flow (applied to 2D ``(M, T)`` or 3D ``(B, M, T)`` arrays):
  1. Subarray selection (``keep_stations`` / ``drop_stations``) + zero masked channels.
  2. Linear detrend (or demean) in ``float64`` on the full 60 s window.
  3. Cosine taper (Tukey) BEFORE bandpass on the full 60 s window so filter
     edge transients stay far outside ``noise_win`` and ``signal_win``.
  4. Zero-phase Butterworth bandpass (``sosfiltfilt``) preserving exact arrival timing.
  5. Exact window slicing around ``p_sample_idx`` (``signal_win``, optional ``noise_win``).
  6. Mask-safe normalization (``event_rms``, ``channel_rms``, ``noise_rms``, or ``none``).

Public API:
    PreprocessConfig, resolve_station_indices, preprocess_waveforms, DetrendMode, NormMode

For visual & CLI inspection on real GERES data, see ``pipeline.inspect_preprocess``.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Literal, cast

import numpy as np
from scipy.signal import butter, detrend, sosfiltfilt
from scipy.signal.windows import tukey

DetrendMode = Literal["linear", "demean", "none"]
NormMode = Literal["none", "event_rms", "channel_rms", "noise_rms"]


@lru_cache(maxsize=16)
def _cached_tukey(t_len: int, alpha: float) -> np.ndarray:
    """Cache the cosine taper window across repeated single-event calls."""
    w = tukey(t_len, alpha=alpha)
    w.setflags(write=False)
    return w


@lru_cache(maxsize=16)
def _cached_butter_sos(order: int, fmin: float, fmax: float, fs: float) -> np.ndarray:
    """Cache Butterworth SOS filter coefficients across repeated single-event calls."""
    return np.asarray(butter(order, [fmin, fmax], btype="bandpass", fs=fs, output="sos"), dtype=np.float64)


@dataclass(frozen=True)
class PreprocessConfig:
    """Runtime DSP configuration for Block 1 (nothing is baked into raw HDF5)."""

    detrend_type: DetrendMode = "linear"
    taper_alpha: float = 0.10  # Tukey alpha=0.10 -> 5% cosine taper on each end
    bandpass_enabled: bool = True
    fmin: float = 1.5  # Hz (use 0.8-3.0 Hz for lower-frequency teleseismic P)
    fmax: float = 6.0  # Hz
    order: int = 4  # Butterworth poles per edge (zero-phase via sosfiltfilt)
    signal_win: tuple[float, float] = (-0.5, 3.5)  # s relative to P -> 160 samples @ 40 Hz
    noise_win: tuple[float, float] | None = (-25.0, -3.0)  # s relative to P -> 880 samples @ 40 Hz
    keep_stations: tuple[str, ...] | None = None
    drop_stations: tuple[str, ...] | None = None
    normalization: NormMode = "event_rms"
    eps: float = 1e-12

    def __post_init__(self) -> None:
        if self.keep_stations is not None:
            object.__setattr__(self, "keep_stations", tuple(self.keep_stations))
        if self.drop_stations is not None:
            object.__setattr__(self, "drop_stations", tuple(self.drop_stations))
        if self.keep_stations is not None and self.drop_stations is not None:
            raise ValueError("Set at most one of 'keep_stations' or 'drop_stations'.")
        if self.detrend_type not in ("linear", "demean", "none"):
            raise ValueError(f"Unsupported detrend_type: {self.detrend_type!r}")
        if self.normalization not in ("none", "event_rms", "channel_rms", "noise_rms"):
            raise ValueError(f"Unsupported normalization: {self.normalization!r}")
        if not (0.0 <= self.taper_alpha <= 1.0):
            raise ValueError(f"taper_alpha must be in [0, 1], got {self.taper_alpha}")
        if self.order < 1:
            raise ValueError(f"Filter order must be >= 1, got {self.order}")
        if self.bandpass_enabled and not (0.0 < self.fmin < self.fmax):
            raise ValueError(f"Bandpass requires 0 < fmin < fmax, got ({self.fmin}, {self.fmax})")
        if self.signal_win[0] >= self.signal_win[1]:
            raise ValueError(f"signal_win start must be < stop, got {self.signal_win}")
        if self.noise_win is not None and self.noise_win[0] >= self.noise_win[1]:
            raise ValueError(f"noise_win start must be < stop, got {self.noise_win}")
        if self.normalization == "noise_rms" and self.noise_win is None:
            raise ValueError("normalization='noise_rms' requires a non-None noise_win.")


def resolve_station_indices(
    station_names: Sequence[str] | None,
    keep_stations: Sequence[str] | None = None,
    drop_stations: Sequence[str] | None = None,
) -> list[int] | None:
    """Return canonical station indices to retain, or None if all stations are kept."""
    if keep_stations is None and drop_stations is None:
        return None
    if keep_stations is not None and drop_stations is not None:
        raise ValueError("Set at most one of 'keep_stations' or 'drop_stations'.")
    if station_names is None:
        raise ValueError("'station_names' is required when filtering by station name.")

    if keep_stations is not None:
        requested = set(keep_stations)
    elif drop_stations is not None:
        requested = set(drop_stations)
    else:
        return None
    unknown = sorted(requested - set(station_names))
    if unknown:
        raise ValueError(f"Unknown station name(s): {unknown}")

    if keep_stations is not None:
        idx = [i for i, n in enumerate(station_names) if n in requested]
    else:
        idx = [i for i, n in enumerate(station_names) if n not in requested]
    if not idx:
        raise ValueError("Station filter removed every station.")
    return idx


def _apply_station_filter(
    waveforms: np.ndarray,
    station_mask: np.ndarray | None = None,
    station_names: Sequence[str] | None = None,
    geom_enu_km: np.ndarray | None = None,
    keep_stations: Sequence[str] | None = None,
    drop_stations: Sequence[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str] | None, np.ndarray | None]:
    """Select subarray stations consistently and sanitize masked channels to exact 0.0."""
    wf = np.asarray(waveforms)
    if wf.ndim not in (2, 3):
        raise ValueError(f"Expected 2D (M, T) or 3D (B, M, T) waveforms, got shape {wf.shape}")
    m = wf.shape[-2]

    mask = np.ones(wf.shape[:-1], dtype=bool) if station_mask is None else np.asarray(station_mask, dtype=bool).copy()
    if mask.shape != wf.shape[:-1]:
        raise ValueError(f"station_mask shape {mask.shape} does not match waveforms {wf.shape[:-1]}")

    names_out = list(station_names) if station_names is not None else None
    if names_out is not None and len(names_out) != m:
        raise ValueError(f"station_names length {len(names_out)} does not match M={m}")
    geom_out = np.asarray(geom_enu_km, dtype=np.float32).copy() if geom_enu_km is not None else None
    if geom_out is not None and geom_out.shape != (m, 3):
        raise ValueError(f"geom_enu_km shape {geom_out.shape} does not match ({m}, 3)")

    idx = resolve_station_indices(names_out, keep_stations, drop_stations)
    if idx is not None and names_out is not None:
        wf = wf[..., idx, :]
        mask = mask[..., idx]
        names_out = [names_out[i] for i in idx]
        if geom_out is not None:
            geom_out = geom_out[idx]

    # Replace any junk/NaN in masked (dead/absent) channels with exact 0.0 (also copies wf).
    wf = np.where(mask[..., None], wf, 0.0)
    return wf, mask, names_out, geom_out


def _slice_window(
    waveforms: np.ndarray, fs: float, p_sample_idx: int, win_sec: tuple[float, float]
) -> np.ndarray:
    """Slice ``[p_sample_idx + win_sec[0]*fs : p_sample_idx + win_sec[1]*fs]`` strictly."""
    t_len = waveforms.shape[-1]
    i0 = p_sample_idx + round(win_sec[0] * fs)
    i1 = p_sample_idx + round(win_sec[1] * fs)
    if i0 < 0 or i1 > t_len or i1 <= i0:
        raise ValueError(
            f"Window {win_sec} s -> samples [{i0}:{i1}] is invalid for length T={t_len} (p_idx={p_sample_idx})."
        )
    return waveforms[..., i0:i1].copy()


def _normalize_waveforms(
    signal: np.ndarray,
    station_mask: np.ndarray | None = None,
    noise: np.ndarray | None = None,
    mode: NormMode = "event_rms",
    eps: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Apply mask-safe RMS normalization to ``signal`` (and identically to ``noise``).

    Masked channels (``station_mask == False``) never enter RMS denominators and
    remain strictly ``0.0`` after scaling.
    """
    sig = np.asarray(signal, dtype=np.float64)
    noi = None if noise is None else np.asarray(noise, dtype=np.float64)
    mask = np.ones(sig.shape[:-1], dtype=bool) if station_mask is None else np.asarray(station_mask, dtype=bool)

    mode_str = cast(str, mode)
    if mode_str == "none":
        sig_out = np.where(mask[..., None], sig, 0.0)
        noi_out = None if noi is None else np.where(mask[..., None], noi, 0.0)
        return sig_out, noi_out

    if mode_str == "event_rms":
        # Single scalar RMS per event over valid stations -> preserves inter-station gains & subspace.
        valid_sq = np.where(mask[..., None], sig**2, 0.0)
        denom = np.maximum(mask.sum(axis=-1, keepdims=True) * sig.shape[-1], 1)
        scale = np.sqrt(valid_sq.sum(axis=(-2, -1), keepdims=True) / denom[..., None])
    elif mode_str == "channel_rms":
        scale = np.sqrt(np.mean(sig**2, axis=-1, keepdims=True))
    elif mode_str == "noise_rms":
        if noi is None:
            raise ValueError("mode='noise_rms' requires a non-None noise array.")
        scale = np.sqrt(np.mean(noi**2, axis=-1, keepdims=True))
    else:
        raise ValueError(f"Unsupported normalization mode: {mode!r}")

    safe_scale = np.where(scale > eps, scale, 1.0)
    sig_out = np.where(mask[..., None], sig / safe_scale, 0.0)
    noi_out = None if noi is None else np.where(mask[..., None], noi / safe_scale, 0.0)
    return sig_out, noi_out


def preprocess_waveforms(
    waveforms: np.ndarray,
    fs: float,
    p_sample_idx: int,
    config: PreprocessConfig | None = None,
    station_mask: np.ndarray | None = None,
    station_names: Sequence[str] | None = None,
    geom_enu_km: np.ndarray | None = None,
    return_full: bool = False,
) -> dict[str, Any]:
    """Run the complete Block 1 preprocessing pipeline on 2D ``(M, T)`` or 3D ``(B, M, T)`` data."""
    cfg = config or PreprocessConfig()
    if not (np.isfinite(fs) and fs > 0.0):
        raise ValueError(f"fs must be finite and > 0, got {fs}")
    if cfg.bandpass_enabled and cfg.fmax >= 0.5 * fs:
        raise ValueError(f"fmax={cfg.fmax} Hz must be strictly below Nyquist ({0.5 * fs} Hz).")

    wf, mask, names_out, geom_out = _apply_station_filter(
        waveforms, station_mask, station_names, geom_enu_km, cfg.keep_stations, cfg.drop_stations
    )
    if wf.size == 0:
        sig = _slice_window(wf.astype(np.float32), fs, p_sample_idx, cfg.signal_win)
        noi = None if cfg.noise_win is None else _slice_window(wf.astype(np.float32), fs, p_sample_idx, cfg.noise_win)
        out: dict[str, Any] = {
            "signal": sig, "noise": noi, "station_mask": mask,
            "station_names": names_out, "geom_enu_km": geom_out,
        }
        if return_full:
            out["full_filtered"] = wf.astype(np.float32)
        return out

    if not np.all(np.isfinite(wf[mask])):
        raise ValueError("Active (unmasked) waveforms contain NaN or Inf values.")

    x = wf.astype(np.float64, copy=True)
    if cfg.detrend_type == "linear":
        x = detrend(x, axis=-1, type="linear")
        x -= x.mean(axis=-1, keepdims=True)
    elif cfg.detrend_type == "demean":
        x -= x.mean(axis=-1, keepdims=True)

    if cfg.taper_alpha > 0.0:
        x *= _cached_tukey(x.shape[-1], cfg.taper_alpha)

    if cfg.bandpass_enabled:
        sos = _cached_butter_sos(cfg.order, cfg.fmin, cfg.fmax, fs)
        x = sosfiltfilt(sos, x, axis=-1)

    x = np.where(mask[..., None], x, 0.0)
    sig = _slice_window(x, fs, p_sample_idx, cfg.signal_win)
    noi = None if cfg.noise_win is None else _slice_window(x, fs, p_sample_idx, cfg.noise_win)
    sig, noi = _normalize_waveforms(sig, station_mask=mask, noise=noi, mode=cfg.normalization, eps=cfg.eps)

    result: dict[str, Any] = {
        "signal": sig.astype(np.float32),
        "noise": None if noi is None else noi.astype(np.float32),
        "station_mask": mask,
        "station_names": names_out,
        "geom_enu_km": geom_out,
    }
    if return_full:
        result["full_filtered"] = x.astype(np.float32)
    return result
