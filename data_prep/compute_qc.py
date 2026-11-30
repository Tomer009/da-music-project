"""Compute reference waveform QC tags (beam_snr, coherence, single_snr) for any canonical HDF5.

This standalone Stage-2 tool operates directly on an existing schema-valid raw HDF5
file in update mode (``"r+"``), keeping ``geres_to_h5.py`` 100% pure format conversion.
If you want to experiment with a different QC frequency band, window, or max move-out
lag (e.g., for another array), re-run this script in ~5 seconds without ever re-reading
the slow 3.4 GB miniSEED archive.

Public API:
    compute_qc_for_h5, main

Usage:
    .venv/bin/python -m data_prep.compute_qc --h5 data/geres/geres_raw.h5
    .venv/bin/python -m data_prep.compute_qc --h5 data/geres/geres_raw.h5 --fmin 0.8 --fmax 3.0
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import butter, detrend, sosfiltfilt
from scipy.signal.windows import tukey
from tqdm import tqdm

from data_prep.schema import h5_attr_float, h5_attr_int, h5_dataset, validate_h5

DEFAULT_FMIN_HZ = 1.5
DEFAULT_FMAX_HZ = 6.0
DEFAULT_TAPER_ALPHA = 0.10  # Tukey alpha=0.10 -> 5% cosine taper on each end
DEFAULT_NOISE_WIN = (-25.0, -3.0)
DEFAULT_SIGNAL_WIN = (-0.5, 3.5)
DEFAULT_MAX_LAG_SEC = 0.5


@dataclass(frozen=True)
class _QCCache:
    """Precomputed DSP objects reused across all events in the HDF5 file."""

    sos: np.ndarray
    taper: np.ndarray
    n0: int
    n1: int
    s0: int
    s1: int
    max_lag: int


def _build_qc_cache(
    t_len: int,
    fs: float,
    p_sample_idx: int,
    fmin: float = DEFAULT_FMIN_HZ,
    fmax: float = DEFAULT_FMAX_HZ,
    noise_win: tuple[float, float] = DEFAULT_NOISE_WIN,
    signal_win: tuple[float, float] = DEFAULT_SIGNAL_WIN,
    taper_alpha: float = DEFAULT_TAPER_ALPHA,
    max_lag_sec: float = DEFAULT_MAX_LAG_SEC,
) -> _QCCache:
    """Precompute Butterworth SOS coefficients, cosine taper, and validated sample bounds."""
    n0 = p_sample_idx + round(noise_win[0] * fs)
    n1 = p_sample_idx + round(noise_win[1] * fs)
    s0 = p_sample_idx + round(signal_win[0] * fs)
    s1 = p_sample_idx + round(signal_win[1] * fs)
    max_lag = round(max_lag_sec * fs)

    taper_samples = int(np.ceil(0.5 * taper_alpha * t_len))
    if n0 < max_lag or s1 + max_lag > t_len:
        raise ValueError(
            f"QC windows [{n0}:{n1}], [{s0}:{s1}] with max_lag={max_lag} exceed [0, {t_len})."
        )
    if n0 < taper_samples or s1 > t_len - taper_samples:
        raise ValueError(
            f"QC windows overlap the {taper_samples}-sample end taper; widen stored window or shrink taper."
        )
    if (s1 - s0) <= max_lag or (n1 - n0) < 8:
        raise ValueError("QC signal/noise windows are too short for lag alignment.")

    # butter(4, [fmin, fmax], btype='bandpass') -> 8th-order bandpass (4 poles/edge),
    # applied forward+backward via sosfiltfilt for zero-phase response.
    sos = np.asarray(butter(4, [fmin, fmax], btype="bandpass", fs=fs, output="sos"), dtype=np.float64)
    taper = tukey(t_len, alpha=taper_alpha)
    return _QCCache(sos=sos, taper=taper, n0=n0, n1=n1, s0=s0, s1=s1, max_lag=max_lag)


def _compute_event_qc(
    waveforms: np.ndarray,
    station_mask: np.ndarray,
    fs: float,
    p_sample_idx: int,
    fmin: float = DEFAULT_FMIN_HZ,
    fmax: float = DEFAULT_FMAX_HZ,
    noise_win: tuple[float, float] = DEFAULT_NOISE_WIN,
    signal_win: tuple[float, float] = DEFAULT_SIGNAL_WIN,
    max_lag_sec: float = DEFAULT_MAX_LAG_SEC,
    _cache: _QCCache | None = None,
) -> tuple[float, float, float]:
    """Compute reference QC metrics on a TEMPORARY filtered copy (never mutates input).

    Steps (upgraded from Malaak's validated QC with non-circular beam alignment):
      1. Linear detrend + demean + cosine taper + zero-phase 4-pole Butterworth.
      2. Compute median single-element RMS SNR (``signal_win`` vs ``noise_win``).
      3. Align each station to the peak-energy reference station via demeaned
         normalized cross-correlation within ``+/- max_lag_sec`` -> ``coherence``.
         Lag sign convention: ``lag > 0`` means station ``i`` arrives later than
         ``ref``, so we read ``valid[i, a + lag : b + lag]`` (zero circular wrap).
      4. Stack aligned stations for both signal and noise -> ``beam_snr``.
    """
    valid = waveforms[station_mask].astype(np.float64, copy=True)
    n_el, t_len = valid.shape
    if n_el < 2:
        return float("nan"), float("nan"), float("nan")

    c = _cache or _build_qc_cache(
        t_len, fs, p_sample_idx, fmin, fmax, noise_win, signal_win, max_lag_sec=max_lag_sec
    )

    valid = detrend(valid, axis=1, type="linear")
    valid -= valid.mean(axis=1, keepdims=True)
    valid *= c.taper[None, :]
    valid = sosfiltfilt(c.sos, valid, axis=1)

    noi = valid[:, c.n0 : c.n1]
    sig = valid[:, c.s0 : c.s1]

    rms_sig = np.sqrt(np.mean(sig**2, axis=1))
    rms_noi = np.sqrt(np.mean(noi**2, axis=1))
    rms_noi[rms_noi == 0.0] = np.nan
    single_snr = float(np.nanmedian(rms_sig / rms_noi))

    # Demean the signal window before normalized cross-correlation (exact parity with _align_lags).
    sig_dm = sig - sig.mean(axis=1, keepdims=True)
    norm = np.sqrt(np.sum(sig_dm**2, axis=1))
    norm[norm == 0.0] = 1.0
    sig_u = sig_dm / norm[:, None]
    ref_idx = int(np.argmax(rms_sig))
    ref = sig_u[ref_idx]

    # Vectorized zero-padded cross-correlation over lags [-max_lag, +max_lag].
    pad = np.pad(sig_u, ((0, 0), (c.max_lag, c.max_lag)), mode="constant")
    windows = sliding_window_view(pad, sig_u.shape[1], axis=1)  # (n_el, 2*max_lag+1, L_sig)
    cc = np.einsum("nkl,l->nk", windows, ref)
    best_k = np.argmax(cc, axis=1)
    lags = best_k - c.max_lag

    peak_vals = np.abs(cc[np.arange(n_el), best_k])
    coherence = float(np.mean(np.delete(peak_vals, ref_idx)))

    # Non-circular delay-and-sum directly inside the full filtered buffer (zero wrap distortion).
    l_sig, l_noi = c.s1 - c.s0, c.n1 - c.n0
    sig_idx = (c.s0 + lags)[:, None] + np.arange(l_sig)[None, :]
    noi_idx = (c.n0 + lags)[:, None] + np.arange(l_noi)[None, :]
    rows = np.arange(n_el)[:, None]
    b_sig = valid[rows, sig_idx].mean(axis=0)
    b_noi = valid[rows, noi_idx].mean(axis=0)

    rms_bn = float(np.sqrt(np.mean(b_noi**2)))
    beam_snr = float(np.sqrt(np.mean(b_sig**2)) / rms_bn) if rms_bn > 0.0 else float("nan")
    return single_snr, beam_snr, coherence


def compute_qc_for_h5(
    h5_path: str | Path,
    fmin: float = DEFAULT_FMIN_HZ,
    fmax: float = DEFAULT_FMAX_HZ,
    noise_win: tuple[float, float] = DEFAULT_NOISE_WIN,
    signal_win: tuple[float, float] = DEFAULT_SIGNAL_WIN,
    max_lag_sec: float = DEFAULT_MAX_LAG_SEC,
    batch_size: int = 64,
) -> dict[str, Any]:
    """Compute and write ``beam_snr``, ``coherence``, and ``extra/single_snr`` into an HDF5 file."""
    h5_path = Path(h5_path)
    validate_h5(h5_path)

    with h5py.File(h5_path, "r+") as f:
        fs = h5_attr_float(f, "fs")
        p_idx = h5_attr_int(f, "p_sample_idx")
        wf_ds = h5_dataset(f, "waveforms")
        n_events, n_stations, t_len = wf_ds.shape
        mask_ds = h5_dataset(f, "station_mask") if "station_mask" in f else None

        cache = _build_qc_cache(
            t_len, fs, p_idx, fmin=fmin, fmax=fmax,
            noise_win=noise_win, signal_win=signal_win, max_lag_sec=max_lag_sec,
        )

        single_snr = np.full(n_events, np.nan, dtype=np.float32)
        beam_snr = np.full(n_events, np.nan, dtype=np.float32)
        coherence = np.full(n_events, np.nan, dtype=np.float32)

        for i0 in tqdm(range(0, n_events, batch_size), desc="Compute QC"):
            i1 = min(i0 + batch_size, n_events)
            wf_chunk = np.asarray(wf_ds[i0:i1], dtype=np.float32)
            mask_chunk = (
                np.asarray(mask_ds[i0:i1], dtype=bool)
                if mask_ds is not None
                else np.ones((i1 - i0, n_stations), dtype=bool)
            )
            for k in range(i1 - i0):
                s_snr, b_snr, coh = _compute_event_qc(
                    wf_chunk[k], mask_chunk[k], fs=fs, p_sample_idx=p_idx, _cache=cache
                )
                single_snr[i0 + k] = s_snr
                beam_snr[i0 + k] = b_snr
                coherence[i0 + k] = coh

        # Overwrite cleanly so re-running with a new frequency band always works.
        for name, arr in [("beam_snr", beam_snr), ("coherence", coherence)]:
            if name in f:
                del f[name]
            f.create_dataset(name, data=arr, dtype=np.float32)

        extra = f["extra"] if "extra" in f else f.create_group("extra")
        if not isinstance(extra, h5py.Group):
            raise TypeError("'extra' must be an HDF5 group")
        if "single_snr" in extra:
            del extra["single_snr"]
        extra.create_dataset("single_snr", data=single_snr, dtype=np.float32)

        # Record exact QC provenance in root attrs.
        f.attrs["qc_fmin_hz"] = float(fmin)
        f.attrs["qc_fmax_hz"] = float(fmax)
        f.attrs["qc_noise_win_s"] = np.array(noise_win, dtype=np.float32)
        f.attrs["qc_signal_win_s"] = np.array(signal_win, dtype=np.float32)
        f.attrs["qc_max_lag_s"] = float(max_lag_sec)

    summary = validate_h5(h5_path)
    summary["beam_snr_median"] = float(np.nanmedian(beam_snr))
    summary["coherence_median"] = float(np.nanmedian(coherence))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute reference QC tags for a canonical raw HDF5 file.")
    parser.add_argument("--h5", default="data/geres/geres_raw.h5", help="Canonical raw HDF5 path")
    parser.add_argument("--fmin", type=float, default=DEFAULT_FMIN_HZ)
    parser.add_argument("--fmax", type=float, default=DEFAULT_FMAX_HZ)
    parser.add_argument("--noise-win", type=float, nargs=2, default=DEFAULT_NOISE_WIN)
    parser.add_argument("--signal-win", type=float, nargs=2, default=DEFAULT_SIGNAL_WIN)
    parser.add_argument("--max-lag", type=float, default=DEFAULT_MAX_LAG_SEC)
    args = parser.parse_args()

    summary = compute_qc_for_h5(
        h5_path=args.h5,
        fmin=args.fmin,
        fmax=args.fmax,
        noise_win=(args.noise_win[0], args.noise_win[1]),
        signal_win=(args.signal_win[0], args.signal_win[1]),
        max_lag_sec=args.max_lag,
    )
    print("QC enrichment complete & schema-validated:")
    for k, v in summary.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
