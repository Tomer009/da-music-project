"""Convert raw GERES miniSEED waveforms + CSS3.0 CSVs into canonical raw HDF5.

Design principles:
  1. Store RAW un-filtered waveforms in a generous window around arrival.time
     (default [-30 s, +30 s) -> T=2400 samples at 40 Hz, p_sample_idx=1200).
     No bandpass filtering or short-window slicing is baked into disk storage.
  2. Keep every station in canonical 25-element order with a boolean
     ``station_mask`` so missing elements (e.g. GEC4) are handled cleanly.
  3. Stream waveforms into HDF5 in small batches with (1, M, T) LZF chunks so
     peak RAM stays ~20 MB (even for all 8,056 events) and random DataLoader
     reads are ~10x faster than multi-event chunks.
  4. Compute reference QC tags (``beam_snr``, ``coherence``, ``single_snr``) on
     a TEMPORARY filtered copy using non-circular lag alignment inside the 60 s
     buffer (zero wrap-around distortion, never mutating stored raw data).

Usage:
    .venv/bin/python -m data_prep.geres_to_h5 --max-events 200 --out data/geres/geres_pilot_200.h5
    .venv/bin/python -m data_prep.geres_to_h5 --max-events 0   --out data/geres/geres_raw.h5
"""
from __future__ import annotations

import argparse
import io
import os
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import h5py
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from obspy import Stream, UTCDateTime, read
from obspy.geodetics import gps2dist_azimuth
from scipy.signal import butter, detrend, sosfiltfilt
from scipy.signal.windows import tukey
from tqdm import tqdm

from data_prep.schema import SCHEMA_VERSION, assign_stratified_splits, validate_h5, wrap_rad_float32

DEG2KM = 111.195
ARRAY_REF_LAT = 48.845
ARRAY_REF_LON = 13.702
DEFAULT_GEOM_CSV = Path(__file__).with_name("geres_geometry.csv")
CLIP_INT32_THRESH = 0.98 * (2**31)

# Default reference QC filter & window parameters (stored in HDF5 root attrs for provenance).
QC_FMIN_HZ = 1.5
QC_FMAX_HZ = 6.0
QC_TAPER_ALPHA = 0.10  # Tukey alpha=0.10 -> 5% cosine taper on each end of the 60 s trace
QC_NOISE_WIN = (-25.0, -3.0)
QC_SIGNAL_WIN = (-0.5, 3.5)
QC_MAX_LAG_SEC = 0.5


@dataclass(frozen=True)
class _QCCache:
    """Precomputed DSP objects reused across all events during conversion."""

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
    fmin: float = QC_FMIN_HZ,
    fmax: float = QC_FMAX_HZ,
    noise_win: tuple[float, float] = QC_NOISE_WIN,
    signal_win: tuple[float, float] = QC_SIGNAL_WIN,
    taper_alpha: float = QC_TAPER_ALPHA,
    max_lag_sec: float = QC_MAX_LAG_SEC,
) -> _QCCache:
    """Precompute Butterworth SOS filter, Tukey taper, and validated window indices."""
    n0 = p_sample_idx + int(round(noise_win[0] * fs))
    n1 = p_sample_idx + int(round(noise_win[1] * fs))
    s0 = p_sample_idx + int(round(signal_win[0] * fs))
    s1 = p_sample_idx + int(round(signal_win[1] * fs))
    max_lag = int(round(max_lag_sec * fs))

    # Guard against windows colliding with the end-taper or out-of-bounds lag shifts.
    taper_samples = int(np.ceil(0.5 * taper_alpha * t_len))
    if n0 < max_lag or s1 + max_lag > t_len:
        raise ValueError(
            f"QC windows [{n0}:{n1}], [{s0}:{s1}] with max_lag={max_lag} exceed [0, {t_len})."
        )
    if n0 < taper_samples or s1 > t_len - taper_samples:
        raise ValueError(
            f"QC windows overlap the {taper_samples}-sample end taper; increase pre_sec/post_sec."
        )
    if (s1 - s0) <= max_lag or (n1 - n0) < 8:
        raise ValueError("QC signal/noise windows are too short for lag alignment.")

    # butter(4, [fmin, fmax], btype='bandpass') -> 8th-order bandpass (4 poles/edge),
    # applied forward+backward via sosfiltfilt for zero-phase response.
    sos = butter(4, [fmin, fmax], btype="bandpass", fs=fs, output="sos")
    taper = tukey(t_len, alpha=taper_alpha)
    return _QCCache(sos=sos, taper=taper, n0=n0, n1=n1, s0=s0, s1=s1, max_lag=max_lag)


def load_geometry(csv_path: str | Path = DEFAULT_GEOM_CSV) -> tuple[list[str], np.ndarray]:
    """Load canonical station names and (M, 3) [East, North, Up] coordinates [km]."""
    df = pd.read_csv(csv_path)
    names = [str(s).strip() for s in df["element"].tolist()]
    enu = df[["east_km", "north_km", "up_km"]].to_numpy(dtype=np.float32)
    return names, enu


def load_catalog(arrival_csv: str | Path, assoc_csv: str | Path, origin_csv: str | Path) -> pd.DataFrame:
    """Join CSS3.0 arrival + assoc + origin tables keyed by unique ``arid``."""
    arr = pd.read_csv(arrival_csv)
    assoc = pd.read_csv(assoc_csv)[["arid", "orid"]]
    org = pd.read_csv(origin_csv)[["orid", "lat", "lon", "depth", "mb"]].rename(
        columns={"lat": "ev_lat", "lon": "ev_lon", "depth": "ev_depth_km", "mb": "ev_mb"}
    )
    if not arr["arid"].is_unique:
        raise ValueError("arrival.csv contains duplicate 'arid' entries.")
    if not assoc["arid"].is_unique:
        raise ValueError("assoc.csv contains duplicate 'arid' entries.")
    if not org["orid"].is_unique:
        raise ValueError("origin.csv contains duplicate 'orid' entries.")

    cat = arr.merge(assoc, on="arid", how="left").merge(org, on="orid", how="left")
    cat["idc_az_rad"] = wrap_rad_float32(np.deg2rad(cat["azimuth"].to_numpy(dtype=np.float64)))
    cat["idc_slow_skm"] = (cat["slow"].to_numpy(dtype=np.float64) / DEG2KM).astype(np.float32)

    # gps2dist_azimuth(array -> event): 2nd return value is back-azimuth clockwise from North.
    true_baz = np.full(len(cat), np.nan, dtype=np.float64)
    dist_deg = np.full(len(cat), np.nan, dtype=np.float64)
    for i, (la, lo) in enumerate(zip(cat["ev_lat"], cat["ev_lon"])):
        if pd.isna(la) or pd.isna(lo):
            continue
        dist_m, az_st_ev, _ = gps2dist_azimuth(ARRAY_REF_LAT, ARRAY_REF_LON, float(la), float(lo))
        true_baz[i] = np.deg2rad(az_st_ev)
        dist_deg[i] = (dist_m / 1000.0) / DEG2KM

    cat["true_baz_rad"] = wrap_rad_float32(true_baz)
    cat["dist_deg"] = dist_deg.astype(np.float32)
    return cat.set_index("arid")


def iter_mseed_source(source_path: str | Path) -> Iterator[tuple[int, Stream]]:
    """Stream (arid, obspy.Stream) from a .tar.gz archive or a directory of .mseed files."""
    source_path = Path(source_path)
    if source_path.is_dir():
        for fn in sorted(source_path.iterdir()):
            if fn.suffix == ".mseed" and not fn.name.startswith("._"):
                yield int(fn.stem), read(str(fn), format="MSEED")
        return

    with tarfile.open(source_path, "r:gz") as tar:
        for member in tar:
            base = os.path.basename(member.name)
            if not member.isfile() or not base.endswith(".mseed") or base.startswith("._"):
                continue
            arid = int(Path(base).stem)
            fh = tar.extractfile(member)
            if fh is None:
                continue
            yield arid, read(io.BytesIO(fh.read()), format="MSEED")


def _slice_station_traces(
    traces: list, p_time: UTCDateTime, fs: float, n_pre: int, n_post: int
) -> np.ndarray | None:
    """Return a gapless raw slice of length ``n_pre + n_post`` around ``p_time``, or None.

    Handles multi-segment stations gracefully: if a gap occurred outside
    ``[-pre_sec, +post_sec)`` (e.g. late in the 5-minute file), the intact
    segment covering ``[-pre_sec, +post_sec)`` is recovered without data loss.
    Any gap inside the window returns None so the station is cleanly masked.
    """
    t_len = n_pre + n_post
    candidates = traces
    if len(traces) > 1:
        # Merge any contiguous gapless fragments while leaving real gaps masked.
        merged = Stream(traces=[tr.copy() for tr in traces])
        merged.merge(method=0, fill_value=None)
        candidates = list(merged)

    for tr in candidates:
        if abs(tr.stats.sampling_rate - fs) > 1e-6:
            continue
        p_idx = int(round((p_time - tr.stats.starttime) * fs))
        i0, i1 = p_idx - n_pre, p_idx + n_post
        if i0 < 0 or i1 > tr.stats.npts:
            continue
        seg = tr.data[i0:i1]
        if np.ma.isMaskedArray(seg) and np.ma.is_masked(seg):
            continue
        arr = np.asarray(seg)
        if arr.shape[0] == t_len and np.all(np.isfinite(arr)):
            return arr
    return None


def extract_raw_window(
    stream: Stream,
    p_time: UTCDateTime,
    station_names: list[str],
    fs: float = 40.0,
    pre_sec: float = 30.0,
    post_sec: float = 30.0,
) -> tuple[np.ndarray, np.ndarray, bool, float]:
    """Cut a raw (un-filtered) ``[p_time - pre_sec, p_time + post_sec)`` window.

    Returns:
        waveforms:    (M, T) float32 raw ADC counts (zeros for missing stations)
        station_mask: (M,)   bool    True where station had an intact valid trace
        clipped:      bool           True if any valid raw sample hits int32 rails
        p_offset_s:   float          Arrival offset from earliest trace start [s]
    """
    n_pre = int(round(pre_sec * fs))
    n_post = int(round(post_sec * fs))
    t_len = n_pre + n_post
    m_total = len(station_names)

    waveforms = np.zeros((m_total, t_len), dtype=np.float32)
    mask = np.zeros(m_total, dtype=bool)
    clipped = False

    by_station: dict[str, list] = {}
    for tr in stream:
        by_station.setdefault(tr.stats.station, []).append(tr)

    t0 = min((tr.stats.starttime for tr in stream), default=None)
    p_offset_s = float(p_time - t0) if t0 is not None else float("nan")

    for idx, sta in enumerate(station_names):
        traces = by_station.get(sta)
        if not traces:
            continue
        raw_seg = _slice_station_traces(traces, p_time, fs, n_pre, n_post)
        if raw_seg is None:
            continue
        if np.any(np.abs(raw_seg.astype(np.float64)) >= CLIP_INT32_THRESH):
            clipped = True
        waveforms[idx] = raw_seg.astype(np.float32)
        mask[idx] = True

    return waveforms, mask, clipped, p_offset_s


def compute_reference_qc(
    waveforms: np.ndarray,
    station_mask: np.ndarray,
    fs: float,
    p_sample_idx: int,
    fmin: float = QC_FMIN_HZ,
    fmax: float = QC_FMAX_HZ,
    noise_win: tuple[float, float] = QC_NOISE_WIN,
    signal_win: tuple[float, float] = QC_SIGNAL_WIN,
    _cache: _QCCache | None = None,
) -> tuple[float, float, float]:
    """Compute reference QC metrics on a TEMPORARY filtered copy (never mutates input).

    Steps (matching Malaak's validated QC, upgraded to non-circular beam alignment):
      1. Linear detrend + demean + 5% cosine taper + zero-phase 4-pole Butterworth.
      2. Compute median single-element RMS SNR (``signal_win`` vs ``noise_win``).
      3. Align each station to the highest-energy reference station via demeaned
         normalized cross-correlation within ``+/- 0.5 s`` -> ``coherence``.
         Lag sign convention: ``lag > 0`` means station ``i`` arrives later than
         ``ref``, so we read ``valid[i, a + lag : b + lag]`` (zero circular wrap!).
      4. Stack aligned stations for both signal and noise -> ``beam_snr``.
    """
    valid = waveforms[station_mask].astype(np.float64, copy=True)
    n_el, t_len = valid.shape
    if n_el < 2:
        return float("nan"), float("nan"), float("nan")

    c = _cache or _build_qc_cache(t_len, fs, p_sample_idx, fmin, fmax, noise_win, signal_win)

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

    # Demean the 4 s signal window before normalized cross-correlation (exact parity with _align_lags).
    sig_dm = sig - sig.mean(axis=1, keepdims=True)
    norm = np.sqrt(np.sum(sig_dm**2, axis=1))
    norm[norm == 0.0] = 1.0
    sig_u = sig_dm / norm[:, None]
    ref_idx = int(np.argmax(rms_sig))
    ref = sig_u[ref_idx]

    # Vectorized zero-padded cross-correlation over lags [-max_lag, +max_lag]:
    # cc[i, k] = sum_n sig_u[i, n + lag] * ref[n], where lag = k - max_lag.
    pad = np.pad(sig_u, ((0, 0), (c.max_lag, c.max_lag)), mode="constant")
    windows = sliding_window_view(pad, sig_u.shape[1], axis=1)  # (n_el, 2*max_lag+1, L_sig)
    cc = np.einsum("nkl,l->nk", windows, ref)
    best_k = np.argmax(cc, axis=1)
    lags = best_k - c.max_lag

    peak_vals = np.abs(cc[np.arange(n_el), best_k])
    coherence = float(np.mean(np.delete(peak_vals, ref_idx)))

    # Non-circular delay-and-sum directly inside the 60 s filtered buffer (zero wrap distortion).
    l_sig, l_noi = c.s1 - c.s0, c.n1 - c.n0
    sig_idx = (c.s0 + lags)[:, None] + np.arange(l_sig)[None, :]
    noi_idx = (c.n0 + lags)[:, None] + np.arange(l_noi)[None, :]
    rows = np.arange(n_el)[:, None]
    b_sig = valid[rows, sig_idx].mean(axis=0)
    b_noi = valid[rows, noi_idx].mean(axis=0)

    rms_bn = float(np.sqrt(np.mean(b_noi**2)))
    beam_snr = float(np.sqrt(np.mean(b_sig**2)) / rms_bn) if rms_bn > 0.0 else float("nan")
    return single_snr, beam_snr, coherence


def convert_geres_to_h5(
    source_path: str | Path,
    arrival_csv: str | Path,
    assoc_csv: str | Path,
    origin_csv: str | Path,
    out_path: str | Path,
    geom_csv: str | Path = DEFAULT_GEOM_CSV,
    fs: float = 40.0,
    pre_sec: float = 30.0,
    post_sec: float = 30.0,
    min_channels: int = 16,
    max_events: int = 0,
    seed: int = 42,
    write_batch_size: int = 64,
) -> dict:
    """Stream raw GERES archive + CSS3.0 tables into a schema-validated raw HDF5 file."""
    if min_channels < 1:
        raise ValueError(f"min_channels must be >= 1, got {min_channels}")
    station_names, geom_enu_km = load_geometry(geom_csv)
    catalog = load_catalog(arrival_csv, assoc_csv, origin_csv)
    m = len(station_names)
    p_sample_idx = int(round(pre_sec * fs))
    t_len = p_sample_idx + int(round(post_sec * fs))
    qc_cache = _build_qc_cache(t_len, fs, p_sample_idx)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

    skipped = {"missing_meta": 0, "too_few_channels": 0}
    meta_rows: list[dict] = []
    wf_buf: list[np.ndarray] = []
    mask_buf: list[np.ndarray] = []
    written = 0

    def _flush(wf_ds, mask_ds) -> None:
        nonlocal written
        if not wf_buf:
            return
        k = len(wf_buf)
        wf_ds.resize(written + k, axis=0)
        mask_ds.resize(written + k, axis=0)
        wf_ds[written : written + k] = np.stack(wf_buf, axis=0)
        mask_ds[written : written + k] = np.stack(mask_buf, axis=0)
        written += k
        wf_buf.clear()
        mask_buf.clear()

    str_dt = h5py.string_dtype(encoding="utf-8")
    total_target = max_events if max_events > 0 else len(catalog)

    try:
        with h5py.File(tmp_path, "w") as f:
            # Root attributes (core contract + geometry/QC provenance)
            f.attrs["schema_version"] = SCHEMA_VERSION
            f.attrs["dataset"] = "GERES2025"
            f.attrs["fs"] = float(fs)
            f.attrs["p_sample_idx"] = int(p_sample_idx)
            f.attrs["pre_sec"] = float(pre_sec)
            f.attrs["post_sec"] = float(post_sec)
            f.attrs["array_ref_lat"] = ARRAY_REF_LAT
            f.attrs["array_ref_lon"] = ARRAY_REF_LON
            f.attrs["geometry_source"] = Path(geom_csv).name
            f.attrs["qc_fmin_hz"] = QC_FMIN_HZ
            f.attrs["qc_fmax_hz"] = QC_FMAX_HZ
            f.attrs["qc_noise_win_s"] = np.array(QC_NOISE_WIN, dtype=np.float32)
            f.attrs["qc_signal_win_s"] = np.array(QC_SIGNAL_WIN, dtype=np.float32)

            # (1, M, T) LZF chunking: ~10x faster random single-event DataLoader reads!
            wf_ds = f.create_dataset(
                "waveforms", shape=(0, m, t_len), maxshape=(None, m, t_len),
                dtype=np.float32, chunks=(1, m, t_len), compression="lzf",
            )
            mask_ds = f.create_dataset(
                "station_mask", shape=(0, m), maxshape=(None, m), dtype=bool, chunks=(64, m),
            )

            pbar = tqdm(total=total_target, desc="GERES -> H5")
            for arid, st in iter_mseed_source(source_path):
                if arid not in catalog.index:
                    skipped["missing_meta"] += 1
                    continue
                row = catalog.loc[arid]
                if pd.isna(row["time"]):
                    skipped["missing_meta"] += 1
                    continue

                wf, mask, clipped, p_off = extract_raw_window(
                    st, UTCDateTime(float(row["time"])), station_names,
                    fs=fs, pre_sec=pre_sec, post_sec=post_sec,
                )
                n_ch = int(mask.sum())
                if n_ch < min_channels:
                    skipped["too_few_channels"] += 1
                    continue

                single_snr, beam_snr, coh = compute_reference_qc(
                    wf, mask, fs=fs, p_sample_idx=p_sample_idx, _cache=qc_cache,
                )
                wf_buf.append(wf)
                mask_buf.append(mask)
                meta_rows.append(
                    {
                        "true_baz_rad": float(row["true_baz_rad"]),
                        "idc_az_rad": float(row["idc_az_rad"]),
                        "idc_slow_skm": float(row["idc_slow_skm"]),
                        "iphase": "" if pd.isna(row["iphase"]) else str(row["iphase"]).strip(),
                        "beam_snr": beam_snr,
                        "coherence": coh,
                        "clipped": clipped,
                        "event_id": int(arid),
                        "origin_id": int(row["orid"]) if pd.notna(row["orid"]) else -1,
                        "dist_deg": float(row["dist_deg"]),
                        "ev_depth_km": float(row["ev_depth_km"]) if pd.notna(row["ev_depth_km"]) else np.nan,
                        "ev_mb": float(row["ev_mb"]) if pd.notna(row["ev_mb"]) else np.nan,
                        "single_snr": single_snr,
                        "idc_snr": float(row["snr"]) if pd.notna(row["snr"]) else np.nan,
                        "p_offset_s": p_off,
                        "n_channels": n_ch,
                    }
                )
                if len(wf_buf) >= write_batch_size:
                    _flush(wf_ds, mask_ds)
                pbar.update(1)
                if max_events > 0 and len(meta_rows) >= max_events:
                    break
            pbar.close()
            _flush(wf_ds, mask_ds)

            if not meta_rows:
                raise RuntimeError(f"No valid events converted! Skipped counts: {skipped}")

            true_baz = wrap_rad_float32(np.array([r["true_baz_rad"] for r in meta_rows], dtype=np.float64))
            origin_ids = np.array([r["origin_id"] for r in meta_rows], dtype=np.int64)
            splits = assign_stratified_splits(true_baz, group_ids=origin_ids, seed=seed)

            # Remaining Tier 1 Core + Tier 2 Standard Optional
            f.create_dataset("geom_enu_km", data=geom_enu_km, dtype=np.float32)
            f.create_dataset("true_baz_rad", data=true_baz, dtype=np.float32)
            f.create_dataset("split", data=splits, dtype=np.int8)
            f.create_dataset("station_names", data=np.array(station_names, dtype=object), dtype=str_dt)
            f.create_dataset("idc_az_rad", data=wrap_rad_float32([r["idc_az_rad"] for r in meta_rows]), dtype=np.float32)
            f.create_dataset("idc_slow_skm", data=np.array([r["idc_slow_skm"] for r in meta_rows], dtype=np.float32))
            f.create_dataset("iphase", data=np.array([r["iphase"] for r in meta_rows], dtype=object), dtype=str_dt)
            f.create_dataset("beam_snr", data=np.array([r["beam_snr"] for r in meta_rows], dtype=np.float32))
            f.create_dataset("coherence", data=np.array([r["coherence"] for r in meta_rows], dtype=np.float32))
            f.create_dataset("clipped", data=np.array([r["clipped"] for r in meta_rows], dtype=bool))
            f.create_dataset("event_id", data=np.array([r["event_id"] for r in meta_rows], dtype=np.int64))
            f.create_dataset("origin_id", data=origin_ids, dtype=np.int64)

            # Tier 3: Dataset-Specific Extras
            extra = f.create_group("extra")
            for key, dt in [
                ("dist_deg", np.float32),
                ("ev_depth_km", np.float32),
                ("ev_mb", np.float32),
                ("single_snr", np.float32),
                ("idc_snr", np.float32),
                ("p_offset_s", np.float32),
                ("n_channels", np.int16),
            ]:
                extra.create_dataset(key, data=np.array([r[key] for r in meta_rows], dtype=dt))

        tmp_path.replace(out_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    summary = validate_h5(out_path)
    summary["skipped"] = skipped
    summary["file_size_mb"] = round(out_path.stat().st_size / (1024**2), 2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert raw GERES miniSEED + CSVs to canonical raw HDF5.")
    parser.add_argument("--source", default="data/geres/GERES2025data.tar.gz", help="Tar.gz archive or .mseed dir")
    parser.add_argument("--arrival", default="data/geres/arrival.csv")
    parser.add_argument("--assoc", default="data/geres/assoc.csv")
    parser.add_argument("--origin", default="data/geres/origin.csv")
    parser.add_argument("--geom", default=str(DEFAULT_GEOM_CSV))
    parser.add_argument("--out", default="data/geres/geres_raw.h5")
    parser.add_argument("--pre-sec", type=float, default=30.0)
    parser.add_argument("--post-sec", type=float, default=30.0)
    parser.add_argument("--min-channels", type=int, default=16)
    parser.add_argument("--max-events", type=int, default=0, help="0 = convert all events")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    summary = convert_geres_to_h5(
        source_path=args.source,
        arrival_csv=args.arrival,
        assoc_csv=args.assoc,
        origin_csv=args.origin,
        out_path=args.out,
        geom_csv=args.geom,
        pre_sec=args.pre_sec,
        post_sec=args.post_sec,
        min_channels=args.min_channels,
        max_events=args.max_events,
        seed=args.seed,
    )
    print("Conversion complete & schema-validated:")
    for k, v in summary.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
