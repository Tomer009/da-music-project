"""Convert raw GERES miniSEED waveforms + CSS3.0 CSVs into canonical raw HDF5.

Design principles:
  1. Store RAW un-filtered waveforms in a generous window around arrival.time
     (default [-30 s, +30 s] -> T=2400 samples at 40 Hz, p_sample_idx=1200).
     No bandpass filtering or short-window slicing is baked into disk storage.
  2. Keep every station in canonical 25-element order with a boolean
     ``station_mask`` so missing elements (e.g. GEC4) are handled cleanly.
  3. Compute reference QC tags (``beam_snr``, ``coherence``, ``single_snr``) on
     a temporary filtered copy so downstream experiments can bucket or filter
     events (All / Clean / Hard) without altering the stored raw data.

Usage:
    .venv/bin/python -m data_prep.geres_to_h5 --max-events 200 --out data/geres/geres_pilot_200.h5
    .venv/bin/python -m data_prep.geres_to_h5 --max-events 0   --out data/geres/geres_raw.h5
"""
from __future__ import annotations

import argparse
import io
import os
import tarfile
from pathlib import Path
from typing import Iterator

import h5py
import numpy as np
import pandas as pd
from obspy import Stream, UTCDateTime, read
from obspy.geodetics import gps2dist_azimuth
from scipy.signal import butter, detrend, sosfiltfilt
from scipy.signal.windows import tukey
from tqdm import tqdm

from data_prep.schema import SCHEMA_VERSION, assign_stratified_splits, validate_h5

DEG2KM = 111.195
ARRAY_REF_LAT = 48.845
ARRAY_REF_LON = 13.702
DEFAULT_GEOM_CSV = Path(__file__).with_name("geres_geometry.csv")
CLIP_INT32_THRESH = 0.98 * (2**31)


def load_geometry(csv_path: str | Path = DEFAULT_GEOM_CSV) -> tuple[list[str], np.ndarray]:
    """Load canonical station names and (M, 3) [East, North, Up] coordinates [km]."""
    df = pd.read_csv(csv_path)
    names = [str(s).strip() for s in df["element"].tolist()]
    enu = df[["east_km", "north_km", "up_km"]].to_numpy(dtype=np.float32)
    return names, enu


def load_catalog(arrival_csv: str | Path, assoc_csv: str | Path, origin_csv: str | Path) -> pd.DataFrame:
    """Join CSS3.0 arrival + assoc + origin tables keyed by ``arid``."""
    arr = pd.read_csv(arrival_csv)
    assoc = pd.read_csv(assoc_csv)[["arid", "orid"]]
    org = pd.read_csv(origin_csv)[["orid", "lat", "lon", "depth", "mb"]].rename(
        columns={"lat": "ev_lat", "lon": "ev_lon", "depth": "ev_depth_km", "mb": "ev_mb"}
    )
    cat = arr.merge(assoc, on="arid", how="left").merge(org, on="orid", how="left")

    cat["idc_az_rad"] = np.deg2rad(cat["azimuth"].to_numpy(dtype=np.float64)) % (2.0 * np.pi)
    cat["idc_slow_skm"] = cat["slow"].to_numpy(dtype=np.float64) / DEG2KM

    true_baz = np.full(len(cat), np.nan, dtype=np.float64)
    dist_deg = np.full(len(cat), np.nan, dtype=np.float64)
    for i, (la, lo) in enumerate(zip(cat["ev_lat"], cat["ev_lon"])):
        if pd.isna(la) or pd.isna(lo):
            continue
        dist_m, az_st_ev, _ = gps2dist_azimuth(ARRAY_REF_LAT, ARRAY_REF_LON, float(la), float(lo))
        true_baz[i] = np.deg2rad(az_st_ev) % (2.0 * np.pi)
        dist_deg[i] = (dist_m / 1000.0) / DEG2KM

    cat["true_baz_rad"] = true_baz
    cat["dist_deg"] = dist_deg
    return cat.set_index("arid")


def iter_mseed_source(source_path: str | Path) -> Iterator[tuple[int, Stream]]:
    """Stream (arid, obspy.Stream) from a .tar.gz archive or a directory of .mseed files."""
    source_path = Path(source_path)
    if source_path.is_dir():
        for fn in sorted(source_path.iterdir()):
            if fn.suffix == ".mseed":
                yield int(fn.stem), read(str(fn), format="MSEED")
        return

    with tarfile.open(source_path, "r:gz") as tar:
        for member in tar:
            if not member.isfile() or not member.name.endswith(".mseed"):
                continue
            arid = int(os.path.basename(member.name).split(".")[0])
            fh = tar.extractfile(member)
            if fh is None:
                continue
            yield arid, read(io.BytesIO(fh.read()), format="MSEED")


def extract_raw_window(
    stream: Stream,
    p_time: UTCDateTime,
    station_names: list[str],
    fs: float = 40.0,
    pre_sec: float = 30.0,
    post_sec: float = 30.0,
) -> tuple[np.ndarray, np.ndarray, bool, float]:
    """Cut a raw (un-filtered) [p_time - pre_sec, p_time + post_sec) window.

    Returns:
        waveforms:    (M, T) float32 raw ADC counts (zeros for missing stations)
        station_mask: (M,)   bool    True where station had a complete valid trace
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
        if not traces or len(traces) != 1:
            continue
        tr = traces[0]
        if abs(tr.stats.sampling_rate - fs) > 1e-6:
            continue

        p_idx = int(round((p_time - tr.stats.starttime) * fs))
        i0, i1 = p_idx - n_pre, p_idx + n_post
        if i0 < 0 or i1 > tr.stats.npts:
            continue

        raw_seg = np.asarray(tr.data[i0:i1])
        if raw_seg.shape[0] != t_len or not np.all(np.isfinite(raw_seg)):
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
    fmin: float = 1.5,
    fmax: float = 6.0,
    noise_win: tuple[float, float] = (-25.0, -3.0),
    signal_win: tuple[float, float] = (-0.5, 3.5),
) -> tuple[float, float, float]:
    """Compute reference QC metrics on a TEMPORARY filtered copy (never mutates input).

    Returns ``(single_snr, beam_snr, coherence)`` using the standard 1.5-6.0 Hz band.
    """
    valid = waveforms[station_mask].astype(np.float64, copy=True)
    n_el, t_len = valid.shape
    if n_el < 2:
        return float("nan"), float("nan"), float("nan")

    # Detrend, taper, and zero-phase Butterworth bandpass on the temporary copy.
    valid = detrend(valid, axis=1, type="linear")
    valid -= valid.mean(axis=1, keepdims=True)
    valid *= tukey(t_len, alpha=0.10)[None, :]
    sos = butter(4, [fmin, fmax], btype="bandpass", fs=fs, output="sos")
    valid = sosfiltfilt(sos, valid, axis=1)

    def _slice(win: tuple[float, float]) -> np.ndarray:
        a = max(0, p_sample_idx + int(round(win[0] * fs)))
        b = min(t_len, p_sample_idx + int(round(win[1] * fs)))
        return valid[:, a:b]

    noi = _slice(noise_win)
    sig = _slice(signal_win)
    if noi.shape[1] < 8 or sig.shape[1] < 8:
        return float("nan"), float("nan"), float("nan")

    rms_sig = np.sqrt(np.mean(sig**2, axis=1))
    rms_noi = np.sqrt(np.mean(noi**2, axis=1))
    rms_noi[rms_noi == 0] = np.nan
    single_snr = float(np.nanmedian(rms_sig / rms_noi))

    # Data-driven inter-station alignment (+/- 0.5 s max move-out) vs peak-energy sensor.
    max_lag = int(round(0.5 * fs))
    ref_idx = int(np.argmax(rms_sig))
    norm = np.sqrt(np.sum(sig**2, axis=1))
    norm[norm == 0] = 1.0
    sig_u = sig / norm[:, None]
    ref = sig_u[ref_idx]

    lags = np.zeros(n_el, dtype=int)
    peaks = []
    for i in range(n_el):
        cc = np.correlate(sig_u[i], ref, mode="full")
        c = cc.size // 2
        seg = cc[c - max_lag : c + max_lag + 1]
        k = int(np.argmax(seg))
        lags[i] = k - max_lag
        if i != ref_idx:
            peaks.append(abs(float(seg[k])))
    coherence = float(np.mean(peaks)) if peaks else 0.0

    # Delay-and-sum beam SNR (comparable to IDC arrival.snr).
    b_sig = np.mean([np.roll(sig[i], -int(lags[i])) for i in range(n_el)], axis=0)
    b_noi = np.mean([np.roll(noi[i], -int(lags[i])) for i in range(n_el)], axis=0)
    rms_bn = float(np.sqrt(np.mean(b_noi**2)))
    beam_snr = float(np.sqrt(np.mean(b_sig**2)) / rms_bn) if rms_bn > 0 else float("nan")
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
) -> dict:
    """Convert raw GERES archive + CSS3.0 tables into a canonical raw HDF5 file."""
    station_names, geom_enu_km = load_geometry(geom_csv)
    catalog = load_catalog(arrival_csv, assoc_csv, origin_csv)
    p_sample_idx = int(round(pre_sec * fs))

    records: list[dict] = []
    skipped = {"missing_meta": 0, "too_few_channels": 0}
    total_target = max_events if max_events > 0 else len(catalog)

    pbar = tqdm(iter_mseed_source(source_path), total=total_target, desc="GERES -> H5")
    for arid, st in pbar:
        if arid not in catalog.index:
            skipped["missing_meta"] += 1
            continue
        row = catalog.loc[arid]
        wf, mask, clipped, p_off = extract_raw_window(
            st, UTCDateTime(float(row["time"])), station_names, fs=fs, pre_sec=pre_sec, post_sec=post_sec
        )
        n_ch = int(mask.sum())
        if n_ch < min_channels:
            skipped["too_few_channels"] += 1
            continue

        single_snr, beam_snr, coh = compute_reference_qc(wf, mask, fs=fs, p_sample_idx=p_sample_idx)
        records.append(
            {
                "waveforms": wf,
                "station_mask": mask,
                "true_baz_rad": float(row["true_baz_rad"]),
                "idc_az_rad": float(row["idc_az_rad"]),
                "idc_slow_skm": float(row["idc_slow_skm"]),
                "iphase": str(row["iphase"]),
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
        if max_events > 0 and len(records) >= max_events:
            break
    pbar.close()

    if not records:
        raise RuntimeError(f"No valid events converted! Skipped counts: {skipped}")

    n = len(records)
    m, t = records[0]["waveforms"].shape
    true_baz = np.array([r["true_baz_rad"] for r in records], dtype=np.float32)
    origin_ids = np.array([r["origin_id"] for r in records], dtype=np.int64)
    splits = assign_stratified_splits(true_baz, group_ids=origin_ids, seed=seed)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    str_dt = h5py.string_dtype(encoding="utf-8")

    with h5py.File(out_path, "w") as f:
        # Root attributes
        f.attrs["schema_version"] = SCHEMA_VERSION
        f.attrs["dataset"] = "GERES2025"
        f.attrs["fs"] = float(fs)
        f.attrs["p_sample_idx"] = int(p_sample_idx)
        f.attrs["pre_sec"] = float(pre_sec)
        f.attrs["post_sec"] = float(post_sec)
        f.attrs["array_ref_lat"] = ARRAY_REF_LAT
        f.attrs["array_ref_lon"] = ARRAY_REF_LON
        f.attrs["geometry_source"] = Path(geom_csv).name

        # Tier 1: Core
        wf_arr = np.stack([r["waveforms"] for r in records], axis=0)
        f.create_dataset(
            "waveforms", data=wf_arr, dtype=np.float32, chunks=(min(16, n), m, t), compression="lzf"
        )
        f.create_dataset("geom_enu_km", data=geom_enu_km, dtype=np.float32)
        f.create_dataset("true_baz_rad", data=true_baz, dtype=np.float32)
        f.create_dataset("split", data=splits, dtype=np.int8)

        # Tier 2: Standard Optional
        f.create_dataset("station_mask", data=np.stack([r["station_mask"] for r in records]), dtype=bool)
        f.create_dataset("station_names", data=np.array(station_names, dtype=object), dtype=str_dt)
        f.create_dataset("idc_az_rad", data=np.array([r["idc_az_rad"] for r in records], dtype=np.float32))
        f.create_dataset("idc_slow_skm", data=np.array([r["idc_slow_skm"] for r in records], dtype=np.float32))
        f.create_dataset("iphase", data=np.array([r["iphase"] for r in records], dtype=object), dtype=str_dt)
        f.create_dataset("beam_snr", data=np.array([r["beam_snr"] for r in records], dtype=np.float32))
        f.create_dataset("coherence", data=np.array([r["coherence"] for r in records], dtype=np.float32))
        f.create_dataset("clipped", data=np.array([r["clipped"] for r in records], dtype=bool))
        f.create_dataset("event_id", data=np.array([r["event_id"] for r in records], dtype=np.int64))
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
            extra.create_dataset(key, data=np.array([r[key] for r in records], dtype=dt))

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
