"""Convert raw GERES miniSEED waveforms + CSS3.0 CSVs into canonical raw HDF5.

Design principles:
  1. Pure lossless format conversion: ZERO bandpass filtering, ZERO QC DSP, and
     ZERO event filtering (only completely empty 0-station files are skipped).
     Run this once ever; run ``data_prep.compute_qc`` afterwards to attach or
     recompute QC tags in ~5 seconds without touching the 3.4 GB .tar.gz.
  2. Store RAW un-filtered waveforms in a generous window around arrival.time
     (default [-30 s, +30 s) -> T=2400 samples at 40 Hz, p_sample_idx=1200).
  3. Keep every station in canonical 25-element order with a boolean
     ``station_mask`` so missing elements (e.g. GEC4) are handled cleanly.
  4. Stream waveforms into HDF5 in small batches with (1, M, T) LZF chunks so
     peak RAM stays ~20 MB and random DataLoader reads are ~10x faster.

Public API:
    convert_geres_to_h5, main

Usage:
    .venv/bin/python -m data_prep.geres_to_h5 --max-events 200 --out data/geres/geres_pilot_200.h5
    .venv/bin/python -m data_prep.geres_to_h5 --max-events 0   --out data/geres/geres_raw.h5
"""
from __future__ import annotations

import argparse
import io
import os
import tarfile
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
from obspy import Stream, Trace, UTCDateTime, read
from obspy.geodetics import gps2dist_azimuth
from tqdm import tqdm

from data_prep.schema import (
    SCHEMA_VERSION,
    assign_stratified_splits,
    validate_h5,
    wrap_rad_float32,
)

# Earth great-circle conversion factor: 1 degree of arc ~= 111.195 km.
# Used to convert IDC slowness from s/deg -> s/km and epicenter distance from km -> deg.
DEG2KM = 111.195

# Reference geographic location of the GERES seismic array (Bavarian Forest, Germany).
# Used ONLY as the origin for computing geodesic true_baz_rad (array -> epicenter).
ARRAY_REF_LAT = 48.845
ARRAY_REF_LON = 13.702

# Default path to the bundled 25-station ENU coordinate table sitting next to this script.
DEFAULT_GEOM_CSV = Path(__file__).with_name("geres_geometry.csv")

# Raw miniSEED samples are signed 32-bit integers (range +/- 2^31).
# Any sample reaching >= 98% of full scale is flagged as ADC rail clipping.
CLIP_INT32_THRESH = 0.98 * (2**31)


def _load_geometry(csv_path: str | Path = DEFAULT_GEOM_CSV) -> tuple[list[str], np.ndarray]:
    """Load canonical station names and (M, 3) [East, North, Up] coordinates [km]."""
    df = pd.read_csv(csv_path)
    names = [str(s).strip() for s in df["element"].tolist()]
    enu = df[["east_km", "north_km", "up_km"]].to_numpy(dtype=np.float32)
    return names, enu


def _load_catalog(arrival_csv: str | Path, assoc_csv: str | Path, origin_csv: str | Path) -> pd.DataFrame:
    """Join CSS3.0 arrival + assoc + origin tables keyed by unique ``arid``."""
    arr = pd.read_csv(arrival_csv)
    assoc = pd.DataFrame(pd.read_csv(assoc_csv)[["arid", "orid"]])
    org = pd.DataFrame(pd.read_csv(origin_csv)[["orid", "lat", "lon", "depth", "mb"]]).rename(
        columns={"lat": "ev_lat", "lon": "ev_lon", "depth": "ev_depth_km", "mb": "ev_mb"}
    )
    if not pd.Index(arr["arid"]).is_unique:
        raise ValueError("arrival.csv contains duplicate 'arid' entries.")
    if not pd.Index(assoc["arid"]).is_unique:
        raise ValueError("assoc.csv contains duplicate 'arid' entries.")
    if not pd.Index(org["orid"]).is_unique:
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


def _iter_mseed_source(source_path: str | Path) -> Iterator[tuple[int, Stream]]:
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
    traces: list[Trace], p_time: UTCDateTime, fs: float, n_pre: int, n_post: int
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
        p_idx = round((p_time - tr.stats.starttime) * fs)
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


def _extract_raw_window(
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
    n_pre = round(pre_sec * fs)
    n_post = round(post_sec * fs)
    t_len = n_pre + n_post
    m_total = len(station_names)

    waveforms = np.zeros((m_total, t_len), dtype=np.float32)
    mask = np.zeros(m_total, dtype=bool)
    clipped = False

    by_station: dict[str, list[Trace]] = {}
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


@contextmanager
def _atomic_path(target: Path) -> Generator[Path]:
    """Write to ``target.tmp`` and atomically rename on clean exit; delete ``.tmp`` on crash/Ctrl+C."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    try:
        yield tmp
        tmp.replace(target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _write_metadata_datasets(
    f: h5py.File,
    meta_rows: list[dict[str, Any]],
    station_names: list[str],
    geom_enu_km: np.ndarray,
    seed: int,
) -> None:
    """Write remaining Tier-1 Core, Tier-2 Optional, and Tier-3 Extra datasets."""
    str_dt = h5py.string_dtype(encoding="utf-8")
    true_baz = wrap_rad_float32([r["true_baz_rad"] for r in meta_rows])
    origin_ids = np.array([r["origin_id"] for r in meta_rows], dtype=np.int64)
    splits = assign_stratified_splits(true_baz, group_ids=origin_ids, seed=seed)

    # Tier 1 Core (waveforms already streamed)
    f.create_dataset("geom_enu_km", data=geom_enu_km, dtype=np.float32)
    f.create_dataset("true_baz_rad", data=true_baz, dtype=np.float32)
    f.create_dataset("split", data=splits, dtype=np.int8)

    # Tier 2 Standard Optional (station_mask already streamed)
    f.create_dataset("station_names", data=np.array(station_names, dtype=object), dtype=str_dt)
    f.create_dataset("idc_az_rad", data=wrap_rad_float32([r["idc_az_rad"] for r in meta_rows]), dtype=np.float32)
    f.create_dataset("idc_slow_skm", data=np.array([r["idc_slow_skm"] for r in meta_rows], dtype=np.float32))
    f.create_dataset("iphase", data=np.array([r["iphase"] for r in meta_rows], dtype=object), dtype=str_dt)
    f.create_dataset("clipped", data=np.array([r["clipped"] for r in meta_rows], dtype=bool))
    f.create_dataset("event_id", data=np.array([r["event_id"] for r in meta_rows], dtype=np.int64))
    f.create_dataset("origin_id", data=origin_ids, dtype=np.int64)

    # Tier 3 Dataset-Specific Extras
    extra = f.create_group("extra")
    for key, dt in [
        ("dist_deg", np.float32),
        ("ev_depth_km", np.float32),
        ("ev_mb", np.float32),
        ("idc_snr", np.float32),
        ("p_offset_s", np.float32),
        ("n_channels", np.int16),
    ]:
        extra.create_dataset(key, data=np.array([r[key] for r in meta_rows], dtype=dt))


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
    max_events: int = 0,
    seed: int = 42,
    write_batch_size: int = 64,
) -> dict[str, Any]:
    """Stream raw GERES archive + CSS3.0 tables into a schema-validated raw HDF5 file."""
    station_names, geom_enu_km = _load_geometry(geom_csv)
    catalog = _load_catalog(arrival_csv, assoc_csv, origin_csv)
    m = len(station_names)
    p_sample_idx = round(pre_sec * fs)
    t_len = p_sample_idx + round(post_sec * fs)
    out_path = Path(out_path)

    skipped = {"missing_meta": 0, "no_valid_stations": 0}
    meta_rows: list[dict[str, Any]] = []
    wf_buf: list[np.ndarray] = []
    mask_buf: list[np.ndarray] = []
    written = 0

    def _flush(wf_ds: h5py.Dataset, mask_ds: h5py.Dataset) -> None:
        """Append buffered waveforms/masks to HDF5 on disk and free the RAM buffers.

        Writing in batches of `write_batch_size` (default 64) keeps peak RAM around
        ~20 MB while avoiding the overhead of resizing HDF5 datasets on every event.
        """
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

    total_target = max_events if max_events > 0 else len(catalog)

    with _atomic_path(out_path) as tmp_path, h5py.File(tmp_path, "w") as f:
        f.attrs["schema_version"] = SCHEMA_VERSION
        f.attrs["dataset"] = "GERES2025"
        f.attrs["fs"] = float(fs)
        f.attrs["p_sample_idx"] = int(p_sample_idx)
        f.attrs["pre_sec"] = float(pre_sec)
        f.attrs["post_sec"] = float(post_sec)
        f.attrs["array_ref_lat"] = ARRAY_REF_LAT
        f.attrs["array_ref_lon"] = ARRAY_REF_LON
        f.attrs["geometry_source"] = Path(geom_csv).name

        # (1, M, T) LZF chunking: ~10x faster random single-event DataLoader reads.
        wf_ds = f.create_dataset(
            "waveforms", shape=(0, m, t_len), maxshape=(None, m, t_len),
            dtype=np.float32, chunks=(1, m, t_len), compression="lzf",
        )
        mask_ds = f.create_dataset(
            "station_mask", shape=(0, m), maxshape=(None, m), dtype=bool, chunks=(64, m),
        )

        pbar = tqdm(total=total_target, desc="GERES -> H5")
        for arid, st in _iter_mseed_source(source_path):
            if arid not in catalog.index:
                skipped["missing_meta"] += 1
                continue
            row = catalog.loc[arid]
            if pd.isna(row["time"]):
                skipped["missing_meta"] += 1
                continue

            wf, mask, clipped, p_off = _extract_raw_window(
                st, UTCDateTime(float(row["time"])), station_names,
                fs=fs, pre_sec=pre_sec, post_sec=post_sec,
            )
            n_active_stations = int(mask.sum())
            if n_active_stations == 0:
                skipped["no_valid_stations"] += 1
                continue

            wf_buf.append(wf)
            mask_buf.append(mask)
            meta_rows.append(
                {
                    "true_baz_rad": float(row["true_baz_rad"]),
                    "idc_az_rad": float(row["idc_az_rad"]),
                    "idc_slow_skm": float(row["idc_slow_skm"]),
                    "iphase": "" if pd.isna(row["iphase"]) else str(row["iphase"]).strip(),
                    "clipped": clipped,
                    "event_id": int(arid),
                    "origin_id": int(row["orid"]) if pd.notna(row["orid"]) else -1,
                    "dist_deg": float(row["dist_deg"]),
                    "ev_depth_km": float(row["ev_depth_km"]) if pd.notna(row["ev_depth_km"]) else np.nan,
                    "ev_mb": float(row["ev_mb"]) if pd.notna(row["ev_mb"]) else np.nan,
                    "idc_snr": float(row["snr"]) if pd.notna(row["snr"]) else np.nan,
                    "p_offset_s": p_off,
                    "n_channels": n_active_stations,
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
        _write_metadata_datasets(f, meta_rows, station_names, geom_enu_km, seed)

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
        max_events=args.max_events,
        seed=args.seed,
    )
    print("Conversion complete & schema-validated:")
    for k, v in summary.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
