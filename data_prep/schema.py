"""Canonical 3-tier HDF5 dataset schema and validation utilities.

All downstream pipeline blocks read ONLY this contract, making datasets
(GERES, future arrays, etc.) interchangeable without modifying pipeline code.

Tier 1 - Core (required in every HDF5 file):
    waveforms      (N, M, T)  float32  Raw un-filtered sensor recordings
    station_mask   (N, M)     bool     True where sensor m is valid for event i (>=1 True/event)
    geom_enu_km    (M, 3)     float32  Sensor [East, North, Up] coordinates [km]
    true_baz_rad   (N,)       float32  Ground-truth back-azimuth [0, 2*pi) [rad]
    split          (N,)       int8     0=train, 1=val, 2=test
    attrs: fs (float > 0), p_sample_idx (int in [0, T))

Tier 2 - Standard Optional (used automatically when present):
    station_names  (M,)       str      Unique canonical sensor names
    idc_az_rad     (N,)       float32  External benchmark azimuth (NEVER model input)
    idc_slow_skm   (N,)       float32  External benchmark slowness [s/km] (NEVER input)
    iphase         (N,)       str      Phase label (e.g., 'P', 'Pn', 'tx', 'N')
    beam_snr       (N,)       float32  Reference default-band beam SNR
    coherence      (N,)       float32  Reference default-band wavefront coherence [0, 1]
    clipped        (N,)       bool     True if raw ADC samples hit rail clipping
    event_id       (N,)       int64    Unique event identifier (e.g., arid)
    origin_id      (N,)       int64    Source origin identifier (e.g., orid; <0 if unknown)

Tier 3 - Dataset-Specific Extras:
    /extra/<name>  (N,)       any      Extra per-event metadata kept for analysis only
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import h5py
import numpy as np
from numpy.typing import ArrayLike

TWO_PI = 2.0 * np.pi

# Integer codes for dataset splits stored as a compact int8 array in HDF5
# (arbitrary 0-indexed order matching the ML workflow: train -> val -> test).
# Baking splits into the .h5 file ensures all classical and neural runs evaluate
# on the exact same events with zero data leakage.
SPLIT_TRAIN = 0
SPLIT_VAL = 1
SPLIT_TEST = 2

# Tier-1 required entries checked by validate_h5(). HDF5 stores array data under
# f[name] and scalar metadata under f.attrs[name], so both are checked separately.
_REQUIRED_DATASETS = ("waveforms", "station_mask", "geom_enu_km", "true_baz_rad", "split")
_REQUIRED_ATTRS = ("fs", "p_sample_idx")

# Tier-2 optional datasets validated when present in an HDF5 file.
_OPTIONAL_DATASETS = (
    "station_names",
    "idc_az_rad",
    "idc_slow_skm",
    "iphase",
    "beam_snr",
    "coherence",
    "clipped",
    "event_id",
    "origin_id",
)


# ---------------------------------------------------------------------------
# Typed HDF5 access helpers
# ---------------------------------------------------------------------------
# h5py returns broad union types (Dataset | Group | Datatype) and NumPy scalars.
# These thin wrappers keep static type-checking clean and fail fast at runtime.


def h5_dataset(group: h5py.Group, name: str) -> h5py.Dataset:
    """Return a named HDF5 dataset with both runtime and static type narrowing."""
    obj = group[name]
    if not isinstance(obj, h5py.Dataset):
        raise TypeError(f"Expected HDF5 Dataset at '{name}', got {type(obj).__name__}")
    return obj


def h5_attr_float(group: h5py.Group, name: str) -> float:
    """Read a scalar numeric HDF5 attribute as a Python float."""
    return float(np.asarray(group.attrs[name]).item())


def h5_attr_int(group: h5py.Group, name: str) -> int:
    """Read a scalar integer HDF5 attribute as a Python int."""
    return int(np.asarray(group.attrs[name]).item())


def h5_str_list(ds: h5py.Dataset) -> list[str]:
    """Read a 1D string HDF5 dataset into a plain list of Python strings."""
    return [str(s) for s in np.asarray(ds.asstr()[:]).tolist()]


def wrap_rad_float32(angles_rad: ArrayLike) -> np.ndarray:
    """Wrap finite angles in radians strictly into [0, 2*pi) as float32.

    Prevents values very close to 2*pi (e.g., 359.99999 deg) from rounding up
    to 6.2831855 > 2*pi during the float64 -> float32 cast.
    """
    arr = np.asarray(angles_rad, dtype=np.float64)
    out = np.full(arr.shape, np.nan, dtype=np.float32)
    finite = np.isfinite(arr)
    wrapped = np.mod(arr[finite], TWO_PI).astype(np.float32)
    # Any float32 value whose exact float64 representation reaches 2*pi wraps to 0.0.
    wrapped[wrapped.astype(np.float64) >= TWO_PI] = 0.0
    out[finite] = wrapped
    return out


def assign_stratified_splits(
    true_baz_rad: np.ndarray,
    group_ids: np.ndarray | None = None,
    train_frac: float = 0.80,
    val_frac: float = 0.10,
    n_bins: int = 12,
    seed: int = 42,
) -> np.ndarray:
    """Assign deterministic train/val/test splits grouped by origin and
    stratified across azimuth bins so every split has balanced directional coverage.

    Groups with negative ``group_id`` (unknown/missing origin) are treated as
    independent single-event groups so unrelated orphan events are never merged.
    """
    n = len(true_baz_rad)
    if not (0.0 < train_frac < 1.0 and 0.0 <= val_frac < 1.0 and train_frac + val_frac < 1.0):
        raise ValueError("train_frac and val_frac must satisfy 0 < train_frac, 0 <= val_frac, sum < 1.")

    if group_ids is None:
        eff_groups = np.arange(n, dtype=np.int64)
    else:
        eff_groups = np.asarray(group_ids, dtype=np.int64).copy()
        if eff_groups.shape != (n,):
            raise ValueError(f"group_ids length {eff_groups.shape} must match true_baz_rad ({n},).")
        # Give each negative/missing origin ID a unique synthetic group key.
        next_gid = int(max(eff_groups.max(initial=0), 0)) + 1
        for idx in np.flatnonzero(eff_groups < 0):
            eff_groups[idx] = next_gid
            next_gid += 1

    group_to_indices: dict[int, list[int]] = {}
    for idx, gid in enumerate(eff_groups):
        group_to_indices.setdefault(int(gid), []).append(idx)

    # Assign each group to an azimuth sector [0, n_bins); bin n_bins holds non-finite azimuths.
    bins: dict[int, list[int]] = {b: [] for b in range(n_bins + 1)}
    baz_arr = np.asarray(true_baz_rad, dtype=np.float64)
    for gid, idxs in group_to_indices.items():
        vals = baz_arr[idxs]
        finite_vals = vals[np.isfinite(vals)]
        if finite_vals.size == 0:
            bins[n_bins].append(gid)
        else:
            baz = float(finite_vals[0]) % TWO_PI
            b = min(int(np.floor(baz / TWO_PI * n_bins)), n_bins - 1)
            bins[b].append(gid)

    rng = np.random.default_rng(seed)
    splits = np.full(n, SPLIT_TRAIN, dtype=np.int8)

    for b in sorted(bins):
        gids = bins[b]
        if not gids:
            continue
        gids = [gids[i] for i in rng.permutation(len(gids))]
        k = len(gids)
        n_train = round(k * train_frac)
        n_val = round(k * val_frac) if val_frac > 0.0 else 0

        # Ensure non-empty test (and val when requested) for bins with enough groups.
        min_needed = 3 if val_frac > 0.0 else 2
        if k >= min_needed and n_train + n_val >= k:
            n_val = max(1, n_val) if val_frac > 0.0 else 0
            n_train = max(1, k - n_val - 1)

        for gid in gids[:n_train]:
            splits[group_to_indices[gid]] = SPLIT_TRAIN
        for gid in gids[n_train : n_train + n_val]:
            splits[group_to_indices[gid]] = SPLIT_VAL
        for gid in gids[n_train + n_val :]:
            splits[group_to_indices[gid]] = SPLIT_TEST

    return splits


def validate_h5(
    path: str | Path, check_chunk_size: int = 256, check_waveforms: bool = True
) -> dict[str, Any]:
    """Validate that an HDF5 file strictly conforms to the canonical 3-tier schema.

    Checks attributes, shapes, dtypes, value ranges, and (when ``check_waveforms=True``)
    chunk-wise waveform finiteness. Raises ValueError on any contract violation.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"HDF5 file not found: {path}")

    with h5py.File(path, "r") as f:
        # 1. Tier-1 required scalar attributes (f.attrs) and core arrays (f[...]).
        for attr in _REQUIRED_ATTRS:
            if attr not in f.attrs:
                raise ValueError(f"Missing required root attribute: '{attr}'")
        for ds_name in _REQUIRED_DATASETS:
            if ds_name not in f:
                raise ValueError(f"Missing required core dataset: '{ds_name}'")

        wf = h5_dataset(f, "waveforms")
        if wf.ndim != 3:
            raise ValueError(f"'waveforms' must be 3D (N, M, T), got {wf.shape}")
        if not np.issubdtype(wf.dtype, np.floating):
            raise ValueError(f"'waveforms' must be floating-point, got {wf.dtype}")
        n, m, t = wf.shape
        if n <= 0 or m <= 0 or t <= 0:
            raise ValueError(f"'waveforms' dimensions must be positive, got {wf.shape}")

        fs = h5_attr_float(f, "fs")
        p_idx = h5_attr_int(f, "p_sample_idx")
        if not (np.isfinite(fs) and fs > 0.0):
            raise ValueError(f"Attribute 'fs' must be finite and > 0, got {fs}")
        if not (0 <= p_idx < t):
            raise ValueError(f"'p_sample_idx'={p_idx} out of range [0, {t})")

        # Chunk-wise waveform finiteness check (constant RAM even for multi-GB files).
        if check_waveforms:
            for i0 in range(0, n, check_chunk_size):
                chunk = np.asarray(wf[i0 : i0 + check_chunk_size])
                if not np.all(np.isfinite(chunk)):
                    raise ValueError(f"'waveforms' contains non-finite values in slice [{i0}:{i0 + len(chunk)}]")

        mask_ds = h5_dataset(f, "station_mask")
        if mask_ds.shape != (n, m) or mask_ds.dtype != np.bool_:
            raise ValueError(f"'station_mask' must be bool ({n}, {m}), got {mask_ds.dtype} {mask_ds.shape}")
        if not np.all(np.any(np.asarray(mask_ds[:]), axis=1)):
            raise ValueError("'station_mask' has at least one event with zero valid stations")

        geom_ds = h5_dataset(f, "geom_enu_km")
        if not np.issubdtype(geom_ds.dtype, np.floating):
            raise ValueError(f"'geom_enu_km' must be floating-point, got {geom_ds.dtype}")
        geom = np.asarray(geom_ds[:])
        if geom.shape != (m, 3) or not np.all(np.isfinite(geom)):
            raise ValueError(f"'geom_enu_km' must be finite with shape ({m}, 3), got {geom.shape}")

        baz_ds = h5_dataset(f, "true_baz_rad")
        if not np.issubdtype(baz_ds.dtype, np.floating) or baz_ds.shape != (n,):
            raise ValueError(f"'true_baz_rad' must be float ({n},), got {baz_ds.dtype} {baz_ds.shape}")
        baz = np.asarray(baz_ds[:], dtype=np.float64)
        fin_baz = baz[np.isfinite(baz)]
        if fin_baz.size > 0 and (np.any(fin_baz < 0.0) or np.any(fin_baz >= TWO_PI)):
            raise ValueError("'true_baz_rad' finite values must lie strictly in [0, 2*pi)")

        split_ds = h5_dataset(f, "split")
        if not np.issubdtype(split_ds.dtype, np.integer) or split_ds.shape != (n,):
            raise ValueError(f"'split' must be integer ({n},), got {split_ds.dtype} {split_ds.shape}")
        split = np.asarray(split_ds[:])
        bad_splits = set(np.unique(split).tolist()) - {SPLIT_TRAIN, SPLIT_VAL, SPLIT_TEST}
        if bad_splits:
            raise ValueError(f"'split' contains invalid labels: {bad_splits}")

        # 2. Tier-2 standard optional datasets (checked only when present).
        optional_present: list[str] = []
        for name in _OPTIONAL_DATASETS:
            if name not in f:
                continue
            optional_present.append(name)
            ds = h5_dataset(f, name)
            if name == "station_names":
                if ds.shape != (m,):
                    raise ValueError(f"'station_names' must have shape ({m},), got {ds.shape}")
                if h5py.check_string_dtype(ds.dtype) is None:
                    raise ValueError(f"'station_names' must have string dtype, got {ds.dtype}")
                names = h5_str_list(ds)
                if len(set(names)) != m:
                    raise ValueError("'station_names' contains duplicate entries")
            elif name == "clipped":
                if ds.shape != (n,) or ds.dtype != np.bool_:
                    raise ValueError(f"'clipped' must be bool ({n},), got {ds.dtype} {ds.shape}")
            elif name == "coherence":
                if ds.shape != (n,):
                    raise ValueError(f"'coherence' must have shape ({n},), got {ds.shape}")
                coh = np.asarray(ds[:], dtype=np.float64)
                fin_coh = coh[np.isfinite(coh)]
                if fin_coh.size > 0 and (np.any(fin_coh < -1e-5) or np.any(fin_coh > 1.0 + 1e-5)):
                    raise ValueError("'coherence' finite values must lie in [0, 1]")
            elif ds.shape != (n,):
                raise ValueError(f"'{name}' must have shape ({n},), got {ds.shape}")

        # 3. Tier-3 dataset-specific extras under /extra/<name>.
        extras_present: list[str] = []
        if "extra" in f:
            extra_grp = f["extra"]
            if not isinstance(extra_grp, h5py.Group):
                raise ValueError("'extra' must be an HDF5 group")
            for key in sorted(extra_grp.keys()):
                extra_ds = h5_dataset(extra_grp, key)
                if extra_ds.shape != (n,):
                    raise ValueError(f"'extra/{key}' must have shape ({n},), got {extra_ds.shape}")
                extras_present.append(key)

        return {
            "path": str(path),
            "n_events": n,
            "n_stations": m,
            "n_samples": t,
            "fs": fs,
            "p_sample_idx": p_idx,
            "split_counts": {
                "train": int(np.sum(split == SPLIT_TRAIN)),
                "val": int(np.sum(split == SPLIT_VAL)),
                "test": int(np.sum(split == SPLIT_TEST)),
            },
            "optional_present": optional_present,
            "extras_present": extras_present,
        }
