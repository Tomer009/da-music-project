"""Canonical 3-tier HDF5 dataset schema and validation utilities.

All downstream pipeline blocks read ONLY this contract, making datasets
(GERES, future arrays, etc.) interchangeable without modifying pipeline code.

Tier 1 - Core (required in every HDF5 file):
    waveforms      (N, M, T)  float32  Raw un-filtered sensor recordings
    geom_enu_km    (M, 3)     float32  Sensor [East, North, Up] coordinates [km]
    true_baz_rad   (N,)       float32  Ground-truth back-azimuth [0, 2*pi) [rad]
    split          (N,)       int8     0=train, 1=val, 2=test
    attrs: fs (float > 0), p_sample_idx (int in [0, T))

Tier 2 - Standard Optional (used automatically when present):
    station_mask   (N, M)     bool     True where sensor m is valid for event i
    station_names  (M,)       str      Canonical sensor names
    idc_az_rad     (N,)       float32  External benchmark azimuth (NEVER model input)
    idc_slow_skm   (N,)       float32  External benchmark slowness [s/km] (NEVER input)
    iphase         (N,)       str      Phase label (e.g., 'P', 'Pn', 'tx', 'N')
    beam_snr       (N,)       float32  Reference default-band beam SNR
    coherence      (N,)       float32  Reference default-band wavefront coherence
    clipped        (N,)       bool     True if raw ADC samples hit rail clipping
    event_id       (N,)       int64    Unique event identifier (e.g., arid)
    origin_id      (N,)       int64    Source origin identifier (e.g., orid)

Tier 3 - Dataset-Specific Extras:
    /extra/<name>  (N,)       any      Extra metadata kept for analysis only
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import h5py
import numpy as np

SCHEMA_VERSION = "1.0"

SPLIT_TRAIN = 0
SPLIT_VAL = 1
SPLIT_TEST = 2

CORE_DATASETS = ("waveforms", "geom_enu_km", "true_baz_rad", "split")
REQUIRED_ATTRS = ("fs", "p_sample_idx")

STANDARD_OPTIONAL_DATASETS = (
    "station_mask",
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


def assign_stratified_splits(
    true_baz_rad: np.ndarray,
    group_ids: np.ndarray | None = None,
    train_frac: float = 0.80,
    val_frac: float = 0.10,
    n_bins: int = 12,
    seed: int = 42,
) -> np.ndarray:
    """Assign deterministic train/val/test splits grouped by origin and
    stratified across azimuth bins so every split has similar directional coverage.
    """
    n = len(true_baz_rad)
    if not (0.0 < train_frac < 1.0 and 0.0 <= val_frac < 1.0 and train_frac + val_frac < 1.0):
        raise ValueError("train_frac and val_frac must be in (0, 1) and sum to < 1.")

    if group_ids is None:
        group_ids = np.arange(n, dtype=np.int64)

    # Group event indices by group_id (e.g., orid) to guarantee zero origin leakage.
    group_to_indices: dict[int, list[int]] = {}
    for idx, gid in enumerate(group_ids):
        group_to_indices.setdefault(int(gid), []).append(idx)

    # Assign each group to an azimuth bin (last bin reserved for NaN azimuths).
    bins: dict[int, list[int]] = {b: [] for b in range(n_bins + 1)}
    for gid, idxs in group_to_indices.items():
        baz = float(true_baz_rad[idxs[0]])
        if np.isnan(baz):
            bins[n_bins].append(gid)
        else:
            b = int(np.floor((baz % (2.0 * np.pi)) / (2.0 * np.pi) * n_bins))
            bins[min(b, n_bins - 1)].append(gid)

    rng = np.random.default_rng(seed)
    splits = np.full(n, SPLIT_TRAIN, dtype=np.int8)

    for b in sorted(bins):
        gids = bins[b]
        if not gids:
            continue
        order = rng.permutation(len(gids))
        gids = [gids[i] for i in order]
        k = len(gids)
        n_train = int(round(k * train_frac))
        n_val = int(round(k * val_frac))
        # Ensure at least 1 test item when a bin has >= 3 groups.
        if k >= 3 and n_train + n_val >= k:
            n_train = max(1, k - 2)
            n_val = 1

        for gid in gids[:n_train]:
            splits[group_to_indices[gid]] = SPLIT_TRAIN
        for gid in gids[n_train : n_train + n_val]:
            splits[group_to_indices[gid]] = SPLIT_VAL
        for gid in gids[n_train + n_val :]:
            splits[group_to_indices[gid]] = SPLIT_TEST

    return splits


def validate_h5(path: str | Path) -> dict[str, Any]:
    """Validate that an HDF5 file conforms to the canonical 3-tier schema.

    Raises ValueError on any contract violation and returns a summary dict.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"HDF5 file not found: {path}")

    with h5py.File(path, "r") as f:
        for attr in REQUIRED_ATTRS:
            if attr not in f.attrs:
                raise ValueError(f"Missing required root attribute: '{attr}'")

        for ds in CORE_DATASETS:
            if ds not in f:
                raise ValueError(f"Missing required core dataset: '{ds}'")

        wf = f["waveforms"]
        if wf.ndim != 3:
            raise ValueError(f"'waveforms' must be 3D (N, M, T), got {wf.shape}")
        n, m, t = wf.shape

        fs = float(f.attrs["fs"])
        p_idx = int(f.attrs["p_sample_idx"])
        if fs <= 0:
            raise ValueError(f"Attribute 'fs' must be > 0, got {fs}")
        if not (0 <= p_idx < t):
            raise ValueError(f"'p_sample_idx'={p_idx} out of range [0, {t})")

        geom = f["geom_enu_km"][:]
        if geom.shape != (m, 3):
            raise ValueError(f"'geom_enu_km' must have shape ({m}, 3), got {geom.shape}")
        if not np.all(np.isfinite(geom)):
            raise ValueError("'geom_enu_km' contains non-finite values")

        if f["true_baz_rad"].shape != (n,):
            raise ValueError(f"'true_baz_rad' must have shape ({n},), got {f['true_baz_rad'].shape}")

        split = f["split"][:]
        if split.shape != (n,):
            raise ValueError(f"'split' must have shape ({n},), got {split.shape}")
        bad_splits = set(np.unique(split).tolist()) - {SPLIT_TRAIN, SPLIT_VAL, SPLIT_TEST}
        if bad_splits:
            raise ValueError(f"'split' contains invalid labels: {bad_splits}")

        optional_present = []
        for name in STANDARD_OPTIONAL_DATASETS:
            if name not in f:
                continue
            optional_present.append(name)
            shape = f[name].shape
            if name == "station_mask" and shape != (n, m):
                raise ValueError(f"'station_mask' must have shape ({n}, {m}), got {shape}")
            elif name == "station_names" and shape != (m,):
                raise ValueError(f"'station_names' must have shape ({m},), got {shape}")
            elif name not in ("station_mask", "station_names") and shape != (n,):
                raise ValueError(f"'{name}' must have shape ({n},), got {shape}")

        extras_present = sorted(f["extra"].keys()) if "extra" in f else []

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
