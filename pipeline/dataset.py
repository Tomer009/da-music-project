"""Block 1 — Canonical HDF5 seismic dataset loader (PyTorch & NumPy compatible).

Reads any file conforming to ``data_prep.schema`` (Tier 1 required; Tier 2
used automatically when present), applies split/phase/QC-bucket filtering,
runs ``pipeline.preprocess``, and returns standardized samples.

Data-leakage guardrail:
    External benchmark estimates (``idc_az_rad``, ``idc_slow_skm``) are NEVER
    placed inside ``sample["x"]`` or model inputs; they live strictly under
    ``sample["meta"]`` for evaluation table comparisons only.

Public API:
    H5SeismicDataset, SplitName, BucketName
"""
from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, cast

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from data_prep.schema import (
    SPLIT_TEST,
    SPLIT_TRAIN,
    SPLIT_VAL,
    h5_attr_float,
    h5_attr_int,
    h5_dataset,
    h5_str_list,
    validate_h5,
)
from pipeline.preprocess import (
    PreprocessConfig,
    preprocess_waveforms,
    resolve_station_indices,
)

SplitName = Literal["train", "val", "test", "all"]
BucketName = Literal["all", "clean", "hard"]

_SPLIT_MAP = {"train": SPLIT_TRAIN, "val": SPLIT_VAL, "test": SPLIT_TEST}
CLEAN_MIN_BEAM_SNR = 4.0
CLEAN_MIN_COHERENCE = 0.50


def _build_selection_mask(
    n_total: int,
    splits: np.ndarray,
    split: SplitName,
    phases: tuple[str, ...] | None,
    iphase: np.ndarray | None,
    bucket: BucketName,
    beam_snr: np.ndarray | None,
    coherence: np.ndarray | None,
    clipped: np.ndarray,
) -> np.ndarray:
    """Compute boolean event selection mask from split, phase, and QC bucket criteria."""
    keep = np.ones(n_total, dtype=bool)
    if split != "all":
        keep &= splits == _SPLIT_MAP[split]
    if phases is not None and iphase is not None:
        keep &= np.isin(iphase, list(phases))
    if bucket != "all":
        if beam_snr is None or (bucket == "clean" and coherence is None):
            raise ValueError(f"bucket={bucket!r} requires 'beam_snr' (and 'coherence' for 'clean') in HDF5.")
        if bucket == "clean":
            assert coherence is not None
            keep &= (beam_snr >= CLEAN_MIN_BEAM_SNR) & (coherence >= CLEAN_MIN_COHERENCE) & (~clipped)
        else:
            keep &= beam_snr < CLEAN_MIN_BEAM_SNR
    return keep


def _build_waveform_cache(
    wf_ds: h5py.Dataset,
    indices: np.ndarray,
    raw_mask: np.ndarray,
    raw_names: list[str],
    raw_geom: np.ndarray,
    fs: float,
    p_sample_idx: int,
    config: PreprocessConfig,
    include_noise: bool,
    chunk_size: int,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Preprocess selected events in bounded RAM chunks and return cached float32 arrays."""
    xs: list[np.ndarray] = []
    nois: list[np.ndarray] = []
    for i0 in range(0, len(indices), chunk_size):
        sub_idx = indices[i0 : i0 + chunk_size]
        out = preprocess_waveforms(
            np.asarray(wf_ds[sub_idx], dtype=np.float32),
            fs, p_sample_idx, config,
            station_mask=raw_mask[sub_idx], station_names=raw_names, geom_enu_km=raw_geom,
        )
        xs.append(out["signal"])
        if include_noise and out["noise"] is not None:
            nois.append(out["noise"])
    x_cache = np.concatenate(xs, axis=0)
    noise_cache = np.concatenate(nois, axis=0) if (include_noise and nois) else None
    return x_cache, noise_cache


class H5SeismicDataset(Dataset[dict[str, Any]]):
    """Dataset wrapper around a canonical raw HDF5 file + Block 1 preprocessing."""

    def __init__(
        self,
        h5_path: str | Path,
        split: SplitName = "all",
        phases: Sequence[str] | str | None = ("P", "Pn"),
        bucket: BucketName = "all",
        preprocess: PreprocessConfig | None = None,
        cache_in_memory: bool = True,
        include_noise: bool = True,
        as_torch: bool = True,
        chunk_size: int = 256,
    ) -> None:
        if cast(str, split) not in ("train", "val", "test", "all"):
            raise ValueError(f"split must be 'train', 'val', 'test', or 'all'; got {split!r}")
        if cast(str, bucket) not in ("all", "clean", "hard"):
            raise ValueError(f"bucket must be 'all', 'clean', or 'hard'; got {bucket!r}")

        self.h5_path = Path(h5_path)
        self.split = split
        self.phases = (phases,) if isinstance(phases, str) else (tuple(phases) if phases is not None else None)
        self.bucket = bucket
        self.config = preprocess or PreprocessConfig()
        self.cache_in_memory = cache_in_memory
        self.include_noise = include_noise and (self.config.noise_win is not None)
        self.as_torch = as_torch

        self._schema_info = validate_h5(self.h5_path)
        self._h5_handle: h5py.File | None = None
        self._h5_pid: int | None = None
        self._x_cache: np.ndarray | None = None
        self._noise_cache: np.ndarray | None = None

        with h5py.File(self.h5_path, "r") as f:
            self.fs = h5_attr_float(f, "fs")
            self.p_sample_idx = h5_attr_int(f, "p_sample_idx")
            wf_ds = h5_dataset(f, "waveforms")
            n_total, m_raw, _ = wf_ds.shape
            self.n_total = n_total

            raw_geom = np.asarray(h5_dataset(f, "geom_enu_km")[:], dtype=np.float32)
            has_names = "station_names" in f
            raw_names = h5_str_list(h5_dataset(f, "station_names")) if has_names else [f"STA{i:02d}" for i in range(m_raw)]
            if not has_names and (self.config.keep_stations or self.config.drop_stations):
                raise ValueError("Cannot filter stations by name when HDF5 lacks 'station_names'.")

            sta_idx = resolve_station_indices(raw_names, self.config.keep_stations, self.config.drop_stations)
            self.station_names = raw_names if sta_idx is None else [raw_names[i] for i in sta_idx]
            self.geom_enu_km = raw_geom if sta_idx is None else raw_geom[sta_idx]

            splits = np.asarray(h5_dataset(f, "split")[:], dtype=np.int8)
            raw_mask = np.asarray(h5_dataset(f, "station_mask")[:], dtype=bool) if "station_mask" in f else np.ones((n_total, m_raw), dtype=bool)
            iphase = np.asarray(h5_str_list(h5_dataset(f, "iphase")), dtype=object) if "iphase" in f else None
            clipped = np.asarray(h5_dataset(f, "clipped")[:], dtype=bool) if "clipped" in f else np.zeros(n_total, dtype=bool)
            beam_snr = np.asarray(h5_dataset(f, "beam_snr")[:], dtype=np.float32) if "beam_snr" in f else None
            coherence = np.asarray(h5_dataset(f, "coherence")[:], dtype=np.float32) if "coherence" in f else None

            keep = _build_selection_mask(n_total, splits, split, self.phases, iphase, bucket, beam_snr, coherence, clipped)
            self.indices = np.flatnonzero(keep).astype(np.int64)
            sel = self.indices

            # Lightweight per-event metadata kept in RAM (strictly separate from waveforms).
            eff_mask = raw_mask if sta_idx is None else raw_mask[:, sta_idx]
            self._true_baz = np.asarray(h5_dataset(f, "true_baz_rad")[sel], dtype=np.float32)
            self._splits = splits[sel].astype(np.int8)
            self._station_mask = eff_mask[sel].astype(bool)
            self._raw_station_mask = raw_mask[sel].astype(bool)
            self._raw_station_names = raw_names
            self._event_id = np.asarray(h5_dataset(f, "event_id")[sel], dtype=np.int64) if "event_id" in f else sel.copy()
            self._origin_id = np.asarray(h5_dataset(f, "origin_id")[sel], dtype=np.int64) if "origin_id" in f else np.full(len(sel), -1, dtype=np.int64)
            self._iphase = [str(v) for v in iphase[sel].tolist()] if iphase is not None else [""] * len(sel)
            self._beam_snr = beam_snr[sel] if beam_snr is not None else np.full(len(sel), np.nan, dtype=np.float32)
            self._coherence = coherence[sel] if coherence is not None else np.full(len(sel), np.nan, dtype=np.float32)
            self._clipped = clipped[sel].astype(bool)
            self._idc_az = np.asarray(h5_dataset(f, "idc_az_rad")[sel], dtype=np.float32) if "idc_az_rad" in f else np.full(len(sel), np.nan, dtype=np.float32)
            self._idc_slow = np.asarray(h5_dataset(f, "idc_slow_skm")[sel], dtype=np.float32) if "idc_slow_skm" in f else np.full(len(sel), np.nan, dtype=np.float32)

            if cache_in_memory and len(sel) > 0:
                self._x_cache, self._noise_cache = _build_waveform_cache(
                    wf_ds, sel, raw_mask, raw_names, raw_geom,
                    self.fs, self.p_sample_idx, self.config, self.include_noise, chunk_size,
                )

    def __getstate__(self) -> dict[str, Any]:
        """Exclude open h5py.File handle so macOS spawn DataLoader workers pickle cleanly."""
        state = self.__dict__.copy()
        state["_h5_handle"] = None
        state["_h5_pid"] = None
        return state

    def _get_h5(self) -> h5py.File:
        """Lazily open a per-process HDF5 handle (safe for PyTorch DataLoader num_workers > 0)."""
        pid = os.getpid()
        if self._h5_handle is None or self._h5_pid != pid:
            self._h5_handle = h5py.File(self.h5_path, "r")
            self._h5_pid = pid
        return self._h5_handle

    def close(self) -> None:
        if self._h5_handle is not None:
            self._h5_handle.close()
            self._h5_handle = None
            self._h5_pid = None

    def __del__(self) -> None:
        self.close()

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        n = len(self.indices)
        if idx < 0:
            idx += n
        if not (0 <= idx < n):
            raise IndexError(f"Index {idx} out of range for dataset of length {n}")

        if self._x_cache is not None:
            x = self._x_cache[idx]
            noi = None if self._noise_cache is None else self._noise_cache[idx]
            mask = self._station_mask[idx]
        else:
            f = self._get_h5()
            raw_wf = np.asarray(h5_dataset(f, "waveforms")[int(self.indices[idx])], dtype=np.float32)
            out = preprocess_waveforms(
                raw_wf, self.fs, self.p_sample_idx, self.config,
                station_mask=self._raw_station_mask[idx], station_names=self._raw_station_names,
            )
            x, noi, mask = out["signal"], out["noise"], out["station_mask"]

        meta = {
            "event_id": int(self._event_id[idx]),
            "origin_id": int(self._origin_id[idx]),
            "iphase": str(self._iphase[idx]),
            "split": int(self._splits[idx]),
            "beam_snr": float(self._beam_snr[idx]),
            "coherence": float(self._coherence[idx]),
            "clipped": bool(self._clipped[idx]),
            # Benchmark comparison ONLY — never feed into neural models:
            "idc_az_rad": float(self._idc_az[idx]),
            "idc_slow_skm": float(self._idc_slow[idx]),
        }

        if self.as_torch:
            sample: dict[str, Any] = {
                "x": torch.from_numpy(x.copy()),
                "station_mask": torch.from_numpy(mask.copy()),
                "geom_enu_km": torch.from_numpy(self.geom_enu_km.copy()),
                "true_baz_rad": torch.tensor(float(self._true_baz[idx]), dtype=torch.float32),
                "meta": meta,
            }
            if self.include_noise and noi is not None:
                sample["noise"] = torch.from_numpy(noi.copy())
            return sample

        sample = {
            "x": x.copy(),
            "station_mask": mask.copy(),
            "geom_enu_km": self.geom_enu_km.copy(),
            "true_baz_rad": np.float32(self._true_baz[idx]),
            "meta": meta,
        }
        if self.include_noise and noi is not None:
            sample["noise"] = noi.copy()
        return sample

    def summary(self) -> dict[str, Any]:
        """Return a concise breakdown of selected events by split, bucket, and station health."""
        is_clean = (self._beam_snr >= CLEAN_MIN_BEAM_SNR) & (self._coherence >= CLEAN_MIN_COHERENCE) & (~self._clipped)
        is_hard = self._beam_snr < CLEAN_MIN_BEAM_SNR
        split_bucket: dict[str, dict[str, int]] = {}
        for name, code in _SPLIT_MAP.items():
            s = self._splits == code
            split_bucket[name] = {
                "all": int(s.sum()),
                "clean": int((s & is_clean).sum()),
                "hard": int((s & is_hard).sum()),
            }
        avail = (
            {n: float(self._station_mask[:, i].mean() * 100.0) for i, n in enumerate(self.station_names)}
            if len(self) > 0
            else {n: 0.0 for n in self.station_names}
        )
        return {
            "n_total": self.n_total,
            "n_selected": len(self),
            "split_bucket_counts": split_bucket,
            "station_availability_pct": avail,
            "selected_beam_snr": self._beam_snr,
        }
