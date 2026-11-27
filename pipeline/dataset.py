"""Block 1 — Canonical HDF5 seismic dataset loader (PyTorch & NumPy compatible).

Reads any file conforming to ``data_prep.schema`` (Tier 1 required; Tier 2
used automatically when present), applies split/phase/QC-bucket filtering,
runs ``pipeline.preprocess``, and returns standardized samples.

Data-leakage guardrail:
    External benchmark estimates (``idc_az_rad``, ``idc_slow_skm``) are NEVER
    placed inside ``sample["x"]`` or model inputs; they live strictly under
    ``sample["meta"]`` for evaluation table comparisons only.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal, Sequence

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from data_prep.schema import SPLIT_TEST, SPLIT_TRAIN, SPLIT_VAL, validate_h5
from pipeline.preprocess import PreprocessConfig, preprocess_waveforms, resolve_station_indices

SplitName = Literal["train", "val", "test", "all"]
BucketName = Literal["all", "clean", "hard"]

_SPLIT_MAP = {"train": SPLIT_TRAIN, "val": SPLIT_VAL, "test": SPLIT_TEST}
CLEAN_MIN_BEAM_SNR = 4.0
CLEAN_MIN_COHERENCE = 0.50


class H5SeismicDataset(Dataset):
    """Dataset wrapper around a canonical raw HDF5 file + Block 1 preprocessing."""

    def __init__(
        self,
        h5_path: str | Path,
        split: SplitName = "all",
        phases: Sequence[str] | str | None = ("P", "Pn"),
        bucket: BucketName = "all",
        exclude_clipped: bool = False,
        min_channels: int | None = None,
        preprocess: PreprocessConfig | None = None,
        cache_in_memory: bool = True,
        include_noise: bool = True,
        as_torch: bool = True,
        chunk_size: int = 256,
    ) -> None:
        if split not in ("train", "val", "test", "all"):
            raise ValueError(f"split must be 'train', 'val', 'test', or 'all'; got {split!r}")
        if bucket not in ("all", "clean", "hard"):
            raise ValueError(f"bucket must be 'all', 'clean', or 'hard'; got {bucket!r}")

        self.h5_path = Path(h5_path)
        self.split = split
        self.phases = (phases,) if isinstance(phases, str) else (tuple(phases) if phases is not None else None)
        self.bucket = bucket
        self.exclude_clipped = exclude_clipped
        self.min_channels = min_channels
        self.config = preprocess or PreprocessConfig()
        self.cache_in_memory = cache_in_memory
        self.include_noise = include_noise and (self.config.noise_win is not None)
        self.as_torch = as_torch

        # Validate contract before loading anything.
        self._schema_info = validate_h5(self.h5_path)
        self._h5_handle: h5py.File | None = None
        self._h5_pid: int | None = None

        with h5py.File(self.h5_path, "r") as f:
            self.fs = float(f.attrs["fs"])
            self.p_sample_idx = int(f.attrs["p_sample_idx"])
            n_total, m_raw, _ = f["waveforms"].shape
            self.n_total = n_total

            raw_geom = f["geom_enu_km"][:].astype(np.float32)
            raw_names = (
                f["station_names"].asstr()[:].tolist()
                if "station_names" in f
                else [f"STA{i:02d}" for i in range(m_raw)]
            )
            has_real_names = "station_names" in f
            if not has_real_names and (self.config.keep_stations or self.config.drop_stations):
                raise ValueError("Cannot filter stations by name when HDF5 lacks 'station_names'.")

            sta_idx = resolve_station_indices(raw_names, self.config.keep_stations, self.config.drop_stations)
            self.station_names = raw_names if sta_idx is None else [raw_names[i] for i in sta_idx]
            self.geom_enu_km = raw_geom if sta_idx is None else raw_geom[sta_idx]

            splits = f["split"][:]
            raw_mask = f["station_mask"][:] if "station_mask" in f else np.ones((n_total, m_raw), dtype=bool)
            eff_mask = raw_mask if sta_idx is None else raw_mask[:, sta_idx]
            iphase = f["iphase"].asstr()[:] if "iphase" in f else None
            clipped = f["clipped"][:] if "clipped" in f else np.zeros(n_total, dtype=bool)
            beam_snr = f["beam_snr"][:].astype(np.float32) if "beam_snr" in f else None
            coherence = f["coherence"][:].astype(np.float32) if "coherence" in f else None

            keep = np.ones(n_total, dtype=bool)
            if split != "all":
                keep &= splits == _SPLIT_MAP[split]
            if self.phases is not None and iphase is not None:
                keep &= np.isin(iphase, list(self.phases))
            if bucket != "all":
                if beam_snr is None or (bucket == "clean" and coherence is None):
                    raise ValueError(f"bucket={bucket!r} requires 'beam_snr' (and 'coherence' for 'clean') in HDF5.")
                if bucket == "clean":
                    keep &= (beam_snr >= CLEAN_MIN_BEAM_SNR) & (coherence >= CLEAN_MIN_COHERENCE) & (~clipped)
                else:
                    keep &= beam_snr < CLEAN_MIN_BEAM_SNR
            if exclude_clipped:
                keep &= ~clipped
            if min_channels is not None:
                keep &= eff_mask.sum(axis=1) >= min_channels

            self.indices = np.flatnonzero(keep).astype(np.int64)
            sel = self.indices

            # Store lightweight per-event metadata arrays in RAM (strictly separate from waveforms!).
            self._true_baz = f["true_baz_rad"][sel].astype(np.float32)
            self._splits = splits[sel].astype(np.int8)
            self._station_mask = eff_mask[sel].astype(bool)
            self._raw_station_mask = raw_mask[sel].astype(bool)
            self._raw_station_names = raw_names
            self._event_id = f["event_id"][sel].astype(np.int64) if "event_id" in f else sel.copy()
            self._origin_id = f["origin_id"][sel].astype(np.int64) if "origin_id" in f else np.full(len(sel), -1, dtype=np.int64)
            self._iphase = iphase[sel].tolist() if iphase is not None else [""] * len(sel)
            self._beam_snr = beam_snr[sel] if beam_snr is not None else np.full(len(sel), np.nan, dtype=np.float32)
            self._coherence = coherence[sel] if coherence is not None else np.full(len(sel), np.nan, dtype=np.float32)
            self._clipped = clipped[sel].astype(bool)
            self._idc_az = f["idc_az_rad"][sel].astype(np.float32) if "idc_az_rad" in f else np.full(len(sel), np.nan, dtype=np.float32)
            self._idc_slow = f["idc_slow_skm"][sel].astype(np.float32) if "idc_slow_skm" in f else np.full(len(sel), np.nan, dtype=np.float32)

            # Optional chunked preprocessing cache (keeps peak RAM low even for 8k events).
            self._x_cache: np.ndarray | None = None
            self._noise_cache: np.ndarray | None = None
            if cache_in_memory and len(sel) > 0:
                xs, nois = [], []
                for i0 in range(0, len(sel), chunk_size):
                    sub_idx = sel[i0 : i0 + chunk_size]
                    wf_chunk = f["waveforms"][sub_idx]
                    m_chunk = raw_mask[sub_idx]
                    out = preprocess_waveforms(
                        wf_chunk, self.fs, self.p_sample_idx, self.config,
                        station_mask=m_chunk, station_names=raw_names, geom_enu_km=raw_geom,
                    )
                    xs.append(out["signal"])
                    if self.include_noise:
                        nois.append(out["noise"])
                self._x_cache = np.concatenate(xs, axis=0)
                self._noise_cache = np.concatenate(nois, axis=0) if self.include_noise else None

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
        return int(len(self.indices))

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
            raw_idx = int(self.indices[idx])
            out = preprocess_waveforms(
                f["waveforms"][raw_idx], self.fs, self.p_sample_idx, self.config,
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
