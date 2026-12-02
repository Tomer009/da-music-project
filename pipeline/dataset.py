"""Block 1 — Canonical HDF5 seismic dataset loader for PyTorch.

Reads any file conforming to ``data_prep.schema``, filters events by
split / phase / QC bucket, runs ``pipeline.preprocess`` once in bounded
L2-friendly chunks, and keeps the resulting compact ``torch.Tensor``s in RAM.

Data-leakage guardrail:
    External benchmark estimates (``idc_az_rad``, ``idc_slow_skm``) are NEVER
    placed inside ``sample["x"]`` or model inputs; they live strictly under
    ``sample["meta"]`` for evaluation table comparisons only.

Public API:
    H5SeismicDataset, SplitName, BucketName, CLEAN_MIN_BEAM_SNR, CLEAN_MIN_COHERENCE
"""
from __future__ import annotations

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

# 64 events x 25 stations x 2400 float64 samples ~= 30 MB scratch (fits comfortably in CPU cache).
_CHUNK_SIZE = 64


class H5SeismicDataset(Dataset[dict[str, Any]]):
    """In-memory PyTorch Dataset wrapping a canonical raw HDF5 file + Block 1 DSP.

    Because waveforms are already preprocessed and cached as ``torch.Tensor``s in RAM
    during ``__init__``, use ``DataLoader(ds, batch_size=..., num_workers=0)`` for
    fastest iteration on macOS (zero disk I/O, zero worker pickling overhead).
    """

    def __init__(
        self,
        h5_path: str | Path,
        split: SplitName = "all",
        phases: Sequence[str] | str | None = ("P", "Pn"),
        bucket: BucketName = "all",
        preprocess: PreprocessConfig | None = None,
        include_noise: bool = True,
        max_cache_gb: float = 4.0,
    ) -> None:
        if cast(str, split) not in ("train", "val", "test", "all"):
            raise ValueError(f"split must be 'train', 'val', 'test', or 'all'; got {split!r}")
        if cast(str, bucket) not in ("all", "clean", "hard"):
            raise ValueError(f"bucket must be 'all', 'clean', or 'hard'; got {bucket!r}")
        if max_cache_gb <= 0.0:
            raise ValueError(f"max_cache_gb must be > 0, got {max_cache_gb}")

        self.h5_path = Path(h5_path)
        self.split = split
        self.phases = (phases,) if isinstance(phases, str) else (tuple(phases) if phases is not None else None)
        self.bucket = bucket
        self.config = preprocess or PreprocessConfig()
        # Separate from config.noise_win so normalization="noise_rms" can still drop the large noise tensor.
        self.include_noise = include_noise and (self.config.noise_win is not None)

        # Fast header/metadata contract check (~5 ms); full waveform finiteness is checked during DSP.
        validate_h5(self.h5_path, check_waveforms=False)

        with h5py.File(self.h5_path, "r") as f:
            self.fs = h5_attr_float(f, "fs")
            self.p_sample_idx = h5_attr_int(f, "p_sample_idx")
            wf_ds = h5_dataset(f, "waveforms")
            n_total, m_raw, t_raw = wf_ds.shape
            self.n_total = n_total

            # Fail fast on invalid DSP/window settings even if 0 events match the filter.
            t_sig = self._validate_window_len(self.config.signal_win, t_raw)
            t_noi = self._validate_window_len(self.config.noise_win, t_raw) if self.config.noise_win else 0
            if self.config.bandpass_enabled and self.config.fmax >= 0.5 * self.fs:
                raise ValueError(f"fmax={self.config.fmax} Hz must be strictly below Nyquist ({0.5 * self.fs} Hz).")

            # 1. Resolve subarray stations and geometry once.
            raw_geom = np.asarray(h5_dataset(f, "geom_enu_km")[:], dtype=np.float32)
            has_names = "station_names" in f
            raw_names = h5_str_list(h5_dataset(f, "station_names")) if has_names else [f"STA{i:02d}" for i in range(m_raw)]
            if not has_names and (self.config.keep_stations or self.config.drop_stations):
                raise ValueError("Cannot filter stations by name when HDF5 lacks 'station_names'.")

            sta_idx = resolve_station_indices(raw_names, self.config.keep_stations, self.config.drop_stations)
            self.station_names = raw_names if sta_idx is None else [raw_names[i] for i in sta_idx]
            geom_np = raw_geom if sta_idx is None else raw_geom[sta_idx]
            self.geom_enu_km = torch.from_numpy(geom_np.copy())

            # 2. Select events matching split, phase, QC bucket, and >= 1 active retained station.
            splits = np.asarray(h5_dataset(f, "split")[:], dtype=np.int8)
            raw_mask = np.asarray(h5_dataset(f, "station_mask")[:], dtype=bool)
            eff_mask = raw_mask if sta_idx is None else raw_mask[:, sta_idx]
            iphase = np.asarray(h5_str_list(h5_dataset(f, "iphase")), dtype=object) if "iphase" in f else None
            clipped = np.asarray(h5_dataset(f, "clipped")[:], dtype=bool) if "clipped" in f else np.zeros(n_total, dtype=bool)
            beam_snr = np.asarray(h5_dataset(f, "beam_snr")[:], dtype=np.float32) if "beam_snr" in f else None
            coherence = np.asarray(h5_dataset(f, "coherence")[:], dtype=np.float32) if "coherence" in f else None

            keep = eff_mask.any(axis=1)
            if split != "all":
                keep &= splits == _SPLIT_MAP[split]
            if self.phases is not None and iphase is not None:
                keep &= np.isin(iphase, list(self.phases))
            if bucket != "all":
                if beam_snr is None or (bucket == "clean" and coherence is None):
                    raise ValueError(f"bucket={bucket!r} requires 'beam_snr' (and 'coherence' for 'clean') in HDF5.")
                if bucket == "clean":
                    assert coherence is not None
                    keep &= (beam_snr >= CLEAN_MIN_BEAM_SNR) & (coherence >= CLEAN_MIN_COHERENCE) & (~clipped)
                else:
                    keep &= beam_snr < CLEAN_MIN_BEAM_SNR

            self.indices = np.flatnonzero(keep).astype(np.int64)
            sel = self.indices
            n_sel = len(sel)
            m_out = len(self.station_names)

            # 3. RAM guardrail before allocating cached tensors.
            est_gb = (n_sel * m_out * (t_sig + (t_noi if self.include_noise else 0)) * 4) / (1024**3)
            if est_gb > max_cache_gb:
                raise MemoryError(
                    f"Estimated in-RAM cache ({est_gb:.2f} GB for {n_sel} events) exceeds "
                    f"max_cache_gb={max_cache_gb:.2f} GB. Try include_noise=False, a smaller split, "
                    f"or pass a higher max_cache_gb."
                )

            # 4. Load lightweight per-event targets & metadata.
            self._true_baz = torch.from_numpy(np.asarray(h5_dataset(f, "true_baz_rad")[sel], dtype=np.float32))
            self._station_mask = torch.from_numpy(eff_mask[sel].astype(bool))
            self._splits = splits[sel].astype(np.int8)
            self._event_id = np.asarray(h5_dataset(f, "event_id")[sel], dtype=np.int64) if "event_id" in f else sel.copy()
            self._origin_id = np.asarray(h5_dataset(f, "origin_id")[sel], dtype=np.int64) if "origin_id" in f else np.full(n_sel, -1, dtype=np.int64)
            self._iphase = [str(v) for v in iphase[sel].tolist()] if iphase is not None else [""] * n_sel
            self._beam_snr = beam_snr[sel] if beam_snr is not None else np.full(n_sel, np.nan, dtype=np.float32)
            self._coherence = coherence[sel] if coherence is not None else np.full(n_sel, np.nan, dtype=np.float32)
            self._clipped = clipped[sel].astype(bool)
            self._idc_az = np.asarray(h5_dataset(f, "idc_az_rad")[sel], dtype=np.float32) if "idc_az_rad" in f else np.full(n_sel, np.nan, dtype=np.float32)
            self._idc_slow = np.asarray(h5_dataset(f, "idc_slow_skm")[sel], dtype=np.float32) if "idc_slow_skm" in f else np.full(n_sel, np.nan, dtype=np.float32)

            # 5. Single call site to preprocess_waveforms: read (1, M, T) LZF chunks directly in cache-friendly batches.
            self._x = torch.empty((n_sel, m_out, t_sig), dtype=torch.float32)
            self._noise = torch.empty((n_sel, m_out, t_noi), dtype=torch.float32) if self.include_noise else None

            for i0 in range(0, n_sel, _CHUNK_SIZE):
                i1 = min(i0 + _CHUNK_SIZE, n_sel)
                sub_idx = sel[i0:i1]
                # Direct per-event reads match the (1, M, T) HDF5 chunk layout (~4x faster than fancy indexing).
                raw_chunk = np.stack([np.asarray(wf_ds[int(idx)], dtype=np.float32) for idx in sub_idx], axis=0)
                out = preprocess_waveforms(
                    raw_chunk, self.fs, self.p_sample_idx, self.config,
                    station_mask=raw_mask[sub_idx], station_names=raw_names,
                )
                self._x[i0:i1] = torch.from_numpy(out["signal"])
                if self._noise is not None and out["noise"] is not None:
                    self._noise[i0:i1] = torch.from_numpy(out["noise"])

    def _validate_window_len(self, win_sec: tuple[float, float], t_raw: int) -> int:
        i0 = self.p_sample_idx + round(win_sec[0] * self.fs)
        i1 = self.p_sample_idx + round(win_sec[1] * self.fs)
        if i0 < 0 or i1 > t_raw or i1 <= i0:
            raise ValueError(
                f"Window {win_sec} s -> samples [{i0}:{i1}] is invalid for length T={t_raw} (p_idx={self.p_sample_idx})."
            )
        return i1 - i0

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        n = len(self.indices)
        if idx < 0:
            idx += n
        if not (0 <= idx < n):
            raise IndexError(f"Index {idx} out of range for dataset of length {n}")

        sample: dict[str, Any] = {
            "x": self._x[idx].clone(),
            "station_mask": self._station_mask[idx].clone(),
            "geom_enu_km": self.geom_enu_km.clone(),
            "true_baz_rad": self._true_baz[idx].clone(),
            # Keep meta floats as np.float32 so DataLoader collates to float32 (not float64).
            "meta": {
                "event_id": int(self._event_id[idx]),
                "origin_id": int(self._origin_id[idx]),
                "iphase": self._iphase[idx],
                "split": int(self._splits[idx]),
                "beam_snr": np.float32(self._beam_snr[idx]),
                "coherence": np.float32(self._coherence[idx]),
                "clipped": bool(self._clipped[idx]),
                # Benchmark comparison ONLY — never feed into neural models:
                "idc_az_rad": np.float32(self._idc_az[idx]),
                "idc_slow_skm": np.float32(self._idc_slow[idx]),
            },
        }
        if self._noise is not None:
            sample["noise"] = self._noise[idx].clone()
        return sample
