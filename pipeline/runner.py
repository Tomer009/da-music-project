"""Block 2.7 — Classical broadband 2D seismic DOA evaluation runner & CLI.

Conducts batched evaluation of classical DOA estimators (Bartlett, Capon, Broadband MUSIC)
over any canonical GERES HDF5 split via ``H5SeismicDataset`` and ``pipeline.metrics``.

Public API:
    run_classical_eval, main
"""
from __future__ import annotations

import argparse
import csv
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from doa.algorithms.classical import BartlettBeamformer, BroadbandMUSIC, CaponBeamformer
from doa.spectrum.seismic_2d import MusicMode
from pipeline.dataset import H5SeismicDataset, SplitName
from pipeline.metrics import evaluate_predictions, format_metrics_table
from pipeline.preprocess import NormMode, PreprocessConfig


def _resolve_device(device: str) -> torch.device:
    """Resolve ``'auto' | 'cpu' | 'mps'`` into a validated ``torch.device``."""
    if device == "auto":
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    if device == "cpu":
        return torch.device("cpu")
    if device == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("Requested device='mps', but Apple Silicon MPS is unavailable.")
        return torch.device("mps")
    raise ValueError(f"Unsupported device {device!r}; expected 'auto', 'cpu', or 'mps'.")


def _build_estimators(
    methods: Sequence[str],
    geom_enu_km: torch.Tensor,
    fs: float,
    nperseg: int,
    hop: int,
    fmin: float,
    fmax: float,
    diag_load: float,
    music_mode: MusicMode,
    device: torch.device,
) -> dict[str, nn.Module]:
    """Instantiate requested classical DOA ``nn.Module`` estimators on ``device``."""
    if not methods:
        raise ValueError("methods must contain at least one estimator name.")

    common: dict[str, Any] = {
        "geom_enu_km": geom_enu_km,
        "fs": fs,
        "nperseg": nperseg,
        "hop": hop,
        "fmin": fmin,
        "fmax": fmax,
        "device": device,
    }
    estimators: dict[str, nn.Module] = {}
    for raw_name in methods:
        name = raw_name.lower()
        if name == "bartlett":
            estimators[name] = BartlettBeamformer(**common)
        elif name == "capon":
            estimators[name] = CaponBeamformer(**common, diag_load=diag_load)
        elif name == "music":
            estimators[name] = BroadbandMUSIC(**common, n_sources=1, mode=music_mode)
        else:
            raise ValueError(f"Unknown method {raw_name!r}; expected 'bartlett', 'capon', or 'music'.")
    return estimators


def _write_csv(rows: Sequence[Mapping[str, Any]], out_csv: Path) -> None:
    """Write evaluation metric rows to a CSV file using stdlib ``csv.DictWriter``."""
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_classical_eval(
    h5_path: str | Path = "data/geres/geres_raw.h5",
    split: SplitName = "val",
    phases: Sequence[str] | str | None = ("P", "Pn"),
    fmin: float = 1.5,
    fmax: float = 6.0,
    methods: Sequence[str] = ("bartlett", "capon", "music"),
    music_mode: MusicMode = "arithmetic",
    norm: NormMode = "event_rms",
    nperseg: int = 96,
    hop: int = 8,
    diag_load: float = 1e-2,
    batch_size: int = 32,
    drop_stations: Sequence[str] | None = None,
    device: str = "auto",
    out_csv: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Run batched classical DOA evaluation on a canonical HDF5 split and return metric rows."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    dev = _resolve_device(device)
    cfg = PreprocessConfig(
        fmin=fmin,
        fmax=fmax,
        normalization=norm,
        drop_stations=tuple(drop_stations) if drop_stations else None,
    )
    ds = H5SeismicDataset(
        h5_path,
        split=split,
        phases=phases,
        bucket="all",
        preprocess=cfg,
        include_noise=(norm == "noise_rms"),
    )
    if len(ds) == 0:
        raise ValueError(f"No events matched split={split!r}, phases={phases!r} in {h5_path}")

    estimators = _build_estimators(
        methods=methods,
        geom_enu_km=ds.geom_enu_km,
        fs=ds.fs,
        nperseg=nperseg,
        hop=hop,
        fmin=fmin,
        fmax=fmax,
        diag_load=diag_load,
        music_mode=music_mode,
        device=dev,
    )
    for model in estimators.values():
        model.eval()

    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    pred_az: dict[str, list[np.ndarray]] = {name: [] for name in estimators}
    pred_slow: dict[str, list[np.ndarray]] = {name: [] for name in estimators}
    true_baz_list: list[np.ndarray] = []
    idc_az_list: list[np.ndarray] = []
    idc_slow_list: list[np.ndarray] = []
    snr_list: list[np.ndarray] = []
    coh_list: list[np.ndarray] = []
    clip_list: list[np.ndarray] = []

    with torch.no_grad():
        for batch in loader:
            # Strict zero-leakage boundary: only waveforms and station_mask enter estimators.
            x = batch["x"].to(dev)
            mask = batch["station_mask"].to(dev)
            for name, model in estimators.items():
                az_hat, slow_hat = model(x, mask)
                pred_az[name].append(az_hat.cpu().numpy())
                pred_slow[name].append(slow_hat.cpu().numpy())

            true_baz_list.append(batch["true_baz_rad"].numpy())
            meta = batch["meta"]
            idc_az_list.append(meta["idc_az_rad"].numpy())
            idc_slow_list.append(meta["idc_slow_skm"].numpy())
            snr_list.append(meta["beam_snr"].numpy())
            coh_list.append(meta["coherence"].numpy())
            clip_list.append(meta["clipped"].numpy())

    predictions: dict[str, tuple[np.ndarray, np.ndarray | None]] = {
        name: (np.concatenate(pred_az[name]), np.concatenate(pred_slow[name])) for name in estimators
    }
    idc_az_arr = np.concatenate(idc_az_list)
    idc_slow_arr = np.concatenate(idc_slow_list)
    idc_az = idc_az_arr if np.any(np.isfinite(idc_az_arr)) else None
    idc_slow = idc_slow_arr if np.any(np.isfinite(idc_slow_arr)) else None

    rows = evaluate_predictions(
        predictions=predictions,
        true_baz_rad=np.concatenate(true_baz_list),
        idc_az_rad=idc_az,
        idc_slow_skm=idc_slow,
        beam_snr=np.concatenate(snr_list),
        coherence=np.concatenate(coh_list),
        clipped=np.concatenate(clip_list),
    )

    if out_csv is not None:
        _write_csv(rows, Path(out_csv))
    return rows


def main() -> None:
    """CLI entrypoint for classical DOA baseline evaluation on GERES HDF5 datasets."""
    parser = argparse.ArgumentParser(description="Evaluate classical broadband 2D seismic DOA baselines.")
    parser.add_argument("--h5", default="data/geres/geres_raw.h5", help="Path to canonical raw HDF5 file.")
    parser.add_argument("--split", default="val", choices=["train", "val", "test", "all"])
    parser.add_argument("--phases", default="P,Pn", help="Comma-separated phases (e.g. 'P,Pn') or 'all'.")
    parser.add_argument("--fmin", type=float, default=1.5)
    parser.add_argument("--fmax", type=float, default=6.0)
    parser.add_argument("--methods", nargs="+", default=["bartlett", "capon", "music"])
    parser.add_argument("--music-mode", default="arithmetic", choices=["arithmetic", "harmonic"])
    parser.add_argument("--norm", default="event_rms", choices=["none", "event_rms", "channel_rms", "noise_rms"])
    parser.add_argument("--nperseg", type=int, default=96)
    parser.add_argument("--hop", type=int, default=8)
    parser.add_argument("--diag-load", type=float, default=1e-2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--drop-stations", nargs="*", default=None)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps"])
    parser.add_argument("--out-csv", default=None)
    parser.add_argument("--out-log", default=None, help="Optional path to save the printed evaluation report.")
    args = parser.parse_args()

    if args.out_csv is not None and args.out_log is not None:
        if Path(args.out_csv).resolve() == Path(args.out_log).resolve():
            parser.error("--out-csv and --out-log must point to different files.")

    phases: list[str] | None = (
        None if args.phases.lower() == "all" else [p.strip() for p in args.phases.split(",") if p.strip()]
    )
    dev = _resolve_device(args.device)
    t0 = time.perf_counter()
    rows = run_classical_eval(
        h5_path=args.h5,
        split=cast(SplitName, args.split),
        phases=phases,
        fmin=args.fmin,
        fmax=args.fmax,
        methods=args.methods,
        music_mode=cast(MusicMode, args.music_mode),
        norm=cast(NormMode, args.norm),
        nperseg=args.nperseg,
        hop=args.hop,
        diag_load=args.diag_load,
        batch_size=args.batch_size,
        drop_stations=args.drop_stations,
        device=args.device,
        out_csv=args.out_csv,
    )
    elapsed = time.perf_counter() - t0
    n_events = int(rows[0]["n"]) if rows else 0
    report = (
        f"Classical DOA Eval | h5={args.h5} | split={args.split} | N={n_events} | "
        f"band=[{args.fmin:.2f}, {args.fmax:.2f}] Hz | norm={args.norm} | "
        f"device={dev} | elapsed={elapsed:.2f}s\n\n"
        f"{format_metrics_table(rows)}"
    )
    if args.out_csv is not None:
        report += f"\n\nSaved metrics CSV -> {args.out_csv}"
    print(report)
    if args.out_log is not None:
        out_log = Path(args.out_log)
        out_log.parent.mkdir(parents=True, exist_ok=True)
        out_log.write_text(report + "\n", encoding="utf-8")
        print(f"\nSaved run log -> {out_log}")


if __name__ == "__main__":
    main()
