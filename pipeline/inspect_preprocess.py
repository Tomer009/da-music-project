"""Diagnostic CLI and 3-panel visual sanity check for Block 1 preprocessing.

Kept separate from ``pipeline/preprocess.py`` so the core DSP library has zero
matplotlib, h5py, or CLI dependencies.

Public API:
    plot_diagnostic, main

Usage:
    .venv/bin/python -m pipeline.inspect_preprocess --h5 data/geres/geres_raw.h5 --plot
    .venv/bin/python -m pipeline.inspect_preprocess --h5 data/geres/geres_raw.h5 --fmin 0.8 --fmax 3.0 --drop-stations GEC4 --plot
"""
from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import matplotlib
import numpy as np

from data_prep.schema import h5_attr_float, h5_attr_int, h5_dataset, h5_str_list
from pipeline.dataset import H5SeismicDataset
from pipeline.preprocess import PreprocessConfig, preprocess_waveforms


def plot_diagnostic(
    h5_path: Path, event_h5_idx: int, cfg: PreprocessConfig, avail_pct: np.ndarray, out_png: Path
) -> None:
    """Save a 3-panel PNG comparing raw vs preprocessed trace, 2D array signal, and station health."""
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with h5py.File(h5_path, "r") as f:
        fs = h5_attr_float(f, "fs")
        p_idx = h5_attr_int(f, "p_sample_idx")
        raw = np.asarray(h5_dataset(f, "waveforms")[event_h5_idx], dtype=np.float32)
        mask = (
            np.asarray(h5_dataset(f, "station_mask")[event_h5_idx], dtype=bool)
            if "station_mask" in f
            else np.ones(raw.shape[0], dtype=bool)
        )
        names = (
            h5_str_list(h5_dataset(f, "station_names"))
            if "station_names" in f
            else [f"S{i}" for i in range(raw.shape[0])]
        )
        arid = int(np.asarray(h5_dataset(f, "event_id")[event_h5_idx]).item()) if "event_id" in f else event_h5_idx
        bsnr = float(np.asarray(h5_dataset(f, "beam_snr")[event_h5_idx]).item()) if "beam_snr" in f else float("nan")
        coh = float(np.asarray(h5_dataset(f, "coherence")[event_h5_idx]).item()) if "coherence" in f else float("nan")

    res = preprocess_waveforms(raw, fs, p_idx, cfg, station_mask=mask, station_names=names, return_full=True)
    active_idx = np.flatnonzero(res["station_mask"])
    if active_idx.size == 0:
        raise ValueError(f"Event {event_h5_idx} (arid={arid}) has zero active stations after filtering.")
    ref_i = int(active_idx[0])
    ref_name = res["station_names"][ref_i]
    raw_ref_i = names.index(ref_name)

    t_full = (np.arange(raw.shape[-1]) - p_idx) / fs
    raw_dm = raw[raw_ref_i].astype(np.float64) - np.mean(raw[raw_ref_i])
    filt = res["full_filtered"][ref_i]
    filt_label = f"Filtered ({cfg.fmin}-{cfg.fmax} Hz)" if cfg.bandpass_enabled else "Preprocessed (no bandpass)"

    fig, axes = plt.subplots(3, 1, figsize=(11, 9))

    # Panel 1: Raw vs Filtered 60 s trace
    ax = axes[0]
    ax.plot(t_full, raw_dm / max(np.max(np.abs(raw_dm)), 1e-12), lw=0.7, alpha=0.5, label="Raw (demeaned, norm)")
    ax.plot(t_full, filt / max(np.max(np.abs(filt)), 1e-12), lw=0.9, label=filt_label)
    if cfg.noise_win is not None:
        ax.axvspan(*cfg.noise_win, color="tab:gray", alpha=0.18, label="noise_win")
    ax.axvspan(*cfg.signal_win, color="tab:orange", alpha=0.25, label="signal_win")
    ax.axvline(0.0, color="crimson", ls="--", lw=1.1, label="P arrival (t=0)")
    ax.set(
        ylabel="Norm. amp", xlabel="Time relative to P [s]",
        title=f"Event arid={arid} | ref={ref_name} | beam_snr={bsnr:.2f}, coh={coh:.2f}",
    )
    ax.legend(loc="upper left", ncol=3, fontsize=8)

    # Panel 2: Signal window multi-station image
    ax = axes[1]
    sig = res["signal"]
    vmax = float(np.percentile(np.abs(sig[res["station_mask"]]), 98)) or 1.0
    ax.imshow(
        sig, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax,
        extent=[cfg.signal_win[0], cfg.signal_win[1], len(res["station_names"]) - 0.5, -0.5],
    )
    ax.axvline(0.0, color="k", ls="--", lw=1.0)
    ax.set_yticks(range(len(res["station_names"])))
    ax.set_yticklabels(res["station_names"], fontsize=7)
    ax.set(xlabel="Time relative to P [s]", title=f"Preprocessed Signal Window ({cfg.normalization}, shape={sig.shape})")

    # Panel 3: Station availability across selected events (matches retained stations)
    ax = axes[2]
    plot_names = res["station_names"]
    colors = ["tab:red" if p < 50.0 else "tab:blue" for p in avail_pct]
    ax.bar(range(len(plot_names)), avail_pct, color=colors)
    ax.set_xticks(range(len(plot_names)))
    ax.set_xticklabels(plot_names, rotation=45, ha="right", fontsize=8)
    ax.set(ylim=(0, 105), ylabel="Active [%]", title="Station Availability Across Selected Events")

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=140)
    plt.close(fig)
    print(f"Saved diagnostic plot -> {out_png}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Sanity check & visual inspection for Block 1 preprocessing.")
    parser.add_argument("--h5", default="data/geres/geres_raw.h5", help="Canonical raw HDF5 path")
    parser.add_argument("--phases", default="P,Pn", help="Comma-separated phases or 'all'")
    parser.add_argument("--fmin", type=float, default=1.5)
    parser.add_argument("--fmax", type=float, default=6.0)
    parser.add_argument("--no-bandpass", action="store_true")
    parser.add_argument("--norm", default="event_rms", choices=["none", "event_rms", "channel_rms", "noise_rms"])
    parser.add_argument("--signal-win", type=float, nargs=2, default=(-0.5, 3.5))
    parser.add_argument("--noise-win", type=float, nargs=2, default=(-25.0, -3.0))
    parser.add_argument("--drop-stations", nargs="*", default=None)
    parser.add_argument("--event-idx", type=int, default=None, help="Dataset index to inspect (default: cleanest event)")
    parser.add_argument("--plot", action="store_true", help="Save a 3-panel diagnostic PNG")
    parser.add_argument("--out", default=None, help="Plot output PNG path (default: <h5_dir>/preprocess_check.png)")
    args = parser.parse_args()

    phases = None if args.phases.lower() == "all" else tuple(p.strip() for p in args.phases.split(",") if p.strip())
    cfg = PreprocessConfig(
        bandpass_enabled=not args.no_bandpass, fmin=args.fmin, fmax=args.fmax,
        signal_win=(args.signal_win[0], args.signal_win[1]),
        noise_win=(args.noise_win[0], args.noise_win[1]),
        drop_stations=tuple(args.drop_stations) if args.drop_stations else None,
        normalization=args.norm,
    )
    ds = H5SeismicDataset(args.h5, split="all", phases=phases, preprocess=cfg, cache_in_memory=False, as_torch=False)
    info = ds.summary()
    print(f"=== Block 1 Sanity Check: {args.h5} ===")
    print(f"Selected events (phases={phases}): {info['n_selected']} / {info['n_total']} | fs={ds.fs} Hz")
    print(f"Split x Bucket counts: {info['split_bucket_counts']}")
    low_sta = {k: round(v, 1) for k, v in info["station_availability_pct"].items() if v < 99.0}
    print(f"Stations <99% active: {low_sta or 'none (all >=99%)'}")

    if len(ds) == 0:
        return
    if args.event_idx is not None:
        pick = args.event_idx
    else:
        snrs = info["selected_beam_snr"]
        pick = int(np.nanargmax(snrs)) if np.any(np.isfinite(snrs)) else 0

    sample = ds[pick]
    x, m = sample["x"], sample["station_mask"]
    masked_max = float(np.max(np.abs(x[~m]))) if np.any(~m) else 0.0
    valid_rms = float(np.sqrt(np.mean(x[m] ** 2))) if np.any(m) else 0.0
    noise_shape = sample["noise"].shape if "noise" in sample else None
    print(
        f"Sample[{pick}] arid={sample['meta']['event_id']} phase={sample['meta']['iphase']} "
        f"x.shape={x.shape} noise.shape={noise_shape} active={int(m.sum())}/{len(m)} "
        f"valid_rms={valid_rms:.4f} max|masked|={masked_max:.1e} finite={bool(np.all(np.isfinite(x)))}"
    )

    if args.plot:
        out_png = Path(args.out) if args.out else Path(args.h5).with_name("preprocess_check.png")
        avail_arr = np.array(list(info["station_availability_pct"].values()), dtype=np.float64)
        plot_diagnostic(Path(args.h5), int(ds.indices[pick]), cfg, avail_arr, out_png)


if __name__ == "__main__":
    main()
