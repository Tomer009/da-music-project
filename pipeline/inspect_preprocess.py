"""Block 1 — Diagnostic CLI and 3-panel visual sanity check for preprocessing.

Reads lightweight HDF5 metadata directly (milliseconds, never loads all waveforms
into RAM) and preprocesses only the single inspected event for fast verification.

Usage:
    .venv/bin/python -m pipeline.inspect_preprocess --h5 data/geres/geres_raw.h5
    .venv/bin/python -m pipeline.inspect_preprocess --h5 data/geres/geres_raw.h5 --plot
    .venv/bin/python -m pipeline.inspect_preprocess --h5 data/geres/geres_raw.h5 --fmin 0.8 --fmax 3.0 --plot
"""
from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import h5py
import matplotlib
import numpy as np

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
from pipeline.dataset import CLEAN_MIN_BEAM_SNR, CLEAN_MIN_COHERENCE
from pipeline.preprocess import PreprocessConfig, preprocess_waveforms, resolve_station_indices

_SPLIT_MAP = {"train": SPLIT_TRAIN, "val": SPLIT_VAL, "test": SPLIT_TEST}


def summarize_h5(
    h5_path: str | Path,
    phases: Sequence[str] | None = ("P", "Pn"),
    keep_stations: Sequence[str] | None = None,
    drop_stations: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Read lightweight HDF5 metadata and compute split/bucket/station health stats."""
    h5_path = Path(h5_path)
    validate_h5(h5_path, check_waveforms=False)

    with h5py.File(h5_path, "r") as f:
        fs = h5_attr_float(f, "fs")
        p_idx = h5_attr_int(f, "p_sample_idx")
        n_total, m_raw, _ = h5_dataset(f, "waveforms").shape

        has_names = "station_names" in f
        raw_names = h5_str_list(h5_dataset(f, "station_names")) if has_names else [f"STA{i:02d}" for i in range(m_raw)]
        if not has_names and (keep_stations or drop_stations):
            raise ValueError("Cannot filter stations by name when HDF5 lacks 'station_names'.")
        sta_idx = resolve_station_indices(raw_names, keep_stations, drop_stations)
        station_names = raw_names if sta_idx is None else [raw_names[i] for i in sta_idx]

        splits = np.asarray(h5_dataset(f, "split")[:], dtype=np.int8)
        raw_mask = np.asarray(h5_dataset(f, "station_mask")[:], dtype=bool)
        eff_mask = raw_mask if sta_idx is None else raw_mask[:, sta_idx]
        iphase = np.asarray(h5_str_list(h5_dataset(f, "iphase")), dtype=object) if "iphase" in f else None
        clipped = np.asarray(h5_dataset(f, "clipped")[:], dtype=bool) if "clipped" in f else np.zeros(n_total, dtype=bool)
        beam_snr = np.asarray(h5_dataset(f, "beam_snr")[:], dtype=np.float32) if "beam_snr" in f else np.full(n_total, np.nan, dtype=np.float32)
        coherence = np.asarray(h5_dataset(f, "coherence")[:], dtype=np.float32) if "coherence" in f else np.full(n_total, np.nan, dtype=np.float32)

        keep = eff_mask.any(axis=1)
        if phases is not None and iphase is not None:
            keep &= np.isin(iphase, list(phases))
        sel = np.flatnonzero(keep).astype(np.int64)

        sel_splits = splits[sel]
        sel_snr = beam_snr[sel]
        sel_coh = coherence[sel]
        sel_clip = clipped[sel]
        sel_mask = eff_mask[sel]

        is_clean = (sel_snr >= CLEAN_MIN_BEAM_SNR) & (sel_coh >= CLEAN_MIN_COHERENCE) & (~sel_clip)
        is_hard = sel_snr < CLEAN_MIN_BEAM_SNR
        split_bucket: dict[str, dict[str, int]] = {}
        for name, code in _SPLIT_MAP.items():
            s = sel_splits == code
            split_bucket[name] = {
                "all": int(s.sum()),
                "clean": int((s & is_clean).sum()),
                "hard": int((s & is_hard).sum()),
            }

        avail = (
            {n: float(sel_mask[:, i].mean() * 100.0) for i, n in enumerate(station_names)}
            if len(sel) > 0
            else {n: 0.0 for n in station_names}
        )

    return {
        "fs": fs,
        "p_sample_idx": p_idx,
        "n_total": n_total,
        "n_selected": len(sel),
        "indices": sel,
        "station_names": station_names,
        "split_bucket_counts": split_bucket,
        "station_availability_pct": avail,
        "selected_beam_snr": sel_snr,
    }


def _load_and_preprocess_event(h5_path: Path, event_h5_idx: int, cfg: PreprocessConfig) -> dict[str, Any]:
    """Read one raw event from HDF5 and run preprocess_waveforms(..., return_full=True)."""
    with h5py.File(h5_path, "r") as f:
        fs = h5_attr_float(f, "fs")
        p_idx = h5_attr_int(f, "p_sample_idx")
        raw = np.asarray(h5_dataset(f, "waveforms")[event_h5_idx], dtype=np.float32)
        mask = np.asarray(h5_dataset(f, "station_mask")[event_h5_idx], dtype=bool)
        names = (
            h5_str_list(h5_dataset(f, "station_names"))
            if "station_names" in f
            else [f"S{i}" for i in range(raw.shape[0])]
        )
        arid = int(np.asarray(h5_dataset(f, "event_id")[event_h5_idx]).item()) if "event_id" in f else event_h5_idx
        phase = str(h5_dataset(f, "iphase").asstr()[event_h5_idx]) if "iphase" in f else ""
        bsnr = float(np.asarray(h5_dataset(f, "beam_snr")[event_h5_idx]).item()) if "beam_snr" in f else float("nan")
        coh = float(np.asarray(h5_dataset(f, "coherence")[event_h5_idx]).item()) if "coherence" in f else float("nan")

    res = preprocess_waveforms(raw, fs, p_idx, cfg, station_mask=mask, station_names=names, return_full=True)
    return {
        "fs": fs, "p_idx": p_idx, "raw": raw, "raw_names": names,
        "arid": arid, "phase": phase, "bsnr": bsnr, "coh": coh, "res": res,
    }


def plot_diagnostic(
    h5_path: Path,
    event_h5_idx: int,
    cfg: PreprocessConfig,
    avail_pct: np.ndarray,
    out_png: Path,
    _event_data: dict[str, Any] | None = None,
) -> None:
    """Save a 3-panel PNG comparing raw vs preprocessed trace, 2D array signal, and station health."""
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ev = _event_data or _load_and_preprocess_event(h5_path, event_h5_idx, cfg)
    res = ev["res"]
    active_idx = np.flatnonzero(res["station_mask"])
    if active_idx.size == 0:
        raise ValueError(f"Event {event_h5_idx} (arid={ev['arid']}) has zero active stations after filtering.")
    ref_i = int(active_idx[0])
    ref_name = res["station_names"][ref_i]
    raw_ref_i = ev["raw_names"].index(ref_name)

    t_full = (np.arange(ev["raw"].shape[-1]) - ev["p_idx"]) / ev["fs"]
    raw_dm = ev["raw"][raw_ref_i].astype(np.float64) - np.mean(ev["raw"][raw_ref_i])
    filt = res["full_filtered"][ref_i].astype(np.float64)
    filt_label = f"Filtered ({cfg.fmin}-{cfg.fmax} Hz)" if cfg.bandpass_enabled else "Detrended (no BP)"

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
        title=f"Event arid={ev['arid']} | ref={ref_name} | beam_snr={ev['bsnr']:.2f}, coh={ev['coh']:.2f}",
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
    drop_sta = tuple(args.drop_stations) if args.drop_stations else None
    cfg = PreprocessConfig(
        bandpass_enabled=not args.no_bandpass, fmin=args.fmin, fmax=args.fmax,
        signal_win=(args.signal_win[0], args.signal_win[1]),
        noise_win=(args.noise_win[0], args.noise_win[1]),
        drop_stations=drop_sta,
        normalization=args.norm,
    )
    info = summarize_h5(args.h5, phases=phases, drop_stations=drop_sta)
    print(f"=== Block 1 Sanity Check: {args.h5} ===")
    print(f"Selected events (phases={phases}): {info['n_selected']} / {info['n_total']} | fs={info['fs']} Hz")
    print(f"Split x Bucket counts: {info['split_bucket_counts']}")
    low_sta = {k: round(v, 1) for k, v in info["station_availability_pct"].items() if v < 99.0}
    print(f"Stations <99% active: {low_sta or 'none (all >=99%)'}")

    if info["n_selected"] == 0:
        return
    if args.event_idx is not None:
        pick = args.event_idx
    else:
        snrs = info["selected_beam_snr"]
        pick = int(np.nanargmax(snrs)) if np.any(np.isfinite(snrs)) else 0

    h5_idx = int(info["indices"][pick])
    ev = _load_and_preprocess_event(Path(args.h5), h5_idx, cfg)
    res = ev["res"]
    x, m = res["signal"], res["station_mask"]
    masked_max = float(np.max(np.abs(x[~m]))) if np.any(~m) else 0.0
    valid_rms = float(np.sqrt(np.mean(x[m] ** 2))) if np.any(m) else 0.0
    noise_shape = res["noise"].shape if res["noise"] is not None else None
    print(
        f"Sample[{pick}] arid={ev['arid']} phase={ev['phase']} "
        f"x.shape={x.shape} noise.shape={noise_shape} active={int(m.sum())}/{len(m)} "
        f"valid_rms={valid_rms:.4f} max|masked|={masked_max:.1e} finite={bool(np.all(np.isfinite(x)))}"
    )

    if args.plot:
        out_png = Path(args.out) if args.out else Path(args.h5).with_name("preprocess_check.png")
        avail_arr = np.array(list(info["station_availability_pct"].values()), dtype=np.float64)
        plot_diagnostic(Path(args.h5), h5_idx, cfg, avail_arr, out_png, _event_data=ev)


if __name__ == "__main__":
    main()
