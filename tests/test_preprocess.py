"""Unit tests for Block 1: pipeline.preprocess and pipeline.dataset."""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from pipeline.dataset import H5SeismicDataset
from pipeline.inspect_preprocess import plot_diagnostic, summarize_h5
from pipeline.preprocess import (
    NormMode,
    PreprocessConfig,
    _apply_station_filter,
    _slice_window,
    preprocess_waveforms,
)


def _make_synthetic_h5(path: Path, idc_offset: float = 0.0) -> None:
    """Create a schema-valid synthetic HDF5 with known splits, phases, and QC buckets."""
    rng = np.random.default_rng(10)
    n, m, t = 12, 5, 2400
    fs, p_idx = 40.0, 1200

    wf = rng.normal(0.0, 10.0, size=(n, m, t)).astype(np.float32)
    mask = np.ones((n, m), dtype=bool)
    mask[:, 2] = False  # Station S2 missing in every event (like GEC4)
    wf[:, 2, :] = 0.0

    str_dt = h5py.string_dtype(encoding="utf-8")
    with h5py.File(path, "w") as f:
        f.attrs["fs"] = fs
        f.attrs["p_sample_idx"] = p_idx
        f.create_dataset("waveforms", data=wf)
        f.create_dataset("geom_enu_km", data=np.arange(m * 3, dtype=np.float32).reshape(m, 3) * 0.1)
        f.create_dataset("true_baz_rad", data=np.linspace(0.2, 5.8, n, dtype=np.float32))
        f.create_dataset("split", data=np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 2, 2, 2], dtype=np.int8))
        f.create_dataset("station_mask", data=mask)
        f.create_dataset("station_names", data=np.array(["S0", "S1", "S2", "S3", "S4"], dtype=object), dtype=str_dt)
        f.create_dataset(
            "iphase",
            data=np.array(["P", "P", "Pn", "tx", "N", "P", "P", "Pn", "N", "P", "P", "tx"], dtype=object),
            dtype=str_dt,
        )
        # Clean (>=4 & >=0.5 & ~clip), Hard (<4), Medium (4..5 & coh<0.5), Clipped
        f.create_dataset("beam_snr", data=np.array([8.0, 2.0, 6.0, 9.0, 1.0, 5.0, 7.0, 1.5, 1.0, 9.0, 2.5, 8.0], dtype=np.float32))
        f.create_dataset("coherence", data=np.array([0.8, 0.2, 0.7, 0.9, 0.1, 0.6, 0.8, 0.2, 0.1, 0.9, 0.3, 0.8], dtype=np.float32))
        f.create_dataset("clipped", data=np.array([False, False, False, False, False, True, False, False, False, False, False, False], dtype=bool))
        f.create_dataset("idc_az_rad", data=np.full(n, 1.0 + idc_offset, dtype=np.float32))
        f.create_dataset("idc_slow_skm", data=np.full(n, 0.08 + idc_offset * 0.01, dtype=np.float32))
        f.create_dataset("event_id", data=np.arange(100, 100 + n, dtype=np.int64))
        f.create_dataset("origin_id", data=np.arange(200, 200 + n, dtype=np.int64))


def test_config_validation():
    with pytest.raises(ValueError):
        PreprocessConfig(fmin=6.0, fmax=1.5)
    with pytest.raises(ValueError):
        PreprocessConfig(fmin=0.0, fmax=5.0)
    with pytest.raises(ValueError):
        PreprocessConfig(taper_alpha=1.5)
    with pytest.raises(ValueError):
        PreprocessConfig(signal_win=(3.5, -0.5))
    with pytest.raises(ValueError):
        PreprocessConfig(keep_stations=("GEA0",), drop_stations=("GEC4",))
    with pytest.raises(ValueError):
        PreprocessConfig(noise_win=None, normalization="noise_rms")
    with pytest.raises(ValueError, match="Nyquist"):
        preprocess_waveforms(np.zeros((2, 2400)), fs=40.0, p_sample_idx=1200, config=PreprocessConfig(fmin=1.0, fmax=20.0))


def test_zero_phase_preserves_arrival_timing_and_no_mutation():
    fs, t_len, p_idx = 40.0, 2400, 1200
    t = (np.arange(t_len) - p_idx) / fs
    # Symmetric 3 Hz Gabor pulse centered at t = +1.0 s on ch0 and delayed by +5 samples on ch1
    pulse0 = np.exp(-0.5 * ((t - 1.0) / 0.25) ** 2) * np.cos(2.0 * np.pi * 3.0 * (t - 1.0))
    pulse1 = np.roll(pulse0, 5)
    raw = np.stack([pulse0, pulse1], axis=0).astype(np.float32)
    snapshot = raw.copy()

    cfg = PreprocessConfig(fmin=1.5, fmax=6.0, signal_win=(-0.5, 3.5), normalization="none")
    out = preprocess_waveforms(raw, fs=fs, p_sample_idx=p_idx, config=cfg)

    np.testing.assert_array_equal(raw, snapshot)
    # Peak in signal_win=[-0.5, 3.5] for t=+1.0s is at sample (1.0 - (-0.5)) * 40 = 60
    peak0 = int(np.argmax(out["signal"][0]))
    peak1 = int(np.argmax(out["signal"][1]))
    assert peak0 == 60
    assert peak1 - peak0 == 5


def test_bandpass_attenuates_out_of_band_and_passes_inband():
    fs, t_len, p_idx = 40.0, 2400, 1200
    t = np.arange(t_len) / fs
    inband = np.sin(2.0 * np.pi * 3.0 * t)
    out_low = 5.0 * np.sin(2.0 * np.pi * 0.2 * t)
    out_high = 5.0 * np.sin(2.0 * np.pi * 15.0 * t)
    drift = 5000.0 + 10.0 * t

    raw = np.stack([inband, out_low + out_high + drift], axis=0).astype(np.float32)
    cfg = PreprocessConfig(fmin=1.5, fmax=6.0, normalization="none")
    out = preprocess_waveforms(raw, fs=fs, p_sample_idx=p_idx, config=cfg)

    rms_in = float(np.sqrt(np.mean(out["signal"][0] ** 2)))
    rms_out = float(np.sqrt(np.mean(out["signal"][1] ** 2)))
    # In-band sine RMS ~ 1/sqrt(2) = 0.7071; out-of-band attenuated > 40 dB
    assert abs(rms_in - np.sqrt(0.5)) < 0.02
    assert rms_out < 0.01

    # With bandpass disabled, out-of-band tones pass through
    out_nobp = preprocess_waveforms(raw, fs=fs, p_sample_idx=p_idx, config=PreprocessConfig(bandpass_enabled=False, normalization="none"))
    assert float(np.sqrt(np.mean(out_nobp["signal"][1] ** 2))) > 4.0


def test_taper_before_bandpass_prevents_edge_ringing_in_windows():
    fs, t_len, p_idx = 40.0, 2400, 1200
    raw = np.zeros((2, t_len), dtype=np.float32)
    # Huge spike right at trace edges (sample 0 and 2399, outside [-27, +27] s)
    raw[:, 0] = 1e6
    raw[:, -1] = -1e6

    out_tapered = preprocess_waveforms(
        raw, fs=fs, p_sample_idx=p_idx,
        config=PreprocessConfig(fmin=1.5, fmax=6.0, taper_alpha=0.10, normalization="none"),
    )
    out_untapered = preprocess_waveforms(
        raw, fs=fs, p_sample_idx=p_idx,
        config=PreprocessConfig(fmin=1.5, fmax=6.0, taper_alpha=0.0, normalization="none"),
    )
    assert np.max(np.abs(out_tapered["signal"])) < 1e-4
    # Taper attenuates edge ringing inside noise_win by > 100x (> 140 dB below the 1e6 edge spike)
    assert np.max(np.abs(out_tapered["noise"])) < 1e-1
    assert np.max(np.abs(out_tapered["noise"])) < 0.01 * np.max(np.abs(out_untapered["noise"]))


def test_slice_window_exact_sample_indices_and_bounds():
    ramp = np.arange(2400, dtype=np.float32)[None, :]
    sig = _slice_window(ramp, fs=40.0, p_sample_idx=1200, win_sec=(-0.5, 3.5))
    noi = _slice_window(ramp, fs=40.0, p_sample_idx=1200, win_sec=(-25.0, -3.0))

    assert sig.shape == (1, 160)
    assert sig[0, 0] == 1180.0 and sig[0, 20] == 1200.0 and sig[0, -1] == 1339.0
    assert noi.shape == (1, 880)
    assert noi[0, 0] == 200.0 and noi[0, -1] == 1079.0

    with pytest.raises(ValueError):
        _slice_window(ramp, fs=40.0, p_sample_idx=1200, win_sec=(-35.0, 0.0))


def test_apply_station_filter_keep_drop_and_mask_zeroing():
    names = ["GEA0", "GEB1", "GEC4", "GED1"]
    wf = np.ones((4, 100), dtype=np.float32)
    wf[2] = np.nan  # Dead station with NaN junk
    mask = np.array([True, True, False, True])

    wf_f, m_f, n_f = _apply_station_filter(wf, mask, names, drop_stations=("GEC4",))
    assert n_f == ["GEA0", "GEB1", "GED1"]
    assert wf_f.shape == (3, 100)
    assert m_f.tolist() == [True, True, True]

    # Without dropping, dead station NaN becomes exact 0.0
    wf_z, _, _ = _apply_station_filter(wf, mask, names)
    assert np.all(wf_z[2] == 0.0)

    with pytest.raises(ValueError, match="Unknown station"):
        _apply_station_filter(wf, mask, names, drop_stations=("NOPE",))


@pytest.mark.parametrize("mode", ["none", "event_rms", "channel_rms", "noise_rms"])
def test_dead_masked_station_stays_zero_and_does_not_skew_normalization(mode: NormMode) -> None:
    rng = np.random.default_rng(42)
    names = [f"S{i}" for i in range(6)]
    raw = rng.normal(0.0, 100.0, size=(6, 2400)).astype(np.float32)
    mask = np.array([True, True, False, True, True, True])
    raw_corrupt = raw.copy()
    raw_corrupt[2] = np.nan  # Masked station has NaN

    cfg_keep = PreprocessConfig(normalization=mode)
    cfg_drop = PreprocessConfig(normalization=mode, drop_stations=("S2",))

    out_keep = preprocess_waveforms(raw_corrupt, 40.0, 1200, cfg_keep, station_mask=mask, station_names=names)
    out_drop = preprocess_waveforms(raw_corrupt, 40.0, 1200, cfg_drop, station_mask=mask, station_names=names)

    # Masked station is strictly zero and remaining 5 stations match dropped subarray identically!
    assert np.all(out_keep["signal"][2] == 0.0)
    assert np.all(out_keep["noise"][2] == 0.0)
    np.testing.assert_allclose(out_keep["signal"][mask], out_drop["signal"], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(out_keep["noise"][mask], out_drop["noise"], rtol=1e-6, atol=1e-6)

    if mode == "event_rms":
        assert np.sqrt(np.mean(out_keep["signal"][mask] ** 2)) == pytest.approx(1.0, abs=1e-5)
    elif mode == "channel_rms":
        assert np.allclose(np.sqrt(np.mean(out_keep["signal"][mask] ** 2, axis=-1)), 1.0, atol=1e-5)
    elif mode == "noise_rms":
        assert np.allclose(np.sqrt(np.mean(out_keep["noise"][mask] ** 2, axis=-1)), 1.0, atol=1e-5)


def test_batch_3d_matches_single_2d_exact():
    rng = np.random.default_rng(99)
    wf = rng.normal(0.0, 50.0, size=(4, 6, 2400)).astype(np.float32)
    mask = np.ones((4, 6), dtype=bool)
    mask[1, 3] = False
    cfg = PreprocessConfig(fmin=0.8, fmax=3.0, normalization="event_rms")

    batch = preprocess_waveforms(wf, 40.0, 1200, cfg, station_mask=mask)
    for b in range(4):
        single = preprocess_waveforms(wf[b], 40.0, 1200, cfg, station_mask=mask[b])
        np.testing.assert_allclose(batch["signal"][b], single["signal"], rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(batch["noise"][b], single["noise"], rtol=1e-6, atol=1e-6)


def test_dataset_filtering_split_phase_bucket_and_ram_guard(tmp_path: Path) -> None:
    p = tmp_path / "syn.h5"
    _make_synthetic_h5(p)

    # Default phases=("P", "Pn") excludes indices 3(tx), 4(N), 8(N), 11(tx) -> 8 events
    ds_all = H5SeismicDataset(p, split="all")
    assert len(ds_all) == 8

    # Clean P+Pn: idx 0, 2, 6, 9 (idx 5 is clipped so excluded from clean!) -> 4 events
    ds_clean = H5SeismicDataset(p, split="all", bucket="clean")
    assert ds_clean.indices.tolist() == [0, 2, 6, 9]

    # Hard P+Pn (beam_snr < 4): idx 1, 7, 10 -> 3 events
    ds_hard = H5SeismicDataset(p, split="all", bucket="hard")
    assert ds_hard.indices.tolist() == [1, 7, 10]

    # Train split (P+Pn): idx 0, 1, 2, 5
    ds_train = H5SeismicDataset(p, split="train")
    assert ds_train.indices.tolist() == [0, 1, 2, 5]

    # Unmatched phase filter returns an empty dataset cleanly without crashing
    ds_empty = H5SeismicDataset(p, phases=("NONEXISTENT",))
    assert len(ds_empty) == 0

    # Keeping only a dead station (S2 is False everywhere) yields 0 events cleanly
    ds_dead = H5SeismicDataset(p, preprocess=PreprocessConfig(keep_stations=("S2",)))
    assert len(ds_dead) == 0

    # RAM guardrail triggers cleanly if estimated cache exceeds max_cache_gb
    with pytest.raises(MemoryError, match="max_cache_gb"):
        H5SeismicDataset(p, split="all", max_cache_gb=1e-6)


def test_dataset_zero_idc_leakage_and_dataloader_collation(tmp_path: Path) -> None:
    p1, p2 = tmp_path / "a.h5", tmp_path / "b.h5"
    _make_synthetic_h5(p1, idc_offset=0.0)
    _make_synthetic_h5(p2, idc_offset=2.5)  # Completely different IDC labels

    ds1 = H5SeismicDataset(p1, split="train")
    ds2 = H5SeismicDataset(p2, split="train")
    assert len(ds1) == len(ds2) == 4

    for i in range(len(ds1)):
        s1, s2 = ds1[i], ds2[i]
        np.testing.assert_allclose(s1["x"].numpy(), s2["x"].numpy(), atol=1e-6)
        np.testing.assert_allclose(s1["noise"].numpy(), s2["noise"].numpy(), atol=1e-6)
        assert s1["meta"]["idc_az_rad"] != s2["meta"]["idc_az_rad"]

    # PyTorch default DataLoader collation works out-of-the-box and keeps meta floats float32 (MPS-safe)
    batch = next(iter(DataLoader(ds1, batch_size=2, shuffle=False)))
    assert batch["x"].shape == (2, 5, 160)
    assert batch["noise"].shape == (2, 5, 880)
    assert batch["station_mask"].shape == (2, 5)
    assert batch["true_baz_rad"].shape == (2,)
    assert batch["meta"]["idc_az_rad"].dtype == torch.float32
    assert batch["meta"]["beam_snr"].dtype == torch.float32

    # include_noise=False works even with normalization="noise_rms" (drops 880-sample noise tensor)
    ds_no_noise = H5SeismicDataset(
        p1, split="train", preprocess=PreprocessConfig(normalization="noise_rms"), include_noise=False
    )
    assert "noise" not in ds_no_noise[0]


def test_dataset_subarray_summarize_h5_and_plot_diagnostic(tmp_path: Path) -> None:
    p = tmp_path / "sub.h5"
    _make_synthetic_h5(p)
    cfg = PreprocessConfig(drop_stations=("S0",), detrend_type="demean", taper_alpha=0.0, noise_win=None)
    ds = H5SeismicDataset(p, split="all", preprocess=cfg)
    info = summarize_h5(p, drop_stations=("S0",))

    # summarize_h5 must reflect the 4 retained stations (S0 dropped), never S0
    assert list(info["station_availability_pct"].keys()) == ["S1", "S2", "S3", "S4"]
    s0 = ds[0]
    assert s0["x"].shape == (4, 160)
    assert "noise" not in s0

    # plot_diagnostic must succeed cleanly with drop_stations and no_bandpass
    out_png = tmp_path / "diag.png"
    avail = np.array(list(info["station_availability_pct"].values()), dtype=np.float64)
    plot_diagnostic(p, int(info["indices"][0]), PreprocessConfig(drop_stations=("S0",), bandpass_enabled=False), avail, out_png)
    assert out_png.is_file() and out_png.stat().st_size > 1000


@pytest.mark.skipif(not Path("data/geres/geres_pilot_200.h5").is_file(), reason="Pilot H5 not present")
def test_real_geres_pilot_smoke():
    ds = H5SeismicDataset("data/geres/geres_pilot_200.h5", split="all", phases=("P", "Pn"))
    assert len(ds) == 176
    s = ds[0]
    assert s["x"].shape == (25, 160)
    assert s["noise"].shape == (25, 880)
    assert np.all(np.isfinite(s["x"].numpy()))
    gec4_idx = ds.station_names.index("GEC4")
    if not bool(s["station_mask"][gec4_idx]):
        assert float(s["x"][gec4_idx].abs().max()) == 0.0
