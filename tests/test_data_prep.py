"""Unit tests for data_prep.schema and data_prep.geres_to_h5."""
from __future__ import annotations

import h5py
import numpy as np
import pytest
from obspy import Stream, Trace, UTCDateTime

from data_prep.geres_to_h5 import (
    CLIP_INT32_THRESH,
    compute_reference_qc,
    extract_raw_window,
    load_geometry,
)
from data_prep.schema import (
    SPLIT_TEST,
    SPLIT_TRAIN,
    SPLIT_VAL,
    assign_stratified_splits,
    validate_h5,
)


def _write_minimal_h5(path, n=12, m=4, t=100):
    with h5py.File(path, "w") as f:
        f.attrs["fs"] = 40.0
        f.attrs["p_sample_idx"] = 50
        f.create_dataset("waveforms", data=np.zeros((n, m, t), dtype=np.float32))
        f.create_dataset("geom_enu_km", data=np.zeros((m, 3), dtype=np.float32))
        f.create_dataset("true_baz_rad", data=np.linspace(0, 6.0, n, dtype=np.float32))
        f.create_dataset("split", data=np.zeros(n, dtype=np.int8))


def test_validate_h5_passes_minimal_core(tmp_path):
    p = tmp_path / "minimal.h5"
    _write_minimal_h5(p)
    info = validate_h5(p)
    assert info["n_events"] == 12
    assert info["n_stations"] == 4
    assert info["n_samples"] == 100
    assert info["optional_present"] == []


def test_validate_h5_catches_missing_core_and_bad_shapes(tmp_path):
    p_missing = tmp_path / "missing.h5"
    with h5py.File(p_missing, "w") as f:
        f.attrs["fs"] = 40.0
        f.attrs["p_sample_idx"] = 50
        f.create_dataset("waveforms", data=np.zeros((5, 3, 100), dtype=np.float32))
    with pytest.raises(ValueError, match="geom_enu_km"):
        validate_h5(p_missing)

    p_bad_mask = tmp_path / "bad_mask.h5"
    _write_minimal_h5(p_bad_mask, n=10, m=4, t=100)
    with h5py.File(p_bad_mask, "a") as f:
        f.create_dataset("station_mask", data=np.ones((10, 3), dtype=bool))
    with pytest.raises(ValueError, match="station_mask"):
        validate_h5(p_bad_mask)


def test_assign_stratified_splits_zero_origin_leakage():
    rng = np.random.default_rng(0)
    # 120 unique origins, 2 events per origin -> 240 events
    origins = np.repeat(np.arange(120), 2)
    baz = np.repeat(rng.uniform(0, 2 * np.pi, size=120), 2)
    splits = assign_stratified_splits(baz, group_ids=origins, seed=42)

    assert set(np.unique(splits)) == {SPLIT_TRAIN, SPLIT_VAL, SPLIT_TEST}
    # Every origin must live exclusively in a single split.
    for orid in range(120):
        orid_splits = splits[origins == orid]
        assert np.all(orid_splits == orid_splits[0])

    # Deterministic check
    splits2 = assign_stratified_splits(baz, group_ids=origins, seed=42)
    np.testing.assert_array_equal(splits, splits2)


def test_load_geometry_has_25_geres_stations():
    names, enu = load_geometry()
    assert len(names) == 25
    assert enu.shape == (25, 3)
    assert "GEA0" in names and "GEC2B" in names and "GEC4" in names
    assert np.all(np.isfinite(enu))


def test_extract_raw_window_alignment_mask_and_clipping():
    fs = 40.0
    t0 = UTCDateTime(1700000000.0)
    p_time = t0 + 60.5  # exact sample 2420
    npts = 12000

    # Build 2 valid stations + omit S2 (missing) + saturate S1 (clipped)
    d0 = np.arange(npts, dtype=np.int32)
    d1 = np.zeros(npts, dtype=np.int32)
    d1[2420] = int(CLIP_INT32_THRESH) + 100

    st = Stream(
        [
            Trace(data=d0, header={"station": "S0", "sampling_rate": fs, "starttime": t0}),
            Trace(data=d1, header={"station": "S1", "sampling_rate": fs, "starttime": t0}),
        ]
    )
    wf, mask, clipped, p_off = extract_raw_window(
        st, p_time, station_names=["S0", "S1", "S2"], fs=fs, pre_sec=30.0, post_sec=30.0
    )

    assert wf.shape == (3, 2400)
    assert mask.tolist() == [True, True, False]
    assert clipped is True
    assert abs(p_off - 60.5) < 1e-6
    # Sample at p_sample_idx=1200 must equal original sample 2420 (exact raw value!)
    assert wf[0, 1200] == pytest.approx(2420.0)
    # Missing station is all zeros
    assert np.all(wf[2] == 0.0)


def test_compute_reference_qc_does_not_mutate_raw_and_distinguishes_signal():
    fs = 40.0
    t_len = 2400
    p_idx = 1200
    rng = np.random.default_rng(7)

    # Pure low-level noise + strong coherent 3 Hz pulse across 8 stations right after p_idx
    t = np.arange(t_len) / fs
    raw = (rng.normal(0.0, 1.0, size=(8, t_len)) + 500.0).astype(np.float32)  # include DC offset
    pulse_env = np.exp(-0.5 * ((t - (p_idx / fs + 1.0)) / 0.4) ** 2)
    pulse = 25.0 * pulse_env * np.sin(2.0 * np.pi * 3.0 * t)
    for m in range(8):
        raw[m] += np.roll(pulse, m).astype(np.float32)

    raw_snapshot = raw.copy()
    mask = np.ones(8, dtype=bool)
    single_snr, beam_snr, coh = compute_reference_qc(raw, mask, fs=fs, p_sample_idx=p_idx)

    # Raw array must never be mutated
    np.testing.assert_array_equal(raw, raw_snapshot)
    assert single_snr > 5.0
    assert beam_snr > 10.0
    assert coh > 0.80
