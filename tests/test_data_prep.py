"""Unit tests for data_prep.schema and data_prep.geres_to_h5."""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
from obspy import Stream, Trace, UTCDateTime

from data_prep.compute_qc import _build_qc_cache, _compute_event_qc, compute_qc_for_h5
from data_prep.geres_to_h5 import (
    ARRAY_REF_LAT,
    ARRAY_REF_LON,
    CLIP_INT32_THRESH,
    _extract_raw_window,
    _load_catalog,
    _load_geometry,
    convert_geres_to_h5,
)
from data_prep.schema import (
    SPLIT_TEST,
    SPLIT_TRAIN,
    SPLIT_VAL,
    TWO_PI,
    assign_stratified_splits,
    h5_dataset,
    validate_h5,
    wrap_rad_float32,
)


def _write_minimal_h5(path: Path, n: int = 12, m: int = 4, t: int = 100) -> None:
    with h5py.File(path, "w") as f:
        f.attrs["fs"] = 40.0
        f.attrs["p_sample_idx"] = 50
        f.create_dataset("waveforms", data=np.zeros((n, m, t), dtype=np.float32))
        f.create_dataset("station_mask", data=np.ones((n, m), dtype=bool))
        f.create_dataset("geom_enu_km", data=np.zeros((m, 3), dtype=np.float32))
        f.create_dataset("true_baz_rad", data=np.linspace(0, 6.0, n, dtype=np.float32))
        f.create_dataset("split", data=np.zeros(n, dtype=np.int8))


def test_wrap_rad_float32_never_reaches_two_pi():
    angles = np.array([0.0, -1e-9, TWO_PI - 1e-8, TWO_PI, 3.0 * TWO_PI - 1e-9, np.nan])
    out = wrap_rad_float32(angles)
    assert out.dtype == np.float32
    assert np.isnan(out[-1])
    fin = out[:-1].astype(np.float64)
    assert np.all((fin >= 0.0) & (fin < TWO_PI))


def test_validate_h5_passes_minimal_core(tmp_path: Path) -> None:
    p = tmp_path / "minimal.h5"
    _write_minimal_h5(p)
    info = validate_h5(p)
    assert info["n_events"] == 12
    assert info["n_stations"] == 4
    assert info["n_samples"] == 100
    assert info["optional_present"] == []


@pytest.mark.parametrize(
    "bad_case",
    [
        "missing_geom", "missing_mask", "nan_fs", "nan_wf", "baz_oob", "int_mask",
        "bad_extra", "all_false_mask", "dup_names", "coh_oob", "p_idx_oob", "non_str_names",
    ],
)
def test_validate_h5_rejects_contract_violations(tmp_path: Path, bad_case: str) -> None:
    p = tmp_path / f"{bad_case}.h5"
    _write_minimal_h5(p, n=10, m=4, t=100)
    with h5py.File(p, "a") as f:
        if bad_case == "missing_geom":
            del f["geom_enu_km"]
        elif bad_case == "missing_mask":
            del f["station_mask"]
        elif bad_case == "nan_fs":
            f.attrs["fs"] = float("nan")
        elif bad_case == "nan_wf":
            h5_dataset(f, "waveforms")[3, 1, 5] = np.nan
        elif bad_case == "baz_oob":
            h5_dataset(f, "true_baz_rad")[0] = np.float32(6.5)
        elif bad_case == "int_mask":
            del f["station_mask"]
            f.create_dataset("station_mask", data=np.ones((10, 4), dtype=np.int8))
        elif bad_case == "bad_extra":
            f.create_group("extra").create_dataset("bad", data=np.zeros(5, dtype=np.float32))
        elif bad_case == "all_false_mask":
            h5_dataset(f, "station_mask")[2, :] = False
        elif bad_case == "dup_names":
            dt = h5py.string_dtype(encoding="utf-8")
            f.create_dataset("station_names", data=np.array(["A", "A", "C", "D"], dtype=object), dtype=dt)
        elif bad_case == "coh_oob":
            f.create_dataset("coherence", data=np.full(10, 1.5, dtype=np.float32))
        elif bad_case == "p_idx_oob":
            f.attrs["p_sample_idx"] = 100
        elif bad_case == "non_str_names":
            f.create_dataset("station_names", data=np.arange(4, dtype=np.int32))
    with pytest.raises(ValueError):
        validate_h5(p)


def test_assign_stratified_splits_zero_leakage_and_edge_cases():
    rng = np.random.default_rng(0)
    origins = np.repeat(np.arange(120), 2)
    baz = np.repeat(rng.uniform(0, TWO_PI, size=120), 2)
    splits = assign_stratified_splits(baz, group_ids=origins, seed=42)

    assert set(np.unique(splits)) == {SPLIT_TRAIN, SPLIT_VAL, SPLIT_TEST}
    for orid in range(120):
        assert np.all(splits[origins == orid] == splits[origins == orid][0])
    np.testing.assert_array_equal(splits, assign_stratified_splits(baz, group_ids=origins, seed=42))

    # val_frac == 0.0 must never emit SPLIT_VAL, and negative orphan IDs must split independently.
    orphan_ids = np.full(30, -1, dtype=np.int64)
    orphan_baz = np.concatenate([rng.uniform(0, TWO_PI, size=28), [np.nan, np.inf]])
    s_noval = assign_stratified_splits(orphan_baz, group_ids=orphan_ids, train_frac=0.8, val_frac=0.0, seed=1)
    assert SPLIT_VAL not in s_noval
    assert SPLIT_TRAIN in s_noval and SPLIT_TEST in s_noval


def test_load_geometry_has_25_geres_stations():
    names, enu = _load_geometry()
    assert len(names) == 25
    assert enu.shape == (25, 3)
    assert "GEA0" in names and "GEC2B" in names and "GEC4" in names
    assert np.all(np.isfinite(enu))


def test_load_catalog_cardinal_azimuths_and_slowness(tmp_path: Path) -> None:
    arr = pd.DataFrame(
        {
            "arid": [1, 2, 3, 4],
            "time": [1700000060.0] * 4,
            "azimuth": [0.0, 90.0, 180.0, 270.0],
            "slow": [11.1195] * 4,  # exact 0.1 s/km
            "iphase": ["P", "Pn", "P", "P"],
            "snr": [10.0] * 4,
        }
    )
    assoc = pd.DataFrame({"arid": [1, 2, 3, 4], "orid": [10, 20, 30, 40]})
    org = pd.DataFrame(
        {
            "orid": [10, 20, 30, 40],
            "lat": [ARRAY_REF_LAT + 5.0, ARRAY_REF_LAT, ARRAY_REF_LAT - 5.0, ARRAY_REF_LAT],
            "lon": [ARRAY_REF_LON, ARRAY_REF_LON + 5.0, ARRAY_REF_LON, ARRAY_REF_LON - 5.0],
            "depth": [10.0] * 4,
            "mb": [4.5] * 4,
        }
    )
    for name, df in [("arr.csv", arr), ("assoc.csv", assoc), ("org.csv", org)]:
        df.to_csv(tmp_path / name, index=False)

    cat = _load_catalog(tmp_path / "arr.csv", tmp_path / "assoc.csv", tmp_path / "org.csv")
    assert np.allclose(cat["idc_slow_skm"].to_numpy(dtype=np.float64), 0.1, atol=1e-5)
    # Cardinal back-azimuths: N ~ 0, E ~ pi/2, S ~ pi, W ~ 3*pi/2
    assert cat.loc[1, "true_baz_rad"] < 0.05 or cat.loc[1, "true_baz_rad"] > TWO_PI - 0.05
    assert abs(cat.loc[2, "true_baz_rad"] - np.pi / 2) < 0.08
    assert abs(cat.loc[3, "true_baz_rad"] - np.pi) < 0.05
    assert abs(cat.loc[4, "true_baz_rad"] - 1.5 * np.pi) < 0.08


def test_extract_raw_window_alignment_mask_clipping_and_late_gap():
    fs = 40.0
    t0 = UTCDateTime(1700000000.0)
    p_time = t0 + 60.5  # sample 2420
    npts = 12000

    d0 = np.arange(npts, dtype=np.int32)
    d1 = np.zeros(npts, dtype=np.int32)
    d1[2420] = int(CLIP_INT32_THRESH) + 100

    # S3 has a late gap AFTER +30 s (should be RECOVERED!)
    tr_s3_a = Trace(data=np.ones(4500, dtype=np.int32) * 7, header={"station": "S3", "sampling_rate": fs, "starttime": t0})
    tr_s3_b = Trace(data=np.ones(4000, dtype=np.int32) * 7, header={"station": "S3", "sampling_rate": fs, "starttime": t0 + 150.0})

    # S4 has a gap INSIDE [-30, +30) s (must be MASKED!)
    tr_s4_a = Trace(data=np.ones(2000, dtype=np.int32) * 5, header={"station": "S4", "sampling_rate": fs, "starttime": t0})
    tr_s4_b = Trace(data=np.ones(4000, dtype=np.int32) * 5, header={"station": "S4", "sampling_rate": fs, "starttime": t0 + 70.0})

    st = Stream(
        [
            Trace(data=d0, header={"station": "S0", "sampling_rate": fs, "starttime": t0}),
            Trace(data=d1, header={"station": "S1", "sampling_rate": fs, "starttime": t0}),
            tr_s3_a,
            tr_s3_b,
            tr_s4_a,
            tr_s4_b,
        ]
    )
    wf, mask, clipped, p_off = _extract_raw_window(
        st, p_time, station_names=["S0", "S1", "S2", "S3", "S4"], fs=fs, pre_sec=30.0, post_sec=30.0
    )

    assert wf.shape == (5, 2400)
    assert mask.tolist() == [True, True, False, True, False]
    assert clipped is True
    assert abs(p_off - 60.5) < 1e-6
    assert wf[0, 1200] == pytest.approx(2420.0)
    assert np.all(wf[2] == 0.0) and np.all(wf[4] == 0.0)
    assert np.all(wf[3] == 7.0)


def test_compute_reference_qc_no_mutation_and_signal_vs_noise():
    fs = 40.0
    t_len, p_idx = 2400, 1200
    rng = np.random.default_rng(7)
    t = np.arange(t_len) / fs

    # Strong coherent 3 Hz pulse with progressive 1-sample moveout + large DC offset
    raw = (rng.normal(0.0, 1.0, size=(8, t_len)) + 500.0).astype(np.float32)
    pulse = 25.0 * np.exp(-0.5 * ((t - (p_idx / fs + 1.0)) / 0.4) ** 2) * np.sin(2.0 * np.pi * 3.0 * t)
    for m in range(8):
        raw[m] += np.roll(pulse, m).astype(np.float32)

    raw_snapshot = raw.copy()
    mask = np.ones(8, dtype=bool)
    cache = _build_qc_cache(t_len, fs, p_idx)
    single_snr, beam_snr, coh = _compute_event_qc(raw, mask, cache)

    np.testing.assert_array_equal(raw, raw_snapshot)
    assert single_snr > 5.0 and beam_snr > 10.0 and coh > 0.80

    # Pure noise should yield low SNR and low coherence
    pure_noise = rng.normal(0.0, 1.0, size=(8, t_len)).astype(np.float32)
    _, n_beam_snr, n_coh = _compute_event_qc(pure_noise, mask, cache)
    assert n_beam_snr < 2.5 and n_coh < 0.45

    # < 2 valid stations returns NaNs cleanly
    s, b, c = _compute_event_qc(raw, np.array([True] + [False] * 7), cache)
    assert np.isnan(s) and np.isnan(b) and np.isnan(c)


def test_convert_geres_to_h5_and_compute_qc_end_to_end(tmp_path: Path) -> None:
    """End-to-end 2-stage test: pure raw conversion -> standalone QC enrichment."""
    fs = 40.0
    t0 = UTCDateTime(1700000000.0)
    npts = 4800  # 120 s; P at +60 s
    rng = np.random.default_rng(123)

    geom_df = pd.DataFrame(
        {
            "element": ["GEA0", "GEA1", "GEA2", "GEA3"],
            "east_km": [0.0, 0.2, -0.2, 0.0],
            "north_km": [0.0, 0.0, 0.2, -0.2],
            "up_km": [0.0, 0.0, 0.0, 0.0],
        }
    )
    geom_path = tmp_path / "geom.csv"
    geom_df.to_csv(geom_path, index=False)

    mseed_dir = tmp_path / "mseed"
    mseed_dir.mkdir()
    arr_rows, assoc_rows, org_rows = [], [], []
    for k in range(6):
        arid = 1000 + k
        orid = 5000 + k
        traces = []
        for sta in geom_df["element"]:
            data = (rng.normal(0.0, 100.0, size=npts)).astype(np.int32)
            traces.append(Trace(data=data, header={"station": sta, "sampling_rate": fs, "starttime": t0}))
        Stream(traces).write(str(mseed_dir / f"{arid}.mseed"), format="MSEED")
        arr_rows.append({"arid": arid, "time": float(t0 + 60.0), "azimuth": 45.0 * k, "slow": 7.0, "iphase": "P", "snr": 8.0})
        assoc_rows.append({"arid": arid, "orid": orid})
        org_rows.append({"orid": orid, "lat": ARRAY_REF_LAT + 1.0, "lon": ARRAY_REF_LON + k * 0.5, "depth": 10.0, "mb": 4.2})

    for name, rows in [("arr.csv", arr_rows), ("assoc.csv", assoc_rows), ("org.csv", org_rows)]:
        pd.DataFrame(rows).to_csv(tmp_path / name, index=False)

    out_h5 = tmp_path / "mini.h5"
    # Stage 1: pure raw conversion (no QC columns yet, still schema-valid!)
    summary = convert_geres_to_h5(
        source_path=mseed_dir,
        arrival_csv=tmp_path / "arr.csv",
        assoc_csv=tmp_path / "assoc.csv",
        origin_csv=tmp_path / "org.csv",
        geom_csv=geom_path,
        out_path=out_h5,
        write_batch_size=2,
    )
    assert summary["n_events"] == 6
    assert summary["n_stations"] == 4
    assert summary["n_samples"] == 2400
    assert summary["skipped"] == {"missing_meta": 0, "no_valid_stations": 0}
    assert "beam_snr" not in summary["optional_present"]

    # Stage 2: standalone QC enrichment updates the H5 in-place cleanly (and is idempotent)
    qc_summary = compute_qc_for_h5(out_h5, batch_size=2)
    assert "beam_snr" in qc_summary["optional_present"]
    assert "coherence" in qc_summary["optional_present"]
    assert "single_snr" in qc_summary["extras_present"]
    qc_summary2 = compute_qc_for_h5(out_h5, fmin=0.8, fmax=3.0, batch_size=2)
    assert qc_summary2["n_events"] == 6
