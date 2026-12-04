"""Unit tests for Block 2.6: pipeline.metrics."""
from __future__ import annotations

import csv
import math
import warnings
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from pipeline.dataset import CLEAN_MIN_BEAM_SNR, CLEAN_MIN_COHERENCE
from pipeline.metrics import (
    bucket_masks,
    compute_doa_metrics,
    evaluate_predictions,
    format_metrics_table,
    wrap_error_rad,
)
from pipeline.runner import main as runner_main, run_classical_eval


def test_wrap_error_rad_boundaries_and_nan_without_warnings() -> None:
    """Circular difference wraps cleanly across 0/360 deg and preserves NaNs with zero warnings."""
    pred = np.deg2rad([359.0, 1.0, 0.0, 180.0, 45.0, float("nan"), 10.0])
    ref = np.deg2rad([1.0, 359.0, 180.0, 0.0, 45.0, 10.0, float("nan")])

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        err_rad = wrap_error_rad(pred, ref)

    err_deg = np.rad2deg(err_rad)
    assert math.isclose(float(err_deg[0]), -2.0, abs_tol=1e-12)
    assert math.isclose(float(err_deg[1]), 2.0, abs_tol=1e-12)
    assert math.isclose(abs(float(err_deg[2])), 180.0, abs_tol=1e-12)
    assert math.isclose(abs(float(err_deg[3])), 180.0, abs_tol=1e-12)
    assert math.isclose(float(err_deg[4]), 0.0, abs_tol=1e-12)
    assert math.isnan(float(err_rad[5]))
    assert math.isnan(float(err_rad[6]))


def test_compute_doa_metrics_analytical_oracle() -> None:
    """Verify every metric against exact hand-computed analytical values."""
    ref_deg = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    err_deg = np.array([-10.0, 0.0, 10.0, 20.0], dtype=np.float64)
    pred_rad = np.deg2rad(ref_deg + err_deg)
    ref_rad = np.deg2rad(ref_deg)

    pred_slow = np.array([0.08, 0.09, 0.07, 0.10], dtype=np.float64)
    ref_slow = np.array([0.08, 0.08, 0.09, 0.08], dtype=np.float64)

    m = compute_doa_metrics(pred_rad, ref_rad, pred_slow_skm=pred_slow, ref_slow_skm=ref_slow)
    assert m["n"] == 4
    assert m["n_slow"] == 4

    expected_rmspe_deg = math.sqrt(150.0)
    assert math.isclose(float(m["rmspe_deg"]), expected_rmspe_deg, rel_tol=1e-12)
    assert math.isclose(float(m["rmspe_rad"]), math.radians(expected_rmspe_deg), rel_tol=1e-12)
    assert math.isclose(float(m["med_abs_deg"]), 10.0, abs_tol=1e-12)
    assert math.isclose(float(m["bias_deg"]), 5.0, abs_tol=1e-12)
    assert math.isclose(float(m["within_10_pct"]), 75.0, abs_tol=1e-12)

    expected_mce = (
        2.0 * (2.0 - 2.0 * math.cos(math.radians(10.0)))
        + (2.0 - 2.0 * math.cos(math.radians(20.0)))
    ) / 4.0
    assert math.isclose(float(m["rmce"]), math.sqrt(expected_mce), rel_tol=1e-12)
    assert math.isclose(
        float(m["theta_eq_deg"]),
        math.degrees(math.acos(1.0 - 0.5 * expected_mce)),
        rel_tol=1e-12,
    )
    assert math.isclose(float(m["slow_mae_skm"]), 0.0125, abs_tol=1e-12)

    # include_chordal=False omits chordal keys.
    m_no_chord = compute_doa_metrics(pred_rad, ref_rad, include_chordal=False)
    assert "rmce" not in m_no_chord and "theta_eq_deg" not in m_no_chord


def test_compute_doa_metrics_torch_cpu_and_mps() -> None:
    """CPU and MPS PyTorch tensors produce identical metrics to NumPy inputs."""
    pred_np = np.deg2rad([359.0, 45.0, 185.0]).astype(np.float32)
    ref_np = np.deg2rad([1.0, 40.0, 180.0]).astype(np.float32)
    m_np = compute_doa_metrics(pred_np, ref_np)

    m_cpu = compute_doa_metrics(torch.from_numpy(pred_np), torch.from_numpy(ref_np))
    for k in m_np:
        assert math.isclose(float(m_cpu[k]), float(m_np[k]), rel_tol=1e-12, abs_tol=1e-12)

    if torch.backends.mps.is_available():
        mps = torch.device("mps")
        m_mps = compute_doa_metrics(
            torch.from_numpy(pred_np).to(mps),
            torch.from_numpy(ref_np).to(mps),
        )
        for k in m_np:
            assert math.isclose(float(m_mps[k]), float(m_np[k]), rel_tol=1e-12, abs_tol=1e-12)


def test_compute_doa_metrics_nans_and_empty_bucket_zero_warnings() -> None:
    """All-NaN / empty inputs return n=0 and NaN metrics without warnings or errors."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m_empty = compute_doa_metrics([], [], pred_slow_skm=[], ref_slow_skm=[])
        m_nan = compute_doa_metrics(
            [float("nan"), 1.0],
            [0.5, float("nan")],
            pred_slow_skm=[float("nan"), 0.08],
            ref_slow_skm=[0.08, float("nan")],
        )

    for m in (m_empty, m_nan):
        assert m["n"] == 0
        assert m["n_slow"] == 0
        for key in ("rmspe_rad", "rmspe_deg", "med_abs_deg", "bias_deg", "within_10_pct", "rmce", "theta_eq_deg", "slow_mae_skm"):
            assert math.isnan(float(m[key]))


def test_bucket_masks_parity_with_dataset_thresholds() -> None:
    """bucket_masks matches H5SeismicDataset thresholds and excludes clipped events from clean."""
    beam_snr = np.array([CLEAN_MIN_BEAM_SNR, CLEAN_MIN_BEAM_SNR + 2.0, CLEAN_MIN_BEAM_SNR + 1.0, CLEAN_MIN_BEAM_SNR - 0.1, float("nan")])
    coherence = np.array([CLEAN_MIN_COHERENCE, CLEAN_MIN_COHERENCE - 0.05, CLEAN_MIN_COHERENCE + 0.2, 0.9, 0.9])
    clipped = np.array([False, False, True, False, False])

    masks = bucket_masks(beam_snr, coherence, clipped)
    np.testing.assert_array_equal(masks["all"], [True, True, True, True, True])
    # Only idx 0 passes SNR >= 4, coh >= 0.5, and ~clipped (idx 2 is clipped!).
    np.testing.assert_array_equal(masks["clean"], [True, False, False, False, False])
    # Only idx 3 has SNR < 4 (NaN at idx 4 is False).
    np.testing.assert_array_equal(masks["hard"], [False, False, False, True, False])


def test_evaluate_predictions_and_format_metrics_table() -> None:
    """evaluate_predictions produces true/idc sections, IDC row, slow_mae_skm, and clean em-dash tables."""
    true_baz = np.deg2rad([30.0, 120.0, 240.0])
    idc_az = np.deg2rad([31.0, 122.0, 238.0])
    idc_slow = np.array([0.080, 0.085, 0.090])

    # All 3 events are clean (so the "hard" bucket is intentionally empty -> n=0 -> '—').
    beam_snr = np.array([8.0, 6.0, 9.0])
    coherence = np.array([0.8, 0.7, 0.9])
    clipped = np.array([False, False, False])

    preds = {
        "Bartlett": (np.deg2rad([32.0, 118.0, 243.0]), np.array([0.082, 0.085, 0.088])),
        "MUSIC": (np.deg2rad([30.5, 121.0, 239.0]), np.array([0.080, 0.084, 0.091])),
    }

    rows = evaluate_predictions(
        preds,
        true_baz_rad=true_baz,
        idc_az_rad=idc_az,
        idc_slow_skm=idc_slow,
        beam_snr=beam_snr,
        coherence=coherence,
        clipped=clipped,
    )

    # Under reference="true", IDC comparison row is appended and slow_mae_skm is absent.
    true_all = [r for r in rows if r["reference"] == "true" and r["bucket"] == "all"]
    assert [r["method"] for r in true_all] == ["Bartlett", "MUSIC", "IDC"]
    assert all("slow_mae_skm" not in r for r in true_all)

    # Under reference="idc", slow_mae_skm is computed for each method (no IDC-vs-IDC row).
    idc_all = [r for r in rows if r["reference"] == "idc" and r["bucket"] == "all"]
    assert [r["method"] for r in idc_all] == ["Bartlett", "MUSIC"]
    assert all("slow_mae_skm" in r and math.isfinite(float(r["slow_mae_skm"])) for r in idc_all)

    # Empty hard bucket produces n=0 and renders cleanly with em-dash '—'.
    hard_rows = [r for r in rows if r["bucket"] == "hard"]
    assert all(r["n"] == 0 for r in hard_rows)

    table = format_metrics_table(rows)
    assert "Reference: true | Bucket: all" in table
    assert "Reference: idc | Bucket: clean" in table
    assert "RMSPE(rad)" in table
    assert "SlowMAE(s/km)" in table
    assert "IDC" in table
    assert "—" in table
    assert format_metrics_table([]) == ""


def test_metrics_validation_errors() -> None:
    """Mismatched lengths or 2D inputs raise ValueError."""
    with pytest.raises(ValueError, match="must match"):
        compute_doa_metrics([0.0, 1.0], [0.0])
    with pytest.raises(ValueError, match="1D"):
        compute_doa_metrics(np.zeros((2, 2)), np.zeros((2, 2)))
    with pytest.raises(ValueError, match="equal length"):
        bucket_masks([5.0, 6.0], [0.8], [False, False])


# === Block 2.7: pipeline/runner.py ===


def _make_plane_wave_h5(path: Path) -> None:
    """Create a schema-valid synthetic GERES HDF5 with literal time-delayed arrivals and offset IDC."""
    csv_path = Path(__file__).resolve().parents[1] / "data_prep" / "geres_geometry.csv"
    geom = np.loadtxt(csv_path, delimiter=",", skiprows=1, usecols=(1, 2, 3), dtype=np.float32)
    names = np.loadtxt(csv_path, delimiter=",", skiprows=1, usecols=(0,), dtype=str)

    n_ev, m, t_len = 6, geom.shape[0], 2400
    fs, p_idx = 40.0, 1200
    t = (np.arange(t_len, dtype=np.float64) - p_idx) / fs
    east = geom[:, 0].astype(np.float64)
    north = geom[:, 1].astype(np.float64)

    true_az_deg = np.array([15.0, 75.0, 25.0, 110.0, 215.0, 310.0], dtype=np.float64)
    true_baz_rad = np.deg2rad(true_az_deg).astype(np.float32)
    # Deliberately offset IDC by +90 deg to prove zero IDC leakage into DOA estimators.
    idc_az_rad = np.deg2rad((true_az_deg + 90.0) % 360.0).astype(np.float32)

    rng = np.random.default_rng(77)
    wf = np.zeros((n_ev, m, t_len), dtype=np.float32)
    for b, az_deg in enumerate(true_az_deg):
        az = np.deg2rad(az_deg)
        tau = -(0.085 * (np.sin(az) * east + np.cos(az) * north))
        dt = t[None, :] - tau[:, None]
        env = np.exp(-0.5 * ((dt - 1.5) / 0.7) ** 2)
        sig = (
            np.cos(2.0 * np.pi * 2.2 * dt + 0.3)
            + np.cos(2.0 * np.pi * 3.5 * dt + 1.1)
            + np.cos(2.0 * np.pi * 4.7 * dt + 2.0)
        )
        wf[b] = (env * sig + rng.normal(0.0, 0.03, size=dt.shape)).astype(np.float32)

    mask = np.ones((n_ev, m), dtype=bool)
    mask[:, 5] = False
    wf[:, 5, :] = 0.0

    str_dt = h5py.string_dtype(encoding="utf-8")
    with h5py.File(path, "w") as f:
        f.attrs["fs"] = fs
        f.attrs["p_sample_idx"] = p_idx
        f.create_dataset("waveforms", data=wf)
        f.create_dataset("geom_enu_km", data=geom)
        f.create_dataset("true_baz_rad", data=true_baz_rad)
        f.create_dataset("split", data=np.array([0, 0, 1, 1, 1, 1], dtype=np.int8))
        f.create_dataset("station_mask", data=mask)
        f.create_dataset("station_names", data=np.array(names.tolist(), dtype=object), dtype=str_dt)
        f.create_dataset("iphase", data=np.array(["P", "Pn", "P", "Pn", "P", "Pn"], dtype=object), dtype=str_dt)
        f.create_dataset("beam_snr", data=np.array([8.0, 2.0, 9.0, 7.0, 2.5, 1.8], dtype=np.float32))
        f.create_dataset("coherence", data=np.array([0.8, 0.2, 0.9, 0.8, 0.3, 0.2], dtype=np.float32))
        f.create_dataset("clipped", data=np.zeros(n_ev, dtype=bool))
        f.create_dataset("idc_az_rad", data=idc_az_rad)
        f.create_dataset("idc_slow_skm", data=np.full(n_ev, 0.085, dtype=np.float32))
        f.create_dataset("event_id", data=np.arange(1, 1 + n_ev, dtype=np.int64))
        f.create_dataset("origin_id", data=np.arange(10, 10 + n_ev, dtype=np.int64))


def test_runner_end_to_end_zero_idc_leakage_and_csv(tmp_path: Path) -> None:
    """run_classical_eval recovers true_baz_rad with zero IDC leakage and exports metrics CSV."""
    h5_path = tmp_path / "synth_geres.h5"
    out_csv = tmp_path / "metrics.csv"
    _make_plane_wave_h5(h5_path)

    rows = run_classical_eval(
        h5_path=h5_path,
        split="val",
        phases=("P", "Pn"),
        device="cpu",
        batch_size=2,
        out_csv=out_csv,
    )

    true_all = {r["method"]: r for r in rows if r["reference"] == "true" and r["bucket"] == "all"}
    assert set(true_all.keys()) == {"bartlett", "capon", "music", "IDC"}

    for method in ("bartlett", "capon", "music"):
        assert true_all[method]["n"] == 4
        assert float(true_all[method]["med_abs_deg"]) <= 2.0

    # Confirms IDC row reflects the deliberate +90 deg offset (estimators did not leak IDC).
    assert math.isclose(float(true_all["IDC"]["med_abs_deg"]), 90.0, abs_tol=1e-2)

    assert out_csv.is_file()
    with out_csv.open("r", encoding="utf-8") as fh:
        csv_rows = list(csv.DictReader(fh))
    assert len(csv_rows) == len(rows)
    assert any(r["method"] == "music" and r["reference"] == "idc" for r in csv_rows)


def test_runner_tier1_h5_without_idc_omits_idc_rows(tmp_path: Path) -> None:
    """Tier-1 HDF5 without idc_az_rad / idc_slow_skm emits zero IDC or reference='idc' rows."""
    h5_path = tmp_path / "tier1_no_idc.h5"
    _make_plane_wave_h5(h5_path)
    with h5py.File(h5_path, "r+") as f:
        del f["idc_az_rad"]
        del f["idc_slow_skm"]

    rows = run_classical_eval(h5_path=h5_path, split="val", phases=("P", "Pn"), device="cpu")
    assert len(rows) > 0
    assert all(r["reference"] == "true" for r in rows)
    assert all(r["method"] != "IDC" for r in rows)


def test_runner_cli_saves_report_and_still_prints_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    h5_path = tmp_path / "synth_geres.h5"
    out_log = tmp_path / "logs" / "classical_eval.log"
    _make_plane_wave_h5(h5_path)
    monkeypatch.setattr(
        "sys.argv",
        [
            "pipeline.runner",
            "--h5",
            str(h5_path),
            "--split",
            "val",
            "--device",
            "cpu",
            "--out-log",
            str(out_log),
        ],
    )

    runner_main()

    console = capsys.readouterr().out
    log = out_log.read_text(encoding="utf-8")
    assert "Classical DOA Eval" in console
    assert "Classical DOA Eval" in log
    assert "RMSPE" in log
    assert "Saved run log ->" in console
