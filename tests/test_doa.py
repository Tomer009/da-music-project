"""Unit tests for Block 2: doa/ covariance, spectrum, subspace, and peak modules."""
from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
import torch
from scipy.signal import csd
from torch.utils.data import DataLoader

from doa.algorithms.classical import BartlettBeamformer, BroadbandMUSIC, CaponBeamformer
from doa.covariance.welch import welch_covariance, welch_freqs
from doa.peaks.argmax import pick_peak_2d
from doa.spectrum.seismic_2d import (
    bartlett_spectrum,
    build_steering_grid,
    capon_spectrum,
    music_spectrum,
)
from doa.subspace.evd import hermitian_evd
from pipeline.dataset import H5SeismicDataset

# === Block 2.1: doa/covariance/welch.py ===


def test_welch_matches_scipy_csd_oracle() -> None:
    """Cross-check Welch covariance (real & imag) against scipy.signal.csd."""
    fs, nperseg, hop = 40.0, 96, 8
    fmin, fmax = 1.5, 6.0
    rng = np.random.default_rng(42)

    # Mix broadband noise with delayed 3 Hz tones so cross-spectra have strong imaginary parts.
    t = np.arange(160, dtype=np.float64) / fs
    x_np = rng.standard_normal((2, 5, 160)) * 0.5
    for m in range(5):
        x_np[:, m, :] += np.sin(2.0 * np.pi * 3.0 * (t - 0.03 * m))

    x_t = torch.from_numpy(x_np.astype(np.float32))
    cov_t, freqs_t = welch_covariance(x_t, fs=fs, nperseg=nperseg, hop=hop, fmin=fmin, fmax=fmax)
    cov_np = cov_t.numpy()
    freqs_np = freqs_t.numpy()

    assert cov_t.dtype == torch.complex64
    assert freqs_t.dtype == torch.float32
    assert cov_t.shape == (2, len(freqs_np), 5, 5)
    assert float(np.max(np.abs(np.imag(cov_np)))) > 1e-2  # Guard against real-only sign blindness.

    for b in range(2):
        for i in range(5):
            for j in range(5):
                f_sp, p_ij = csd(
                    x_np[b, i],
                    x_np[b, j],
                    fs=fs,
                    window="hann",
                    nperseg=nperseg,
                    noverlap=nperseg - hop,
                    detrend="constant",
                    scaling="density",
                    return_onesided=False,
                )
                inband = (f_sp >= fmin) & (f_sp <= fmax)
                np.testing.assert_allclose(freqs_np, f_sp[inband], atol=1e-6, rtol=1e-6)
                # SciPy defines csd(x_i, x_j) = E[X_i* X_j], whereas R_ij = E[X_i X_j*] = conj(csd(x_i, x_j)).
                expected_ij = np.conj(p_ij[inband] * fs)
                np.testing.assert_allclose(
                    np.real(cov_np[b, :, i, j]), np.real(expected_ij), atol=1e-5, rtol=1e-5
                )
                np.testing.assert_allclose(
                    np.imag(cov_np[b, :, i, j]), np.imag(expected_ij), atol=1e-5, rtol=1e-5
                )


def test_welch_hermitian_and_psd() -> None:
    """Covariance matrices must be exactly Hermitian and positive semidefinite."""
    gen = torch.Generator().manual_seed(7)
    x = torch.randn(3, 8, 160, generator=gen, dtype=torch.float32)
    cov, _ = welch_covariance(x, fs=40.0, nperseg=96, hop=8, fmin=1.5, fmax=6.0)

    assert torch.equal(cov, cov.mH)
    eigvals = torch.linalg.eigvalsh(cov)
    assert float(eigvals.min().item()) >= -1e-6


def test_welch_station_mask_nan_isolation_and_subarray_equivalence() -> None:
    """Dead NaN/Inf stations stay exact 0; active submatrix matches slicing bit-for-bit."""
    gen = torch.Generator().manual_seed(11)
    x = torch.randn(2, 5, 160, generator=gen, dtype=torch.float32)
    mask = torch.tensor(
        [[True, True, False, True, True], [False, True, True, True, False]],
        dtype=torch.bool,
    )
    x_corrupt = x.clone()
    x_corrupt[0, 2, :] = float("nan")
    x_corrupt[1, 0, :20] = float("inf")
    x_corrupt[1, 4, 50:] = float("nan")
    x_corrupt.requires_grad_(True)

    cov, _ = welch_covariance(x_corrupt, fs=40.0, nperseg=96, hop=8, station_mask=mask)
    assert torch.isfinite(cov.real).all()
    assert torch.isfinite(cov.imag).all()

    for b in range(2):
        dead = ~mask[b]
        live = mask[b]
        assert (cov[b, :, dead, :] == 0).all()
        assert (cov[b, :, :, dead] == 0).all()

        cov_live_oracle, _ = welch_covariance(x[b, live, :], fs=40.0, nperseg=96, hop=8)
        cov_sub = cov[b][:, live, :][:, :, live]
        assert torch.equal(cov_sub, cov_live_oracle)

    # Differentiability check: backward pass must not propagate NaN from masked stations.
    loss = (cov.real.square() + cov.imag.square()).sum()
    loss.backward()
    assert x_corrupt.grad is not None
    assert torch.isfinite(x_corrupt.grad).all()
    assert (x_corrupt.grad[~mask] == 0).all()
    assert float(x_corrupt.grad[mask].abs().max().item()) > 0.0


def test_welch_2d_vs_3d_parity_and_freqs() -> None:
    """2D (M, T) matches 3D (1, M, T), dtypes preserve precision, and bin counts match GERES bands."""
    gen = torch.Generator().manual_seed(19)
    x2d = torch.randn(5, 160, generator=gen, dtype=torch.float32)
    mask1d = torch.tensor([True, False, True, True, True], dtype=torch.bool)

    cov2d, freqs2d = welch_covariance(x2d, station_mask=mask1d)
    cov3d, freqs3d = welch_covariance(x2d.unsqueeze(0), station_mask=mask1d.unsqueeze(0))
    assert cov2d.shape == (11, 5, 5)
    assert cov3d.shape == (1, 11, 5, 5)
    assert torch.equal(cov2d, cov3d.squeeze(0))
    assert torch.equal(freqs2d, freqs3d)

    # Exact bin counts for GERES primary (1.5-6.0 Hz) and teleseismic (0.8-3.0 Hz) bands.
    f_primary = welch_freqs(fs=40.0, nperseg=96, fmin=1.5, fmax=6.0)
    f_tele = welch_freqs(fs=40.0, nperseg=96, fmin=0.8, fmax=3.0)
    assert f_primary.shape == (11,)
    assert f_tele.shape == (6,)
    assert torch.equal(f_primary, freqs2d)
    assert float(f_primary.min()) >= 1.5 and float(f_primary.max()) <= 6.0
    assert float(f_tele.min()) >= 0.8 and float(f_tele.max()) <= 3.0

    # float64 input produces complex128 covariance and float64 frequencies.
    cov64, freqs64 = welch_covariance(x2d.double())
    assert cov64.dtype == torch.complex128
    assert freqs64.dtype == torch.float64


def test_welch_validation_errors() -> None:
    """Invalid signal lengths, empty frequency bands, and malformed masks raise ValueError."""
    x = torch.zeros(2, 5, 160, dtype=torch.float32)

    with pytest.raises(ValueError, match="nperseg"):
        welch_covariance(torch.zeros(5, 80), nperseg=96)
    with pytest.raises(ValueError, match="No rfft bins"):
        welch_freqs(fs=40.0, nperseg=96, fmin=1.3, fmax=1.6)
    with pytest.raises(ValueError, match="No rfft bins"):
        welch_covariance(x, fs=40.0, nperseg=96, fmin=1.3, fmax=1.6)
    with pytest.raises(ValueError, match="station_mask shape"):
        welch_covariance(x, station_mask=torch.ones(5, dtype=torch.bool))
    with pytest.raises(ValueError, match="station_mask must be bool"):
        welch_covariance(x, station_mask=torch.ones(2, 5, dtype=torch.int64))
    with pytest.raises(ValueError, match="2D"):
        welch_covariance(torch.zeros(160))
    with pytest.raises(ValueError, match="floating-point"):
        welch_covariance(torch.zeros(5, 160, dtype=torch.int32))
    with pytest.raises(ValueError, match="fs"):
        welch_freqs(fs=0.0)
    with pytest.raises(ValueError, match="hop"):
        welch_covariance(x, hop=0)
    with pytest.raises(ValueError, match="fmin"):
        welch_freqs(fs=40.0, fmin=6.0, fmax=1.5)
    with pytest.raises(ValueError, match="fs/2"):
        welch_freqs(fs=40.0, fmin=1.5, fmax=25.0)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable")
def test_welch_mps_parity() -> None:
    """MPS float32->complex64 forward and backward passes match CPU."""
    gen = torch.Generator().manual_seed(23)
    x_cpu = torch.randn(2, 6, 160, generator=gen, dtype=torch.float32)
    x_cpu[0, 3, :10] = float("nan")
    mask_cpu = torch.ones(2, 6, dtype=torch.bool)
    mask_cpu[0, 3] = False

    cov_cpu, freqs_cpu = welch_covariance(x_cpu, station_mask=mask_cpu)

    mps = torch.device("mps")
    x_mps = x_cpu.to(mps).requires_grad_(True)
    mask_mps = mask_cpu.to(mps)
    cov_mps, freqs_mps = welch_covariance(x_mps, station_mask=mask_mps)

    assert cov_mps.device.type == "mps"
    assert cov_mps.dtype == torch.complex64
    assert freqs_mps.device.type == "mps"
    assert freqs_mps.dtype == torch.float32
    assert torch.equal(cov_mps, cov_mps.mH)
    torch.testing.assert_close(cov_mps.cpu(), cov_cpu, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(freqs_mps.cpu(), freqs_cpu, atol=0.0, rtol=0.0)

    loss = (cov_mps.real.square() + cov_mps.imag.square()).sum()
    loss.backward()
    assert x_mps.grad is not None
    assert torch.isfinite(x_mps.grad).all()
    assert (x_mps.grad[~mask_mps] == 0).all()


# === Block 2.2: doa/subspace/evd.py ===


def test_evd_rank_deficient_masked_active_subarray_parity() -> None:
    """Rank-deficient masked EVD matches active-subarray eigh projector & eigenvalues."""
    gen = torch.Generator().manual_seed(31)
    b_size, n_freq, m, n_seg = 2, 3, 11, 4
    # N_seg = 4 < M_act = 8 (and 9) -> genuinely rank-deficient active covariance.
    x_re = torch.randn(b_size, n_freq, m, n_seg, generator=gen, dtype=torch.float32)
    x_im = torch.randn(b_size, n_freq, m, n_seg, generator=gen, dtype=torch.float32)
    x_c = torch.complex(x_re, x_im)
    cov = torch.matmul(x_c, x_c.mH) / float(n_seg)

    mask = torch.ones(b_size, m, dtype=torch.bool)
    mask[0, [1, 5, 9]] = False  # n_dead = 3, M_act = 8
    mask[1, [0, 7]] = False  # n_dead = 2, M_act = 9

    # Poison dead rows/cols with NaN to ensure torch.where isolates them cleanly.
    cov_corrupt = cov.clone()
    nan_c = torch.complex(torch.tensor(float("nan")), torch.tensor(float("nan")))
    for b in range(b_size):
        dead = ~mask[b]
        cov_corrupt[b, :, dead, :] = nan_c
        cov_corrupt[b, :, :, dead] = nan_c

    for n_sources in (1, 2):
        e_n, eigvals = hermitian_evd(cov_corrupt, n_sources=n_sources, station_mask=mask)
        assert e_n.shape == (b_size, n_freq, m, m - n_sources)
        assert eigvals.shape == (b_size, n_freq, m)
        assert e_n.dtype == torch.complex64
        assert eigvals.dtype == torch.float32

        proj = torch.matmul(e_n, e_n.mH)
        for b in range(b_size):
            live = mask[b]
            dead = ~live
            n_dead = int(dead.sum().item())
            assert (e_n[b, :, dead, :] == 0).all()
            assert (eigvals[b, :, :n_dead] == 0.0).all()

            for f in range(n_freq):
                r_act = cov[b, f][live][:, live]
                r_act = 0.5 * (r_act + r_act.mH)
                w_ref, v_ref = torch.linalg.eigh(r_act)
                e_n_ref = v_ref[:, : int(live.sum().item()) - n_sources]
                proj_ref = e_n_ref @ e_n_ref.mH

                proj_act = proj[b, f][live][:, live]
                torch.testing.assert_close(proj_act, proj_ref, atol=1e-5, rtol=1e-5)
                torch.testing.assert_close(eigvals[b, f, n_dead:], w_ref, atol=1e-5, rtol=1e-5)

    # Also verify (M,) broadcast mask on 3D (F, M, M) and exact (B, F, M) mask on 4D.
    e_n_3d, w_3d = hermitian_evd(cov_corrupt[0], n_sources=1, station_mask=mask[0])
    e_n_4d, w_4d = hermitian_evd(cov_corrupt, n_sources=1, station_mask=mask.unsqueeze(1).expand(b_size, n_freq, m))
    torch.testing.assert_close(e_n_3d @ e_n_3d.mH, e_n_4d[0] @ e_n_4d[0].mH, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(w_3d, w_4d[0], atol=1e-6, rtol=1e-6)


def test_evd_validation_errors() -> None:
    """Malformed shapes, dtypes, source counts, and insufficient active sensors raise ValueError."""
    eye = torch.eye(5, dtype=torch.complex64)
    batched = eye.expand(2, 3, 5, 5).clone()

    with pytest.raises(ValueError, match="n_sources"):
        hermitian_evd(eye, n_sources=0)
    with pytest.raises(ValueError, match="n_sources"):
        hermitian_evd(eye, n_sources=5)
    with pytest.raises(ValueError, match="active stations"):
        mask_few = torch.tensor([True, True, False, False, False], dtype=torch.bool)
        hermitian_evd(eye, n_sources=2, station_mask=mask_few)
    with pytest.raises(ValueError, match="ndim >= 2"):
        hermitian_evd(torch.zeros(5, dtype=torch.complex64))
    with pytest.raises(ValueError, match="M, M"):
        hermitian_evd(torch.zeros(4, 5, dtype=torch.complex64))
    with pytest.raises(ValueError, match="complex"):
        hermitian_evd(torch.eye(5, dtype=torch.float32))
    with pytest.raises(ValueError, match="bool"):
        hermitian_evd(eye, station_mask=torch.ones(5, dtype=torch.int64))
    with pytest.raises(ValueError, match="incompatible"):
        hermitian_evd(batched, station_mask=torch.ones(3, 5, dtype=torch.bool))


def test_evd_block3_autograd_with_multiple_dead_stations() -> None:
    """Distinct negative dead shifts keep eigh.backward() finite for n_dead >= 2."""
    gen = torch.Generator().manual_seed(43)
    # Full-rank active covariance (distinct active eigenvalues) with n_dead = 2.
    a = torch.complex(
        torch.randn(2, 3, 8, 16, generator=gen, dtype=torch.float32),
        torch.randn(2, 3, 8, 16, generator=gen, dtype=torch.float32),
    )
    cov = (torch.matmul(a, a.mH) / 16.0).detach().requires_grad_(True)
    mask = torch.ones(2, 8, dtype=torch.bool)
    mask[0, [2, 6]] = False
    mask[1, [0, 3]] = False

    e_n, _ = hermitian_evd(cov, n_sources=1, station_mask=mask)
    loss = (e_n @ e_n.mH).real.square().sum()
    loss.backward()

    assert cov.grad is not None
    assert torch.isfinite(cov.grad.real).all()
    assert torch.isfinite(cov.grad.imag).all()
    pair_mask = (mask[:, None, :, None] & mask[:, None, None, :]).expand_as(cov)
    assert (cov.grad[~pair_mask] == 0).all()
    assert float(cov.grad[pair_mask].abs().max().item()) > 0.0


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable")
def test_evd_mps_parity() -> None:
    """MPS complex64 EVD noise projector and eigenvalues match CPU with station_mask."""
    gen = torch.Generator().manual_seed(53)
    a = torch.complex(
        torch.randn(2, 5, 10, 6, generator=gen, dtype=torch.float32),
        torch.randn(2, 5, 10, 6, generator=gen, dtype=torch.float32),
    )
    cov_cpu = torch.matmul(a, a.mH) / 6.0
    mask_cpu = torch.ones(2, 10, dtype=torch.bool)
    mask_cpu[0, [1, 8]] = False
    mask_cpu[1, [4]] = False

    e_n_cpu, w_cpu = hermitian_evd(cov_cpu, n_sources=1, station_mask=mask_cpu)

    mps = torch.device("mps")
    e_n_mps, w_mps = hermitian_evd(cov_cpu.to(mps), n_sources=1, station_mask=mask_cpu.to(mps))

    assert e_n_mps.device.type == "mps"
    assert e_n_mps.dtype == torch.complex64
    assert w_mps.device.type == "mps"
    assert w_mps.dtype == torch.float32
    torch.testing.assert_close((e_n_mps @ e_n_mps.mH).cpu(), e_n_cpu @ e_n_cpu.mH, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(w_mps.cpu(), w_cpu, atol=1e-5, rtol=1e-5)


# === Block 2.3: doa/spectrum/seismic_2d.py ===


def _load_geres_geom_tensor() -> torch.Tensor:
    """Load the 25-station GERES ENU geometry (km) from data_prep/geres_geometry.csv."""
    csv_path = Path(__file__).resolve().parents[1] / "data_prep" / "geres_geometry.csv"
    coords = np.loadtxt(csv_path, delimiter=",", skiprows=1, usecols=(1, 2, 3), dtype=np.float32)
    return torch.from_numpy(coords)


def _peak_az_slow(spec_2d: torch.Tensor, az_rad: torch.Tensor, slow_skm: torch.Tensor) -> tuple[float, float]:
    """Return ``(az_deg, slow_skm)`` at the global maximum of a 2D spectrum."""
    flat_idx = int(torch.argmax(spec_2d).item())
    n_u = int(slow_skm.numel())
    i_az, i_u = divmod(flat_idx, n_u)
    return float(torch.rad2deg(az_rad[i_az]).item()), float(slow_skm[i_u].item())


def test_spectrum_literal_time_domain_plane_wave_oracle() -> None:
    """All 2D estimators recover exact back-azimuth & slowness from literal delayed waveforms."""
    geom = _load_geres_geom_tensor()  # (25, 3) km
    assert geom.shape == (25, 3)

    fs, n_samp = 40.0, 160
    t = np.arange(n_samp, dtype=np.float64) / fs
    east = geom[:, 0].numpy().astype(np.float64)
    north = geom[:, 1].numpy().astype(np.float64)

    true_az_degs = [0.0, 42.0, 137.0, 225.0, 318.0]
    true_u = 0.085
    rng = np.random.default_rng(101)

    # Synthesize literal time-domain delayed broadband waveforms x_m(t) = s(t - tau_m), NO steering vectors.
    tone_freqs = (2.1, 3.0, 4.1, 5.2)
    tone_phases = (0.3, 1.1, 2.4, 0.8)
    waveforms = np.zeros((len(true_az_degs), 25, n_samp), dtype=np.float32)
    for b, az_deg in enumerate(true_az_degs):
        az = np.deg2rad(az_deg)
        tau = -(true_u * (np.sin(az) * east + np.cos(az) * north))  # (25,) s
        dt = t[None, :] - tau[:, None]  # (25, T)
        env = np.exp(-0.5 * ((dt - 2.0) / 0.85) ** 2)
        sig = np.zeros_like(dt)
        for fk, ph in zip(tone_freqs, tone_phases, strict=True):
            sig += np.cos(2.0 * np.pi * fk * dt + ph)
        waveforms[b] = (env * sig + rng.normal(0.0, 0.05, size=dt.shape)).astype(np.float32)

    cov, freqs = welch_covariance(torch.from_numpy(waveforms), fs=fs, nperseg=96, hop=8, fmin=1.5, fmax=6.0)
    grid = build_steering_grid(geom, freqs)
    assert grid.steering.shape == (11, 360 * 25, 25)

    e_n, _ = hermitian_evd(cov, n_sources=1)
    spectra = {
        "music_arith": music_spectrum(e_n, grid, mode="arithmetic"),
        "music_harm": music_spectrum(e_n, grid, mode="harmonic"),
        "bartlett": bartlett_spectrum(cov, grid),
        "capon": capon_spectrum(cov, grid, diag_load=1e-2),
    }

    for name, spec in spectra.items():
        assert spec.shape == (len(true_az_degs), 360, 25)
        for b, true_az in enumerate(true_az_degs):
            est_az, est_u = _peak_az_slow(spec[b], grid.az_rad, grid.slow_skm)
            az_err = abs(((est_az - true_az + 180.0) % 360.0) - 180.0)
            u_err = abs(est_u - true_u)
            assert az_err <= 1.0, f"{name} b={b}: est_az={est_az}, true={true_az}"
            assert u_err <= 0.005 + 1e-6, f"{name} b={b}: est_u={est_u}, true={true_u}"


def test_spectrum_heterogeneous_mask_active_subarray_parity() -> None:
    """Masked 2D MUSIC, Bartlett, and Capon spectra match sliced active-subarray runs."""
    gen = torch.Generator().manual_seed(71)
    b_size, n_freq, m, n_seg = 3, 4, 10, 6
    geom = torch.randn(m, 3, generator=gen, dtype=torch.float32) * 0.8
    freqs = torch.tensor([1.7, 2.5, 3.8, 5.0], dtype=torch.float32)
    az = torch.deg2rad(torch.arange(0, 360, 15, dtype=torch.float32))
    slow = torch.linspace(0.03, 0.12, 7, dtype=torch.float32)
    grid = build_steering_grid(geom, freqs, az_rad=az, slow_skm=slow)

    x_c = torch.complex(
        torch.randn(b_size, n_freq, m, n_seg, generator=gen, dtype=torch.float32),
        torch.randn(b_size, n_freq, m, n_seg, generator=gen, dtype=torch.float32),
    )
    cov = torch.matmul(x_c, x_c.mH) / float(n_seg)
    mask = torch.ones(b_size, m, dtype=torch.bool)
    mask[0, [1, 4, 8]] = False
    mask[1, [0, 9]] = False
    mask[2, [3]] = False

    e_n, _ = hermitian_evd(cov, n_sources=1, station_mask=mask)
    spec_ma = music_spectrum(e_n, grid, mode="arithmetic", station_mask=mask)
    spec_mh = music_spectrum(e_n, grid, mode="harmonic", station_mask=mask)
    spec_ba = bartlett_spectrum(cov, grid, station_mask=mask)
    spec_ca = capon_spectrum(cov, grid, station_mask=mask, diag_load=1e-2)

    for b in range(b_size):
        live = mask[b]
        sub_grid = build_steering_grid(geom[live], freqs, az_rad=az, slow_skm=slow)
        cov_act = cov[b][:, live, :][:, :, live]
        e_n_act, _ = hermitian_evd(cov_act, n_sources=1)

        torch.testing.assert_close(
            spec_ma[b], music_spectrum(e_n_act, sub_grid, mode="arithmetic"), atol=1e-4, rtol=1e-4
        )
        torch.testing.assert_close(
            spec_mh[b], music_spectrum(e_n_act, sub_grid, mode="harmonic"), atol=1e-4, rtol=1e-4
        )
        torch.testing.assert_close(spec_ba[b], bartlett_spectrum(cov_act, sub_grid), atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(
            spec_ca[b], capon_spectrum(cov_act, sub_grid, diag_load=1e-2), atol=1e-4, rtol=1e-4
        )


def test_spectrum_zero_signal_scale_invariance_and_block3_autograd() -> None:
    """Capon handles all-zero inputs & 1e4 scaling cleanly; MUSIC backprops through EVD."""
    gen = torch.Generator().manual_seed(83)
    m, n_freq = 8, 5
    geom = torch.randn(m, 2, generator=gen, dtype=torch.float32) * 0.7
    freqs = torch.linspace(1.5, 5.5, n_freq, dtype=torch.float32)
    az = torch.deg2rad(torch.arange(0, 360, 10, dtype=torch.float32))
    slow = torch.linspace(0.02, 0.14, 9, dtype=torch.float32)
    grid = build_steering_grid(geom, freqs, az_rad=az, slow_skm=slow)

    a = torch.complex(
        torch.randn(2, n_freq, m, 14, generator=gen, dtype=torch.float32),
        torch.randn(2, n_freq, m, 14, generator=gen, dtype=torch.float32),
    )
    cov = torch.matmul(a, a.mH) / 14.0
    cov_with_zero = cov.clone()
    cov_with_zero[1] = 0.0

    # Zero-signal Capon must stay completely finite.
    cap_zero = capon_spectrum(cov_with_zero, grid, diag_load=1e-2)
    assert torch.isfinite(cap_zero).all()

    # Scaling x by 1e4 (cov by 1e8) must preserve exact Capon peak index.
    cap_base = capon_spectrum(cov[0], grid, diag_load=1e-2)
    cap_scaled = capon_spectrum(cov[0] * 1e8, grid, diag_load=1e-2)
    assert int(torch.argmax(cap_base).item()) == int(torch.argmax(cap_scaled).item())

    # Block-3 autograd: MUSIC spectrum backpropagates finite gradients through hermitian_evd.
    mask = torch.ones(2, m, dtype=torch.bool)
    mask[0, [1, 5]] = False
    cov_grad = cov.detach().clone().requires_grad_(True)
    e_n, _ = hermitian_evd(cov_grad, n_sources=1, station_mask=mask)
    spec_m = music_spectrum(e_n, grid, mode="harmonic", station_mask=mask)
    spec_m.sum().backward()
    assert cov_grad.grad is not None
    assert torch.isfinite(cov_grad.grad.real).all()
    assert torch.isfinite(cov_grad.grad.imag).all()
    assert float(cov_grad.grad.abs().max().item()) > 0.0

    # Validation checks on bad inputs.
    with pytest.raises(ValueError, match="mode"):
        music_spectrum(e_n.detach(), grid, mode=cast(Any, "geometric"))
    with pytest.raises(ValueError, match="diag_load"):
        capon_spectrum(cov, grid, diag_load=0.0)
    with pytest.raises(ValueError, match="geom_enu_km"):
        build_steering_grid(torch.zeros(4, 4), freqs)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable")
def test_spectrum_mps_parity() -> None:
    """MPS complex64 Bartlett, Capon (CPU-inv fallback), and MUSIC match CPU."""
    gen = torch.Generator().manual_seed(97)
    b_size, n_freq, m = 2, 5, 10
    geom = torch.randn(m, 3, generator=gen, dtype=torch.float32) * 0.6
    freqs = torch.linspace(1.5, 5.5, n_freq, dtype=torch.float32)
    az = torch.deg2rad(torch.arange(0, 360, 12, dtype=torch.float32))
    slow = torch.linspace(0.02, 0.14, 7, dtype=torch.float32)
    grid_cpu = build_steering_grid(geom, freqs, az_rad=az, slow_skm=slow)

    a = torch.complex(
        torch.randn(b_size, n_freq, m, 8, generator=gen, dtype=torch.float32),
        torch.randn(b_size, n_freq, m, 8, generator=gen, dtype=torch.float32),
    )
    cov_cpu = torch.matmul(a, a.mH) / 8.0
    mask_cpu = torch.ones(b_size, m, dtype=torch.bool)
    mask_cpu[0, [2, 7]] = False

    e_n_cpu, _ = hermitian_evd(cov_cpu, n_sources=1, station_mask=mask_cpu)
    ba_cpu = bartlett_spectrum(cov_cpu, grid_cpu, station_mask=mask_cpu)
    ca_cpu = capon_spectrum(cov_cpu, grid_cpu, station_mask=mask_cpu, diag_load=1e-2)
    ma_cpu = music_spectrum(e_n_cpu, grid_cpu, mode="arithmetic", station_mask=mask_cpu)
    mh_cpu = music_spectrum(e_n_cpu, grid_cpu, mode="harmonic", station_mask=mask_cpu)

    mps = torch.device("mps")
    grid_mps = grid_cpu.to(mps)
    cov_mps = cov_cpu.to(mps)
    mask_mps = mask_cpu.to(mps)
    e_n_mps, _ = hermitian_evd(cov_mps, n_sources=1, station_mask=mask_mps)

    ba_mps = bartlett_spectrum(cov_mps, grid_mps, station_mask=mask_mps)
    ca_mps = capon_spectrum(cov_mps, grid_mps, station_mask=mask_mps, diag_load=1e-2)
    ma_mps = music_spectrum(e_n_mps, grid_mps, mode="arithmetic", station_mask=mask_mps)
    mh_mps = music_spectrum(e_n_mps, grid_mps, mode="harmonic", station_mask=mask_mps)

    for t in (ba_mps, ca_mps, ma_mps, mh_mps):
        assert t.device.type == "mps"
        assert t.dtype == torch.float32

    torch.testing.assert_close(ba_mps.cpu(), ba_cpu, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(ca_mps.cpu(), ca_cpu, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(ma_mps.cpu(), ma_cpu, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(mh_mps.cpu(), mh_cpu, atol=1e-4, rtol=1e-4)


# === Block 2.4: doa/peaks/argmax.py ===


def test_pick_peak_2d_boundaries_and_shapes() -> None:
    """Global argmax recovers exact interior and boundary (az, slow) peaks for 2D and 3D inputs."""
    geom = torch.zeros(4, 2, dtype=torch.float32)
    freqs = torch.tensor([2.0], dtype=torch.float32)
    grid = build_steering_grid(geom, freqs)  # default 360 x 25
    n_az, n_u = grid.az_rad.numel(), grid.slow_skm.numel()

    # Boundaries + interior: (0°, u_min), (359°, u_max), (180°, u_mid), (0°, u_max)
    targets = [(0, 0), (n_az - 1, n_u - 1), (180, n_u // 2), (0, n_u - 1)]
    spec_3d = torch.full((len(targets), n_az, n_u), -1.0, dtype=torch.float32)
    for b, (i_az, i_u) in enumerate(targets):
        spec_3d[b, i_az, i_u] = 42.0

    az_b, u_b = pick_peak_2d(spec_3d, grid)
    assert az_b.shape == (len(targets),)
    assert u_b.shape == (len(targets),)
    for b, (i_az, i_u) in enumerate(targets):
        assert torch.equal(az_b[b], grid.az_rad[i_az])
        assert torch.equal(u_b[b], grid.slow_skm[i_u])

    # 2D input returns scalar () tensors matching batch element 1 (359°, u_max).
    az_0, u_0 = pick_peak_2d(spec_3d[1], grid)
    assert az_0.shape == ()
    assert u_0.shape == ()
    assert torch.equal(az_0, grid.az_rad[n_az - 1])
    assert torch.equal(u_0, grid.slow_skm[n_u - 1])


def test_pick_peak_2d_validation_errors() -> None:
    """Invalid ndim, non-real dtype, and grid shape mismatch raise ValueError."""
    grid = build_steering_grid(torch.zeros(4, 2), torch.tensor([2.0]))

    with pytest.raises(ValueError, match="2D"):
        pick_peak_2d(torch.zeros(360 * 25), grid)
    with pytest.raises(ValueError, match="2D"):
        pick_peak_2d(torch.zeros(1, 2, 360, 25), grid)
    with pytest.raises(ValueError, match="floating-point"):
        pick_peak_2d(torch.zeros(360, 25, dtype=torch.complex64), grid)
    with pytest.raises(ValueError, match="floating-point"):
        pick_peak_2d(torch.zeros(360, 25, dtype=torch.int64), grid)
    with pytest.raises(ValueError, match="does not match grid"):
        pick_peak_2d(torch.zeros(2, 180, 25), grid)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable")
def test_pick_peak_2d_mps_parity() -> None:
    """MPS 2D and 3D peak picking matches CPU exactly."""
    gen = torch.Generator().manual_seed(113)
    grid_cpu = build_steering_grid(torch.zeros(4, 2), torch.tensor([2.0]))
    spec_cpu = torch.randn(3, 360, 25, generator=gen, dtype=torch.float32)

    az_cpu, u_cpu = pick_peak_2d(spec_cpu, grid_cpu)
    az_cpu_2d, u_cpu_2d = pick_peak_2d(spec_cpu[0], grid_cpu)

    mps = torch.device("mps")
    grid_mps = grid_cpu.to(mps)
    spec_mps = spec_cpu.to(mps)
    az_mps, u_mps = pick_peak_2d(spec_mps, grid_mps)
    az_mps_2d, u_mps_2d = pick_peak_2d(spec_mps[0], grid_mps)

    assert az_mps.device.type == "mps" and u_mps.device.type == "mps"
    assert az_mps_2d.shape == () and u_mps_2d.shape == ()
    assert torch.equal(az_mps.cpu(), az_cpu)
    assert torch.equal(u_mps.cpu(), u_cpu)
    assert torch.equal(az_mps_2d.cpu(), az_cpu_2d)
    assert torch.equal(u_mps_2d.cpu(), u_cpu_2d)


# === Block 2.5: doa/algorithms/classical.py ===


def _make_geres_plane_waves(
    geom: torch.Tensor,
    az_degs: list[float],
    slow_skm: float = 0.085,
    fs: float = 40.0,
    n_samp: int = 160,
    seed: int = 202,
) -> torch.Tensor:
    """Synthesize literal time-domain delayed broadband waveforms ``x_m(t) = s(t - tau_m)``."""
    t = np.arange(n_samp, dtype=np.float64) / fs
    east = geom[:, 0].numpy().astype(np.float64)
    north = geom[:, 1].numpy().astype(np.float64)
    rng = np.random.default_rng(seed)
    waveforms = np.zeros((len(az_degs), geom.shape[0], n_samp), dtype=np.float32)
    for b, az_deg in enumerate(az_degs):
        az = np.deg2rad(az_deg)
        tau = -(slow_skm * (np.sin(az) * east + np.cos(az) * north))
        dt = t[None, :] - tau[:, None]
        env = np.exp(-0.5 * ((dt - 2.0) / 0.85) ** 2)
        sig = (
            np.cos(2.0 * np.pi * 2.2 * dt + 0.2)
            + np.cos(2.0 * np.pi * 3.4 * dt + 1.0)
            + np.cos(2.0 * np.pi * 4.8 * dt + 2.1)
        )
        waveforms[b] = (env * sig + rng.normal(0.0, 0.05, size=dt.shape)).astype(np.float32)
    return torch.from_numpy(waveforms)


def test_classical_modules_unified_forward_2d_3d_and_masked_parity() -> None:
    """All 3 classical nn.Modules share (x, mask) -> (az, slow) contract & active-subarray parity."""
    geom = _load_geres_geom_tensor()
    true_azs = [35.0, 160.0, 290.0]
    x = _make_geres_plane_waves(geom, true_azs, slow_skm=0.085)

    mask = torch.ones(len(true_azs), 25, dtype=torch.bool)
    mask[0, [3, 12, 22]] = False
    mask[1, [0, 19]] = False
    mask[2, [7]] = False

    x_corrupt = x.clone()
    x_corrupt[0, 3, :30] = float("nan")
    x_corrupt[1, 19, 40:80] = float("inf")
    x_corrupt[2, 7, :] = float("nan")

    # Accepts NumPy geom array as well as torch.Tensor.
    models = {
        "bartlett": BartlettBeamformer(geom.numpy()),
        "capon": CaponBeamformer(geom, diag_load=1e-2),
        "music": BroadbandMUSIC(geom, n_sources=1, mode="harmonic"),
    }

    for name, model in models.items():
        # Batched 3D forward with NaN-corrupted dead channels.
        az_b, u_b = model(x_corrupt, mask)
        assert az_b.shape == (len(true_azs),) and u_b.shape == (len(true_azs),)

        # Single 2D forward matches batch element 0 bit-for-bit.
        az_0, u_0 = model(x_corrupt[0], mask[0])
        assert az_0.shape == () and u_0.shape == ()
        assert torch.equal(az_0, az_b[0]) and torch.equal(u_0, u_b[0])

        spec_full = model.compute_spectrum(x_corrupt, mask)
        for b, true_az in enumerate(true_azs):
            est_deg = float(torch.rad2deg(az_b[b]).item())
            az_err = abs(((est_deg - true_az + 180.0) % 360.0) - 180.0)
            assert az_err <= 1.0, f"{name} b={b}: est={est_deg}, true={true_az}"
            assert abs(float(u_b[b].item()) - 0.085) <= 0.005 + 1e-6

            # Active-subarray spectrum equivalence.
            live = mask[b]
            sub_geom = geom[live]
            sub_model: BartlettBeamformer | CaponBeamformer | BroadbandMUSIC
            if name == "bartlett":
                sub_model = BartlettBeamformer(sub_geom)
            elif name == "capon":
                sub_model = CaponBeamformer(sub_geom, diag_load=1e-2)
            else:
                sub_model = BroadbandMUSIC(sub_geom, n_sources=1, mode="harmonic")
            torch.testing.assert_close(
                spec_full[b], sub_model.compute_spectrum(x[b, live]), atol=1e-4, rtol=1e-4
            )

    # Validation checks on constructor parameters.
    with pytest.raises(ValueError, match="diag_load"):
        CaponBeamformer(geom, diag_load=0.0)
    with pytest.raises(ValueError, match="n_sources"):
        BroadbandMUSIC(geom, n_sources=25)
    with pytest.raises(ValueError, match="hop"):
        BartlettBeamformer(geom, hop=0)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable")
def test_classical_modules_mps_parity() -> None:
    """Moving all 3 classical nn.Modules via .to('mps') matches CPU predictions."""
    geom = _load_geres_geom_tensor()
    x_cpu = _make_geres_plane_waves(geom, [55.0, 240.0], slow_skm=0.085, seed=303)
    mask_cpu = torch.ones(2, 25, dtype=torch.bool)
    mask_cpu[0, [4, 15]] = False

    mps = torch.device("mps")
    x_mps = x_cpu.to(mps)
    mask_mps = mask_cpu.to(mps)

    for model in (
        BartlettBeamformer(geom),
        CaponBeamformer(geom, diag_load=1e-2),
        BroadbandMUSIC(geom, n_sources=1, mode="arithmetic"),
    ):
        az_cpu, u_cpu = model(x_cpu, mask_cpu)
        spec_cpu = model.compute_spectrum(x_cpu, mask_cpu)

        model_mps = model.to(mps)
        az_mps, u_mps = model_mps(x_mps, mask_mps)
        spec_mps = model_mps.compute_spectrum(x_mps, mask_mps)

        assert az_mps.device.type == "mps" and u_mps.device.type == "mps"
        torch.testing.assert_close(spec_mps.cpu(), spec_cpu, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(az_mps.cpu(), az_cpu, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(u_mps.cpu(), u_cpu, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(
    not Path("data/geres/geres_pilot_200.h5").is_file(),
    reason="Pilot H5 not present",
)
def test_classical_modules_real_geres_pilot_smoke() -> None:
    """Real GERES pilot clean P/Pn events achieve <= 15 deg median circular BAZ error."""
    ds = H5SeismicDataset(
        "data/geres/geres_pilot_200.h5",
        split="all",
        phases=("P", "Pn"),
        bucket="clean",
        include_noise=False,
    )
    assert len(ds) > 0
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)

    models = {
        "bartlett": BartlettBeamformer(ds.geom_enu_km, fs=ds.fs),
        "capon": CaponBeamformer(ds.geom_enu_km, fs=ds.fs, diag_load=1e-2),
        "music": BroadbandMUSIC(ds.geom_enu_km, fs=ds.fs, n_sources=1, mode="arithmetic"),
    }

    for name, model in models.items():
        errs_deg: list[torch.Tensor] = []
        with torch.no_grad():
            for batch in loader:
                az_hat, _ = model(batch["x"], batch["station_mask"])
                diff = torch.atan2(
                    torch.sin(az_hat - batch["true_baz_rad"]),
                    torch.cos(az_hat - batch["true_baz_rad"]),
                )
                errs_deg.append(torch.rad2deg(diff.abs()))
        all_errs = torch.cat(errs_deg)
        med_err = float(torch.median(all_errs).item())
        assert med_err <= 15.0, f"{name} median BAZ error {med_err:.2f} deg > 15.0 deg"


def test_regressions_float64_input_bool_nsources_and_int32_scale_evd() -> None:
    """Regressions: float64 waveforms, bool n_sources, non-finite fs, and int32-scale EVD."""
    geom = _load_geres_geom_tensor()
    x_f32 = _make_geres_plane_waves(geom, [42.0, 215.0], slow_skm=0.085, seed=404)
    mask = torch.ones(2, 25, dtype=torch.bool)
    mask[0, [2, 11]] = False

    # 1. float64 waveform input works cleanly on all 3 classical float32 nn.Modules.
    x_f64 = x_f32.double()
    for model in (
        BartlettBeamformer(geom),
        CaponBeamformer(geom, diag_load=1e-2),
        BroadbandMUSIC(geom, n_sources=1),
    ):
        az32, u32 = model(x_f32, mask)
        az64, u64 = model(x_f64, mask)
        assert torch.equal(az64, az32) and torch.equal(u64, u32)

    # 2. bool n_sources and non-finite Welch band params are rejected.
    with pytest.raises(ValueError, match="n_sources"):
        BroadbandMUSIC(geom, n_sources=True)
    with pytest.raises(ValueError, match="n_sources"):
        hermitian_evd(torch.eye(4, dtype=torch.complex64), n_sources=True)
    with pytest.raises(ValueError, match="finite"):
        welch_freqs(fs=float("nan"))
    with pytest.raises(ValueError, match="finite"):
        welch_freqs(fs=40.0, fmin=1.5, fmax=float("inf"))

    # 3. int32-scale (2e9) waveform -> welch_covariance -> masked hermitian_evd stays finite.
    x_huge = x_f32 * 2e9
    cov_huge, _ = welch_covariance(x_huge, fs=40.0, nperseg=96, hop=8, station_mask=mask)
    e_n, eigvals = hermitian_evd(cov_huge, n_sources=1, station_mask=mask)
    assert torch.isfinite(e_n.real).all() and torch.isfinite(e_n.imag).all()
    assert torch.isfinite(eigvals).all()
    assert (e_n[0, :, [2, 11], :] == 0).all()


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable")
def test_regression_cpu_station_mask_with_mps_tensors() -> None:
    """Passing a CPU station_mask alongside MPS waveforms/covariances works across all doa blocks."""
    geom = _load_geres_geom_tensor()
    x_cpu = _make_geres_plane_waves(geom, [60.0, 200.0], slow_skm=0.085, seed=505)
    mask_cpu = torch.ones(2, 25, dtype=torch.bool)
    mask_cpu[0, [5, 14]] = False

    mps = torch.device("mps")
    x_mps = x_cpu.to(mps)

    cov_mps, freqs_mps = welch_covariance(x_mps, station_mask=mask_cpu)
    e_n_mps, _ = hermitian_evd(cov_mps, n_sources=1, station_mask=mask_cpu)
    grid_mps = build_steering_grid(geom.to(mps), freqs_mps)

    spec_m = music_spectrum(e_n_mps, grid_mps, station_mask=mask_cpu)
    spec_b = bartlett_spectrum(cov_mps, grid_mps, station_mask=mask_cpu)
    spec_c = capon_spectrum(cov_mps, grid_mps, station_mask=mask_cpu)
    for t in (spec_m, spec_b, spec_c):
        assert t.device.type == "mps" and torch.isfinite(t).all()

    model_mps = BroadbandMUSIC(geom, device=mps)
    az_mps, u_mps = model_mps(x_mps, mask_cpu)
    assert az_mps.device.type == "mps" and u_mps.device.type == "mps"
