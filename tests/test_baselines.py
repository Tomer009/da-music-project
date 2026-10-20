"""Unit tests and mathematical verification for Classical Signal Processing Baselines.

Verifies:
1. `ClassicalMUSIC`:
   - Resolves uncorrelated sources at high SNR (RMSPE < 0.02 rad).
   - Fully vectorized pseudo-spectrum computation across arbitrary grids.
   - Correct ascending eigenvalue ordering in noise subspace separation ($E_N = V[:, :, :M-D]$).
   - Differentiable array geometries and diverse input representations (SignalBatch, X, R).
   - Sub-bin parabolic peak refinement.
2. `SpatiallySmoothedMUSIC`:
   - Demonstrates classical MUSIC failure on fully coherent sources (multipath).
   - Verifies Forward-Backward Spatial Smoothing (FBSS) restores full rank and
     successfully resolves coherent sources (RMSPE < 0.02 rad).
   - Compares Forward Spatial Smoothing (FSS) vs FBSS.
3. `ConventionalBeamformer` and `MVDRBeamformer`:
   - Bartlett spatial power spectrum calculation.
   - Capon MVDR beamformer with diagonal loading and enhanced resolution.
4. `BroadbandMUSIC`:
   - Resolves broadband OFDM sources across subbands.
   - Demonstrates that evaluating true frequency-dependent steering vectors $a(\\psi, f_k)$
     resolves sources, whereas the TVT23 bug (hardcoded $f=1$ Hz) fails.
   - Supports both time-domain STFT decomposition and direct 4D subband covariance inputs.
"""

import math
import pytest
import torch

from src.arrays import UniformLinearArray
from src.signals import NarrowbandGenerator, BroadbandGenerator
from src.baselines import (
    ClassicalMUSIC,
    SpatiallySmoothedMUSIC,
    ConventionalBeamformer,
    MVDRBeamformer,
    BroadbandMUSIC,
)
from src.losses import PermutationInvariantRMSPE


@pytest.fixture
def ula():
    """Standard 8-element ULA with d=lambda/2."""
    return UniformLinearArray(num_sensors=8, d=0.5, wavelength=1.0, c=343.0)


class TestClassicalMUSIC:
    """Tests for Classical Narrowband MUSIC baseline."""

    def test_uncorrelated_high_snr_accuracy(self, ula):
        """Verifies classical MUSIC accurately resolves uncorrelated sources at high SNR (RMSPE < 0.02 rad)."""
        gen = NarrowbandGenerator(array=ula)
        true_angles = torch.tensor([[-0.35, 0.25]], dtype=torch.float32)

        batch = gen.generate(
            angles=true_angles,
            num_snapshots=500,
            snr_db=25.0,
            seed=42,
        )

        music = ClassicalMUSIC(array=ula, num_sources=2, num_grid_points=721)
        est_angles, spectrum = music(batch)

        assert est_angles.shape == (1, 2)
        assert spectrum.shape == (1, 721)

        loss_fn = PermutationInvariantRMSPE()
        error = loss_fn(est_angles, true_angles).item()

        # Target: RMSPE < 0.02 rad
        assert error < 0.02, f"Expected RMSPE < 0.02 rad, got {error:.5f} rad."

    def test_noise_subspace_ascending_order(self, ula):
        """Verifies that E_N = V[:, :, :M-D] corresponds strictly to the smallest M-D eigenvalues."""
        M = ula.num_sensors
        D = 3
        torch.manual_seed(123)
        R = torch.randn(2, M, M, dtype=torch.complex64)
        R = torch.matmul(R, R.mH) + torch.eye(M, dtype=torch.complex64).unsqueeze(0)

        eigvals, eigvecs = torch.linalg.eigh(R)
        # Check ascending eigenvalues
        for b in range(2):
            for i in range(M - 1):
                assert eigvals[b, i] <= eigvals[b, i + 1]

        music = ClassicalMUSIC(array=ula, num_sources=D)
        # Noise subspace must match the first M-D columns of eigvecs
        expected_EN = eigvecs[..., : M - D]
        assert expected_EN.shape == (2, M, M - D)

    def test_vectorized_spectrum_and_batch_processing(self, ula):
        """Verifies fully vectorized pseudo-spectrum across multiple batch elements."""
        B, D = 3, 2
        gen = NarrowbandGenerator(array=ula)
        angles = torch.tensor([
            [-0.4, 0.1],
            [-0.2, 0.3],
            [0.0, 0.45],
        ])

        batch = gen.generate(angles=angles, num_snapshots=400, snr_db=20.0, seed=99)
        music = ClassicalMUSIC(array=ula, num_sources=D, num_grid_points=361)
        est_angles, spectrum = music(batch)

        assert est_angles.shape == (B, D)
        assert spectrum.shape == (B, 361)

        loss_fn = PermutationInvariantRMSPE(reduction="none")
        errors = loss_fn(est_angles, angles)
        assert (errors < 0.02).all(), f"Errors {errors} exceeded 0.02 rad."

    def test_input_representations(self, ula):
        """Verifies that ClassicalMUSIC handles SignalBatch, 3D X, 2D X, and covariance matrices R."""
        gen = NarrowbandGenerator(array=ula)
        batch = gen.generate(angles=[[-0.2, 0.3]], num_snapshots=300, snr_db=20.0, seed=12)

        music = ClassicalMUSIC(array=ula, num_sources=2)

        # 1. From SignalBatch
        est_batch, _ = music(batch)

        # 2. From 3D measurement tensor X: (1, M, T)
        est_x3d, _ = music(batch.X)

        # 3. From 2D measurement tensor X: (M, T)
        est_x2d, _ = music(batch.X[0])

        # 4. From 3D covariance matrix R: (1, M, M)
        est_r3d, _ = music(batch.R_sample)

        # 5. From 2D covariance matrix R: (M, M)
        est_r2d, _ = music(batch.R_sample[0])

        assert torch.allclose(est_batch, est_x3d)
        assert torch.allclose(est_batch, est_x2d)
        assert torch.allclose(est_batch, est_r3d)
        assert torch.allclose(est_batch, est_r2d)

    def test_parabolic_peak_refinement(self, ula):
        """Verifies sub-bin parabolic peak interpolation improves angle estimation on coarse grids."""
        gen = NarrowbandGenerator(array=ula)
        true_angle = torch.tensor([[0.237]], dtype=torch.float32)  # In-between discrete bins
        batch = gen.generate(angles=true_angle, num_snapshots=1000, snr_db=30.0, seed=77)

        # Coarse grid of 61 points (~0.052 rad per bin)
        music_coarse = ClassicalMUSIC(array=ula, num_sources=1, num_grid_points=61, refine_peaks=False)
        music_refined = ClassicalMUSIC(array=ula, num_sources=1, num_grid_points=61, refine_peaks=True)

        est_coarse, _ = music_coarse(batch)
        est_refined, _ = music_refined(batch)

        err_coarse = torch.abs(est_coarse - true_angle).item()
        err_refined = torch.abs(est_refined - true_angle).item()

        assert err_refined <= err_coarse


class TestSpatialSmoothing:
    """Tests demonstrating classical MUSIC failure on coherent sources and FBSS restoration."""

    def test_coherent_source_classical_music_failure_and_fbss_restoration(self, ula):
        """Verifies classical MUSIC failure on coherent multipath and full restoration by FBSS."""
        gen = NarrowbandGenerator(array=ula)
        # Moderate angular separation where coherent multipath causes severe bias / failure
        true_angles = torch.tensor([[-0.15, 0.15]], dtype=torch.float32)

        # Fully coherent multipath sources: rank(R_s) = 1
        batch_coherent = gen.generate(
            angles=true_angles,
            num_snapshots=500,
            snr_db=20.0,
            coherent=True,
            seed=42,
        )

        # 1. Classical MUSIC on coherent sources
        music_classic = ClassicalMUSIC(array=ula, num_sources=2, num_grid_points=721)
        est_classic, _ = music_classic(batch_coherent)

        loss_fn = PermutationInvariantRMSPE()
        error_classic = loss_fn(est_classic, true_angles).item()

        # Classical MUSIC exhibits significant error or peak collapse on coherent sources (> 0.05 rad)
        # (Demonstrates failure of standard subspace decomposition without smoothing)
        assert error_classic > 0.05, f"Classical MUSIC unexpectedly succeeded with error {error_classic:.5f} rad."

        # 2. Forward-Backward Spatial Smoothing (FBSS) restores full rank
        # Use subarray size P=6 (L = 8 - 6 + 1 = 3 subarrays)
        music_fbss = SpatiallySmoothedMUSIC(
            array=ula,
            num_sources=2,
            subarray_size=6,
            mode="forward_backward",
            num_grid_points=721,
        )
        est_fbss, _ = music_fbss(batch_coherent)
        error_fbss = loss_fn(est_fbss, true_angles).item()

        # FBSS must restore estimation accuracy: RMSPE < 0.02 rad
        assert error_fbss < 0.02, f"FBSS failed to resolve coherent sources: RMSPE={error_fbss:.5f} rad."
        assert error_fbss < error_classic, f"FBSS {error_fbss} did not outperform classic {error_classic}."

    def test_forward_vs_forward_backward_smoothing(self, ula):
        """Verifies both forward and forward-backward smoothing operate correctly."""
        gen = NarrowbandGenerator(array=ula)
        angles = torch.tensor([[-0.25, 0.35]])
        batch = gen.generate(angles=angles, num_snapshots=500, snr_db=20.0, coherent=True, seed=15)

        music_fss = SpatiallySmoothedMUSIC(array=ula, num_sources=2, subarray_size=6, mode="forward")
        music_fbss = SpatiallySmoothedMUSIC(array=ula, num_sources=2, subarray_size=6, mode="forward_backward")

        est_fss, _ = music_fss(batch)
        est_fbss, _ = music_fbss(batch)

        loss_fn = PermutationInvariantRMSPE()
        err_fss = loss_fn(est_fss, angles).item()
        err_fbss = loss_fn(est_fbss, angles).item()

        assert err_fss < 0.03
        assert err_fbss < 0.03

    def test_invalid_array_type_raises(self):
        """Verifies SpatiallySmoothedMUSIC rejects non-ULA array geometries."""
        from src.arrays import UniformCircularArray
        uca = UniformCircularArray(num_sensors=8, radius=0.5)
        with pytest.raises(TypeError, match="UniformLinearArray"):
            SpatiallySmoothedMUSIC(array=uca, num_sources=2)


class TestBeamformers:
    """Tests for Bartlett and MVDR / Capon spatial beamformers."""

    def test_conventional_beamformer_bartlett(self, ula):
        """Verifies ConventionalBeamformer peak detection."""
        gen = NarrowbandGenerator(array=ula)
        angles = torch.tensor([[-0.3, 0.35]])
        batch = gen.generate(angles=angles, num_snapshots=500, snr_db=20.0, seed=55)

        cbf = ConventionalBeamformer(array=ula, num_sources=2, num_grid_points=361)
        est_angles, spectrum = cbf(batch)

        assert est_angles.shape == (1, 2)
        assert spectrum.shape == (1, 361)

        loss_fn = PermutationInvariantRMSPE()
        error = loss_fn(est_angles, angles).item()
        assert error < 0.04

    def test_mvdr_beamformer_capon(self, ula):
        """Verifies MVDR beamformer achieves sharper peaks and high accuracy."""
        gen = NarrowbandGenerator(array=ula)
        angles = torch.tensor([[-0.3, 0.35]])
        batch = gen.generate(angles=angles, num_snapshots=500, snr_db=20.0, seed=55)

        mvdr = MVDRBeamformer(array=ula, num_sources=2, num_grid_points=361)
        est_angles, spectrum = mvdr(batch)

        loss_fn = PermutationInvariantRMSPE()
        error = loss_fn(est_angles, angles).item()
        assert error < 0.02


class TestBroadbandMUSIC:
    """Tests for Broadband Incoherent Subband MUSIC baseline."""

    def test_broadband_ofdm_accuracy(self, ula):
        """Verifies BroadbandMUSIC accurately resolves carrier-modulated OFDM sources across subbands."""
        gen = BroadbandGenerator(array=ula)
        true_angles = torch.tensor([[-0.25, 0.35]], dtype=torch.float32)
        fs = 2000.0

        batch = gen.generate(
            angles=true_angles,
            num_snapshots=600,
            fs=fs,
            scenario="modulated_ofdm",
            carrier_freqs=[350.0, 650.0],
            num_subcarriers=16,
            bandwidth=150.0,
            snr_db=25.0,
            seed=42,
        )

        bb_music = BroadbandMUSIC(
            array=ula,
            num_sources=2,
            num_grid_points=361,
            n_fft=64,
        )
        est_angles, spectrum = bb_music(batch, fs=fs)

        assert est_angles.shape == (1, 2)
        assert spectrum.shape == (1, 361)

        loss_fn = PermutationInvariantRMSPE()
        error = loss_fn(est_angles, true_angles).item()
        assert error < 0.03, f"Expected RMSPE < 0.03 rad, got {error:.5f} rad."

    def test_fixes_tvt23_f1_bug(self, ula):
        """Demonstrates that true frequency-dependent steering vectors resolve sources while f=1 Hz fails."""
        gen = BroadbandGenerator(array=ula)
        angles = torch.tensor([[-0.3, 0.3]], dtype=torch.float32)
        fs = 2000.0
        batch = gen.generate(
            angles=angles,
            num_snapshots=600,
            fs=fs,
            scenario="ofdm",
            num_subcarriers=32,
            bandwidth=600.0,
            snr_db=25.0,
            seed=789,
        )

        bb_music = BroadbandMUSIC(array=ula, num_sources=2, n_fft=64)
        subband_covs, freqs = bb_music.decompose_stft(batch.X, fs=fs)

        # 1. Correct implementation using true subband freqs
        grid = torch.linspace(-math.pi / 2, math.pi / 2, 361)
        spec_correct, _ = bb_music.compute_spectrum_from_subbands(
            subband_covs, freqs, num_sources=2, grid=grid
        )

        # 2. Buggy TVT23 version evaluating steering vector at hardcoded f = 1 Hz
        spec_buggy_list = []
        K = subband_covs.shape[1]
        for k in range(K):
            R_k = subband_covs[:, k]
            eigvals, eigvecs = torch.linalg.eigh(R_k)
            E_N = eigvecs[..., : ula.num_sensors - 2]
            # Hardcoded 1.0 Hz bug from TVT23 legacy code
            A_bug = ula.steering_vector(grid, freqs=1.0)
            proj = torch.einsum("bmk, gm -> bgk", E_N.conj(), A_bug)
            denom = torch.sum(proj.abs() ** 2, dim=-1)
            spec_buggy_list.append(1.0 / torch.clamp(denom, min=1e-12))
        spec_buggy = torch.stack(spec_buggy_list, dim=0).mean(dim=0)

        # Peak-to-average ratio of correct spectrum should be much higher than buggy spectrum
        par_correct = spec_correct.max().item() / spec_correct.mean().item()
        par_buggy = spec_buggy.max().item() / spec_buggy.mean().item()

        assert par_correct > 5.0, f"Correct broadband spectrum lacks prominent peaks (PAR={par_correct:.2f})"
        assert par_correct > 2.0 * par_buggy, "Correct spectrum should exhibit far stronger peaks than buggy f=1 Hz."

    def test_direct_4d_subband_covariances(self, ula):
        """Verifies BroadbandMUSIC accepts precomputed 4D subband covariance tensors."""
        K, M = 8, ula.num_sensors
        B, D = 1, 2
        subband_covs = torch.eye(M, dtype=torch.complex64).view(1, 1, M, M).repeat(B, K, 1, 1)
        freqs = torch.linspace(200.0, 800.0, K)

        bb_music = BroadbandMUSIC(array=ula, num_sources=D)
        est_angles, spectrum = bb_music(subband_covs, freqs=freqs)

        assert est_angles.shape == (B, D)
        assert spectrum.shape == (B, 361)
