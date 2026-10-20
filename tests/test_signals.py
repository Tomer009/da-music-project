"""Unit tests and mathematical verification for the signal generation module.

Verifies:
1. SignalBatch dataclass functionality, properties, device transfer, and sample covariance.
2. Noise generators: AWGN statistics, spatially colored AR(1) covariance, directional jammers.
3. NarrowbandGenerator:
   - Output tensor shapes (B, M, T).
   - Sample covariance convergence: R_sample -> R_theory as T -> inf (T = 10,000).
   - Signal coherence: rank(R_s) = 1 for coherent, rank(R_s) = D for uncorrelated.
   - Strict SNR scaling: measured SNR matches target SNR within theoretical tolerance.
   - Reproducibility across runs with random seeds.
4. BroadbandGenerator:
   - Scenario 1 (Multi-carrier), Scenario 2 (OFDM), Scenario 3 (Carrier-modulated OFDM).
   - Accurate frequency-domain delay modeling without circular FFT aliasing.
   - Strict SNR scaling and reproducibility.
"""

import math
import pytest
import torch

from src.arrays import UniformLinearArray, UniformCircularArray
from src.signals import (
    SignalBatch,
    AWGNGenerator,
    SpatiallyColoredNoiseGenerator,
    DirectionalNoiseGenerator,
    NarrowbandGenerator,
    BroadbandGenerator,
)


class TestSignalBatch:
    """Tests for SignalBatch dataclass and helper methods."""

    def test_dimensions_and_properties(self):
        B, M, T, D = 4, 8, 200, 3
        X = torch.randn(B, M, T, dtype=torch.complex64)
        angles = torch.zeros(B, D, dtype=torch.float32)
        S = torch.randn(B, D, T, dtype=torch.complex64)
        V = torch.randn(B, M, T, dtype=torch.complex64)

        batch = SignalBatch(X=X, angles=angles, S=S, V=V, snr_db=10.0)

        assert batch.batch_size == B
        assert batch.num_sensors == M
        assert batch.num_snapshots == T
        assert batch.num_sources == D
        assert batch.R_sample is not None
        assert batch.R_sample.shape == (B, M, M)

    def test_sample_covariance_hermitian_psd(self):
        B, M, T, D = 2, 6, 500, 2
        X = torch.randn(B, M, T, dtype=torch.complex64)
        angles = torch.zeros(B, D)
        batch = SignalBatch(X=X, angles=angles)

        R_sample = batch.compute_sample_covariance()
        # Verify Hermiticity: R = R^H
        assert torch.allclose(R_sample, R_sample.mH, atol=1e-5)

        # Verify Positive Semi-Definiteness (all eigenvalues >= -1e-6)
        eigvals = torch.linalg.eigvalsh(R_sample)
        assert (eigvals >= -1e-6).all()

    def test_measured_snr(self):
        B, M, T, D = 2, 4, 10000, 1
        sig = torch.randn(B, M, T, dtype=torch.complex64)
        # Power of signal is ~1.0. Set noise to have power 0.1 -> SNR = 10 dB
        noise = 0.3162277 * torch.randn(B, M, T, dtype=torch.complex64)
        X = sig + noise
        angles = torch.zeros(B, D)

        batch = SignalBatch(X=X, angles=angles, V=noise)
        measured = batch.measured_snr()
        # Should be close to 10 dB
        assert torch.allclose(measured, torch.tensor([10.0, 10.0]), atol=0.3)

    def test_device_transfer_and_detach(self):
        B, M, T, D = 2, 4, 100, 2
        X = torch.randn(B, M, T, dtype=torch.complex64, requires_grad=True)
        angles = torch.zeros(B, D)
        batch = SignalBatch(X=X, angles=angles)

        detached = batch.detach()
        assert not detached.X.requires_grad

        batch_cpu = batch.to(device="cpu")
        assert batch_cpu.X.device.type == "cpu"


class TestNoiseGenerators:
    """Tests for AWGN, spatially colored, and directional noise generators."""

    def test_awgn_statistics(self):
        gen = AWGNGenerator()
        shape = (1, 8, 20000)
        sigma = 2.5
        noise = gen.generate(shape, sigma=sigma, dtype=torch.complex64)

        assert noise.shape == shape
        # Empirical power: E[|V|^2] should be ~ sigma^2 = 6.25
        measured_power = torch.mean(noise.abs() ** 2).item()
        expected_power = sigma ** 2
        assert math.isclose(measured_power, expected_power, rel_tol=0.03)

        # Covariance matrix: sigma^2 * I
        Q = gen.covariance_matrix(num_sensors=8, sigma=sigma)
        expected_Q = (sigma ** 2) * torch.eye(8, dtype=torch.complex64)
        assert torch.allclose(Q, expected_Q)

    def test_spatially_colored_ar1(self):
        M = 6
        rho = 0.7
        sigma = 1.5
        gen = SpatiallyColoredNoiseGenerator.from_ar1(num_sensors=M, rho=rho, sigma=sigma)

        Q_true = gen.covariance_matrix(num_sensors=M)
        # Check AR(1) property: Q_true[m1, m2] = sigma^2 * rho^|m1 - m2|
        for m1 in range(M):
            for m2 in range(M):
                expected_val = (sigma ** 2) * (rho ** abs(m1 - m2))
                assert math.isclose(Q_true[m1, m2].real.item(), expected_val, rel_tol=1e-5)

        # Generate large snapshot sequence to check convergence: R_sample -> Q_true
        shape = (1, M, 30000)
        rng = torch.Generator().manual_seed(42)
        noise = gen.generate(shape, generator=rng)
        R_sample = torch.matmul(noise, noise.mH).squeeze(0) / 30000.0

        rel_error = torch.norm(R_sample - Q_true) / torch.norm(Q_true)
        assert rel_error.item() < 0.05

    def test_directional_noise_generator(self):
        ula = UniformLinearArray(num_sensors=8, wavelength=1.0)
        # Jammer at 30 deg (pi/6 rad) with power 10.0, thermal noise 1.0
        jammer_angle = [math.pi / 6.0]
        jammer_power = [10.0]
        gen = DirectionalNoiseGenerator(
            array=ula,
            jammer_angles=jammer_angle,
            jammer_powers=jammer_power,
            thermal_power=1.0,
        )

        Q = gen.covariance_matrix(num_sensors=8)
        assert Q.shape == (8, 8)
        assert torch.allclose(Q, Q.mH, atol=1e-5)

        # Jammer steering vector should be the dominant principal component
        eigvals, eigvecs = torch.linalg.eigh(Q)
        # Max eigenvalue should be approximately thermal_power + M * jammer_power = 1 + 8*10 = 81
        max_eigval = eigvals[-1].item()
        assert math.isclose(max_eigval, 81.0, rel_tol=1e-3)


class TestNarrowbandGenerator:
    """Tests for NarrowbandGenerator mathematical correctness and properties."""

    @pytest.fixture
    def ula(self):
        return UniformLinearArray(num_sensors=8, wavelength=1.0)

    def test_tensor_shapes(self, ula):
        """Verify output tensor shapes (B, M, T)."""
        gen = NarrowbandGenerator(array=ula)
        B, D, T = 4, 3, 250
        angles = torch.tensor([
            [-0.3, 0.0, 0.4],
            [-0.5, -0.1, 0.2],
            [0.1, 0.3, 0.5],
            [-0.4, 0.1, 0.4],
        ])

        batch = gen.generate(angles=angles, num_snapshots=T, snr_db=15.0)

        assert batch.X.shape == (B, ula.num_sensors, T)
        assert batch.angles.shape == (B, D)
        assert batch.S.shape == (B, D, T)
        assert batch.V.shape == (B, ula.num_sensors, T)
        assert batch.R_true.shape == (B, ula.num_sensors, ula.num_sensors)
        assert batch.R_sample.shape == (B, ula.num_sensors, ula.num_sensors)
        assert batch.X.dtype == torch.complex64

    def test_single_batch_1d_angles(self, ula):
        """Test passing 1D angles (D,) automatically expands to (1, D)."""
        gen = NarrowbandGenerator(array=ula)
        angles = [-0.2, 0.3]
        batch = gen.generate(angles=angles, num_snapshots=100)

        assert batch.batch_size == 1
        assert batch.num_sources == 2
        assert batch.num_sensors == ula.num_sensors
        assert batch.X.shape == (1, ula.num_sensors, 100)

    def test_covariance_convergence(self, ula):
        """Verify empirical covariance R_sample -> R_theory as T -> inf (T = 10,000)."""
        gen = NarrowbandGenerator(array=ula)
        angles = torch.tensor([[-0.2, 0.25]])
        T_large = 15000
        rng = torch.Generator().manual_seed(12345)

        batch = gen.generate(
            angles=angles,
            num_snapshots=T_large,
            snr_db=10.0,
            generator=rng,
            dtype=torch.complex128,  # Use double precision for high accuracy test
        )

        R_true = batch.R_true.squeeze(0)
        R_sample = batch.R_sample.squeeze(0)

        # Relative Frobenius norm error ||R_sample - R_true||_F / ||R_true||_F
        frobenius_error = (torch.norm(R_sample - R_true) / torch.norm(R_true)).item()
        # For T=15000, 1/sqrt(T) ~ 0.008, relative error should comfortably be < 0.035
        assert frobenius_error < 0.035

    def test_signal_coherence_rank(self, ula):
        """Verify rank(R_s) = 1 for coherent signals, and rank(R_s) = D for uncorrelated."""
        gen = NarrowbandGenerator(array=ula)
        D = 4
        angles = torch.linspace(-0.5, 0.5, D).unsqueeze(0)

        # 1. Uncorrelated sources
        batch_uncorr = gen.generate(angles=angles, num_snapshots=500, coherent=False)
        R_s_uncorr = batch_uncorr.metadata["R_s"].squeeze(0)
        rank_uncorr = torch.linalg.matrix_rank(R_s_uncorr).item()
        assert rank_uncorr == D

        # 2. Fully coherent sources
        batch_corr = gen.generate(angles=angles, num_snapshots=500, coherent=True)
        R_s_corr = batch_corr.metadata["R_s"].squeeze(0)
        rank_corr = torch.linalg.matrix_rank(R_s_corr).item()
        assert rank_corr == 1

        # Check that all sub-signals in S are proportional to S[0]
        S_corr = batch_corr.S.squeeze(0)  # (D, T)
        for d in range(1, D):
            ratio = S_corr[d] / (S_corr[0] + 1e-12)
            # All ratios should be identical constant scalar
            assert torch.allclose(ratio, ratio[0].expand_as(ratio), atol=1e-4)

    def test_strict_snr_scaling(self, ula):
        """Verify target SNR matches measured SNR across different SNR levels."""
        gen = NarrowbandGenerator(array=ula)
        angles = torch.tensor([[-0.3, 0.2]])
        T = 20000
        rng = torch.Generator().manual_seed(999)

        for target_snr in [-5.0, 0.0, 10.0, 20.0]:
            batch = gen.generate(
                angles=angles,
                num_snapshots=T,
                snr_db=target_snr,
                generator=rng,
                dtype=torch.complex128,
            )
            measured_snr = batch.measured_snr().item()
            # For 20000 snapshots * 8 sensors = 160,000 samples, empirical error is < 0.15 dB
            assert math.isclose(measured_snr, target_snr, abs_tol=0.15)

    def test_reproducibility_with_seed(self, ula):
        """Verify identical seed produces identical measurements and covariance."""
        gen = NarrowbandGenerator(array=ula)
        angles = [-0.1, 0.4]

        batch1 = gen.generate(angles=angles, num_snapshots=200, seed=42)
        batch2 = gen.generate(angles=angles, num_snapshots=200, seed=42)
        batch3 = gen.generate(angles=angles, num_snapshots=200, seed=99)

        assert torch.allclose(batch1.X, batch2.X)
        assert torch.allclose(batch1.S, batch2.S)
        assert torch.allclose(batch1.R_sample, batch2.R_sample)

        # Different seed should not match
        assert not torch.allclose(batch1.X, batch3.X)

    def test_custom_correlation_matrix(self, ula):
        """Verify custom source correlation matrix R_s."""
        gen = NarrowbandGenerator(array=ula)
        angles = [-0.1, 0.3]
        D = 2
        # Partially correlated sources with rho = 0.6 + 0.3j
        rho = 0.6 + 0.3j
        R_s = torch.tensor([[1.0, rho], [rho.conjugate(), 1.0]], dtype=torch.complex64)

        batch = gen.generate(
            angles=angles,
            num_snapshots=5000,
            correlation_matrix=R_s,
            snr_db=20.0,
            seed=42,
        )

        assert torch.allclose(batch.metadata["R_s"].squeeze(0), R_s)
        # Sample covariance of S should approximate R_s
        S = batch.S.squeeze(0)
        R_s_emp = torch.matmul(S, S.mH) / 5000.0
        assert torch.allclose(R_s_emp, R_s, atol=0.08)

    def test_spatially_colored_noise_narrowband(self, ula):
        """Verify NarrowbandGenerator with SpatiallyColoredNoiseGenerator."""
        gen = NarrowbandGenerator(array=ula)
        angles = [-0.2, 0.4]
        M = ula.num_sensors
        noise_gen = SpatiallyColoredNoiseGenerator.from_ar1(num_sensors=M, rho=0.5)

        batch = gen.generate(
            angles=angles,
            num_snapshots=1000,
            noise_generator=noise_gen,
            snr_db=10.0,
            seed=101,
        )

        assert batch.R_true is not None
        assert batch.R_true.shape == (1, M, M)
        # Verify Hermiticity of theoretical covariance
        assert torch.allclose(batch.R_true, batch.R_true.mH, atol=1e-5)

    def test_circular_array_compatibility(self):
        """Verify NarrowbandGenerator with UniformCircularArray."""
        uca = UniformCircularArray(num_sensors=8, radius=1.0)
        gen = NarrowbandGenerator(array=uca)
        angles = [0.0, math.pi / 3.0]

        batch = gen.generate(angles=angles, num_snapshots=200, snr_db=10.0, angle_domain="azimuth")
        assert batch.X.shape == (1, 8, 200)
        assert batch.R_true.shape == (1, 8, 8)



class TestBroadbandGenerator:
    """Tests for BroadbandGenerator across Merkofer et al. TVT23 scenarios."""

    @pytest.fixture
    def ula(self):
        return UniformLinearArray(num_sensors=8, wavelength=1.0)

    def test_scenario1_multi_carrier(self, ula):
        """Verify Scenario 1: Multi-carrier modulated signals."""
        gen = BroadbandGenerator(array=ula)
        angles = torch.tensor([[-0.2, 0.3]])
        carrier_freqs = [200.0, 500.0]

        batch = gen.generate(
            angles=angles,
            num_snapshots=200,
            scenario="multi_carrier",
            carrier_freqs=carrier_freqs,
            snr_db=15.0,
        )

        assert batch.X.shape == (1, ula.num_sensors, 200)
        assert batch.S.shape == (1, 2, 200)
        assert batch.metadata["scenario"] == "multi_carrier"

        # Check empirical SNR
        measured_snr = batch.measured_snr().item()
        assert math.isclose(measured_snr, 15.0, abs_tol=0.25)

    def test_scenario2_ofdm(self, ula):
        """Verify Scenario 2: OFDM signals with K subcarriers."""
        gen = BroadbandGenerator(array=ula)
        angles = torch.tensor([[-0.4, 0.1, 0.5]])

        batch = gen.generate(
            angles=angles,
            num_snapshots=250,
            scenario="ofdm",
            num_subcarriers=32,
            bandwidth=600.0,
            snr_db=10.0,
        )

        assert batch.X.shape == (1, ula.num_sensors, 250)
        assert batch.S.shape == (1, 3, 250)
        assert batch.metadata["scenario"] == "ofdm"

        measured_snr = batch.measured_snr().item()
        assert math.isclose(measured_snr, 10.0, abs_tol=0.25)

    def test_scenario3_modulated_ofdm(self, ula):
        """Verify Scenario 3: Carrier-modulated OFDM."""
        gen = BroadbandGenerator(array=ula)
        angles = torch.tensor([[-0.3, 0.2]])
        carrier_freqs = [300.0, 700.0]

        batch = gen.generate(
            angles=angles,
            num_snapshots=300,
            scenario="modulated_ofdm",
            carrier_freqs=carrier_freqs,
            num_subcarriers=16,
            bandwidth=150.0,
            snr_db=20.0,
        )

        assert batch.X.shape == (1, ula.num_sensors, 300)
        assert batch.S.shape == (1, 2, 300)
        assert batch.metadata["scenario"] == "modulated_ofdm"

        measured_snr = batch.measured_snr().item()
        assert math.isclose(measured_snr, 20.0, abs_tol=0.25)

    def test_frequency_domain_propagation_no_circular_aliasing(self, ula):
        """Verify frequency domain propagation without circular FFT wrap-around."""
        gen = BroadbandGenerator(array=ula)
        B, D, T = 1, 1, 400
        fs = 2000.0
        angle = [0.4]

        # Generate a pulse localized in the first half of the window
        S = torch.zeros((B, D, T), dtype=torch.complex64)
        t = torch.arange(100, dtype=torch.float32) / fs
        # Gaussian pulse in time
        S[0, 0, 50:150] = torch.exp(-0.5 * ((t - 0.025) / 0.005) ** 2).to(torch.complex64)

        # Propagate through array
        Y = gen.propagate_frequency_domain(S, angles=angle, fs=fs)

        assert Y.shape == (B, ula.num_sensors, T)

        # Since source pulse is strictly within [50, 150] and max delay is small (< 10 samples),
        # the tail [300, 400] must remain zero. If circular aliasing occurred, the tail would wrap to front.
        tail_energy = torch.sum(Y[..., 300:].abs() ** 2).item()
        assert tail_energy < 1e-6

    def test_broadband_reproducibility(self, ula):
        """Verify reproducibility of broadband signals with seed."""
        gen = BroadbandGenerator(array=ula)
        angles = [-0.2, 0.3]

        batch1 = gen.generate(angles=angles, num_snapshots=150, scenario="ofdm", seed=777)
        batch2 = gen.generate(angles=angles, num_snapshots=150, scenario="ofdm", seed=777)
        batch3 = gen.generate(angles=angles, num_snapshots=150, scenario="ofdm", seed=888)

        assert torch.allclose(batch1.X, batch2.X)
        assert torch.allclose(batch1.S, batch2.S)
        assert not torch.allclose(batch1.X, batch3.X)

    def test_multi_batch_broadband(self, ula):
        """Verify broadband generation across batch B > 1."""
        gen = BroadbandGenerator(array=ula)
        B, D, T = 3, 2, 200
        angles = torch.tensor([
            [-0.3, 0.2],
            [-0.1, 0.4],
            [0.0, 0.5],
        ])

        batch = gen.generate(
            angles=angles,
            num_snapshots=T,
            scenario="ofdm",
            num_subcarriers=16,
            bandwidth=400.0,
            snr_db=[5.0, 10.0, 15.0],
        )

        assert batch.X.shape == (B, ula.num_sensors, T)
        assert batch.S.shape == (B, D, T)
        assert batch.V.shape == (B, ula.num_sensors, T)
        measured_snr = batch.measured_snr()
        assert measured_snr.shape == (B,)
        for b, expected in enumerate([5.0, 10.0, 15.0]):
            assert math.isclose(measured_snr[b].item(), expected, abs_tol=0.35)

    def test_invalid_scenario_raises(self, ula):
        """Verify invalid scenario name raises ValueError."""
        gen = BroadbandGenerator(array=ula)
        with pytest.raises(ValueError, match="Unknown scenario"):
            gen.generate(angles=[-0.1, 0.2], scenario="invalid_scenario")

