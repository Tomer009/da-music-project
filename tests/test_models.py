r"""Unit, mathematical, and gradient verification tests for DA-MUSIC neural architectures.

Verifies:
1. Spatial Covariance Estimators:
   - `SampleCovarianceEstimator`: Classical baseline, exact Hermitian symmetry, PSD.
   - `GRUCovarianceEstimator`: Modern TVT23 remediation, Cholesky/Gram parameterization,
     strictly Hermitian PSD ($R = R^H, \lambda_i > 0$), batched and unbatched inputs.
   - `SpatioTemporalAttentionCovariance`: Multi-head self-attention, Hermitian PSD, variable snapshot lengths.
2. Stable EVD & Subspace Extraction:
   - `StableEVD`: Real ascending eigenvalues ($\lambda_1 \le \dots \le \lambda_M$),
     clean noise subspace extraction ($E_N = V[:, :, :M-D]$), orthonormal columns ($E_N^H E_N \approx I$).
   - Soft noise subspace weighting: column scaling $V @ \operatorname{diag}(q)$ vs legacy row error.
   - Source count classifier: shape $(B, M-1)$, autograd backward, integer count predictions.
3. Peak Finders:
   - `MLPPeakFinder`: Spectrum-to-angle regression, bounded output, full autograd differentiability.
   - `ClassicalPeakFinder`: Discrete local maxima detection, parabolic interpolation,
     soft differentiable mode.
4. DeepAugmentedMUSIC Pipeline:
   - Unified modular composition (GRU + MLP, Attention + MLP, SCM + Classical).
   - Inspection of intermediate representations (`DAMusicOutput`).
   - Soft subspace weighting end-to-end.
   - Full end-to-end differentiability: Loss -> PeakFinder -> Spectrum -> StableEVD -> CovNet
     without any NaNs or broken autograd graph!
"""

from __future__ import annotations

import math
import pytest
import torch
import torch.nn as nn

from src.arrays import UniformLinearArray
from src.signals import NarrowbandGenerator
from src.losses import PermutationInvariantRMSPE
from src.models import (
    BaseCovarianceEstimator,
    SampleCovarianceEstimator,
    GRUCovarianceEstimator,
    SpatioTemporalAttentionCovariance,
    StableEVD,
    SubspaceOutput,
    MLPPeakFinder,
    ClassicalPeakFinder,
    DeepAugmentedMUSIC,
    DAMusicOutput,
)


@pytest.fixture
def ula():
    """Standard 8-element ULA with d=lambda/2."""
    return UniformLinearArray(num_sensors=8, d=0.5, wavelength=1.0)


@pytest.fixture
def synthetic_batch(ula):
    """Generates synthetic narrowband signal batch with known ground truth."""
    gen = NarrowbandGenerator(array=ula)
    true_angles = torch.tensor([[-0.25, 0.20], [-0.40, 0.15], [0.05, 0.35], [-0.30, 0.10]])
    batch = gen.generate(
        angles=true_angles,
        num_snapshots=64,
        snr_db=15.0,
        coherent=False,
        seed=42,
    )
    return batch


# ==============================================================================
# 1. Spatial Covariance Estimators Tests
# ==============================================================================

class TestCovarianceEstimators:
    """Verifies Hermitian Positive Semi-Definiteness and autograd across all covariance models."""

    def test_sample_covariance_hermitian_psd(self):
        M, T, B = 6, 50, 4
        scm = SampleCovarianceEstimator(num_sensors=M, eps=1e-4)

        # Batched complex input
        X = torch.randn(B, M, T, dtype=torch.complex64)
        R = scm(X)

        assert R.shape == (B, M, M)
        assert BaseCovarianceEstimator.is_hermitian(R).all()
        assert BaseCovarianceEstimator.is_psd(R).all()

        # Check eigenvalues explicitly
        eigvals = torch.linalg.eigvalsh(R)
        assert (eigvals > 0.0).all(), "All eigenvalues of sample covariance with eps must be positive."

        # Unbatched input
        X_unbatched = torch.randn(M, T, dtype=torch.complex64)
        R_unbatched = scm(X_unbatched)
        assert R_unbatched.shape == (M, M)
        assert BaseCovarianceEstimator.is_hermitian(R_unbatched)
        assert BaseCovarianceEstimator.is_psd(R_unbatched)

    def test_sample_covariance_real_input(self):
        M, T, B = 6, 40, 3
        scm = SampleCovarianceEstimator(num_sensors=M, eps=1e-4)
        # Real-stacked representation: 2*M channels
        X_real = torch.randn(B, 2 * M, T, dtype=torch.float32)
        R = scm(X_real)

        assert R.shape == (B, M, M)
        assert torch.is_complex(R)
        assert BaseCovarianceEstimator.is_hermitian(R).all()
        assert BaseCovarianceEstimator.is_psd(R).all()

    @pytest.mark.parametrize("method", ["cholesky", "gram"])
    def test_gru_covariance_hermitian_psd(self, method):
        """CRITICAL: Enforces that GRUCovarianceEstimator produces strictly Hermitian PSD matrices."""
        M, T, B = 6, 40, 4
        gru_net = GRUCovarianceEstimator(
            num_sensors=M,
            hidden_dim=32,
            num_layers=1,
            method=method,
            eps=1e-4,
        )

        X = torch.randn(B, M, T, dtype=torch.complex64)
        R = gru_net(X)

        assert R.shape == (B, M, M)
        assert torch.is_complex(R)

        # 1. Strict Hermitian symmetry: ||R - R^H|| <= 1e-4
        hermitian_mask = BaseCovarianceEstimator.is_hermitian(R, atol=1e-4)
        assert hermitian_mask.all(), f"Method '{method}' failed Hermitian symmetry test!"

        # 2. Strict Positive Semi-Definiteness: lambda_i > 0
        eigvals = torch.linalg.eigvalsh(R)
        assert (eigvals > 0.0).all(), (
            f"Method '{method}' produced non-positive eigenvalues: min={eigvals.min().item()}"
        )

        # 3. Unbatched test
        X_single = torch.randn(M, T, dtype=torch.complex64)
        R_single = gru_net(X_single)
        assert R_single.shape == (M, M)
        assert BaseCovarianceEstimator.is_hermitian(R_single)
        assert BaseCovarianceEstimator.is_psd(R_single)

    def test_gru_covariance_autograd(self):
        """Verifies backward pass through GRU covariance estimator without NaNs."""
        M, T, B = 4, 30, 2
        gru_net = GRUCovarianceEstimator(num_sensors=M, hidden_dim=32, method="cholesky")

        X = torch.randn(B, M, T, dtype=torch.complex64, requires_grad=True)
        R = gru_net(X)

        loss = R.real.sum() + R.imag.sum()
        loss.backward()

        assert X.grad is not None
        assert not torch.isnan(X.grad).any()
        assert not torch.isinf(X.grad).any()

        # Check model parameter gradients
        for name, param in gru_net.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"Parameter {name} has no gradient."
                assert not torch.isnan(param.grad).any(), f"Parameter {name} has NaN gradient."

    @pytest.mark.parametrize("method", ["cholesky", "gram"])
    def test_attention_covariance_hermitian_psd(self, method):
        """Verifies Transformer / Attention covariance estimator produces strictly Hermitian PSD matrices."""
        M, T, B = 6, 35, 3
        attn_net = SpatioTemporalAttentionCovariance(
            num_sensors=M,
            d_model=32,
            nhead=2,
            num_layers=1,
            method=method,
            eps=1e-4,
        )

        X = torch.randn(B, M, T, dtype=torch.complex64)
        R = attn_net(X)

        assert R.shape == (B, M, M)
        assert BaseCovarianceEstimator.is_hermitian(R).all()
        eigvals = torch.linalg.eigvalsh(R)
        assert (eigvals > 0.0).all()

    def test_attention_covariance_variable_snapshot_lengths(self):
        M = 4
        attn_net = SpatioTemporalAttentionCovariance(num_sensors=M, d_model=32, nhead=2, num_layers=1)
        for T in [20, 60, 120]:
            X = torch.randn(2, M, T, dtype=torch.complex64)
            R = attn_net(X)
            assert R.shape == (2, M, M)
            assert BaseCovarianceEstimator.is_hermitian(R).all()
            assert BaseCovarianceEstimator.is_psd(R).all()


# ==============================================================================
# 2. Stable EVD & Subspace Extraction Tests
# ==============================================================================

class TestStableEVD:
    """Verifies stable Hermitian eigendecomposition, soft subspace weighting, and source classification."""

    def test_ascending_eigenvalues_and_subspaces(self):
        M, D, B = 6, 2, 3
        evd = StableEVD(num_sensors=M)

        # Generate random Hermitian PSD matrices
        A = torch.randn(B, M, M, dtype=torch.complex64)
        R = A @ A.mH + 0.1 * torch.eye(M, dtype=torch.complex64)

        out = evd(R, num_sources=D, use_soft_weights=False)

        assert isinstance(out, SubspaceOutput)
        assert out.eigenvalues.shape == (B, M)
        assert out.eigenvectors.shape == (B, M, M)
        assert out.noise_subspace.shape == (B, M, M - D)
        assert out.signal_subspace.shape == (B, M, D)

        # Verify ascending eigenvalue order: lambda_1 <= lambda_2 <= ... <= lambda_M
        for b in range(B):
            diffs = torch.diff(out.eigenvalues[b])
            assert (diffs >= -1e-5).all(), f"Eigenvalues not in ascending order: {out.eigenvalues[b]}"

        # Verify noise subspace orthonormality: E_N^H @ E_N == I_{M-D}
        I_noise = torch.eye(M - D, dtype=torch.complex64).unsqueeze(0).expand(B, -1, -1)
        E_N_gram = out.noise_subspace.mH @ out.noise_subspace
        assert torch.allclose(E_N_gram, I_noise, atol=1e-4)

        # Verify signal subspace orthonormality: E_S^H @ E_S == I_D
        I_signal = torch.eye(D, dtype=torch.complex64).unsqueeze(0).expand(B, -1, -1)
        E_S_gram = out.signal_subspace.mH @ out.signal_subspace
        assert torch.allclose(E_S_gram, I_signal, atol=1e-4)

    def test_soft_subspace_weighting_column_vs_row_remediation(self):
        """CRITICAL: Verifies column-wise eigenvector scaling fixing the TVT23 legacy row bug.

        In the legacy code:
            tf.matmul(P, yVec) where P = diag(p_i)
        scaled the *rows* of the eigenvector matrix.
        Our modern implementation scales the *columns* (eigenvectors v_j):
            V @ diag(q) == V * q.unsqueeze(1).
        """
        M, B = 6, 2
        evd = StableEVD(num_sensors=M, enable_soft_weighting=True)

        A = torch.randn(B, M, M, dtype=torch.complex64)
        R = A @ A.mH + 0.1 * torch.eye(M, dtype=torch.complex64)

        out = evd(R, use_soft_weights=True)

        assert out.soft_weights is not None
        assert out.soft_weights.shape == (B, M)
        assert (out.soft_weights >= 0.0).all() and (out.soft_weights <= 1.0).all()

        # The soft noise subspace must have shape (B, M, M)
        assert out.noise_subspace.shape == (B, M, M)

        V = out.eigenvectors  # (B, M, M)
        q = out.soft_weights  # (B, M)

        # Mathematical verification: column j of out.noise_subspace must equal q[:, j] * V[:, :, j]
        for j in range(M):
            expected_col = V[:, :, j] * q[:, j].unsqueeze(-1).to(V.dtype)
            actual_col = out.noise_subspace[:, :, j]
            assert torch.allclose(actual_col, expected_col, atol=1e-5), (
                f"Column {j} not properly weighted by q_{j}!"
            )

        # Demonstrate contrast with legacy row multiplication error
        diag_q = torch.diag_embed(q.to(V.dtype))
        legacy_row_scaled = diag_q @ V  # Wrong legacy operation: P @ V
        correct_col_scaled = V @ diag_q  # Correct column operation: V @ P

        assert not torch.allclose(legacy_row_scaled, correct_col_scaled, atol=1e-3), (
            "Row scaling and column scaling must differ for non-scalar weights!"
        )
        assert torch.allclose(out.noise_subspace, correct_col_scaled, atol=1e-5)

    def test_source_count_classifier(self):
        M, B = 8, 4
        evd = StableEVD(num_sensors=M, enable_source_classifier=True, hidden_dim=32)

        A = torch.randn(B, M, M, dtype=torch.complex64)
        R = A @ A.mH + 0.1 * torch.eye(M, dtype=torch.complex64)

        out = evd(R)
        assert out.source_count_logits is not None
        assert out.source_count_logits.shape == (B, M - 1)
        assert out.predicted_d is not None
        assert out.predicted_d.shape == (B,)
        assert (out.predicted_d >= 1).all() and (out.predicted_d < M).all()

        # Test loss and backward pass on source classifier
        target_d = torch.randint(low=0, high=M - 1, size=(B,))
        loss = nn.CrossEntropyLoss()(out.source_count_logits, target_d)
        loss.backward()

        for name, param in evd.source_classifier.named_parameters():
            if param.requires_grad:
                assert param.grad is not None
                assert not torch.isnan(param.grad).any()


# ==============================================================================
# 3. Peak Finders Tests
# ==============================================================================

class TestPeakFinders:
    """Verifies both neural MLP and classical/differentiable peak finders."""

    def test_mlp_peak_finder_shapes_and_differentiability(self):
        N_g, D, B = 181, 2, 4
        peak_finder = MLPPeakFinder(
            num_grid_points=N_g,
            num_sources=D,
            hidden_dim=64,
            num_layers=2,
            angle_range=(-math.pi / 2.0, math.pi / 2.0),
            sort_output=True,
        )

        spectrum = torch.rand(B, N_g, requires_grad=True)
        pred_angles = peak_finder(spectrum)

        assert pred_angles.shape == (B, D)
        assert (pred_angles >= -math.pi / 2.0).all()
        assert (pred_angles <= math.pi / 2.0).all()

        # Check sorted order
        for b in range(B):
            assert pred_angles[b, 0] <= pred_angles[b, 1]

        # Verify gradient backpropagation to spectrum
        loss = pred_angles.sum()
        loss.backward()
        assert spectrum.grad is not None
        assert not torch.isnan(spectrum.grad).any()
        assert (spectrum.grad.abs() > 0.0).any()

    def test_classical_peak_finder_accuracy(self):
        grid = torch.linspace(-math.pi / 2.0, math.pi / 2.0, 181)
        finder = ClassicalPeakFinder(grid=grid, num_sources=2, refine_peaks=True)

        # Synthesize spectrum with 2 distinct Gaussian peaks at -0.3 and 0.2 rad
        true_peaks = [-0.3, 0.2]
        spec = (
            torch.exp(-0.5 * ((grid - true_peaks[0]) / 0.05) ** 2)
            + torch.exp(-0.5 * ((grid - true_peaks[1]) / 0.05) ** 2)
        )

        est = finder(spec)
        assert est.shape == (2,)
        assert math.isclose(est[0].item(), true_peaks[0], abs_tol=0.03)
        assert math.isclose(est[1].item(), true_peaks[1], abs_tol=0.03)

    def test_classical_peak_finder_differentiable_mode(self):
        grid = torch.linspace(-math.pi / 2.0, math.pi / 2.0, 181)
        finder = ClassicalPeakFinder(
            grid=grid,
            num_sources=2,
            differentiable=True,
            temperature=0.05,
        )

        spec = (
            torch.exp(-0.5 * ((grid - (-0.2)) / 0.05) ** 2)
            + torch.exp(-0.5 * ((grid - 0.3) / 0.05) ** 2)
        )
        spec = spec.unsqueeze(0).requires_grad_(True)

        est = finder(spec)
        assert est.shape == (1, 2)

        loss = est.sum()
        loss.backward()
        assert spec.grad is not None
        assert not torch.isnan(spec.grad).any()


# ==============================================================================
# 4. Deep Augmented MUSIC (DA-MUSIC) Unified Pipeline Tests
# ==============================================================================

class TestDeepAugmentedMUSIC:
    """Verifies end-to-end forward pass, intermediate inspection, and autograd gradient flow."""

    def test_forward_pass_gru_mlp(self, ula, synthetic_batch):
        model = DeepAugmentedMUSIC(
            array=ula,
            num_sources=2,
            covariance_estimator="gru",
            peak_finder="mlp",
            use_soft_weights=False,
        )

        pred_angles = model(synthetic_batch.X)
        assert pred_angles.shape == (synthetic_batch.batch_size, 2)
        assert (pred_angles >= -math.pi / 2.0).all()
        assert (pred_angles <= math.pi / 2.0).all()

    def test_forward_pass_attention_mlp(self, ula, synthetic_batch):
        model = DeepAugmentedMUSIC(
            array=ula,
            num_sources=2,
            covariance_estimator="attention",
            peak_finder="mlp",
            use_soft_weights=False,
        )

        pred_angles = model(synthetic_batch.X)
        assert pred_angles.shape == (synthetic_batch.batch_size, 2)

    def test_forward_pass_sample_classical(self, ula, synthetic_batch):
        model = DeepAugmentedMUSIC(
            array=ula,
            num_sources=2,
            covariance_estimator="sample",
            peak_finder="classical",
        )

        pred_angles = model(synthetic_batch.X)
        assert pred_angles.shape == (synthetic_batch.batch_size, 2)

    def test_intermediate_inspection(self, ula, synthetic_batch):
        """Verifies return_full=True returns all intermediate representations in DAMusicOutput."""
        model = DeepAugmentedMUSIC(
            array=ula,
            num_sources=2,
            covariance_estimator="gru",
            peak_finder="mlp",
            use_soft_weights=True,
        )

        out = model(synthetic_batch.X, return_full=True)
        assert isinstance(out, DAMusicOutput)
        assert out.angles.shape == (synthetic_batch.batch_size, 2)
        assert out.spectrum.shape == (synthetic_batch.batch_size, len(model.grid))
        assert out.grid.shape == (len(model.grid),)
        assert out.covariance.shape == (synthetic_batch.batch_size, ula.num_sensors, ula.num_sensors)
        assert out.eigenvalues.shape == (synthetic_batch.batch_size, ula.num_sensors)
        assert out.eigenvectors.shape == (synthetic_batch.batch_size, ula.num_sensors, ula.num_sensors)
        assert out.noise_subspace.shape == (synthetic_batch.batch_size, ula.num_sensors, ula.num_sensors)
        assert out.soft_weights is not None
        assert out.soft_weights.shape == (synthetic_batch.batch_size, ula.num_sensors)
        assert out.source_count_logits is not None
        assert out.source_count_logits.shape == (synthetic_batch.batch_size, ula.num_sensors - 1)

    def test_end_to_end_differentiability_and_gradient_flow(self, ula, synthetic_batch):
        """CRITICAL: Tests full end-to-end differentiability:

        loss = criterion(pred_angles, true_angles)
        loss.backward()

        Verifies that gradients propagate through the entire pipeline:
            Peak Finder -> Spatial Spectrum -> Stable EVD -> GRU CovNet
        without NaNs or broken computation graphs.
        """
        model = DeepAugmentedMUSIC(
            array=ula,
            num_sources=2,
            covariance_estimator="gru",
            peak_finder="mlp",
            use_soft_weights=True,
        )

        X = synthetic_batch.X.clone()
        true_angles = synthetic_batch.angles

        pred_angles = model(X, num_sources=2)
        criterion = PermutationInvariantRMSPE()
        loss = criterion(pred_angles, true_angles)

        assert not torch.isnan(loss)
        assert not torch.isinf(loss)
        assert loss.item() > 0.0

        # Execute backpropagation through entire computational graph
        loss.backward()

        # 1. Verify gradients on peak finder parameters
        pf_grad_found = False
        for name, param in model.peak_finder.named_parameters():
            if param.requires_grad and param.grad is not None:
                assert not torch.isnan(param.grad).any(), f"NaN grad in peak_finder: {name}"
                if param.grad.abs().sum() > 0:
                    pf_grad_found = True
        assert pf_grad_found, "Peak finder has zero gradient!"

        # 2. Verify gradients on soft subspace weighting network
        subspace_grad_found = False
        for name, param in model.subspace_extractor.soft_weight_mlp.named_parameters():
            if param.requires_grad and param.grad is not None:
                assert not torch.isnan(param.grad).any(), f"NaN grad in subspace_extractor: {name}"
                if param.grad.abs().sum() > 0:
                    subspace_grad_found = True
        assert subspace_grad_found, "Subspace soft-weighting network has zero gradient!"

        # 3. Verify gradients on GRU covariance estimator
        cov_grad_found = False
        for name, param in model.covariance_estimator.named_parameters():
            if param.requires_grad and param.grad is not None:
                assert not torch.isnan(param.grad).any(), f"NaN grad in covariance_estimator: {name}"
                if param.grad.abs().sum() > 0:
                    cov_grad_found = True
        assert cov_grad_found, "Covariance estimator has zero gradient!"

    def test_attention_cov_end_to_end_differentiability(self, ula, synthetic_batch):
        """Verifies end-to-end backprop with Transformer Attention covariance estimator."""
        model = DeepAugmentedMUSIC(
            array=ula,
            num_sources=2,
            covariance_estimator="attention",
            peak_finder="mlp",
            use_soft_weights=True,
        )

        pred_angles = model(synthetic_batch.X, num_sources=2)
        loss = PermutationInvariantRMSPE()(pred_angles, synthetic_batch.angles)
        loss.backward()

        assert not torch.isnan(loss)

        # Check that attention parameters have non-zero, non-NaN gradients
        attn_grad_found = False
        for name, param in model.covariance_estimator.named_parameters():
            if param.requires_grad and param.grad is not None:
                assert not torch.isnan(param.grad).any(), f"NaN grad in attention covariance: {name}"
                if param.grad.abs().sum() > 0:
                    attn_grad_found = True
        assert attn_grad_found, "Attention covariance estimator has zero gradient!"
