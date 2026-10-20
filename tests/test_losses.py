"""Unit tests and mathematical verification for DoA loss functions in DA-MUSIC.

Verifies:
1. `wrap_angle` periodic wrapping behavior across modular boundaries.
2. `PermutationInvariantRMSPE`:
   - Exact mathematical evaluation on known analytical angles.
   - Strict permutation invariance: any permutation of predicted or true angles
     yields identical loss values.
   - Unbroken autograd differentiability: gradients are non-zero, finite, and point
     in the direction reducing error.
   - Equivalence of brute-force and Hungarian matching algorithms for D <= 4.
   - Correct scaling with Hungarian matching for D > 4.
   - Reductions: 'mean', 'sum', 'none'.
   - Degrees mode: period = 180° / 360°.
"""

import math
import pytest
import torch

from src.losses import PermutationInvariantRMSPE, wrap_angle


class TestWrapAngle:
    """Tests for modular angular difference wrapping."""

    def test_within_interval(self):
        # Within [-pi/2, pi/2), value should be unchanged
        diff = torch.tensor([-0.5, 0.0, 0.5], dtype=torch.float32)
        wrapped = wrap_angle(diff, period=math.pi)
        assert torch.allclose(diff, wrapped, atol=1e-6)

    def test_positive_wrapping(self):
        # 0.9 * pi should wrap to -0.1 * pi for period pi
        diff = torch.tensor([0.9 * math.pi], dtype=torch.float32)
        wrapped = wrap_angle(diff, period=math.pi)
        expected = torch.tensor([-0.1 * math.pi], dtype=torch.float32)
        assert torch.allclose(wrapped, expected, atol=1e-5)

    def test_negative_wrapping(self):
        # -0.9 * pi should wrap to +0.1 * pi for period pi
        diff = torch.tensor([-0.9 * math.pi], dtype=torch.float32)
        wrapped = wrap_angle(diff, period=math.pi)
        expected = torch.tensor([0.1 * math.pi], dtype=torch.float32)
        assert torch.allclose(wrapped, expected, atol=1e-5)

    def test_full_circle_period(self):
        # For period 2*pi, 1.8*pi wraps to -0.2*pi
        diff = torch.tensor([1.8 * math.pi], dtype=torch.float32)
        wrapped = wrap_angle(diff, period=2.0 * math.pi)
        expected = torch.tensor([-0.2 * math.pi], dtype=torch.float32)
        assert torch.allclose(wrapped, expected, atol=1e-5)


class TestPermutationInvariantRMSPE:
    """Tests for PermutationInvariantRMSPE loss module."""

    def test_zero_loss_exact_match(self):
        loss_fn = PermutationInvariantRMSPE(period=math.pi)
        true_angles = torch.tensor([[-0.4, 0.1, 0.5]], dtype=torch.float32)
        pred_angles = torch.tensor([[-0.4, 0.1, 0.5]], dtype=torch.float32)

        loss = loss_fn(pred_angles, true_angles)
        assert loss.item() < 1e-4

    def test_permutation_invariance_pred(self):
        loss_fn = PermutationInvariantRMSPE(period=math.pi)
        true_angles = torch.tensor([[-0.3, 0.2, 0.6]], dtype=torch.float32)

        # Different permutations of the same predicted angles
        pred_1 = torch.tensor([[-0.32, 0.18, 0.61]], dtype=torch.float32)
        pred_2 = torch.tensor([[0.18, 0.61, -0.32]], dtype=torch.float32)
        pred_3 = torch.tensor([[0.61, -0.32, 0.18]], dtype=torch.float32)

        loss_1 = loss_fn(pred_1, true_angles)
        loss_2 = loss_fn(pred_2, true_angles)
        loss_3 = loss_fn(pred_3, true_angles)

        assert torch.allclose(loss_1, loss_2, atol=1e-6)
        assert torch.allclose(loss_1, loss_3, atol=1e-6)

    def test_permutation_invariance_true(self):
        loss_fn = PermutationInvariantRMSPE(period=math.pi)
        pred_angles = torch.tensor([[-0.3, 0.2, 0.6]], dtype=torch.float32)

        true_1 = torch.tensor([[-0.3, 0.2, 0.6]], dtype=torch.float32)
        true_2 = torch.tensor([[0.6, -0.3, 0.2]], dtype=torch.float32)

        loss_1 = loss_fn(pred_angles, true_1)
        loss_2 = loss_fn(pred_angles, true_2)

        assert torch.allclose(loss_1, loss_2, atol=1e-6)

    def test_autograd_gradients_flow_and_decrease_loss(self):
        """CRITICAL: Verifies autograd continuity and gradient descent optimization."""
        loss_fn = PermutationInvariantRMSPE(period=math.pi)
        true_angles = torch.tensor([[-0.4, 0.3]], dtype=torch.float32)

        # Initial prediction intentionally permuted and displaced:
        # source 0 at 0.35 (true is 0.3, error +0.05)
        # source 1 at -0.45 (true is -0.4, error -0.05)
        pred_angles = torch.tensor([[0.35, -0.45]], dtype=torch.float32, requires_grad=True)

        initial_loss = loss_fn(pred_angles, true_angles)
        initial_loss.backward()

        assert pred_angles.grad is not None
        assert not torch.isnan(pred_angles.grad).any()
        assert not (pred_angles.grad == 0).all()

        # Step in direction of negative gradient
        lr = 0.05
        with torch.no_grad():
            updated_pred = pred_angles - lr * pred_angles.grad
            updated_loss = loss_fn(updated_pred, true_angles)

        # Updated loss must be strictly lower than initial loss
        assert updated_loss < initial_loss

    def test_hungarian_and_brute_force_equivalence(self):
        """Verifies that Hungarian matching and brute force give identical losses and gradients for D <= 4."""
        fn_brute = PermutationInvariantRMSPE(period=math.pi, method="brute_force")
        fn_hung = PermutationInvariantRMSPE(period=math.pi, method="hungarian")

        B, D = 4, 3
        torch.manual_seed(42)
        true_angles = torch.rand(B, D) * 1.4 - 0.7  # in [-0.7, 0.7]

        # Shift and permute predictions
        pred_base = true_angles + 0.03 * torch.randn(B, D)
        pred_angles_1 = pred_base[:, [1, 2, 0]].clone().detach().requires_grad_(True)
        pred_angles_2 = pred_base[:, [1, 2, 0]].clone().detach().requires_grad_(True)

        loss_brute = fn_brute(pred_angles_1, true_angles)
        loss_hung = fn_hung(pred_angles_2, true_angles)

        assert torch.allclose(loss_brute, loss_hung, atol=1e-5)

        loss_brute.backward()
        loss_hung.backward()

        assert torch.allclose(pred_angles_1.grad, pred_angles_2.grad, atol=1e-5)

    def test_large_source_count_hungarian(self):
        """Verifies Hungarian matching for D=6 (where brute-force would require 720 perms)."""
        loss_fn = PermutationInvariantRMSPE(period=math.pi, method="hungarian")
        B, D = 2, 6
        torch.manual_seed(101)
        true_angles = torch.linspace(-0.6, 0.6, D).unsqueeze(0).expand(B, -1)

        # Reverse order with small perturbation
        pred_angles = torch.flip(true_angles, dims=[-1]) + 0.01 * torch.randn(B, D)
        pred_angles.requires_grad_(True)

        loss = loss_fn(pred_angles, true_angles)
        loss.backward()

        assert loss.item() < 0.05
        assert pred_angles.grad is not None
        assert not torch.isnan(pred_angles.grad).any()

    def test_reductions(self):
        loss_mean = PermutationInvariantRMSPE(reduction="mean")
        loss_sum = PermutationInvariantRMSPE(reduction="sum")
        loss_none = PermutationInvariantRMSPE(reduction="none")

        true_angles = torch.tensor([[-0.2, 0.4], [0.1, -0.3]], dtype=torch.float32)
        pred_angles = torch.tensor([[-0.22, 0.41], [0.12, -0.28]], dtype=torch.float32)

        out_none = loss_none(pred_angles, true_angles)
        out_mean = loss_mean(pred_angles, true_angles)
        out_sum = loss_sum(pred_angles, true_angles)

        assert out_none.shape == (2,)
        assert math.isclose(out_mean.item(), out_none.mean().item(), rel_tol=1e-5)
        assert math.isclose(out_sum.item(), out_none.sum().item(), rel_tol=1e-5)

    def test_1d_input_handling(self):
        loss_fn = PermutationInvariantRMSPE()
        true_1d = torch.tensor([-0.3, 0.2])
        pred_1d = torch.tensor([0.21, -0.29])

        loss = loss_fn(pred_1d, true_1d)
        assert loss.ndim == 0
        assert loss.item() < 0.02

    def test_degrees_mode(self):
        loss_deg = PermutationInvariantRMSPE(degrees=True)
        true_deg = torch.tensor([[10.0, -45.0]])
        pred_deg = torch.tensor([[-44.0, 11.0]], requires_grad=True)

        loss = loss_deg(pred_deg, true_deg)
        # Expected error: sqrt(0.5 * (1^2 + 1^2)) = 1.0 deg
        assert math.isclose(loss.item(), 1.0, abs_tol=1e-3)
        loss.backward()
        assert pred_deg.grad is not None
