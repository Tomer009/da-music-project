"""Loss functions for Direction of Arrival (DoA) estimation in DA-MUSIC.

Provides permutation-invariant periodic root mean square periodic error (RMSPE)
and related spatial angle loss metrics with full PyTorch autograd differentiability.
"""

from __future__ import annotations

from typing import Optional, Union, Sequence, Literal
import itertools
import math
import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import linear_sum_assignment


def wrap_angle(diff: torch.Tensor, period: float = math.pi) -> torch.Tensor:
    """Wraps angular difference into the symmetric interval `[-period / 2, period / 2)`.

    $$\\bmod_\\beta(\\Delta) = ((\\Delta + \\beta / 2) \\bmod \\beta) - \\beta / 2$$

    Parameters
    ----------
    diff : torch.Tensor
        Angular difference tensor $\\Delta = \\theta - \\hat{\\theta}$.
    period : float, default=math.pi
        Angular periodicity $\\beta$ in radians ($\\pi$ for broadside angles $[-\\pi/2, \\pi/2]$,
        $2\\pi$ for full azimuth $[-\\pi, \\pi]$ or $[0, 2\\pi)$).

    Returns
    -------
    wrapped : torch.Tensor
        Wrapped angular difference in `[-period / 2, period / 2)`.
    """
    return torch.remainder(diff + period / 2.0, period) - period / 2.0


class PermutationInvariantRMSPE(nn.Module):
    """Permutation-Invariant Root Mean Square Periodic Error (RMSPE).

    Given ground-truth directions $\\theta \\in [-\\pi/2, \\pi/2]^D$ and predicted directions
    $\\hat{\\theta} \\in [-\\pi/2, \\pi/2]^D$, calculates the minimal periodic error across all
    source order permutations:

    $$\\text{RMSPE}(\\theta, \\hat{\\theta}) = \\min_{P \\in \\mathcal{P}_D} \\sqrt{\\frac{1}{D} \\sum_{d=1}^D (\\bmod_\\beta(\\theta_d - (P\\hat{\\theta})_d))^2}$$

    Unlike flawed legacy implementations that convert tensors to NumPy lists and destroy
    the computational graph, this module strictly preserves autograd continuity:
    gradients $\\nabla_{\\hat{\\theta}} \\mathcal{L}$ flow smoothly through the matched
    angles without graph disconnection or NaN singularities.

    Parameters
    ----------
    period : float, default=math.pi
        Periodicity $\\beta$ in radians (default $\\pi$ for broadside angles $[-\\pi/2, \\pi/2]$).
    reduction : Literal["mean", "sum", "none"], default="mean"
        Batch reduction strategy.
    method : Literal["auto", "brute_force", "hungarian"], default="auto"
        Permutation assignment method:
        - `"auto"`: pure tensor brute-force on GPU/CPU for $D \\le 4$ ($D! \\le 24$);
          Hungarian assignment via SciPy for $D > 4$.
        - `"brute_force"`: evaluate all $D!$ permutations vectorized over tensors.
        - `"hungarian"`: optimal bipartite matching via SciPy's Hungarian algorithm.
    eps : float, default=1e-10
        Numerical stability epsilon inside the square root to avoid zero-division gradients.
    degrees : bool, default=False
        If True, angles are interpreted in degrees instead of radians (period is scaled to 180° or 360°).
    """

    def __init__(
        self,
        period: Optional[float] = None,
        reduction: Literal["mean", "sum", "none"] = "mean",
        method: Literal["auto", "brute_force", "hungarian"] = "auto",
        eps: float = 1e-10,
        degrees: bool = False,
    ) -> None:
        super().__init__()
        if degrees:
            self.period = 180.0 if period is None else float(period)
        else:
            self.period = math.pi if period is None else float(period)

        self.reduction = reduction
        self.method = method
        self.eps = float(eps)
        self.degrees = degrees

        # Cache permutation index tensors for small D
        self._permutation_cache: dict[int, torch.Tensor] = {}

    def _get_permutations(self, D: int, device: torch.device) -> torch.Tensor:
        """Retrieves or precomputes all D! permutations as an index tensor (D!, D)."""
        if D not in self._permutation_cache or self._permutation_cache[D].device != device:
            perms = list(itertools.permutations(range(D)))
            perms_tensor = torch.tensor(perms, dtype=torch.int64, device=device)
            self._permutation_cache[D] = perms_tensor
        return self._permutation_cache[D]

    def forward(
        self,
        pred_angles: torch.Tensor,
        true_angles: torch.Tensor,
    ) -> torch.Tensor:
        """Computes differentiable permutation-invariant RMSPE.

        Parameters
        ----------
        pred_angles : torch.Tensor
            Estimated source angles of shape `(B, D)` or `(D,)`.
        true_angles : torch.Tensor
            Ground truth source angles of shape `(B, D)` or `(D,)`.

        Returns
        -------
        loss : torch.Tensor
            Scalar loss if reduction is 'mean' or 'sum', or tensor of shape `(B,)` if 'none'.
        """
        if not isinstance(pred_angles, torch.Tensor) or not isinstance(true_angles, torch.Tensor):
            raise TypeError("Both pred_angles and true_angles must be torch.Tensor instances.")

        squeeze_output = False
        if pred_angles.ndim == 1 and true_angles.ndim == 1:
            pred_angles = pred_angles.unsqueeze(0)
            true_angles = true_angles.unsqueeze(0)
            squeeze_output = True
        elif pred_angles.ndim != 2 or true_angles.ndim != 2:
            raise ValueError(
                f"Expected 1D or 2D angle tensors (B, D), got {pred_angles.shape} and {true_angles.shape}."
            )

        if pred_angles.shape != true_angles.shape:
            raise ValueError(
                f"Shape mismatch: pred_angles {pred_angles.shape} != true_angles {true_angles.shape}."
            )

        B, D = pred_angles.shape
        if D == 0:
            return torch.tensor(0.0, device=pred_angles.device, dtype=pred_angles.dtype)

        # Decide solver method
        use_brute_force = (
            self.method == "brute_force"
            or (self.method == "auto" and D <= 4)
        )

        if use_brute_force:
            rmspe = self._solve_brute_force(pred_angles, true_angles, B, D)
        else:
            rmspe = self._solve_hungarian(pred_angles, true_angles, B, D)

        if squeeze_output and self.reduction == "none":
            rmspe = rmspe.squeeze(0)

        if self.reduction == "mean":
            return rmspe.mean()
        elif self.reduction == "sum":
            return rmspe.sum()
        elif self.reduction == "none":
            return rmspe
        else:
            raise ValueError(f"Unknown reduction: {self.reduction}. Use 'mean', 'sum', or 'none'.")

    def _solve_brute_force(
        self,
        pred_angles: torch.Tensor,
        true_angles: torch.Tensor,
        B: int,
        D: int,
    ) -> torch.Tensor:
        """Pure vectorized tensor evaluation across all D! permutations."""
        perms = self._get_permutations(D, pred_angles.device)  # (D!, D)
        num_perms = perms.shape[0]

        # pred_angles: (B, D) -> permute: (B, num_perms, D)
        # Using indexing: pred_angles[:, perms] has shape (B, num_perms, D)
        pred_perms = pred_angles[:, perms]

        # true_angles: (B, 1, D)
        true_expanded = true_angles.unsqueeze(1)

        # Wrap angular difference
        diff = wrap_angle(true_expanded - pred_perms, self.period)

        # Mean squared periodic error across D sources for each permutation: (B, num_perms)
        sq_err = torch.mean(diff ** 2, dim=-1)

        # RMSPE across permutations: (B, num_perms)
        rmspe_perms = torch.sqrt(sq_err + self.eps)

        # Minimum across permutations: (B,)
        min_rmspe, _ = torch.min(rmspe_perms, dim=-1)
        return min_rmspe

    def _solve_hungarian(
        self,
        pred_angles: torch.Tensor,
        true_angles: torch.Tensor,
        B: int,
        D: int,
    ) -> torch.Tensor:
        """Optimal bipartite matching using SciPy Hungarian assignment while preserving autograd."""
        # Pairwise squared wrapped angular difference matrix: (B, D_true, D_pred)
        # true_angles: (B, D, 1), pred_angles: (B, 1, D)
        pairwise_diff = wrap_angle(
            true_angles.unsqueeze(2) - pred_angles.unsqueeze(1),
            self.period,
        )
        cost_matrix = (pairwise_diff ** 2).detach().cpu().numpy()

        col_indices = np.zeros((B, D), dtype=np.int64)
        for b in range(B):
            row_ind, col_ind = linear_sum_assignment(cost_matrix[b])
            col_indices[b] = col_ind[np.argsort(row_ind)]

        col_indices_t = torch.from_numpy(col_indices).to(device=pred_angles.device)

        # Gather matched predictions while retaining autograd graph:
        # matched_pred[b, d] = pred_angles[b, col_indices[b, d]]
        matched_pred = torch.gather(pred_angles, dim=1, index=col_indices_t)

        # Compute RMSPE on matched predictions
        diff = wrap_angle(true_angles - matched_pred, self.period)
        mean_sq = torch.mean(diff ** 2, dim=-1)
        return torch.sqrt(mean_sq + self.eps)
