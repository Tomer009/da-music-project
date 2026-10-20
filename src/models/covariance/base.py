"""Base class and common interfaces for spatial covariance estimators in DA-MUSIC.

Provides the `BaseCovarianceEstimator` abstract base class defining standard
interfaces for estimating spatial covariance matrices $\\tilde{R} \\in \\mathbb{C}^{M \\times M}$
from array snapshots $X \\in \\mathbb{C}^{M \\times T}$ with strict Hermitian Positive
Semi-Definite (PSD) verification and PyTorch autograd compatibility.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Tuple, Union, Optional
import torch
import torch.nn as nn


class BaseCovarianceEstimator(nn.Module, ABC):
    """Abstract base class for spatial covariance estimators.

    Estimates spatial covariance matrices $\\tilde{R} \\in \\mathbb{C}^{B \\times M \\times M}$
    from multi-channel sensor measurements $X \\in \\mathbb{C}^{B \\times M \\times T}$.

    Parameters
    ----------
    num_sensors : int
        Number of array sensor elements $M \\ge 2$.
    eps : float, default=1e-5
        Small positive constant for diagonal loading and numerical conditioning:
        $\\tilde{R} \\leftarrow \\tilde{R} + \\epsilon I$.
    """

    def __init__(self, num_sensors: int, eps: float = 1e-5) -> None:
        super().__init__()
        if num_sensors < 2:
            raise ValueError(f"num_sensors must be at least 2, got {num_sensors}.")
        self.num_sensors = int(num_sensors)
        self.eps = float(eps)

    def _prepare_input(self, X: torch.Tensor) -> Tuple[torch.Tensor, bool]:
        """Validates and standardizes input measurement tensor dimensions.

        Parameters
        ----------
        X : torch.Tensor
            Measurement tensor of shape `(B, M, T)` or `(M, T)`.

        Returns
        -------
        X_batched : torch.Tensor
            Batched measurement tensor of shape `(B, M, T)`.
        was_2d : bool
            True if the original input was unbatched `(M, T)`.
        """
        if X.ndim == 2:
            X_batched = X.unsqueeze(0)
            was_2d = True
        elif X.ndim == 3:
            X_batched = X
            was_2d = False
        else:
            raise ValueError(
                f"Expected 2D (M, T) or 3D (B, M, T) measurements, got tensor with shape {X.shape}."
            )

        M = X_batched.shape[1]
        # In case real representation with 2*M channels was passed directly
        if M != self.num_sensors and M != 2 * self.num_sensors:
            raise ValueError(
                f"Input channel dimension {M} does not match expected num_sensors {self.num_sensors} "
                f"(or real-stacked 2 * num_sensors = {2 * self.num_sensors})."
            )

        return X_batched, was_2d

    def _restore_output(self, R: torch.Tensor, was_2d: bool) -> torch.Tensor:
        """Restores output covariance shape if input was unbatched."""
        return R.squeeze(0) if was_2d else R

    @abstractmethod
    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """Estimates spatial covariance matrix $\\tilde{R}$ from measurements $X$.

        Parameters
        ----------
        X : torch.Tensor
            Array sensor measurements of shape `(B, M, T)` or `(M, T)`.
            May be complex (`torch.complex64` / `torch.complex128`) or real `(B, 2*M, T)`
            representing concatenated real and imaginary parts.

        Returns
        -------
        R : torch.Tensor
            Estimated spatial covariance matrix of shape `(B, M, M)` or `(M, M)`.
            Guaranteed complex Hermitian positive semidefinite.
        """
        raise NotImplementedError

    @staticmethod
    def is_hermitian(R: torch.Tensor, atol: float = 1e-4) -> torch.Tensor:
        """Verifies whether estimated covariance matrices are conjugate symmetric: $R = R^H$.

        Parameters
        ----------
        R : torch.Tensor
            Covariance matrix of shape `(B, M, M)` or `(M, M)`.
        atol : float, default=1e-4
            Absolute tolerance for difference $\\|R - R^H\\|_\\infty$.

        Returns
        -------
        hermitian : torch.Tensor
            Boolean tensor of shape `(B,)` (or scalar boolean for unbatched input).
        """
        R_batched = R.unsqueeze(0) if R.ndim == 2 else R
        diff = torch.norm(R_batched - R_batched.mH, p=float("inf"), dim=(-2, -1))
        res = diff <= atol
        return res.squeeze(0) if R.ndim == 2 else res

    @staticmethod
    def is_psd(R: torch.Tensor, tol: float = -1e-5) -> torch.Tensor:
        """Verifies whether estimated covariance matrices are positive semi-definite: $\\lambda_i \\ge 0$.

        Parameters
        ----------
        R : torch.Tensor
            Covariance matrix of shape `(B, M, M)` or `(M, M)`.
        tol : float, default=-1e-5
            Tolerance threshold for smallest eigenvalue to accommodate machine precision.

        Returns
        -------
        psd : torch.Tensor
            Boolean tensor of shape `(B,)` (or scalar boolean for unbatched input).
        """
        R_batched = R.unsqueeze(0) if R.ndim == 2 else R
        eigvals = torch.linalg.eigvalsh(R_batched)  # (B, M) real ascending
        min_eigvals = eigvals[:, 0]
        res = min_eigvals >= tol
        return res.squeeze(0) if R.ndim == 2 else res
