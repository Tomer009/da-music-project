"""Classical sample covariance estimator module for DA-MUSIC.

Provides the `SampleCovarianceEstimator` computing the empirical spatial covariance matrix:
$$\\hat{R} = \\frac{1}{T} X X^H + \\epsilon I$$
serving as a classical baseline, benchmark, and building block for neural estimators.
"""

from __future__ import annotations

from typing import Optional
import torch
import torch.nn as nn
from .base import BaseCovarianceEstimator


class SampleCovarianceEstimator(BaseCovarianceEstimator):
    """Empirical Sample Covariance Matrix (SCM) estimator.

    Computes the standard unbiased sample spatial covariance:
    $$\\hat{R} = \\frac{1}{T} X X^H + \\epsilon I$$
    where $X \\in \\mathbb{C}^{B \\times M \\times T}$ is the received array data.

    By construction, $\\hat{R}$ is strictly Hermitian and positive semi-definite (and strictly
    positive definite when diagonal loading $\\epsilon > 0$ or snapshots $T \\ge M$).

    Parameters
    ----------
    num_sensors : int
        Number of array sensor elements $M$.
    eps : float, default=1e-5
        Diagonal loading regularization coefficient $\\epsilon > 0$.
    """

    def __init__(self, num_sensors: int, eps: float = 1e-5) -> None:
        super().__init__(num_sensors=num_sensors, eps=eps)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """Computes sample spatial covariance matrix from array measurements.

        Parameters
        ----------
        X : torch.Tensor
            Measurement tensor of shape `(B, M, T)` or `(M, T)`.
            May be complex (`complex64`, `complex128`) or real `(B, 2*M, T)`
            with real and imaginary parts concatenated along channel dimension.

        Returns
        -------
        R : torch.Tensor
            Sample covariance matrix of shape `(B, M, M)` or `(M, M)`.
        """
        X_batched, was_2d = self._prepare_input(X)
        B, channels, T = X_batched.shape

        if T < 1:
            raise ValueError(f"Number of snapshots T must be >= 1, got T={T}.")

        # Convert real-stacked representations to complex
        if not torch.is_complex(X_batched):
            if channels == 2 * self.num_sensors:
                X_complex = torch.complex(
                    X_batched[:, : self.num_sensors, :],
                    X_batched[:, self.num_sensors :, :],
                )
            elif channels == self.num_sensors:
                # Real-only signal (e.g. seismic raw or baseband real)
                X_complex = torch.complex(
                    X_batched,
                    torch.zeros_like(X_batched),
                )
            else:
                raise ValueError(
                    f"Real input tensor has {channels} channels, expected {self.num_sensors} "
                    f"or {2 * self.num_sensors}."
                )
        else:
            X_complex = X_batched

        # Compute empirical covariance R = (1 / T) * X @ X^H
        R = torch.matmul(X_complex, X_complex.mH) / float(T)

        # Enforce exact Hermitian symmetry against floating point round-off:
        R = 0.5 * (R + R.mH)

        # Apply diagonal loading if eps > 0
        if self.eps > 0.0:
            eye = torch.eye(
                self.num_sensors,
                dtype=R.dtype,
                device=R.device,
            ).unsqueeze(0)
            R = R + self.eps * eye

        return self._restore_output(R, was_2d)
