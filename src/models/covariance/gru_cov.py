"""GRU-based spatial covariance estimator for DA-MUSIC.

Provides the `GRUCovarianceEstimator` implementing the modern, remediated recurrent surrogate
covariance estimator inspired by TVT23.

Critical Remediation
--------------------
In the legacy TVT23 TensorFlow implementation (`legacy_reference/models.py`), the GRU network
mapped snapshot sequences to an unconstrained real vector, reshaped it into real and imaginary
parts, and formed an unconstrained complex matrix:
    `yVal, yVec = tf.linalg.eig(tf.complex(yReal, yImag))`
This flawed construction suffered from three fatal issues:
1. Non-Hermitian: $R \\ne R^H$, resulting in complex eigenvalues with non-zero imaginary parts.
2. Indefinite: Eigenvalues could be arbitrarily negative, violating the physical definition
   of covariance $R = \\mathbb{E}[x x^H] \\succeq 0$.
3. Unstable Eigensolver: `tf.linalg.eig` has unstable backward gradients, causing training divergence.

In this implementation, Hermitian Positive Semi-Definiteness (PSD) is strictly enforced by construction:
- `"cholesky"` method: Parameterizes $R = L L^H + \\epsilon I$, where $L$ is a lower triangular
  complex matrix with strictly positive real diagonal entries $L_{ii} = \\operatorname{softplus}(\\hat{d}_i) + \\epsilon$.
- `"gram"` method: Parameterizes $R = A A^H + \\epsilon I$, where $A \\in \\mathbb{C}^{B \\times M \\times M}$
  is a general complex matrix predicted by the recurrent network.
Both parameterizations mathematically guarantee:
- Conjugate symmetry: $R = R^H$
- Strictly positive eigenvalues: $\\lambda_i > 0$ for all $i \\in \\{1, \\dots, M\\}$
- Smooth, stable autograd backpropagation through `torch.linalg.eigh`.
"""

from __future__ import annotations

from typing import Literal, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from .base import BaseCovarianceEstimator


class GRUCovarianceEstimator(BaseCovarianceEstimator):
    """GRU surrogate spatial covariance matrix estimator.

    Processes multi-snapshot array measurements $X \\in \\mathbb{C}^{B \\times M \\times T}$ through
    a gated recurrent neural network (GRU) and projects the recurrent representation into a
    structured Hermitian Positive Definite matrix $\\tilde{R} \\in \\mathbb{C}^{B \\times M \\times M}$.

    Parameters
    ----------
    num_sensors : int
        Number of array sensor elements $M \\ge 2$.
    hidden_dim : int, default=64
        Hidden dimension of the GRU cells.
    num_layers : int, default=2
        Number of stacked GRU recurrent layers.
    bidirectional : bool, default=False
        If True, uses a bidirectional GRU across snapshots.
    dropout : float, default=0.0
        Dropout probability applied between GRU layers.
    method : Literal["cholesky", "gram"], default="cholesky"
        Parameterization method guaranteeing Hermitian PSD:
        - `"cholesky"`: $R = L L^H + \\epsilon I$ with positive real diagonal.
        - `"gram"`: $R = A A^H + \\epsilon I$ with complex matrix $A$.
    eps : float, default=1e-4
        Diagonal loading coefficient $\\epsilon > 0$ ensuring strict positive definiteness.
    """

    def __init__(
        self,
        num_sensors: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        bidirectional: bool = False,
        dropout: float = 0.0,
        method: Literal["cholesky", "gram"] = "cholesky",
        eps: float = 1e-4,
    ) -> None:
        super().__init__(num_sensors=num_sensors, eps=eps)

        if method not in ("cholesky", "gram"):
            raise ValueError(f"method must be 'cholesky' or 'gram', got {method}.")

        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.bidirectional = bool(bidirectional)
        self.method = method

        # Input representation: snapshot real + imag concatenated -> 2 * M channels
        in_features = 2 * self.num_sensors
        self.input_norm = nn.LayerNorm(in_features)

        self.gru = nn.GRU(
            input_size=in_features,
            hidden_size=self.hidden_dim,
            num_layers=self.num_layers,
            batch_first=True,
            bidirectional=self.bidirectional,
            dropout=dropout if self.num_layers > 1 else 0.0,
        )

        num_directions = 2 if self.bidirectional else 1
        gru_out_dim = self.hidden_dim * num_directions
        # Aggregation concatenates last step and temporal mean
        agg_dim = 2 * gru_out_dim

        # Compute output dimensions required for parameterization
        M = self.num_sensors
        if self.method == "cholesky":
            # Diagonal: M real values (softplus)
            # Strictly lower triangular: M * (M - 1) / 2 complex entries = M * (M - 1) real values
            # Total parameters = M + M * (M - 1) = M^2
            self.num_diag = M
            self.num_tril = (M * (M - 1)) // 2
            out_dim = self.num_diag + 2 * self.num_tril
            # Precompute lower triangular indices
            tril_r, tril_c = torch.tril_indices(M, M, offset=-1)
            self.register_buffer("tril_r", tril_r)
            self.register_buffer("tril_c", tril_c)
            self.register_buffer("diag_idx", torch.arange(M))
        else:  # "gram"
            # General complex matrix A of shape (M, M) requires 2 * M^2 real values
            out_dim = 2 * M * M

        self.projection = nn.Sequential(
            nn.Linear(agg_dim, max(128, 2 * M * M)),
            nn.GELU(),
            nn.LayerNorm(max(128, 2 * M * M)),
            nn.Linear(max(128, 2 * M * M), out_dim),
        )

    def _build_cholesky(
        self,
        params: torch.Tensor,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Constructs lower triangular matrix L with strictly positive real diagonal."""
        M = self.num_sensors
        complex_dtype = torch.complex64 if dtype in (torch.float32, torch.complex64) else torch.complex128

        diag_raw = params[:, : self.num_diag]
        tril_real = params[:, self.num_diag : self.num_diag + self.num_tril]
        tril_imag = params[:, self.num_diag + self.num_tril :]

        # Diagonal entries are strictly positive real numbers
        diag_val = F.softplus(diag_raw) + self.eps

        # Construct complex lower-triangular matrix L
        L = torch.zeros((batch_size, M, M), dtype=complex_dtype, device=device)
        L[:, self.diag_idx, self.diag_idx] = diag_val.to(complex_dtype)
        if self.num_tril > 0:
            tril_complex = torch.complex(tril_real, tril_imag)
            L[:, self.tril_r, self.tril_c] = tril_complex

        return L

    def _build_gram(
        self,
        params: torch.Tensor,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Constructs general complex matrix A of shape (B, M, M)."""
        M = self.num_sensors
        complex_dtype = torch.complex64 if dtype in (torch.float32, torch.complex64) else torch.complex128

        real_part = params[:, : M * M].view(batch_size, M, M)
        imag_part = params[:, M * M :].view(batch_size, M, M)
        A = torch.complex(real_part, imag_part).to(dtype=complex_dtype, device=device)
        return A

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """Estimates spatial covariance matrix from array snapshots.

        Parameters
        ----------
        X : torch.Tensor
            Measurement tensor of shape `(B, M, T)` or `(M, T)`.
            May be complex (`torch.complex64` / `torch.complex128`) or real `(B, 2*M, T)`.

        Returns
        -------
        R : torch.Tensor
            Estimated spatial covariance matrix of shape `(B, M, M)` or `(M, M)`.
            Guaranteed Hermitian Positive Semi-Definite.
        """
        X_batched, was_2d = self._prepare_input(X)
        B, channels, T = X_batched.shape

        # Format input to (B, T, 2*M) real feature sequence
        if torch.is_complex(X_batched):
            real_part = X_batched.real  # (B, M, T)
            imag_part = X_batched.imag  # (B, M, T)
            features = torch.cat([real_part, imag_part], dim=1)  # (B, 2*M, T)
        else:
            if channels == 2 * self.num_sensors:
                features = X_batched
            elif channels == self.num_sensors:
                features = torch.cat([X_batched, torch.zeros_like(X_batched)], dim=1)
            else:
                raise ValueError(
                    f"Unexpected number of channels {channels}, expected {self.num_sensors} "
                    f"or {2 * self.num_sensors}."
                )

        # Transpose to sequence format: (B, T, 2*M)
        seq = features.permute(0, 2, 1)
        seq_norm = self.input_norm(seq)

        # Recurrent GRU forward pass
        gru_out, _ = self.gru(seq_norm)  # (B, T, hidden_dim * num_dirs)

        # Spatio-temporal aggregation: combine final state and temporal mean
        final_state = gru_out[:, -1, :]  # (B, H)
        mean_state = torch.mean(gru_out, dim=1)  # (B, H)
        aggregated = torch.cat([final_state, mean_state], dim=-1)  # (B, 2*H)

        # Predict matrix parameters
        params = self.projection(aggregated)

        # Construct Hermitian Positive Definite matrix R
        M = self.num_sensors
        eye = torch.eye(M, dtype=torch.complex64, device=X.device).unsqueeze(0)

        if self.method == "cholesky":
            L = self._build_cholesky(params, batch_size=B, device=X.device, dtype=X.dtype)
            # R = L @ L^H + eps * I
            R = torch.matmul(L, L.mH) + self.eps * eye
        else:  # "gram"
            A = self._build_gram(params, batch_size=B, device=X.device, dtype=X.dtype)
            # R = A @ A^H + eps * I
            R = torch.matmul(A, A.mH) + self.eps * eye

        # Enforce exact Hermitian symmetry against floating-point roundoff
        R = 0.5 * (R + R.mH)

        return self._restore_output(R, was_2d)
