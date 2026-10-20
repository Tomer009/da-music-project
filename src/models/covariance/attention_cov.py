"""Spatio-temporal attention covariance estimator for DA-MUSIC.

Provides the `SpatioTemporalAttentionCovariance` architecture utilizing multi-head
self-attention across temporal snapshots and sensor channels to produce a structured,
Hermitian Positive Definite spatial covariance matrix.
"""

from __future__ import annotations

from typing import Literal, Optional, Tuple
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from .base import BaseCovarianceEstimator


class SpatioTemporalAttentionCovariance(BaseCovarianceEstimator):
    """Transformer / Attention-based spatial covariance estimator.

    Uses Multi-Head Self-Attention across temporal snapshots to dynamically weigh informative
    snapshots and model non-stationary, coherent, or colored noise conditions, followed by
    cross-channel spatial projection into a guaranteed Hermitian Positive Definite matrix:
    $$\\tilde{R} = L L^H + \\epsilon I \\quad \\text{or} \\quad \\tilde{R} = A A^H + \\epsilon I$$

    Parameters
    ----------
    num_sensors : int
        Number of array sensor elements $M \\ge 2$.
    d_model : int, default=64
        Transformer embedding dimension.
    nhead : int, default=4
        Number of attention heads in multi-head self-attention.
    num_layers : int, default=2
        Number of transformer encoder layers.
    dim_feedforward : int, default=128
        Dimension of feedforward network within transformer blocks.
    dropout : float, default=0.0
        Dropout probability.
    method : Literal["cholesky", "gram"], default="cholesky"
        Hermitian PSD parameterization method.
    eps : float, default=1e-4
        Diagonal loading coefficient $\\epsilon > 0$.
    """

    def __init__(
        self,
        num_sensors: int,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.0,
        method: Literal["cholesky", "gram"] = "cholesky",
        eps: float = 1e-4,
    ) -> None:
        super().__init__(num_sensors=num_sensors, eps=eps)

        if method not in ("cholesky", "gram"):
            raise ValueError(f"method must be 'cholesky' or 'gram', got {method}.")

        self.d_model = int(d_model)
        self.nhead = int(nhead)
        self.num_layers = int(num_layers)
        self.method = method

        # Input projection: 2*M features (real + imag per snapshot) -> d_model
        in_features = 2 * self.num_sensors
        self.input_proj = nn.Linear(in_features, self.d_model)

        # Transformer encoder across temporal snapshots
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=self.nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=self.num_layers,
            enable_nested_tensor=False,
        )

        # Learned attention pooling query across temporal tokens
        self.pool_query = nn.Parameter(torch.randn(1, 1, self.d_model) * 0.02)
        self.pool_attn = nn.MultiheadAttention(
            embed_dim=self.d_model,
            num_heads=self.nhead,
            batch_first=True,
        )

        # Output parameterization dimensions
        M = self.num_sensors
        if self.method == "cholesky":
            self.num_diag = M
            self.num_tril = (M * (M - 1)) // 2
            out_dim = self.num_diag + 2 * self.num_tril
            tril_r, tril_c = torch.tril_indices(M, M, offset=-1)
            self.register_buffer("tril_r", tril_r)
            self.register_buffer("tril_c", tril_c)
            self.register_buffer("diag_idx", torch.arange(M))
        else:
            out_dim = 2 * M * M

        self.projection = nn.Sequential(
            nn.Linear(self.d_model, max(128, 2 * M * M)),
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

        diag_val = F.softplus(diag_raw) + self.eps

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
        return torch.complex(real_part, imag_part).to(dtype=complex_dtype, device=device)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """Estimates spatial covariance matrix from array snapshots.

        Parameters
        ----------
        X : torch.Tensor
            Measurement tensor of shape `(B, M, T)` or `(M, T)`.

        Returns
        -------
        R : torch.Tensor
            Estimated spatial covariance matrix of shape `(B, M, M)` or `(M, M)`.
            Guaranteed Hermitian Positive Semi-Definite.
        """
        X_batched, was_2d = self._prepare_input(X)
        B, channels, T = X_batched.shape

        # Format input to real features: (B, 2*M, T)
        if torch.is_complex(X_batched):
            real_part = X_batched.real
            imag_part = X_batched.imag
            features = torch.cat([real_part, imag_part], dim=1)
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

        # Transpose to snapshot sequence format: (B, T, 2*M)
        seq = features.permute(0, 2, 1)

        # Linear projection into transformer embedding space: (B, T, d_model)
        h = self.input_proj(seq)

        # Multi-head self-attention across temporal snapshots
        h_encoded = self.transformer_encoder(h)  # (B, T, d_model)

        # Temporal attention pooling using learned query
        query = self.pool_query.expand(B, -1, -1)  # (B, 1, d_model)
        pooled, _ = self.pool_attn(query, h_encoded, h_encoded)  # (B, 1, d_model)
        pooled = pooled.squeeze(1)  # (B, d_model)

        # Predict covariance matrix parameters
        params = self.projection(pooled)

        M = self.num_sensors
        eye = torch.eye(M, dtype=torch.complex64, device=X.device).unsqueeze(0)

        if self.method == "cholesky":
            L = self._build_cholesky(params, batch_size=B, device=X.device, dtype=X.dtype)
            R = torch.matmul(L, L.mH) + self.eps * eye
        else:
            A = self._build_gram(params, batch_size=B, device=X.device, dtype=X.dtype)
            R = torch.matmul(A, A.mH) + self.eps * eye

        # Enforce exact Hermitian symmetry against floating-point roundoff
        R = 0.5 * (R + R.mH)

        return self._restore_output(R, was_2d)
