"""Stable Hermitian Eigendecomposition and Neural Subspace Extraction for DA-MUSIC.

Provides `StableEVD` module implementing:
1. Numerically stable Hermitian eigendecomposition via `torch.linalg.eigh`.
2. Ascending eigenvalue sorting ($\\lambda_1 \\le \\dots \\le \\lambda_M$) and clean noise subspace
   extraction $E_N = V[:, :, :M-D]$.
3. Soft noise subspace weighting $q = \\operatorname{sigmoid}(\\operatorname{MLP}(\\lambda))$,
   $\\tilde{E}_N = V \\operatorname{diag}(q)$, fixing the critical column-vs-row multiplication
   bug from the legacy TVT23 code.
4. Source count classification MLP mapping eigenvalues $\\lambda$ to logits for $D \\in \\{1, \\dots, M-1\\}$.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class SubspaceOutput:
    """Dataclass holding extracted subspace components and intermediate representations.

    Attributes
    ----------
    noise_subspace : torch.Tensor
        Noise subspace eigenvectors. Shape `(B, M, M - D)` for hard truncation,
        or `(B, M, M)` for soft-weighted subspace $\\tilde{E}_N$.
    signal_subspace : Optional[torch.Tensor]
        Signal subspace eigenvectors of shape `(B, M, D)`.
    eigenvalues : torch.Tensor
        Real ascending eigenvalues $\\lambda_1 \\le \\dots \\le \\lambda_M$ of shape `(B, M)`.
    eigenvectors : torch.Tensor
        Complete orthonormal unitary eigenvector matrix $V$ of shape `(B, M, M)`.
    soft_weights : Optional[torch.Tensor]
        Soft eigenvector weights $q \\in (0, 1)^M$ of shape `(B, M)`.
    source_count_logits : Optional[torch.Tensor]
        Classification logits for source count $D \\in \\{1, \\dots, M-1\\}$ of shape `(B, M-1)`.
    predicted_d : Optional[torch.Tensor]
        Predicted source count integer tensor of shape `(B,)`.
    """

    noise_subspace: torch.Tensor
    signal_subspace: Optional[torch.Tensor]
    eigenvalues: torch.Tensor
    eigenvectors: torch.Tensor
    soft_weights: Optional[torch.Tensor] = None
    source_count_logits: Optional[torch.Tensor] = None
    predicted_d: Optional[torch.Tensor] = None

    def __iter__(self):
        """Allows unpacking as (E_N, eigenvalues, eigenvectors)."""
        yield self.noise_subspace
        yield self.eigenvalues
        yield self.eigenvectors


class StableEVD(nn.Module):
    """Stable Hermitian eigendecomposition and neural subspace module.

    Parameters
    ----------
    num_sensors : int
        Number of array sensor elements $M \\ge 2$.
    enable_soft_weighting : bool, default=True
        Whether to instantiate the soft subspace weighting MLP:
        $q = \\operatorname{sigmoid}(\\operatorname{MLP}(\\lambda))$.
    enable_source_classifier : bool, default=True
        Whether to instantiate the source count classifier MLP:
        $\\lambda \\mapsto \\text{logits for } D \\in \\{1, \\dots, M-1\\}$.
    hidden_dim : int, default=64
        Hidden dimension for MLP sub-networks.
    eps : float, default=1e-7
        Numerical conditioning factor.
    """

    def __init__(
        self,
        num_sensors: int,
        enable_soft_weighting: bool = True,
        enable_source_classifier: bool = True,
        hidden_dim: int = 64,
        eps: float = 1e-7,
    ) -> None:
        super().__init__()
        if num_sensors < 2:
            raise ValueError(f"num_sensors must be at least 2, got {num_sensors}.")

        self.num_sensors = int(num_sensors)
        self.enable_soft_weighting = bool(enable_soft_weighting)
        self.enable_source_classifier = bool(enable_source_classifier)
        self.hidden_dim = int(hidden_dim)
        self.eps = float(eps)

        M = self.num_sensors

        # Soft subspace weighting network: maps eigenvalue profile (M) -> weights q (M) in (0, 1)
        if self.enable_soft_weighting:
            self.soft_weight_mlp = nn.Sequential(
                nn.Linear(M, self.hidden_dim),
                nn.ReLU(),
                nn.Linear(self.hidden_dim, self.hidden_dim),
                nn.ReLU(),
                nn.Linear(self.hidden_dim, M),
            )
        else:
            self.soft_weight_mlp = None

        # Source count classification network: maps eigenvalue profile (M) -> logits for D in {1, ..., M-1}
        # Class 0 corresponds to D=1, Class M-2 corresponds to D=M-1.
        if self.enable_source_classifier:
            self.source_classifier = nn.Sequential(
                nn.Linear(M, self.hidden_dim),
                nn.ReLU(),
                nn.Linear(self.hidden_dim, self.hidden_dim),
                nn.ReLU(),
                nn.Linear(self.hidden_dim, M - 1),
            )
        else:
            self.source_classifier = None

    def _prepare_matrix(self, R: torch.Tensor) -> Tuple[torch.Tensor, bool]:
        """Validates input covariance matrix dimensions and enforces exact Hermitian symmetry."""
        if R.ndim == 2:
            R_batched = R.unsqueeze(0)
            was_2d = True
        elif R.ndim == 3:
            R_batched = R
            was_2d = False
        else:
            raise ValueError(f"Expected 2D (M, M) or 3D (B, M, M) covariance matrix, got {R.shape}.")

        B, M, M_col = R_batched.shape
        if M != self.num_sensors or M_col != self.num_sensors:
            raise ValueError(
                f"Covariance matrix shape ({M}, {M_col}) does not match num_sensors={self.num_sensors}."
            )

        # Enforce exact Hermitian symmetry: R_sym = 0.5 * (R + R^H)
        R_sym = 0.5 * (R_batched + R_batched.mH)
        return R_sym, was_2d

    def _normalize_eigenvalues(self, eigvals: torch.Tensor) -> torch.Tensor:
        """Normalizes eigenvalues to trace-normalized scale with log compression for MLP stability."""
        # eigvals shape: (B, M)
        trace = torch.sum(torch.clamp(eigvals, min=self.eps), dim=-1, keepdim=True)
        normalized = eigvals / (trace + self.eps)
        # Apply log features: log(lambda_norm + eps)
        log_features = torch.log(torch.clamp(normalized, min=self.eps))
        return log_features

    def compute_soft_weights(self, eigvals: torch.Tensor) -> torch.Tensor:
        """Predicts continuous noise subspace weighting vector $q \\in (0, 1)^M$.

        Parameters
        ----------
        eigvals : torch.Tensor
            Ascending eigenvalues of shape `(B, M)`.

        Returns
        -------
        q : torch.Tensor
            Soft weights of shape `(B, M)`.
        """
        if self.soft_weight_mlp is None:
            raise RuntimeError("Soft weighting MLP is disabled for this StableEVD instance.")
        features = self._normalize_eigenvalues(eigvals)
        logits = self.soft_weight_mlp(features)
        return torch.sigmoid(logits)

    def classify_source_count(self, eigvals: torch.Tensor) -> torch.Tensor:
        """Computes class logits for source count $D \\in \\{1, \\dots, M-1\\}$.

        Parameters
        ----------
        eigvals : torch.Tensor
            Ascending eigenvalues of shape `(B, M)`.

        Returns
        -------
        logits : torch.Tensor
            Source count logits of shape `(B, M - 1)`. Class index `k` corresponds to $D = k + 1$.
        """
        if self.source_classifier is None:
            raise RuntimeError("Source count classifier is disabled for this StableEVD instance.")
        features = self._normalize_eigenvalues(eigvals)
        return self.source_classifier(features)

    def predict_num_sources(self, R: torch.Tensor) -> torch.Tensor:
        """Infers the number of incident sources $D \\in \\{1, \\dots, M-1\\}$ from covariance matrix.

        Parameters
        ----------
        R : torch.Tensor
            Covariance matrix of shape `(B, M, M)` or `(M, M)`.

        Returns
        -------
        D_pred : torch.Tensor
            Integer tensor of estimated source counts of shape `(B,)` (or scalar for unbatched).
        """
        R_sym, was_2d = self._prepare_matrix(R)
        eigvals = torch.linalg.eigvalsh(R_sym)
        logits = self.classify_source_count(eigvals)
        pred = torch.argmax(logits, dim=-1) + 1  # 1-indexed: D in {1, ..., M-1}
        return pred.squeeze(0) if was_2d else pred

    def forward(
        self,
        R: torch.Tensor,
        num_sources: Optional[Union[int, torch.Tensor]] = None,
        use_soft_weights: bool = False,
    ) -> SubspaceOutput:
        """Performs stable EVD and extracts structured signal/noise subspaces.

        Parameters
        ----------
        R : torch.Tensor
            Spatial covariance matrix of shape `(B, M, M)` or `(M, M)`.
        num_sources : int or torch.Tensor, optional
            Number of incident signal sources $D < M$.
            If None and classifier is enabled, $D$ is predicted via `predict_num_sources`.
            If None and classifier is disabled, defaults to $D = 1$.
        use_soft_weights : bool, default=False
            If True, returns soft-weighted noise subspace $\\tilde{E}_N = V \\operatorname{diag}(q)$
            where $q = \\operatorname{sigmoid}(\\operatorname{MLP}(\\lambda))$.
            **CRITICAL REMEDIATION**: In the flawed TVT23 legacy implementation, matrix
            multiplication `P @ V` was used, which erroneously scaled the *rows* of $V$.
            Here, we strictly apply column scaling $V @ \\operatorname{diag}(q)$, properly
            weighting each individual eigenvector $v_j$ by $q_j$.

        Returns
        -------
        output : SubspaceOutput
            Dataclass containing noise subspace, signal subspace, eigenvalues, eigenvectors,
            and optional soft weights and source count logits.
        """
        R_sym, was_2d = self._prepare_matrix(R)
        B, M, _ = R_sym.shape

        # Stable Hermitian eigendecomposition:
        # eigvals: real ascending (lambda_1 <= ... <= lambda_M) of shape (B, M)
        # eigvecs: orthonormal unitary matrix V of shape (B, M, M) where column j is v_j
        eigvals, eigvecs = torch.linalg.eigh(R_sym)

        # Source count classification
        d_logits = self.classify_source_count(eigvals) if self.enable_source_classifier else None
        predicted_d = None
        if d_logits is not None:
            predicted_d = torch.argmax(d_logits, dim=-1) + 1  # shape (B,)

        # Determine effective num_sources D
        if num_sources is None:
            if predicted_d is not None:
                # Use majority/first prediction or require explicit integer for batch slicing
                effective_d = int(torch.mode(predicted_d).values.item())
            else:
                effective_d = 1
        elif isinstance(num_sources, torch.Tensor):
            effective_d = int(num_sources.item()) if num_sources.numel() == 1 else int(num_sources[0].item())
        else:
            effective_d = int(num_sources)

        if not (1 <= effective_d < M):
            raise ValueError(
                f"Number of sources D={effective_d} must satisfy 1 <= D < M={M}."
            )

        # Extract classical noise subspace E_N = V[:, :, :M-D]
        # and signal subspace E_S = V[:, :, M-D:]
        E_N_hard = eigvecs[:, :, : M - effective_d]
        E_S_hard = eigvecs[:, :, M - effective_d :]

        # Compute soft subspace weighting if requested or enabled
        soft_q = None
        if self.enable_soft_weighting:
            soft_q = self.compute_soft_weights(eigvals)  # (B, M)

        if use_soft_weights:
            if soft_q is None:
                raise RuntimeError("Soft weighting requested but soft_weight_mlp is not enabled.")
            # Column-wise eigenvector weighting:
            # v_j <- q_j * v_j  for j = 0, ..., M-1
            # E_N_soft = V @ diag(q) == V * q.unsqueeze(1)
            complex_q = soft_q.to(dtype=eigvecs.dtype).unsqueeze(1)  # (B, 1, M)
            E_N = eigvecs * complex_q  # (B, M, M)
        else:
            E_N = E_N_hard

        if was_2d:
            E_N = E_N.squeeze(0)
            E_S_hard = E_S_hard.squeeze(0)
            eigvals = eigvals.squeeze(0)
            eigvecs = eigvecs.squeeze(0)
            if soft_q is not None:
                soft_q = soft_q.squeeze(0)
            if d_logits is not None:
                d_logits = d_logits.squeeze(0)
            if predicted_d is not None:
                predicted_d = predicted_d.squeeze(0)

        return SubspaceOutput(
            noise_subspace=E_N,
            signal_subspace=E_S_hard,
            eigenvalues=eigvals,
            eigenvectors=eigvecs,
            soft_weights=soft_q,
            source_count_logits=d_logits,
            predicted_d=predicted_d,
        )
