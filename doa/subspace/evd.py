"""Block 2.2 — Differentiable, mask-safe Hermitian eigendecomposition (EVD).

Extracts the noise subspace ``E_n`` and ascending eigenvalues from batched complex
Hermitian spatial covariance matrices ``R(f)``, preserving exact active-subarray
equivalence and finite gradients even when multiple stations are masked out.

Public API:
    hermitian_evd
"""
from __future__ import annotations

import torch


def _expand_station_mask(
    mask: torch.Tensor,
    cov_shape: torch.Size,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Validate, device-align, and broadcast ``station_mask`` to ``cov_shape[:-1]``."""
    if mask.dtype != torch.bool:
        raise ValueError(f"station_mask must be bool, got dtype {mask.dtype}")

    if device is not None:
        mask = mask.to(device=device)

    target_shape = cov_shape[:-1]
    m = cov_shape[-1]
    if mask.shape == target_shape:
        return mask
    if mask.shape == (m,):
        return mask.expand(target_shape)
    if len(cov_shape) == 4 and mask.shape == (cov_shape[0], m):
        return mask.unsqueeze(1).expand(target_shape)
    raise ValueError(
        f"station_mask shape {tuple(mask.shape)} is incompatible with cov shape {tuple(cov_shape)}; "
        f"expected {(m,)}, {(cov_shape[0], m) if len(cov_shape) == 4 else tuple(target_shape)}, "
        f"or {tuple(target_shape)}"
    )


def hermitian_evd(
    cov: torch.Tensor,
    n_sources: int = 1,
    station_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ascending Hermitian EVD and extract the noise subspace ``E_n``.

    Args:
        cov: Complex Hermitian covariance tensor of shape ``(..., M, M)`` (``ndim >= 2``).
        n_sources: Number of signal sources ``K`` with ``1 <= K < M``.
        station_mask: Optional boolean mask of shape ``(M,)``, ``(B, M)`` (broadcast
            across frequency for 4D ``(B, F, M, M)``), or ``cov.shape[:-1]``.

    Returns:
        ``(noise_subspace, eigvals)`` where ``noise_subspace`` has shape
        ``(..., M, M - n_sources)`` (same complex dtype/device as ``cov``) and
        ``eigvals`` has shape ``(..., M)`` (real ascending eigenvalues, with
        dead-sensor slots restored to ``0.0``).
    """
    if cov.ndim < 2 or cov.shape[-2] != cov.shape[-1]:
        raise ValueError(f"cov must have shape (..., M, M) with ndim >= 2, got {tuple(cov.shape)}")
    if not cov.is_complex():
        raise ValueError(f"cov must be a complex tensor, got dtype {cov.dtype}")

    m = cov.shape[-1]
    if isinstance(n_sources, bool) or not (1 <= n_sources < m):
        raise ValueError(f"n_sources must satisfy 1 <= n_sources < M ({m}), got {n_sources!r}")

    r_h = 0.5 * (cov + cov.conj().transpose(-2, -1))
    if station_mask is None:
        eigvals, eigvecs = torch.linalg.eigh(r_h)
        return eigvecs[..., :, : m - n_sources], eigvals

    mask = _expand_station_mask(station_mask, cov.shape, device=cov.device)
    n_active = mask.sum(dim=-1)
    if bool(torch.any(n_active <= n_sources)):
        raise ValueError(
            f"Each item must have strictly more active stations than n_sources={n_sources}; "
            f"min active count is {int(n_active.min().item())}"
        )

    # Zero dead rows/cols with torch.where so NaN/Inf on dead stations cannot leak.
    pair_mask = mask.unsqueeze(-1) & mask.unsqueeze(-2)
    r_h = torch.where(pair_mask, r_h, r_h.new_zeros(()))

    # Place distinct negative shifts on dead diagonals, strictly below -||R_h||_F:
    # (a) separates dead eigenvectors from active nullspace even when rank-deficient (N_seg < M_act),
    # (b) keeps dead eigenvalues distinct for n_dead >= 2 so eigh.backward() stays finite in Block 3.
    # Scale-safe Frobenius norm avoids float32 overflow on raw int32-scale (~1e19) covariances.
    scale = r_h.abs().amax(dim=(-2, -1), keepdim=True).clamp(min=1.0).detach()
    fro = (r_h / scale).abs().square().sum(dim=(-2, -1)).sqrt().detach() * scale.squeeze(-1).squeeze(-1)
    alpha = fro.clamp(min=1.0) * 2.0
    sensor_scale = 1.0 + torch.arange(m, device=cov.device, dtype=fro.dtype) / float(m)
    neg_shifts = -alpha.unsqueeze(-1) * sensor_scale
    diag_shift = torch.where(mask, neg_shifts.new_zeros(()), neg_shifts)
    r_reg = r_h + torch.diag_embed(diag_shift).to(dtype=r_h.dtype)

    eigvals, eigvecs = torch.linalg.eigh(r_reg)

    # Zero dead rows: columns [0:n_dead] become exact 0; [n_dead:M-K] form the active noise basis.
    noise_subspace = eigvecs[..., :, : m - n_sources] * mask.unsqueeze(-1).to(dtype=eigvecs.dtype)

    # Restore dead-sensor eigenvalue slots [0:n_dead] to 0.0 out-of-place (autograd-safe).
    n_dead = m - n_active
    col_idx = torch.arange(m, device=cov.device)
    eigvals = torch.where(col_idx < n_dead.unsqueeze(-1), eigvals.new_zeros(()), eigvals)
    return noise_subspace, eigvals
