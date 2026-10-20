"""Narrowband signal generation for sensor arrays in DA-MUSIC.

Provides:
- `NarrowbandGenerator`: Rigorous physical simulator for narrowband plane-wave measurements:
  $$X(t) = A(\\theta) S(t) + V(t), \\quad t = 1, \\dots, T$$
  with exact theoretical covariance $R_{\\text{theory}} = A R_s A^H + Q_n$,
  sample covariance $\\hat{R} = \\frac{1}{T} X X^H$,
  strict SNR scaling, support for coherent/multipath or uncorrelated sources,
  and PyTorch batched tensor autograd and reproducibility.
"""

from __future__ import annotations

from typing import Optional, Union, Sequence, Dict, Any, Tuple
import math
import torch
import torch.nn as nn

from src.arrays.base import BaseArray
from .base import BaseSignalGenerator, SignalBatch
from .noise import BaseNoiseGenerator, AWGNGenerator, SpatiallyColoredNoiseGenerator


class NarrowbandGenerator(BaseSignalGenerator):
    """Narrowband array signal generator.

    Simulates the classical array signal processing measurement equation:
    $$X(t) = A(\\theta) S(t) + V(t), \\quad t = 1, \\dots, T$$

    Parameters
    ----------
    array : BaseArray
        Sensor array geometry defining element layout and steering vector computation.
    """

    def __init__(self, array: BaseArray) -> None:
        super().__init__(array=array)

    def generate(
        self,
        angles: Union[torch.Tensor, Sequence[float], Sequence[Sequence[float]]],
        num_snapshots: int = 200,
        snr_db: Union[float, Sequence[float], torch.Tensor] = 10.0,
        coherent: bool = False,
        correlation_matrix: Optional[torch.Tensor] = None,
        coherence_coeffs: Optional[Union[Sequence[complex], torch.Tensor]] = None,
        source_powers: Optional[Union[Sequence[float], torch.Tensor]] = None,
        noise_generator: Optional[BaseNoiseGenerator] = None,
        angle_domain: str = "broadside",
        seed: Optional[int] = None,
        generator: Optional[torch.Generator] = None,
        dtype: torch.dtype = torch.complex64,
        device: Optional[torch.device] = None,
    ) -> SignalBatch:
        """Synthesizes batched narrowband array measurements and theoretical statistics.

        Parameters
        ----------
        angles : torch.Tensor or Sequence[float]
            DoA angles in radians of shape `(B, D)` or `(D,)`.
        num_snapshots : int, default=200
            Number of time snapshots $T$.
        snr_db : float or torch.Tensor, default=10.0
            Signal-to-noise ratio in decibels. Can be scalar or `(B,)`.
        coherent : bool, default=False
            If True, simulates fully coherent sources ($S_d(t) = \\alpha_d S_1(t)$),
            resulting in $\\text{rank}(R_s) = 1$.
            If False, simulates uncorrelated sources, resulting in $\\text{rank}(R_s) = D$.
        correlation_matrix : torch.Tensor, optional
            Explicit source correlation matrix $R_s$ of shape `(D, D)` or `(B, D, D)`.
            Overrides `coherent` flag if provided.
        coherence_coeffs : torch.Tensor or Sequence, optional
            Complex attenuation/reflection coefficients $\\boldsymbol{\\alpha}$ of shape `(D,)`
            or `(B, D)` when `coherent=True`. Defaults to all ones $\\boldsymbol{\\alpha} = [1, \\dots, 1]^T$.
        source_powers : torch.Tensor or Sequence[float], optional
            Individual source powers $\\sigma_{s, d}^2$ of shape `(D,)` or `(B, D)`.
            Defaults to 1.0 for all sources.
        noise_generator : BaseNoiseGenerator, optional
            Noise model generator. Defaults to `AWGNGenerator()`.
        angle_domain : str, default="broadside"
            Angle convention ("broadside" or "azimuth").
        seed : int, optional
            Random seed for reproducibility.
        generator : torch.Generator, optional
            Pre-configured PyTorch random generator.
        dtype : torch.dtype, default=torch.complex64
            Complex tensor precision (`torch.complex64` or `torch.complex128`).
        device : torch.device, optional
            Computation device. Defaults to array position device.

        Returns
        -------
        batch : SignalBatch
            Dataclass containing measurements `X`, true DoAs `angles`, sources `S`,
            noise `V`, true covariance `R_true`, sample covariance `R_sample`, and SNR.
        """
        if device is None:
            device = self.array.positions.device

        real_dtype = torch.float32 if dtype == torch.complex64 else torch.float64
        rng = self._setup_generator(seed=seed, generator=generator, device=device)

        # Format angles to (B, D)
        angles_t = self._format_angles(angles, device=device, dtype=real_dtype)
        B, D = angles_t.shape
        M = self.array.num_sensors
        T = num_snapshots

        # Format SNR tensor: (B,)
        if not isinstance(snr_db, torch.Tensor):
            snr_t = torch.tensor(snr_db, dtype=real_dtype, device=device)
        else:
            snr_t = snr_db.to(device=device, dtype=real_dtype)

        if snr_t.ndim == 0:
            snr_t = snr_t.expand(B)
        elif snr_t.shape != (B,):
            raise ValueError(f"snr_db shape mismatch: expected ({B},), got {snr_t.shape}")

        # Compute Steering Matrix A(theta):
        # BaseArray steering_vector returns shape (*batch, M) -> (B, D, M)
        a_steer = self._compute_steering_vector(angles_t, freqs=None, angle_domain=angle_domain)
        # Transpose last two dimensions to get A in (B, M, D)
        A = a_steer.transpose(-2, -1).to(dtype=dtype, device=device)

        # Source signal S and theoretical source covariance R_s
        S, R_s = self._generate_sources(
            B=B,
            D=D,
            T=T,
            coherent=coherent,
            correlation_matrix=correlation_matrix,
            coherence_coeffs=coherence_coeffs,
            source_powers=source_powers,
            generator=rng,
            dtype=dtype,
            device=device,
        )

        # Uncorrupted array measurement: Y = A @ S -> (B, M, T)
        Y = torch.matmul(A, S)

        # Theoretical average signal power per sensor element:
        # P_signal,b = (1 / M) * Tr(A_b @ R_{s,b} @ A_b^H)
        ARsAH = torch.matmul(torch.matmul(A, R_s), A.mH)  # (B, M, M)
        p_signal = torch.diagonal(ARsAH, dim1=-2, dim2=-1).real.sum(dim=-1) / float(M)  # (B,)

        # Strict SNR scaling: SNR = 10 * log10(P_signal / P_noise)
        # -> P_noise = P_signal * 10^(-SNR / 10)
        p_noise = p_signal * torch.pow(10.0, -snr_t / 10.0)  # (B,)
        sigma_noise = torch.sqrt(torch.clamp(p_noise, min=1e-12))  # (B,)

        # Generate Noise V: (B, M, T) and theoretical noise covariance Q_n: (B, M, M)
        if noise_generator is None:
            noise_generator = AWGNGenerator()

        V = torch.zeros((B, M, T), dtype=dtype, device=device)
        Q_n = torch.zeros((B, M, M), dtype=dtype, device=device)

        for b in range(B):
            sig_b = sigma_noise[b].item()
            V[b : b + 1] = noise_generator.generate(
                (1, M, T), sigma=sig_b, generator=rng, dtype=dtype, device=device
            )
            Q_n[b] = noise_generator.covariance_matrix(
                num_sensors=M, sigma=sig_b, dtype=dtype, device=device
            )

        # Total sensor array measurement
        X = Y + V  # (B, M, T)

        # Exact Theoretical Spatial Covariance Matrix:
        # R_theory = A @ R_s @ A^H + Q_n
        R_true = ARsAH + Q_n  # (B, M, M)

        # Empirical Sample Covariance Matrix:
        # R_sample = (1 / T) * X @ X^H
        R_sample = torch.matmul(X, X.mH) / float(T)

        return SignalBatch(
            X=X,
            angles=angles_t,
            S=S,
            V=V,
            R_true=R_true,
            R_sample=R_sample,
            snr_db=snr_t,
            freqs=self.array.c / self.array.wavelength,
            metadata={
                "type": "narrowband",
                "coherent": coherent,
                "angle_domain": angle_domain,
                "R_s": R_s,
            },
        )

    def _generate_sources(
        self,
        B: int,
        D: int,
        T: int,
        coherent: bool,
        correlation_matrix: Optional[torch.Tensor],
        coherence_coeffs: Optional[Union[Sequence[complex], torch.Tensor]],
        source_powers: Optional[Union[Sequence[float], torch.Tensor]],
        generator: Optional[torch.Generator],
        dtype: torch.dtype,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Synthesizes source signals S and theoretical source covariance R_s."""
        real_dtype = torch.float32 if dtype == torch.complex64 else torch.float64
        awgn = AWGNGenerator()

        # Format source powers
        if source_powers is not None:
            if not isinstance(source_powers, torch.Tensor):
                p_src = torch.tensor(source_powers, dtype=real_dtype, device=device)
            else:
                p_src = source_powers.to(device=device, dtype=real_dtype)
            if p_src.ndim == 1:
                p_src = p_src.expand(B, D)
        else:
            p_src = torch.ones((B, D), dtype=real_dtype, device=device)

        if correlation_matrix is not None:
            # Custom correlation matrix provided
            R_s = correlation_matrix.to(device=device, dtype=dtype)
            if R_s.ndim == 2:
                R_s = R_s.unsqueeze(0).expand(B, D, D)

            # S = L_s @ W where L_s @ L_s^H = R_s
            eps = 1e-6
            eye = torch.eye(D, dtype=dtype, device=device).unsqueeze(0)
            try:
                L_s = torch.linalg.cholesky(R_s)
            except RuntimeError:
                L_s = torch.linalg.cholesky(R_s + eps * eye)

            # W ~ CN(0, I_D): (B, D, T)
            W = awgn.generate((B, D, T), sigma=1.0, generator=generator, dtype=dtype, device=device)
            S = torch.matmul(L_s, W)
            return S, R_s

        if coherent:
            # Fully coherent sources: S_d(t) = alpha_d * S_1(t)
            if coherence_coeffs is not None:
                if not isinstance(coherence_coeffs, torch.Tensor):
                    alpha = torch.tensor(coherence_coeffs, dtype=dtype, device=device)
                else:
                    alpha = coherence_coeffs.to(device=device, dtype=dtype)
                if alpha.ndim == 1:
                    alpha = alpha.expand(B, D)
            else:
                # Default coherent coefficients with amplitude scaling from source_powers
                alpha = torch.sqrt(p_src).to(dtype=dtype)

            # Master signal S_1(t) ~ CN(0, 1): (B, 1, T)
            S1 = awgn.generate((B, 1, T), sigma=1.0, generator=generator, dtype=dtype, device=device)
            # S: (B, D, T) = alpha.unsqueeze(-1) * S1
            S = alpha.unsqueeze(-1) * S1

            # Theoretical source covariance: R_s = alpha @ alpha^H -> rank 1
            # alpha: (B, D, 1)
            alpha_col = alpha.unsqueeze(-1)
            R_s = torch.matmul(alpha_col, alpha_col.mH)  # (B, D, D)
            return S, R_s

        # Uncorrelated sources: S_d(t) ~ CN(0, sigma_d^2)
        # R_s = diag(p_1, ..., p_D) -> rank D
        R_s = torch.zeros((B, D, D), dtype=dtype, device=device)
        for b in range(B):
            R_s[b] = torch.diag(p_src[b].to(dtype=dtype))

        # Generate each source independently
        W = awgn.generate((B, D, T), sigma=1.0, generator=generator, dtype=dtype, device=device)
        # Scale each source by sqrt(p_src)
        std_scale = torch.sqrt(p_src).unsqueeze(-1)  # (B, D, 1)
        S = W * std_scale

        return S, R_s
