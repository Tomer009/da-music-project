"""Broadband Incoherent MUSIC baseline algorithm.

Implements Incoherent Subband MUSIC (IMUSIC) across multiple subcarrier or frequency bins.
Crucially fixes the bug present in Merkofer et al. (IEEE TVT 2023 legacy codebase) where
steering vectors were evaluated at hardcoded $f = 1$ Hz regardless of subband frequency:
$$a_{\\text{buggy}}(\\psi) = \\exp\\left(-j 2\\pi \\cdot 1 \\cdot \\tau_m(\\psi)\\right)$$
BroadbandMUSIC evaluates the exact, physically accurate frequency-dependent steering vector:
$$a(\\psi, f_k) = \\exp\\left(-j 2\\pi f_k \\tau_m(\\psi)\\right)$$
for every frequency bin $f_k$.
"""

from __future__ import annotations

from typing import Optional, Union, Tuple, Literal, Sequence
import math
import torch
import torch.nn as nn

from src.arrays.base import BaseArray
from src.signals.base import SignalBatch
from .beamformer import extract_spectrum_peaks


class BroadbandMUSIC(nn.Module):
    """Broadband Incoherent MUSIC algorithm for wideband direction finding.

    Decomposes wideband array measurements into $K$ narrowband subbands using Short-Time
    Fourier Transform (STFT) or discrete subband filter banks. For each frequency bin $f_k$:
    1. Computes the subband sample covariance matrix $\\hat{R}(f_k) = \\frac{1}{T_k} X(f_k) X(f_k)^H$.
    2. Performs Hermitian eigendecomposition $\\hat{R}(f_k) = V_k \\Lambda_k V_k^H$.
    3. Extracts noise subspace $E_N(f_k) = V_k[:, :, :M-D]$.
    4. Evaluates the true frequency-dependent steering vector $a(\\psi, f_k)$.
    5. Computes subband pseudo-spectrum:
       $$P_k(\\psi) = \\frac{1}{\\|E_N(f_k)^H a(\\psi, f_k)\\|^2}$$
    6. Combines subbands via arithmetic or harmonic averaging:
       $$P_{\\text{broadband}}(\\psi) = \\frac{1}{K} \\sum_{k=1}^K P_k(\\psi)$$

    Parameters
    ----------
    array : BaseArray
        Sensor array geometry.
    num_sources : Optional[int], default=None
        Number of incident sources $D$.
    grid : Optional[torch.Tensor], default=None
        Angular evaluation grid in radians.
    num_grid_points : int, default=361
        Default angular grid size if `grid` is None.
    angle_domain : Literal["broadside", "azimuth"], default="broadside"
        Angle convention.
    subband_mode : Literal["arithmetic", "harmonic"], default="arithmetic"
        Averaging method across frequency bins:
        - `"arithmetic"`: average pseudo-spectra $P(\\psi) = \\frac{1}{K} \\sum_k P_k(\\psi)$.
        - `"harmonic"`: average denominators before inverting $P(\\psi) = \\frac{1}{\\frac{1}{K} \\sum_k d_k(\\psi)}$.
    n_fft : int, default=64
        FFT size for STFT subband decomposition.
    hop_length : Optional[int], default=None
        STFT hop length in samples (defaults to `n_fft // 4`).
    min_freq : float, default=20.0
        Minimum frequency threshold in Hz to exclude near-DC bins.
    energy_threshold : float, default=1e-4
        Relative energy threshold below which inactive frequency bins are discarded.
    refine_peaks : bool, default=False
        Whether to refine discrete peaks via parabolic interpolation.
    eps : float, default=1e-12
        Denominator stability epsilon.
    """

    def __init__(
        self,
        array: BaseArray,
        num_sources: Optional[int] = None,
        grid: Optional[torch.Tensor] = None,
        num_grid_points: int = 361,
        angle_domain: Literal["broadside", "azimuth"] = "broadside",
        subband_mode: Literal["arithmetic", "harmonic"] = "arithmetic",
        n_fft: int = 64,
        hop_length: Optional[int] = None,
        min_freq: float = 20.0,
        energy_threshold: float = 1e-4,
        refine_peaks: bool = False,
        eps: float = 1e-12,
    ) -> None:
        super().__init__()
        self.array = array
        self.num_sources = num_sources
        self.num_grid_points = num_grid_points
        self.angle_domain = angle_domain
        self.subband_mode = subband_mode
        self.n_fft = int(n_fft)
        self.hop_length = int(hop_length) if hop_length is not None else max(1, self.n_fft // 4)
        self.min_freq = float(min_freq)
        self.energy_threshold = float(energy_threshold)
        self.refine_peaks = refine_peaks
        self.eps = float(eps)

        if grid is None:
            if angle_domain == "broadside":
                grid = torch.linspace(-math.pi / 2.0, math.pi / 2.0, self.num_grid_points)
            else:
                grid = torch.linspace(-math.pi, math.pi, self.num_grid_points)
        else:
            if not isinstance(grid, torch.Tensor):
                grid = torch.tensor(grid, dtype=torch.float32)
        self.register_buffer("grid", grid.to(dtype=torch.float32))

    def decompose_stft(
        self,
        X: torch.Tensor,
        fs: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Decomposes time-domain signals into subband snapshots via STFT.

        Parameters
        ----------
        X : torch.Tensor
            Time-domain array signal of shape `(B, M, T)`.
        fs : float
            Sampling frequency in Hz.

        Returns
        -------
        subband_covs : torch.Tensor
            Subband covariance matrices of shape `(B, K, M, M)`.
        freqs : torch.Tensor
            Frequencies corresponding to each of the $K$ bins `(K,)`.
        """
        B, M, T = X.shape
        window = torch.hann_window(self.n_fft, device=X.device)

        # Reshape to (B * M, T) for torch.stft
        X_flat = X.reshape(B * M, T)
        stft_out = torch.stft(
            X_flat,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            window=window,
            return_complex=True,
        )
        # stft_out shape: (B * M, F, N_frames)
        _, F, N_frames = stft_out.shape
        stft_out = stft_out.view(B, M, F, N_frames).permute(0, 2, 1, 3)  # (B, F, M, N_frames)

        # Discrete frequencies
        all_freqs = torch.fft.fftfreq(self.n_fft, 1.0 / fs, device=X.device)

        # Filter active frequencies: positive, above min_freq, and below Nyquist
        valid_mask = (all_freqs >= self.min_freq) & (all_freqs < (fs / 2.0))
        valid_indices = torch.nonzero(valid_mask, as_tuple=True)[0]

        if len(valid_indices) == 0:
            raise ValueError(f"No valid frequency bins found in range [{self.min_freq}, {fs / 2.0} Hz].")

        selected_stft = stft_out[:, valid_indices]  # (B, K, M, N_frames)
        freqs = all_freqs[valid_indices]  # (K,)

        # Compute sample covariance per subband: (B, K, M, M)
        subband_covs = torch.matmul(selected_stft, selected_stft.mH) / float(max(1, N_frames))
        return subband_covs, freqs

    def compute_spectrum_from_subbands(
        self,
        subband_covs: torch.Tensor,
        freqs: torch.Tensor,
        num_sources: int,
        grid: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Computes incoherent broadband pseudo-spectrum from subband covariances.

        Parameters
        ----------
        subband_covs : torch.Tensor
            Subband covariances of shape `(B, K, M, M)`.
        freqs : torch.Tensor
            Subband frequencies in Hz of shape `(K,)`.
        num_sources : int
            Number of incident sources $D$.
        grid : Optional[torch.Tensor], default=None
            Angular search grid.

        Returns
        -------
        broadband_spectrum : torch.Tensor
            Averaged spatial pseudo-spectrum `(B, N_g)`.
        eval_grid : torch.Tensor
            Angular grid `(N_g,)`.
        """
        B, K, M, _ = subband_covs.shape
        eval_grid = self.grid if grid is None else grid.to(device=subband_covs.device, dtype=torch.float32)
        N_g = eval_grid.shape[0]

        if num_sources >= M:
            raise ValueError(f"Number of sources D={num_sources} must be less than sensors M={M}.")

        subband_spectra = []
        subband_denoms = []

        # Total energy across subbands for thresholding: shape (B, K)
        energies = torch.diagonal(subband_covs, dim1=-2, dim2=-1).real.sum(dim=-1)
        max_energy = energies.max(dim=-1, keepdim=True).values  # (B, 1)

        active_count = 0
        for k in range(K):
            fk = freqs[k]
            # Skip inactive bins with energy < threshold * max_energy
            is_active = (energies[:, k:k+1] >= self.energy_threshold * max_energy).all()
            if not is_active:
                continue

            R_k = subband_covs[:, k]  # (B, M, M)
            eigvals, eigvecs = torch.linalg.eigh(R_k)
            E_N = eigvecs[..., : M - num_sources]  # (B, M, M - D)

            # TRUE frequency-dependent steering vector at frequency fk!
            # FIXES legacy bug where fk was hardcoded to 1 Hz.
            A_k = self.array.steering_vector(eval_grid, freqs=fk, angle_domain=self.angle_domain)
            if A_k.device != R_k.device:
                A_k = A_k.to(device=R_k.device)

            proj = torch.einsum("bmk, gm -> bgk", E_N.conj(), A_k)
            denom_k = torch.sum(proj.real ** 2 + proj.imag ** 2, dim=-1)  # (B, N_g)

            subband_denoms.append(denom_k)
            subband_spectra.append(1.0 / torch.clamp(denom_k, min=self.eps))
            active_count += 1

        if active_count == 0:
            # Fallback: evaluate without energy thresholding
            for k in range(K):
                fk = freqs[k]
                R_k = subband_covs[:, k]
                eigvals, eigvecs = torch.linalg.eigh(R_k)
                E_N = eigvecs[..., : M - num_sources]
                A_k = self.array.steering_vector(eval_grid, freqs=fk, angle_domain=self.angle_domain)
                proj = torch.einsum("bmk, gm -> bgk", E_N.conj(), A_k)
                denom_k = torch.sum(proj.real ** 2 + proj.imag ** 2, dim=-1)
                subband_spectra.append(1.0 / torch.clamp(denom_k, min=self.eps))
                subband_denoms.append(denom_k)

        if self.subband_mode == "arithmetic":
            broadband_spectrum = torch.stack(subband_spectra, dim=0).mean(dim=0)
        elif self.subband_mode == "harmonic":
            avg_denom = torch.stack(subband_denoms, dim=0).mean(dim=0)
            broadband_spectrum = 1.0 / torch.clamp(avg_denom, min=self.eps)
        else:
            raise ValueError(f"Unknown subband_mode '{self.subband_mode}'. Use 'arithmetic' or 'harmonic'.")

        return broadband_spectrum, eval_grid

    def forward(
        self,
        input_data: Union[torch.Tensor, SignalBatch],
        num_sources: Optional[int] = None,
        grid: Optional[torch.Tensor] = None,
        fs: Optional[float] = None,
        freqs: Optional[Union[torch.Tensor, Sequence[float]]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Performs Broadband Incoherent MUSIC DoA estimation.

        Parameters
        ----------
        input_data : Union[torch.Tensor, SignalBatch]
            Time-domain measurement tensor `X` of shape `(B, M, T)` or `(M, T)`,
            or subband covariances `(B, K, M, M)`, or a `SignalBatch`.
        num_sources : Optional[int], default=None
            Number of incident sources $D$.
        grid : Optional[torch.Tensor], default=None
            Angular search grid.
        fs : Optional[float], default=None
            Sampling rate in Hz (required if `input_data` is time-domain).
        freqs : Optional[Union[torch.Tensor, Sequence[float]]], default=None
            Explicit subband frequencies (required if subband covariance is directly passed).

        Returns
        -------
        estimated_angles : torch.Tensor
            Estimated source DoAs of shape `(B, D)`.
        spectrum : torch.Tensor
            Combined broadband pseudo-spectrum `(B, N_g)`.
        """
        D = num_sources or self.num_sources

        if isinstance(input_data, SignalBatch):
            D = D or input_data.num_sources
            X = input_data.X
            sample_rate = fs or input_data.metadata.get("fs", 2000.0)
            subband_covs, subband_freqs = self.decompose_stft(X, fs=sample_rate)
        elif isinstance(input_data, torch.Tensor):
            if input_data.ndim == 2:
                # Shape (M, T) -> unflatten to (1, M, T)
                input_data = input_data.unsqueeze(0)

            if input_data.ndim == 3:
                # Time-domain (B, M, T)
                if fs is None:
                    raise ValueError("Sampling frequency 'fs' must be provided for time-domain signals.")
                subband_covs, subband_freqs = self.decompose_stft(input_data, fs=fs)
            elif input_data.ndim == 4:
                # Subband covariances directly: (B, K, M, M)
                if freqs is None:
                    raise ValueError("Explicit 'freqs' tensor must be provided for 4D subband covariance tensors.")
                subband_covs = input_data
                subband_freqs = (
                    freqs if isinstance(freqs, torch.Tensor) else torch.tensor(freqs, device=input_data.device)
                )
            else:
                raise ValueError(f"Unsupported tensor shape {input_data.shape}.")
        else:
            raise TypeError(f"Unsupported input type: {type(input_data).__name__}.")

        if D is None:
            raise ValueError("num_sources must be specified.")

        spectrum, eval_grid = self.compute_spectrum_from_subbands(
            subband_covs=subband_covs,
            freqs=subband_freqs,
            num_sources=D,
            grid=grid,
        )

        estimated_angles = extract_spectrum_peaks(
            spectrum=spectrum,
            grid=eval_grid,
            num_sources=D,
            refine_peaks=self.refine_peaks,
        )

        return estimated_angles, spectrum
