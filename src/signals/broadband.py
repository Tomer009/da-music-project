"""Broadband signal generation and delay modeling for sensor arrays in DA-MUSIC.

Implements the three broadband scenarios from Merkofer et al. (IEEE TVT 2023, Section IV-B):
1. **Scenario 1: Multi-carrier modulated signals**:
   $$s_d(t) = \\bar{s}_d e^{j 2\\pi f_{c, d} t}$$
2. **Scenario 2: OFDM signals**:
   $$s_d(t) = \\frac{1}{\\sqrt{K}} \\sum_{k=0}^{K-1} \\bar{s}_{d, k} e^{j 2\\pi f_k t}$$
3. **Scenario 3: Carrier-modulated OFDM**:
   $$s_d(t) = e^{j 2\\pi f_{c, d} t} s_{d, \\text{OFDM}}(t) = \\frac{1}{\\sqrt{K}} \\sum_{k=0}^{K-1} \\bar{s}_{d, k} e^{j 2\\pi (f_{c, d} + f_k) t}$$

Also provides frequency-domain delay modeling without circular FFT aliasing:
$$X_m(\\omega) = \\sum_{d=1}^D S_d(\\omega) e^{-j \\omega \\tau_{m, d}} + V_m(\\omega)$$
using linear convolution zero-padding.
"""

from __future__ import annotations

from typing import Optional, Union, Sequence, Dict, Any, Tuple, Literal
import math
import torch
import torch.nn as nn

from src.arrays.base import BaseArray
from .base import BaseSignalGenerator, SignalBatch
from .noise import BaseNoiseGenerator, AWGNGenerator


class BroadbandGenerator(BaseSignalGenerator):
    """Broadband signal generator implementing the Merkofer et al. (TVT23) benchmarks.

    Parameters
    ----------
    array : BaseArray
        Sensor array geometry defining element layout, aperture, and wave speed.
    """

    def __init__(self, array: BaseArray) -> None:
        super().__init__(array=array)

    def generate(
        self,
        angles: Union[torch.Tensor, Sequence[float], Sequence[Sequence[float]]],
        num_snapshots: int = 200,
        fs: float = 2000.0,
        scenario: Literal["multi_carrier", "ofdm", "modulated_ofdm"] = "ofdm",
        carrier_freqs: Optional[Union[Sequence[float], torch.Tensor]] = None,
        num_subcarriers: int = 64,
        bandwidth: float = 800.0,
        snr_db: Union[float, Sequence[float], torch.Tensor] = 10.0,
        coherent: bool = False,
        noise_generator: Optional[BaseNoiseGenerator] = None,
        angle_domain: str = "broadside",
        seed: Optional[int] = None,
        generator: Optional[torch.Generator] = None,
        dtype: torch.dtype = torch.complex64,
        device: Optional[torch.device] = None,
    ) -> SignalBatch:
        """Synthesizes batched broadband array measurements across Merkofer et al. scenarios.

        Parameters
        ----------
        angles : torch.Tensor or Sequence[float]
            DoA angles in radians of shape `(B, D)` or `(D,)`.
        num_snapshots : int, default=200
            Number of temporal snapshots $T$.
        fs : float, default=2000.0
            Temporal sampling frequency in Hertz.
        scenario : Literal["multi_carrier", "ofdm", "modulated_ofdm"], default="ofdm"
            Broadband waveform scenario:
            - `"multi_carrier"`: Scenario 1 (carrier modulated pure tones)
            - `"ofdm"`: Scenario 2 (baseband OFDM subcarrier multiplex)
            - `"modulated_ofdm"`: Scenario 3 (carrier-modulated OFDM channels)
        carrier_freqs : torch.Tensor or Sequence[float], optional
            Carrier frequencies $f_{c, d}$ in Hz of shape `(D,)` or `(B, D)`.
            Required/used for scenarios 1 and 3.
        num_subcarriers : int, default=64
            Number of subcarriers $K$ for OFDM scenarios 2 and 3.
        bandwidth : float, default=800.0
            OFDM subcarrier bandwidth $\\Delta f$ in Hertz.
        snr_db : float or torch.Tensor, default=10.0
            Target signal-to-noise ratio in decibels.
        coherent : bool, default=False
            If True, subcarrier symbols or carrier amplitudes share identical phases across sources.
        noise_generator : BaseNoiseGenerator, optional
            Noise generator. Defaults to AWGN.
        angle_domain : str, default="broadside"
            Angle convention ("broadside" or "azimuth").
        seed : int, optional
            Random seed for reproducibility.
        generator : torch.Generator, optional
            PyTorch random number generator.
        dtype : torch.dtype, default=torch.complex64
            Complex precision.
        device : torch.device, optional
            Device. Defaults to array position device.

        Returns
        -------
        batch : SignalBatch
            Synthesized broadband signal batch.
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

        # Compute sensor arrival delays: tau of shape (B, D, M) in seconds
        delays = self._compute_delays(angles_t, angle_domain=angle_domain)  # (B, D, M)

        # Discrete sampling time vector: t = n / fs for n=0..T-1
        # shape: (1, 1, 1, T)
        t = (torch.arange(T, dtype=real_dtype, device=device) / float(fs)).view(1, 1, 1, T)

        # Handle carrier frequencies for scenarios 1 and 3
        fc_tensor = self._format_carrier_freqs(carrier_freqs, B, D, fs, rng, device, real_dtype)

        # Synthesize noise-free source signals S: (B, D, T) and sensor measurements Y: (B, M, T)
        if scenario == "multi_carrier":
            S, Y = self._synthesize_multi_carrier(
                B=B, D=D, M=M, T=T, t=t, delays=delays, fcs=fc_tensor,
                coherent=coherent, rng=rng, dtype=dtype, device=device
            )
        elif scenario == "ofdm":
            S, Y = self._synthesize_ofdm(
                B=B, D=D, M=M, T=T, t=t, delays=delays, num_subcarriers=num_subcarriers,
                bandwidth=bandwidth, coherent=coherent, rng=rng, dtype=dtype, device=device
            )
        elif scenario == "modulated_ofdm":
            S, Y = self._synthesize_modulated_ofdm(
                B=B, D=D, M=M, T=T, t=t, delays=delays, fcs=fc_tensor,
                num_subcarriers=num_subcarriers, bandwidth=bandwidth,
                coherent=coherent, rng=rng, dtype=dtype, device=device
            )
        else:
            raise ValueError(f"Unknown scenario '{scenario}'. Choose 'multi_carrier', 'ofdm', or 'modulated_ofdm'.")

        # Strict SNR scaling:
        # P_signal,b = (1 / (M * T)) * sum_{m,t} |Y_{b,m,t}|^2
        p_signal = torch.sum(Y.abs() ** 2, dim=(-2, -1)) / (float(M) * float(T))  # (B,)
        p_noise = p_signal * torch.pow(10.0, -snr_t / 10.0)  # (B,)
        sigma_noise = torch.sqrt(torch.clamp(p_noise, min=1e-12))  # (B,)

        if noise_generator is None:
            noise_generator = AWGNGenerator()

        V = torch.zeros((B, M, T), dtype=dtype, device=device)
        for b in range(B):
            sig_b = sigma_noise[b].item()
            V[b : b + 1] = noise_generator.generate(
                (1, M, T), sigma=sig_b, generator=rng, dtype=dtype, device=device
            )

        X = Y + V  # (B, M, T)

        # Empirical sample covariance
        R_sample = torch.matmul(X, X.mH) / float(T)

        return SignalBatch(
            X=X,
            angles=angles_t,
            S=S,
            V=V,
            R_true=None,  # Broadband covariance is frequency-dependent
            R_sample=R_sample,
            snr_db=snr_t,
            freqs=fc_tensor,
            metadata={
                "type": "broadband",
                "scenario": scenario,
                "fs": fs,
                "bandwidth": bandwidth,
                "num_subcarriers": num_subcarriers,
                "angle_domain": angle_domain,
            },
        )

    def propagate_frequency_domain(
        self,
        S: torch.Tensor,
        angles: Union[torch.Tensor, Sequence[float]],
        fs: float,
        angle_domain: str = "broadside",
    ) -> torch.Tensor:
        """Propagates source signals to array elements in frequency domain without circular aliasing.

        Evaluates:
        $$X_m(\\omega) = \\sum_{d=1}^D S_d(\\omega) e^{-j \\omega \\tau_{m, d}}$$
        using linear convolution zero-padding: $N_{\\text{fft}} \\ge T + \\lceil \\tau_{\\max} f_s \\rceil$.

        Parameters
        ----------
        S : torch.Tensor
            Source time waveforms of shape `(B, D, T)`.
        angles : torch.Tensor or Sequence[float]
            Incident angles in radians of shape `(B, D)`.
        fs : float
            Sampling rate in Hz.
        angle_domain : str, default="broadside"
            Angle domain convention.

        Returns
        -------
        Y : torch.Tensor
            Sensor array signals of shape `(B, M, T)`.
        """
        B, D, T = S.shape
        angles_t = self._format_angles(angles, device=S.device, dtype=torch.float32)
        delays = self._compute_delays(angles_t, angle_domain=angle_domain)  # (B, D, M)
        M = self.array.num_sensors

        # Maximum physical propagation delay across the array
        max_delay = delays.abs().max().item()
        n_delay = int(math.ceil(max_delay * fs)) + 4

        # Zero-pad to avoid circular FFT aliasing (linear convolution)
        n_fft = 2 ** math.ceil(math.log2(T + n_delay))

        # FFT frequencies: shape (n_fft,)
        freqs = torch.fft.fftfreq(n_fft, d=1.0 / fs, device=S.device)
        omega = 2.0 * math.pi * freqs  # (n_fft,)

        # Zero-pad S along time dimension: (B, D, n_fft)
        S_padded = torch.zeros((B, D, n_fft), dtype=S.dtype, device=S.device)
        S_padded[..., :T] = S

        # S_omega: (B, D, n_fft)
        S_omega = torch.fft.fft(S_padded, dim=-1)

        # Phase factor: exp(-1j * omega * tau)
        # omega: (1, 1, 1, n_fft)
        # delays: (B, D, M, 1)
        omega_view = omega.view(1, 1, 1, n_fft)
        delays_view = delays.unsqueeze(-1)  # (B, D, M, 1)

        phase = omega_view * delays_view  # (B, D, M, n_fft)
        steering_freq = torch.exp(-1j * phase)  # (B, D, M, n_fft)

        # S_omega: (B, D, 1, n_fft)
        # Broadcast multiply and sum over sources d:
        # X_omega: (B, M, n_fft)
        X_omega = torch.sum(S_omega.unsqueeze(2) * steering_freq, dim=1)

        # Inverse FFT: (B, M, n_fft)
        X_time = torch.fft.ifft(X_omega, dim=-1)

        # Extract unaliased snapshots: (B, M, T)
        return X_time[..., :T]

    def _format_carrier_freqs(
        self,
        carrier_freqs: Optional[Union[Sequence[float], torch.Tensor]],
        B: int,
        D: int,
        fs: float,
        rng: Optional[torch.Generator],
        device: torch.device,
        real_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Formats or randomly samples carrier frequencies for broadband sources."""
        if carrier_freqs is not None:
            if not isinstance(carrier_freqs, torch.Tensor):
                fcs = torch.tensor(carrier_freqs, dtype=real_dtype, device=device)
            else:
                fcs = carrier_freqs.to(device=device, dtype=real_dtype)
            if fcs.ndim == 1:
                fcs = fcs.expand(B, D)
            return fcs

        # Default random carrier frequencies in [0.1 * fs, 0.45 * fs]
        f_min = 0.1 * fs
        f_max = 0.45 * fs
        alloc_device = rng.device if rng is not None else device
        rand_u = torch.rand((B, D), generator=rng, dtype=real_dtype, device=alloc_device).to(device=device)
        return f_min + (f_max - f_min) * rand_u

    def _synthesize_multi_carrier(
        self,
        B: int,
        D: int,
        M: int,
        T: int,
        t: torch.Tensor,
        delays: torch.Tensor,
        fcs: torch.Tensor,
        coherent: bool,
        rng: Optional[torch.Generator],
        dtype: torch.dtype,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Scenario 1: Multi-carrier modulated signals s_d(t) = s_d_bar * exp(j * 2 * pi * f_{c,d} * t)."""
        awgn = AWGNGenerator()

        # Random complex amplitude s_d_bar: shape (B, D)
        if coherent:
            # All sources share same base amplitude
            s_base = awgn.generate((B, 1), sigma=1.0, generator=rng, dtype=dtype, device=device)
            s_bar = s_base.expand(B, D)
        else:
            s_bar = awgn.generate((B, D), sigma=1.0, generator=rng, dtype=dtype, device=device)

        # Source signal: S_d(t) = s_bar_d * exp(j * 2 * pi * fc_d * t)
        # fcs: (B, D, 1, 1), t: (1, 1, 1, T)
        fcs_view = fcs.view(B, D, 1, 1)
        phase_s = 2.0 * math.pi * fcs_view * t  # (B, D, 1, T)
        S = s_bar.view(B, D, 1, 1) * torch.exp(1j * phase_s)  # (B, D, 1, T)
        S = S.squeeze(2)  # (B, D, T)

        # Array signal:
        # X_{m, d}(t) = s_bar_d * exp(-j * 2 * pi * fc_d * tau_{m, d}) * exp(j * 2 * pi * fc_d * t)
        # delays: (B, D, M, 1)
        delays_view = delays.unsqueeze(-1)
        phase_tau = 2.0 * math.pi * fcs_view * delays_view  # (B, D, M, 1)
        a_m = torch.exp(-1j * phase_tau)  # (B, D, M, 1)

        # Delayed signal per source: (B, D, M, T)
        # s_bar: (B, D, 1, 1)
        s_delayed = s_bar.view(B, D, 1, 1) * a_m * torch.exp(1j * phase_s)
        # Sum over sources D: (B, M, T)
        Y = torch.sum(s_delayed, dim=1)

        return S, Y

    def _synthesize_ofdm(
        self,
        B: int,
        D: int,
        M: int,
        T: int,
        t: torch.Tensor,
        delays: torch.Tensor,
        num_subcarriers: int,
        bandwidth: float,
        coherent: bool,
        rng: Optional[torch.Generator],
        dtype: torch.dtype,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Scenario 2: OFDM signals with K subcarriers over bandwidth Delta f."""
        awgn = AWGNGenerator()
        K = num_subcarriers
        real_dtype = torch.float32 if dtype == torch.complex64 else torch.float64

        # Subcarrier frequencies f_k: (K,)
        # Centered subcarriers or baseband 0..K-1
        f_k = (torch.arange(K, dtype=real_dtype, device=device) * (bandwidth / float(K))).view(1, 1, K, 1, 1)

        # Complex subcarrier symbols s_{b, d, k}
        if coherent:
            s_base = awgn.generate((B, 1, K), sigma=1.0, generator=rng, dtype=dtype, device=device)
            symbols = s_base.expand(B, D, K).unsqueeze(-1).unsqueeze(-1)  # (B, D, K, 1, 1)
        else:
            symbols = awgn.generate((B, D, K), sigma=1.0, generator=rng, dtype=dtype, device=device).unsqueeze(-1).unsqueeze(-1)

        # Normalized by sqrt(K)
        symbols = symbols / math.sqrt(K)

        # Phase in time: 2 * pi * f_k * t
        # t: (1, 1, 1, 1, T)
        t_view = t.unsqueeze(2)  # (1, 1, 1, 1, T)
        phase_t = 2.0 * math.pi * f_k * t_view  # (1, 1, K, 1, T)
        subcarrier_t = torch.exp(1j * phase_t)  # (1, 1, K, 1, T)

        # Source signal: sum over K subcarriers
        # symbols: (B, D, K, 1, 1), subcarrier_t: (1, 1, K, 1, T)
        S_k = symbols * subcarrier_t  # (B, D, K, 1, T)
        S = torch.sum(S_k, dim=2).squeeze(2)  # (B, D, T)

        # Spatial steering per subcarrier: a_m(f_k) = exp(-j * 2 * pi * f_k * tau)
        # delays: (B, D, 1, M, 1)
        delays_view = delays.unsqueeze(2).unsqueeze(-1)
        phase_tau = 2.0 * math.pi * f_k * delays_view  # (B, D, K, M, 1)
        a_sub = torch.exp(-1j * phase_tau)  # (B, D, K, M, 1)

        # Array signal: sum over subcarriers K, then sum over sources D
        # Y_k = symbols * a_sub * subcarrier_t -> (B, D, K, M, T)
        Y_k = symbols * a_sub * subcarrier_t
        # Sum over K (dim 2) and D (dim 1)
        Y = torch.sum(Y_k, dim=(1, 2))  # (B, M, T)

        return S, Y

    def _synthesize_modulated_ofdm(
        self,
        B: int,
        D: int,
        M: int,
        T: int,
        t: torch.Tensor,
        delays: torch.Tensor,
        fcs: torch.Tensor,
        num_subcarriers: int,
        bandwidth: float,
        coherent: bool,
        rng: Optional[torch.Generator],
        dtype: torch.dtype,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Scenario 3: Carrier-modulated OFDM s_d(t) = exp(j * 2 * pi * fc_d * t) * s_{d,OFDM}(t)."""
        awgn = AWGNGenerator()
        K = num_subcarriers
        real_dtype = torch.float32 if dtype == torch.complex64 else torch.float64

        # Subcarrier offset frequencies: (1, 1, K, 1, 1)
        f_sub = (torch.arange(K, dtype=real_dtype, device=device) * (bandwidth / float(K))).view(1, 1, K, 1, 1)

        # Total frequencies: f_{c, d} + f_k -> shape (B, D, K, 1, 1)
        f_total = fcs.view(B, D, 1, 1, 1) + f_sub

        # Subcarrier symbols
        if coherent:
            s_base = awgn.generate((B, 1, K), sigma=1.0, generator=rng, dtype=dtype, device=device)
            symbols = s_base.expand(B, D, K).unsqueeze(-1).unsqueeze(-1)
        else:
            symbols = awgn.generate((B, D, K), sigma=1.0, generator=rng, dtype=dtype, device=device).unsqueeze(-1).unsqueeze(-1)

        symbols = symbols / math.sqrt(K)

        # Time phase: 2 * pi * f_total * t
        t_view = t.unsqueeze(2)  # (1, 1, 1, 1, T)
        phase_t = 2.0 * math.pi * f_total * t_view  # (B, D, K, 1, T)
        subcarrier_t = torch.exp(1j * phase_t)  # (B, D, K, 1, T)

        # Source signal: sum over K subcarriers
        S_k = symbols * subcarrier_t  # (B, D, K, 1, T)
        S = torch.sum(S_k, dim=2).squeeze(2)  # (B, D, T)

        # Steering: a_m(f_total) = exp(-j * 2 * pi * f_total * tau)
        delays_view = delays.unsqueeze(2).unsqueeze(-1)  # (B, D, 1, M, 1)
        phase_tau = 2.0 * math.pi * f_total * delays_view  # (B, D, K, M, 1)
        a_sub = torch.exp(-1j * phase_tau)  # (B, D, K, M, 1)

        # Array signal: sum over K and D
        Y_k = symbols * a_sub * subcarrier_t  # (B, D, K, M, T)
        Y = torch.sum(Y_k, dim=(1, 2))  # (B, M, T)

        return S, Y
