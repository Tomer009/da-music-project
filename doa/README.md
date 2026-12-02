# `doa/` — Modular Broadband 2D Seismic DOA Building Blocks

Every subpackage in `doa/` holds compact, single-responsibility PyTorch modules that stay differentiable and Apple Silicon MPS-safe so **Block 2** classical estimators and **Block 3** neural DA-MUSIC models share the exact same physics, steering manifold, EVD, and forward contract.

> **Zero Data Leakage:** `idc_az_rad` and `idc_slow_skm` never enter any file under `doa/`.

---

## Subpackages & Tensor Contracts

| Subpackage | File | Public API | Input -> Output Contract |
|---|---|---|---|
| `covariance/` | [welch.py](file:///Users/tomerbachar/Desktop/DA_MUSIC/doa/covariance/welch.py) | `welch_freqs`, `welch_covariance` | `x: (M, T) or (B, M, T)` float -> `cov: (F, M, M) or (B, F, M, M)` complex (`complex64` for `float32`), `freqs: (F,)` real |
| `subspace/` | [evd.py](file:///Users/tomerbachar/Desktop/DA_MUSIC/doa/subspace/evd.py) | `hermitian_evd` | `cov: (..., M, M)` complex -> `E_n: (..., M, M - K)` complex, `eigvals: (..., M)` real ascending |
| `spectrum/` | [seismic_2d.py](file:///Users/tomerbachar/Desktop/DA_MUSIC/doa/spectrum/seismic_2d.py) | `SteeringGrid`, `build_steering_grid`, `music_spectrum`, `bartlett_spectrum`, `capon_spectrum`, `MusicMode` | `(F, M, K)` or `(B, F, M, K)` -> `(N_az, N_u)` or `(B, N_az, N_u)` real (`360 x 25` default) |
| `peaks/` | [argmax.py](file:///Users/tomerbachar/Desktop/DA_MUSIC/doa/peaks/argmax.py) | `pick_peak_2d` | `(N_az, N_u)` or `(B, N_az, N_u)` real -> `(az_rad, slow_skm)` scalar `()` or `(B,)` |
| `algorithms/` | [classical.py](file:///Users/tomerbachar/Desktop/DA_MUSIC/doa/algorithms/classical.py) | `BartlettBeamformer`, `CaponBeamformer`, `BroadbandMUSIC` | `nn.Module`: `(x, station_mask=None) -> (az_rad, slow_skm)` + `compute_spectrum(x, station_mask)` |

---

## Verified GERES Sign Convention

For a plane wave arriving from back-azimuth $\theta \in [0, 2\pi)$ (clockwise from North, **GERES -> epicenter**) with horizontal slowness $u \in [0.02, 0.14]\text{ s/km}$:

- Horizontal slowness vector (East, North):
  $$\mathbf{s} = u\,[\sin\theta,\; \cos\theta]$$
- Inter-station arrival delay at station $m$ with East-North coordinates $\mathbf{r}_m \in \mathbb{R}^2$ (km):
  $$\tau_m = -(\mathbf{s} \cdot \mathbf{r}_m)$$
- Frequency-domain steering vector aligned with `torch.fft.rfft` (`X_m(f) = S(f) e^{-j 2\pi f \tau_m}`):
  $$a_m(f) = \exp\!\big(+j 2\pi f (\mathbf{s} \cdot \mathbf{r}_m)\big)$$
- Welch spatial covariance $R_{ij}(f) = \mathbb{E}[X_i(f) X_j^*(f)]$ aligns directly with $\mathbf{a}(f)\mathbf{a}^H(f)$ (`conj(scipy.signal.csd(x_i, x_j) * fs)`).

---

## Station Masking & Active-Subarray Equivalence

Missing/dead GERES stations (`station_mask == False`, e.g., `GEC4`) are handled cleanly without dropping array dimensions or breaking batching:

1. **`welch_covariance`**: Sanitizes masked channels via `torch.where` before segmentation and zeros dead rows/cols of `cov` after Hermitian symmetrization (prevents `NaN`/`Inf` leakage in forward and backward passes).
2. **`hermitian_evd`**: Assigns distinct negative diagonal shifts `-2 * max(||R_h||_F, 1) * (1 + m/M)` to dead sensors before `torch.linalg.eigh`. This guarantees dead eigenvectors stay strictly below active nullspace eigenvalues even when rank-deficient ($N_{\text{seg}} < M_{\text{act}}$) and prevents repeated dead eigenvalues so `eigh.backward()` remains finite when $n_{\text{dead}} \ge 2$.
3. **`seismic_2d`**: Zeroes dead rows of `E_n` (MUSIC), dead rows/cols of `R` (Bartlett), and uses block-diagonal regularization (`load * I_act + 1 * I_dead`) + post-inverse dead zeroing (Capon), matching sliced active-subarray evaluation identically.

---

## Apple Silicon MPS Notes

- All tensors remain `float32` / `complex64` (never force `float64` / `complex128` on MPS).
- `welch_covariance` locates the in-band `rfftfreq` slice on CPU and keeps window normalization on-device to avoid MPS-to-CPU syncs.
- `capon_spectrum` uses `_mps_safe_inv` (CPU fallback for complex64 `torch.linalg.inv`, which MPS does not natively support).
- `music_spectrum` loops over frequency bins `F` to cap peak memory at `(B, K_n, G)` and computes `proj.real.square() + proj.imag.square()` for smooth autograd near `proj == 0`.

---

## How Block 3 (Neural DA-MUSIC) Plugs In

Block 3 neural models will inherit the exact same `(x, station_mask) -> (az_rad, slow_skm)` `nn.Module` interface as `doa/algorithms/classical.py` and directly reuse:
- `doa/covariance/` (augmenting or replacing Welch covariance with learned GRU / spatio-temporal covariance networks),
- `doa/subspace/evd.py` (`hermitian_evd` with finite multi-dead-station autograd),
- `doa/spectrum/seismic_2d.py` (`SteeringGrid` & differentiable `music_spectrum`),
- `doa/peaks/` (replacing `argmax.py` with differentiable soft-argmax / MLP peak heads during training).
