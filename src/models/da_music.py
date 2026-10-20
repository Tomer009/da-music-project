"""Deep Augmented MUSIC (DA-MUSIC) unified neural architecture.

Provides `DeepAugmentedMUSIC` composing:
1. Spatial covariance estimator (GRU surrogate, Attention, or Sample covariance).
2. Stable Hermitian eigendecomposition with soft subspace weighting and source classifier.
3. Fully differentiable spatial pseudo-spectrum calculation using physical array steering vectors.
4. Peak finder module (neural MLP peak finder or classical/differentiable grid search).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Union, Tuple, Literal
import math
import torch
import torch.nn as nn

from src.arrays.base import BaseArray
from src.arrays.ula import UniformLinearArray
from .covariance.base import BaseCovarianceEstimator
from .covariance.sample_cov import SampleCovarianceEstimator
from .covariance.gru_cov import GRUCovarianceEstimator
from .covariance.attention_cov import SpatioTemporalAttentionCovariance
from .subspace.stable_evd import StableEVD, SubspaceOutput
from .peak_finders.mlp_peak_finder import MLPPeakFinder
from .peak_finders.classical_peaks import ClassicalPeakFinder


@dataclass
class DAMusicOutput:
    """Comprehensive container for DA-MUSIC intermediate and final outputs.

    Attributes
    ----------
    angles : torch.Tensor
        Estimated source angles $\\hat{\\theta}$ of shape `(B, D)`.
    spectrum : torch.Tensor
        Spatial pseudo-spectrum $P(\\theta)$ of shape `(B, N_g)`.
    grid : torch.Tensor
        Angular evaluation grid of shape `(N_g,)`.
    covariance : torch.Tensor
        Estimated spatial covariance matrix $\\tilde{R}$ of shape `(B, M, M)`.
    eigenvalues : torch.Tensor
        Ascending eigenvalues $\\lambda$ of shape `(B, M)`.
    eigenvectors : torch.Tensor
        Orthonormal eigenvectors $V$ of shape `(B, M, M)`.
    noise_subspace : torch.Tensor
        Extracted noise subspace $E_N$ of shape `(B, M, M - D)` or $(B, M, M)$.
    soft_weights : Optional[torch.Tensor]
        Continuous noise subspace weighting $q \\in (0, 1)^M$ of shape `(B, M)`.
    source_count_logits : Optional[torch.Tensor]
        Source count classification logits of shape `(B, M - 1)`.
    predicted_num_sources : Optional[torch.Tensor]
        Predicted source count integer tensor of shape `(B,)`.
    """

    angles: torch.Tensor
    spectrum: torch.Tensor
    grid: torch.Tensor
    covariance: torch.Tensor
    eigenvalues: torch.Tensor
    eigenvectors: torch.Tensor
    noise_subspace: torch.Tensor
    soft_weights: Optional[torch.Tensor] = None
    source_count_logits: Optional[torch.Tensor] = None
    predicted_num_sources: Optional[torch.Tensor] = None


class DeepAugmentedMUSIC(nn.Module):
    """Deep Augmented MUSIC (DA-MUSIC) unified neural architecture.

    A modular, fully differentiable model integrating data-driven neural representations
    with signal processing physics:
    $$X(t) \\xrightarrow{\\text{CovNet}} \\tilde{R} \\xrightarrow{\\text{StableEVD}} (E_N, q, \\hat{D}) \\xrightarrow{\\text{Physics}} P(\\theta) \\xrightarrow{\\text{PeakFinder}} \\hat{\\theta}$$

    Parameters
    ----------
    array : Optional[BaseArray], default=None
        Array geometry defining spatial element layout and steering vectors.
        Defaults to `UniformLinearArray(num_sensors=num_sensors)`.
    num_sensors : Optional[int], default=None
        Number of array elements $M$. Inferred from `array` if not provided.
    num_sources : Optional[int], default=2
        Default number of source directions $D$ to estimate.
    covariance_estimator : Union[BaseCovarianceEstimator, str], default="gru"
        Covariance estimator instance or type name (`"gru"`, `"attention"`, or `"sample"`).
    subspace_extractor : Optional[StableEVD], default=None
        Eigendecomposition module. Defaults to `StableEVD(num_sensors=num_sensors)`.
    peak_finder : Union[nn.Module, str], default="mlp"
        Peak finder instance or type name (`"mlp"` or `"classical"`).
    grid : Optional[torch.Tensor], default=None
        Angular evaluation grid $\\theta \\in [-\\pi/2, \\pi/2]$. Defaults to 181 uniformly spaced points.
    angle_domain : str, default="broadside"
        Angle convention for steering vector evaluation (`"broadside"` or `"azimuth"`).
    use_soft_weights : bool, default=False
        Whether to compute spatial pseudo-spectrum using soft subspace weighting
        $\\tilde{E}_N = V \\operatorname{diag}(q)$ instead of hard truncation $E_N = V[:, :, :M-D]$.
    eps_spectrum : float, default=1e-6
        Denominator regularization floor in pseudo-spectrum computation.
    """

    def __init__(
        self,
        array: Optional[BaseArray] = None,
        num_sensors: Optional[int] = None,
        num_sources: Optional[int] = 2,
        covariance_estimator: Union[BaseCovarianceEstimator, str] = "gru",
        subspace_extractor: Optional[StableEVD] = None,
        peak_finder: Union[nn.Module, str] = "mlp",
        grid: Optional[torch.Tensor] = None,
        angle_domain: str = "broadside",
        use_soft_weights: bool = False,
        eps_spectrum: float = 1e-6,
    ) -> None:
        super().__init__()

        # Resolve array geometry and sensor count
        if array is None:
            if num_sensors is None:
                num_sensors = 8
            self.array = UniformLinearArray(num_sensors=num_sensors)
        else:
            self.array = array
            if num_sensors is not None and num_sensors != array.num_sensors:
                raise ValueError(
                    f"Mismatch between provided num_sensors={num_sensors} and array.num_sensors={array.num_sensors}."
                )
            num_sensors = array.num_sensors

        self.num_sensors = int(num_sensors)
        self.num_sources = int(num_sources) if num_sources is not None else None
        self.angle_domain = angle_domain
        self.use_soft_weights = bool(use_soft_weights)
        self.eps_spectrum = float(eps_spectrum)

        # Set angular grid
        if grid is None:
            grid = torch.linspace(-math.pi / 2.0, math.pi / 2.0, 181)
        self.register_buffer("grid", grid.float())

        # Initialize covariance estimator
        if isinstance(covariance_estimator, BaseCovarianceEstimator):
            self.covariance_estimator = covariance_estimator
        elif isinstance(covariance_estimator, str):
            cov_type = covariance_estimator.lower()
            if cov_type == "gru":
                self.covariance_estimator = GRUCovarianceEstimator(num_sensors=self.num_sensors)
            elif cov_type in ("attention", "transformer"):
                self.covariance_estimator = SpatioTemporalAttentionCovariance(num_sensors=self.num_sensors)
            elif cov_type in ("sample", "scm"):
                self.covariance_estimator = SampleCovarianceEstimator(num_sensors=self.num_sensors)
            else:
                raise ValueError(
                    f"Unknown covariance estimator type '{covariance_estimator}'. "
                    f"Expected 'gru', 'attention', or 'sample'."
                )
        else:
            raise TypeError(f"Invalid covariance_estimator: {type(covariance_estimator)}")

        # Initialize subspace extractor
        if subspace_extractor is None:
            self.subspace_extractor = StableEVD(
                num_sensors=self.num_sensors,
                enable_soft_weighting=True,
                enable_source_classifier=True,
            )
        else:
            self.subspace_extractor = subspace_extractor

        # Initialize peak finder
        if isinstance(peak_finder, nn.Module):
            self.peak_finder = peak_finder
        elif isinstance(peak_finder, str):
            finder_type = peak_finder.lower()
            if finder_type == "mlp":
                D_init = self.num_sources if self.num_sources is not None else 2
                self.peak_finder = MLPPeakFinder(
                    num_grid_points=len(self.grid),
                    num_sources=D_init,
                )
            elif finder_type == "classical":
                self.peak_finder = ClassicalPeakFinder(
                    grid=self.grid,
                    num_sources=self.num_sources,
                    differentiable=True,
                )
            else:
                raise ValueError(f"Unknown peak finder type '{peak_finder}'. Expected 'mlp' or 'classical'.")
        else:
            raise TypeError(f"Invalid peak_finder: {type(peak_finder)}")

    def estimate_covariance(self, X: torch.Tensor) -> torch.Tensor:
        """Estimates spatial covariance matrix $\\tilde{R}$ from array measurements $X$.

        Parameters
        ----------
        X : torch.Tensor
            Array measurements of shape `(B, M, T)` or `(M, T)`.

        Returns
        -------
        R : torch.Tensor
            Estimated spatial covariance matrix of shape `(B, M, M)`.
        """
        return self.covariance_estimator(X)

    def extract_subspace(
        self,
        R: torch.Tensor,
        num_sources: Optional[int] = None,
        use_soft_weights: Optional[bool] = None,
    ) -> SubspaceOutput:
        """Extracts signal and noise subspaces via stable Hermitian eigendecomposition.

        Parameters
        ----------
        R : torch.Tensor
            Spatial covariance matrix of shape `(B, M, M)`.
        num_sources : Optional[int]
            Number of sources $D$. Defaults to `self.num_sources`.
        use_soft_weights : Optional[bool]
            Whether to use soft subspace weighting. Defaults to `self.use_soft_weights`.

        Returns
        -------
        subspace : SubspaceOutput
            Extracted subspaces, eigenvalues, eigenvectors, and classification metadata.
        """
        d = num_sources if num_sources is not None else self.num_sources
        soft = use_soft_weights if use_soft_weights is not None else self.use_soft_weights
        return self.subspace_extractor(R, num_sources=d, use_soft_weights=soft)

    def compute_spectrum(
        self,
        noise_subspace: torch.Tensor,
        freqs: Optional[Union[float, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Evaluates the spatial pseudo-spectrum across the angular grid.

        $$P(\\theta) = \\frac{1}{\\|E_N^H a(\\theta)\\|^2 + \\epsilon_{\\text{spec}}}$$

        Parameters
        ----------
        noise_subspace : torch.Tensor
            Noise subspace eigenvectors $E_N$ of shape `(B, M, K)` where $K = M - D$ (hard)
            or $K = M$ (soft-weighted).
        freqs : Optional[float or torch.Tensor]
            Carrier frequency for steering vector computation.

        Returns
        -------
        spectrum : torch.Tensor
            Spatial pseudo-spectrum of shape `(B, N_g)`.
        grid : torch.Tensor
            Angular grid tensor of shape `(N_g,)`.
        """
        was_2d = noise_subspace.ndim == 2
        E_N = noise_subspace.unsqueeze(0) if was_2d else noise_subspace

        # Evaluate steering matrix across all grid points: A has shape (N_g, M)
        A = self.array.steering_vector(self.grid, freqs=freqs, angle_domain=self.angle_domain)
        if A.device != E_N.device:
            A = A.to(device=E_N.device)

        # Vectorized projection across batch, grid, and subspace:
        # proj[b, g, k] = sum_m E_N^*(b, m, k) * A(g, m)
        proj = torch.einsum("bmk, gm -> bgk", E_N.conj(), A)

        # Denominator: ||E_N^H a(theta)||^2
        denom = torch.sum(proj.real ** 2 + proj.imag ** 2, dim=-1)  # (B, N_g)

        # Continuous spatial pseudo-spectrum
        spectrum = 1.0 / (denom + self.eps_spectrum)

        if was_2d:
            spectrum = spectrum.squeeze(0)

        return spectrum, self.grid

    def find_peaks(
        self,
        spectrum: torch.Tensor,
        num_sources: Optional[int] = None,
    ) -> torch.Tensor:
        """Extracts source angle directions $\\hat{\\theta}$ from spatial pseudo-spectrum.

        Parameters
        ----------
        spectrum : torch.Tensor
            Spatial pseudo-spectrum of shape `(B, N_g)`.
        num_sources : Optional[int]
            Number of sources $D$. Defaults to `self.num_sources`.

        Returns
        -------
        pred_angles : torch.Tensor
            Estimated source angles of shape `(B, D)`.
        """
        d = num_sources if num_sources is not None else self.num_sources
        if isinstance(self.peak_finder, ClassicalPeakFinder):
            return self.peak_finder(spectrum, grid=self.grid, num_sources=d)
        else:
            return self.peak_finder(spectrum, num_sources=d)

    def forward(
        self,
        X: torch.Tensor,
        num_sources: Optional[int] = None,
        freqs: Optional[Union[float, torch.Tensor]] = None,
        return_full: bool = False,
    ) -> Union[torch.Tensor, DAMusicOutput]:
        """Executes full forward pass of Deep Augmented MUSIC.

        Parameters
        ----------
        X : torch.Tensor
            Sensor array measurements of shape `(B, M, T)` or `(M, T)`.
        num_sources : Optional[int]
            Number of incident sources $D$. If None, infers from classifier or default.
        freqs : Optional[float or torch.Tensor]
            Carrier frequencies for steering vectors.
        return_full : bool, default=False
            If True, returns `DAMusicOutput` dataclass with all intermediate representations.
            If False, returns estimated angles tensor $\\hat{\\theta}$ of shape `(B, D)`.

        Returns
        -------
        output : torch.Tensor or DAMusicOutput
            Estimated source angles `(B, D)` or full output dataclass.
        """
        was_2d = X.ndim == 2
        X_batched = X.unsqueeze(0) if was_2d else X

        # Step 1: Spatial covariance estimation (B, M, M)
        R = self.estimate_covariance(X_batched)

        # Step 2: Stable EVD and subspace decomposition
        d_val = num_sources if num_sources is not None else self.num_sources
        subspace_out = self.extract_subspace(
            R,
            num_sources=d_val,
            use_soft_weights=self.use_soft_weights,
        )

        effective_d = d_val
        if effective_d is None and subspace_out.predicted_d is not None:
            effective_d = int(torch.mode(subspace_out.predicted_d).values.item())
        elif effective_d is None:
            effective_d = 2

        # Step 3: Differentiable spatial pseudo-spectrum (B, N_g)
        spectrum, grid = self.compute_spectrum(subspace_out.noise_subspace, freqs=freqs)

        # Step 4: Peak finding -> source angles (B, D)
        pred_angles = self.find_peaks(spectrum, num_sources=effective_d)

        if return_full:
            full_output = DAMusicOutput(
                angles=pred_angles.squeeze(0) if was_2d else pred_angles,
                spectrum=spectrum.squeeze(0) if was_2d else spectrum,
                grid=grid,
                covariance=R.squeeze(0) if was_2d else R,
                eigenvalues=subspace_out.eigenvalues.squeeze(0) if was_2d else subspace_out.eigenvalues,
                eigenvectors=subspace_out.eigenvectors.squeeze(0) if was_2d else subspace_out.eigenvectors,
                noise_subspace=(
                    subspace_out.noise_subspace.squeeze(0)
                    if was_2d
                    else subspace_out.noise_subspace
                ),
                soft_weights=(
                    subspace_out.soft_weights.squeeze(0)
                    if (subspace_out.soft_weights is not None and was_2d)
                    else subspace_out.soft_weights
                ),
                source_count_logits=(
                    subspace_out.source_count_logits.squeeze(0)
                    if (subspace_out.source_count_logits is not None and was_2d)
                    else subspace_out.source_count_logits
                ),
                predicted_num_sources=(
                    subspace_out.predicted_d.squeeze(0)
                    if (subspace_out.predicted_d is not None and was_2d)
                    else subspace_out.predicted_d
                ),
            )
            return full_output

        return pred_angles.squeeze(0) if was_2d else pred_angles
