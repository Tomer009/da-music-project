"""Neural MLP peak finder module for DA-MUSIC.

Provides `MLPPeakFinder` which processes a continuous spatial pseudo-spectrum
$P(\\theta) \\in \\mathbb{R}^{B \\times N_g}$ and directly predicts $D$ source angles $\\hat{\\theta}$,
ensuring complete end-to-end differentiability through the entire DA-MUSIC architecture.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class MLPPeakFinder(nn.Module):
    """Multi-Layer Perceptron (MLP) for continuous DoA angle regression from spatial spectrum.

    Given spatial spectrum evaluations $P(\\theta) \\in \\mathbb{R}^{B \\times N_g}$, predicts
    $D$ source directions of arrival $\\hat{\\theta} \\in [\\theta_{\\min}, \\theta_{\\max}]^D$.

    Unlike non-differentiable argmax operations, `MLPPeakFinder` provides smooth, continuous
    gradients $\\nabla_P \\mathcal{L}$ that backpropagate into the spatial spectrum, subspace
    decomposition, and neural covariance estimator.

    Parameters
    ----------
    num_grid_points : int
        Number of angular grid resolution points $N_g$.
    num_sources : int
        Number of source angles $D$ to predict.
    hidden_dim : int, default=256
        Hidden dimension of MLP layers.
    num_layers : int, default=3
        Number of fully connected layers.
    dropout : float, default=0.0
        Dropout probability.
    angle_range : Tuple[float, float], default=(-math.pi / 2, math.pi / 2)
        Output angular interval $(\\theta_{\\min}, \\theta_{\\max})$ in radians.
    use_log_spectrum : bool, default=True
        Whether to compress spectrum dynamic range via logarithmic transformation $\\log(P + \\epsilon)$.
    sort_output : bool, default=True
        Whether to sort output angles in ascending order.
    eps : float, default=1e-8
        Numerical floor for logarithmic scaling.
    """

    def __init__(
        self,
        num_grid_points: int,
        num_sources: int,
        hidden_dim: int = 256,
        num_layers: int = 3,
        dropout: float = 0.0,
        angle_range: Tuple[float, float] = (-math.pi / 2.0, math.pi / 2.0),
        use_log_spectrum: bool = True,
        sort_output: bool = True,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        if num_grid_points < 2:
            raise ValueError(f"num_grid_points must be >= 2, got {num_grid_points}.")
        if num_sources < 1:
            raise ValueError(f"num_sources must be >= 1, got {num_sources}.")
        if num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {num_layers}.")

        self.num_grid_points = int(num_grid_points)
        self.num_sources = int(num_sources)
        self.hidden_dim = int(hidden_dim)
        self.angle_range = (float(angle_range[0]), float(angle_range[1]))
        self.use_log_spectrum = bool(use_log_spectrum)
        self.sort_output = bool(sort_output)
        self.eps = float(eps)

        layers = []
        in_dim = self.num_grid_points
        for i in range(num_layers - 1):
            layers.append(nn.Linear(in_dim, self.hidden_dim))
            layers.append(nn.LayerNorm(self.hidden_dim))
            layers.append(nn.GELU())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            in_dim = self.hidden_dim

        layers.append(nn.Linear(in_dim, self.num_sources))
        self.mlp = nn.Sequential(*layers)

    def _preprocess_spectrum(self, spectrum: torch.Tensor) -> torch.Tensor:
        """Normalizes and compresses spatial pseudo-spectrum."""
        if self.use_log_spectrum:
            # Compress dynamic range via log(P + eps)
            spec = torch.log(torch.clamp(spectrum, min=self.eps))
            # Normalize each spectrum in batch to zero mean, unit variance
            spec_mean = torch.mean(spec, dim=-1, keepdim=True)
            spec_std = torch.std(spec, dim=-1, keepdim=True) + self.eps
            return (spec - spec_mean) / spec_std
        else:
            # Peak normalize
            max_val = torch.amax(spectrum, dim=-1, keepdim=True) + self.eps
            return spectrum / max_val

    def forward(
        self,
        spectrum: torch.Tensor,
        num_sources: Optional[int] = None,
    ) -> torch.Tensor:
        """Predicts incident source angles from spatial pseudo-spectrum.

        Parameters
        ----------
        spectrum : torch.Tensor
            Spatial pseudo-spectrum of shape `(B, N_g)` or `(N_g,)`.
        num_sources : int, optional
            Number of angles to extract. If different from `self.num_sources`,
            slices or pads appropriately.

        Returns
        -------
        pred_angles : torch.Tensor
            Estimated angles in radians of shape `(B, D)` or `(D,)`.
        """
        was_1d = spectrum.ndim == 1
        spec = spectrum.unsqueeze(0) if was_1d else spectrum

        if spec.shape[-1] != self.num_grid_points:
            raise ValueError(
                f"Input spectrum size {spec.shape[-1]} does not match num_grid_points={self.num_grid_points}."
            )

        norm_spec = self._preprocess_spectrum(spec)
        raw_out = self.mlp(norm_spec)  # (B, num_sources)

        # Scale output from sigmoid to [theta_min, theta_max]
        theta_min, theta_max = self.angle_range
        scaled_angles = theta_min + (theta_max - theta_min) * torch.sigmoid(raw_out)

        if self.sort_output:
            scaled_angles = torch.sort(scaled_angles, dim=-1).values

        if num_sources is not None and num_sources != self.num_sources:
            if num_sources <= self.num_sources:
                scaled_angles = scaled_angles[:, :num_sources]
            else:
                # Pad if requested more than default
                pad_size = num_sources - self.num_sources
                pad = scaled_angles[:, -1:].expand(-1, pad_size)
                scaled_angles = torch.cat([scaled_angles, pad], dim=-1)

        return scaled_angles.squeeze(0) if was_1d else scaled_angles
