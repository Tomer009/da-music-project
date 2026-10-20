"""Classical and differentiable grid peak finder module for DA-MUSIC.

Provides `ClassicalPeakFinder` implementing:
1. Standard discrete local maxima search with top-D ranking.
2. Sub-bin parabolic interpolation for continuous angle estimation.
3. Soft continuous relaxation mode (`differentiable=True`) utilizing local softmax
   windowing around candidate peaks to support end-to-end autograd differentiability.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ClassicalPeakFinder(nn.Module):
    """Grid-based spatial pseudo-spectrum peak finder.

    Identifies the $D$ most prominent peaks in a spatial pseudo-spectrum $P(\\theta)$ evaluated
    over an angular grid $\\theta \\in [\\theta_{\\min}, \\theta_{\\max}]$.

    Parameters
    ----------
    grid : Optional[torch.Tensor], default=None
        Pre-configured angular evaluation grid of shape `(N_g,)`.
        If None, can be supplied dynamically to `forward()`.
    num_sources : Optional[int], default=None
        Default number of source angles $D$ to extract.
    refine_peaks : bool, default=True
        Whether to apply sub-bin quadratic interpolation for discrete peak refinement.
    differentiable : bool, default=False
        If True, applies a local continuous softmax window around candidate peaks to enable
        smooth PyTorch autograd gradient propagation: $\\nabla_P \\mathcal{L} \\ne 0$.
    temperature : float, default=0.05
        Softmax temperature $\\tau$ for continuous peak interpolation when `differentiable=True`.
    window_size : int, default=3
        Half-width of local window around each peak used for soft spatial interpolation.
    """

    def __init__(
        self,
        grid: Optional[torch.Tensor] = None,
        num_sources: Optional[int] = None,
        refine_peaks: bool = True,
        differentiable: bool = False,
        temperature: float = 0.05,
        window_size: int = 3,
    ) -> None:
        super().__init__()
        if grid is not None:
            self.register_buffer("grid", grid.float())
        else:
            self.grid = None

        self.num_sources = num_sources
        self.refine_peaks = bool(refine_peaks)
        self.differentiable = bool(differentiable)
        self.temperature = float(temperature)
        self.window_size = int(window_size)

    def forward(
        self,
        spectrum: torch.Tensor,
        grid: Optional[torch.Tensor] = None,
        num_sources: Optional[int] = None,
    ) -> torch.Tensor:
        """Finds $D$ peaks in the spatial pseudo-spectrum.

        Parameters
        ----------
        spectrum : torch.Tensor
            Spatial pseudo-spectrum of shape `(B, N_g)` or `(N_g,)`.
        grid : Optional[torch.Tensor]
            Angular grid in radians of shape `(N_g,)`. Defaults to `self.grid`.
        num_sources : Optional[int]
            Number of peaks $D$ to extract. Defaults to `self.num_sources`.

        Returns
        -------
        estimated_angles : torch.Tensor
            Estimated source angles of shape `(B, D)` or `(D,)`, sorted in ascending order.
        """
        was_1d = spectrum.ndim == 1
        spec = spectrum.unsqueeze(0) if was_1d else spectrum

        if grid is None:
            if self.grid is None:
                raise ValueError("Angular grid must be provided either at initialization or in forward().")
            g = self.grid
        else:
            g = grid.to(device=spec.device, dtype=torch.float32)

        if spec.shape[-1] != g.shape[0]:
            raise ValueError(
                f"Spectrum dimension {spec.shape[-1]} does not match grid length {g.shape[0]}."
            )

        D = num_sources if num_sources is not None else self.num_sources
        if D is None:
            raise ValueError("num_sources must be specified either at initialization or in forward().")

        B, N_g = spec.shape
        grid_step = (g[-1] - g[0]) / float(N_g - 1) if N_g > 1 else torch.tensor(0.0)

        # Detect local maxima: S[i] > S[i-1] and S[i] > S[i+1]
        is_peak = torch.zeros_like(spec, dtype=torch.bool)
        if N_g >= 3:
            is_peak[:, 1:-1] = (spec[:, 1:-1] > spec[:, :-2]) & (spec[:, 1:-1] > spec[:, 2:])
            is_peak[:, 0] = spec[:, 0] > spec[:, 1]
            is_peak[:, -1] = spec[:, -1] > spec[:, -2]
        else:
            is_peak[:] = True

        batch_results = []
        for b in range(B):
            peak_indices = torch.nonzero(is_peak[b], as_tuple=True)[0]

            if len(peak_indices) >= D:
                # Rank local maxima by peak height
                heights = spec[b, peak_indices]
                top_order = torch.argsort(heights, descending=True)[:D]
                chosen_idx = peak_indices[top_order]
            elif len(peak_indices) > 0:
                # Supplement with top values from full spectrum
                chosen = list(peak_indices.tolist())
                top_all = torch.argsort(spec[b], descending=True)
                for idx in top_all.tolist():
                    if idx not in chosen:
                        chosen.append(idx)
                    if len(chosen) == D:
                        break
                chosen_idx = torch.tensor(chosen, dtype=torch.int64, device=g.device)
            else:
                chosen_idx = torch.topk(spec[b], k=min(D, N_g)).indices

            if self.differentiable:
                # Continuous soft-argmax over local window around chosen peaks
                refined_angles = []
                for p_idx in chosen_idx:
                    p = int(p_idx.item())
                    w_start = max(0, p - self.window_size)
                    w_end = min(N_g, p + self.window_size + 1)
                    idx_win = torch.arange(w_start, w_end, device=spec.device)
                    # Normalize local window values to prevent overflow
                    local_vals = spec[b, idx_win]
                    local_logits = (local_vals - torch.amax(local_vals)) / max(self.temperature, 1e-4)
                    weights = torch.softmax(local_logits, dim=-1)
                    theta_soft = torch.sum(weights * g[idx_win])
                    refined_angles.append(theta_soft)
                angles_b = torch.stack(refined_angles)
            elif self.refine_peaks and N_g >= 3:
                # Sub-bin parabolic interpolation
                angles_raw = g[chosen_idx]
                refined_list = []
                for idx, ang in zip(chosen_idx, angles_raw):
                    k = int(idx.item())
                    if 1 <= k < N_g - 1:
                        y0 = spec[b, k - 1]
                        y1 = spec[b, k]
                        y2 = spec[b, k + 1]
                        denom = 2.0 * (y0 - 2.0 * y1 + y2)
                        if torch.abs(denom) > 1e-8:
                            delta = (y0 - y2) / denom
                            delta = torch.clamp(delta, min=-0.5, max=0.5)
                            refined_list.append(ang + delta * grid_step)
                        else:
                            refined_list.append(ang)
                    else:
                        refined_list.append(ang)
                angles_b = torch.stack(refined_list)
            else:
                angles_b = g[chosen_idx]

            # Sort angles in ascending order
            angles_sorted = torch.sort(angles_b).values
            batch_results.append(angles_sorted)

        out = torch.stack(batch_results, dim=0)
        return out.squeeze(0) if was_1d else out
