"""Block 2.6 — Algorithm-agnostic circular DOA & slowness evaluation metrics.

Pure NumPy/PyTorch metric suite shared by classical DOA estimators (Block 2) and
neural DA-MUSIC models (Block 3), with zero HDF5 or DataLoader coupling.

Public API:
    wrap_error_rad, bucket_masks, compute_doa_metrics,
    evaluate_predictions, format_metrics_table
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
from numpy.typing import ArrayLike

from pipeline.dataset import CLEAN_MIN_BEAM_SNR, CLEAN_MIN_COHERENCE

_ArrayInput = ArrayLike | torch.Tensor


def _to_f64(values: _ArrayInput) -> np.ndarray:
    """Convert a NumPy array-like or CPU/MPS PyTorch tensor to a ``float64`` ndarray."""
    raw = values.detach().cpu().numpy() if isinstance(values, torch.Tensor) else values
    return np.asarray(raw, dtype=np.float64)


def _to_f64_1d(values: _ArrayInput, name: str) -> np.ndarray:
    """Convert to a 1D ``float64`` array, raising ``ValueError`` if ``ndim > 1``."""
    arr = _to_f64(values)
    if arr.ndim > 1:
        raise ValueError(f"{name} must be 1D, got shape {arr.shape}")
    return np.atleast_1d(arr)


def _to_bool_1d(values: _ArrayInput, name: str) -> np.ndarray:
    """Convert to a 1D boolean array, raising ``ValueError`` if ``ndim > 1``."""
    raw = values.detach().cpu().numpy() if isinstance(values, torch.Tensor) else values
    arr = np.asarray(raw, dtype=bool)
    if arr.ndim > 1:
        raise ValueError(f"{name} must be 1D, got shape {arr.shape}")
    return np.atleast_1d(arr)


def wrap_error_rad(pred_rad: _ArrayInput, ref_rad: _ArrayInput) -> np.ndarray:
    """Compute signed circular difference ``pred - ref`` wrapped to ``[-pi, pi)`` in float64.

    Non-finite entries propagate as ``NaN`` without emitting NumPy ``RuntimeWarning``s.
    """
    diff = _to_f64(pred_rad) - _to_f64(ref_rad)
    finite = np.isfinite(diff)
    out = np.full(diff.shape, np.nan, dtype=np.float64)
    if np.any(finite):
        out[finite] = np.remainder(diff[finite] + np.pi, 2.0 * np.pi) - np.pi
    return out


def bucket_masks(
    beam_snr: _ArrayInput,
    coherence: _ArrayInput,
    clipped: _ArrayInput,
) -> dict[str, np.ndarray]:
    """Return ``{'all', 'clean', 'hard'}`` boolean masks matching ``H5SeismicDataset`` thresholds."""
    snr = _to_f64_1d(beam_snr, "beam_snr")
    coh = _to_f64_1d(coherence, "coherence")
    clip = _to_bool_1d(clipped, "clipped")
    if not (snr.shape == coh.shape == clip.shape):
        raise ValueError(
            f"QC arrays must have equal length; got beam_snr={snr.shape}, "
            f"coherence={coh.shape}, clipped={clip.shape}"
        )
    return {
        "all": np.ones(snr.shape, dtype=bool),
        "clean": (snr >= CLEAN_MIN_BEAM_SNR) & (coh >= CLEAN_MIN_COHERENCE) & (~clip),
        "hard": snr < CLEAN_MIN_BEAM_SNR,
    }


def compute_doa_metrics(
    pred_az_rad: _ArrayInput,
    ref_az_rad: _ArrayInput,
    pred_slow_skm: _ArrayInput | None = None,
    ref_slow_skm: _ArrayInput | None = None,
    include_chordal: bool = True,
) -> dict[str, float | int]:
    """Compute circular azimuth (and optional slowness) error metrics over finite pairs."""
    pred = _to_f64_1d(pred_az_rad, "pred_az_rad")
    ref = _to_f64_1d(ref_az_rad, "ref_az_rad")
    if pred.shape != ref.shape:
        raise ValueError(f"pred_az_rad {pred.shape} and ref_az_rad {ref.shape} must match")

    fin = np.isfinite(pred) & np.isfinite(ref)
    n = int(np.count_nonzero(fin))

    if n == 0:
        metrics: dict[str, float | int] = {
            "n": 0,
            "rmspe_rad": float("nan"),
            "rmspe_deg": float("nan"),
            "med_abs_deg": float("nan"),
            "bias_deg": float("nan"),
            "within_10_pct": float("nan"),
        }
        if include_chordal:
            metrics["rmce"] = float("nan")
            metrics["theta_eq_deg"] = float("nan")
    else:
        err_rad = wrap_error_rad(pred[fin], ref[fin])
        err_deg = np.rad2deg(err_rad)
        abs_deg = np.abs(err_deg)
        rmspe_rad = float(np.sqrt(np.mean(err_rad**2)))
        metrics = {
            "n": n,
            "rmspe_rad": rmspe_rad,
            "rmspe_deg": float(np.rad2deg(rmspe_rad)),
            "med_abs_deg": float(np.median(abs_deg)),
            "bias_deg": float(np.mean(err_deg)),
            "within_10_pct": float(100.0 * np.mean(abs_deg <= 10.0)),
        }
        if include_chordal:
            # Mean squared chordal distance on S^1: E[|e^{j pred} - e^{j ref}|^2] = E[2 - 2 cos(e)].
            mce = float(np.mean(2.0 - 2.0 * np.cos(err_rad)))
            metrics["rmce"] = float(np.sqrt(max(mce, 0.0)))
            metrics["theta_eq_deg"] = float(np.rad2deg(np.arccos(np.clip(1.0 - 0.5 * mce, -1.0, 1.0))))

    if pred_slow_skm is not None and ref_slow_skm is not None:
        ps = _to_f64_1d(pred_slow_skm, "pred_slow_skm")
        rs = _to_f64_1d(ref_slow_skm, "ref_slow_skm")
        if ps.shape != rs.shape or ps.shape != pred.shape:
            raise ValueError(
                f"Slowness arrays {ps.shape}, {rs.shape} must match azimuth shape {pred.shape}"
            )
        fin_s = np.isfinite(ps) & np.isfinite(rs)
        n_slow = int(np.count_nonzero(fin_s))
        metrics["n_slow"] = n_slow
        metrics["slow_mae_skm"] = (
            float(np.mean(np.abs(ps[fin_s] - rs[fin_s]))) if n_slow > 0 else float("nan")
        )

    return metrics


def evaluate_predictions(
    predictions: Mapping[str, tuple[_ArrayInput, _ArrayInput | None]],
    true_baz_rad: _ArrayInput,
    idc_az_rad: _ArrayInput | None = None,
    idc_slow_skm: _ArrayInput | None = None,
    beam_snr: _ArrayInput | None = None,
    coherence: _ArrayInput | None = None,
    clipped: _ArrayInput | None = None,
    include_chordal: bool = True,
) -> list[dict[str, Any]]:
    """Evaluate multiple methods across QC buckets against ``true`` (and optional ``idc``) references."""
    true_baz = _to_f64_1d(true_baz_rad, "true_baz_rad")
    n = len(true_baz)

    idc_az = _to_f64_1d(idc_az_rad, "idc_az_rad") if idc_az_rad is not None else None
    idc_slow = _to_f64_1d(idc_slow_skm, "idc_slow_skm") if idc_slow_skm is not None else None
    if idc_az is not None and len(idc_az) != n:
        raise ValueError(f"idc_az_rad length {len(idc_az)} != true_baz_rad length {n}")
    if idc_slow is not None and len(idc_slow) != n:
        raise ValueError(f"idc_slow_skm length {len(idc_slow)} != true_baz_rad length {n}")

    parsed: dict[str, tuple[np.ndarray, np.ndarray | None]] = {}
    for name, (p_az_raw, p_slow_raw) in predictions.items():
        p_az = _to_f64_1d(p_az_raw, f"predictions[{name!r}].az")
        if len(p_az) != n:
            raise ValueError(f"predictions[{name!r}].az length {len(p_az)} != {n}")
        p_slow = _to_f64_1d(p_slow_raw, f"predictions[{name!r}].slow") if p_slow_raw is not None else None
        if p_slow is not None and len(p_slow) != n:
            raise ValueError(f"predictions[{name!r}].slow length {len(p_slow)} != {n}")
        parsed[name] = (p_az, p_slow)

    if beam_snr is not None and coherence is not None and clipped is not None:
        snr_arr = _to_f64_1d(beam_snr, "beam_snr")
        if len(snr_arr) != n:
            raise ValueError(f"beam_snr length {len(snr_arr)} != {n}")
        buckets = (
            bucket_masks(snr_arr, coherence, clipped)
            if np.any(np.isfinite(snr_arr))
            else {"all": np.ones(n, dtype=bool)}
        )
    else:
        buckets = {"all": np.ones(n, dtype=bool)}

    rows: list[dict[str, Any]] = []
    for b_name, b_mask in buckets.items():
        # Reference 1: geometric ground-truth back-azimuth from origin.csv (no ground-truth slowness).
        for method, (p_az, _) in parsed.items():
            m = compute_doa_metrics(p_az[b_mask], true_baz[b_mask], include_chordal=include_chordal)
            rows.append({"reference": "true", "bucket": b_name, "method": method, **m})
        if idc_az is not None:
            m_idc = compute_doa_metrics(idc_az[b_mask], true_baz[b_mask], include_chordal=include_chordal)
            rows.append({"reference": "true", "bucket": b_name, "method": "IDC", **m_idc})

    if idc_az is not None:
        for b_name, b_mask in buckets.items():
            # Reference 2: IDC operational array estimates (azimuth + optional slowness).
            for method, (p_az, p_slow) in parsed.items():
                m = compute_doa_metrics(
                    p_az[b_mask],
                    idc_az[b_mask],
                    pred_slow_skm=p_slow[b_mask] if p_slow is not None else None,
                    ref_slow_skm=idc_slow[b_mask] if idc_slow is not None else None,
                    include_chordal=include_chordal,
                )
                rows.append({"reference": "idc", "bucket": b_name, "method": method, **m})

    return rows


def _fmt_num(val: Any, fmt: str) -> str:
    """Format numeric metric value, rendering missing/non-finite entries as '—'."""
    if val is None:
        return "—"
    if isinstance(val, int) and not isinstance(val, bool):
        return str(val)
    fval = float(val)
    return "—" if not math.isfinite(fval) else format(fval, fmt)


def format_metrics_table(rows: Sequence[Mapping[str, Any]]) -> str:
    """Format evaluation rows into clean aligned tables grouped by ``(reference, bucket)``."""
    if not rows:
        return ""

    groups: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for row in rows:
        key = (str(row.get("reference", "")), str(row.get("bucket", "")))
        groups.setdefault(key, []).append(row)

    sections: list[str] = []
    for (ref, bucket), group_rows in groups.items():
        cols: list[tuple[str, str, str]] = [
            ("Method", "method", ""),
            ("N", "n", "d"),
            ("RMSPE(rad)", "rmspe_rad", ".4f"),
            ("RMSPE(deg)", "rmspe_deg", ".2f"),
            ("MedAbs(deg)", "med_abs_deg", ".2f"),
            ("Bias(deg)", "bias_deg", "+.2f"),
            ("<=10deg(%)", "within_10_pct", ".1f"),
        ]
        if any("rmce" in r for r in group_rows):
            cols.extend([("RMCE", "rmce", ".3f"), ("ThetaEq(deg)", "theta_eq_deg", ".2f")])
        if any("slow_mae_skm" in r for r in group_rows):
            cols.append(("SlowMAE(s/km)", "slow_mae_skm", ".4f"))

        grid: list[list[str]] = [[h for h, _, _ in cols]]
        for r in group_rows:
            cells = [str(r.get("method", ""))]
            for _, k, fmt in cols[1:]:
                cells.append(_fmt_num(r.get(k), fmt))
            grid.append(cells)

        widths = [max(len(row[i]) for row in grid) for i in range(len(cols))]

        def _fmt_row(cells: list[str], w: list[int] = widths) -> str:
            parts = [cells[0].ljust(w[0])] + [cells[i].rjust(w[i]) for i in range(1, len(cells))]
            return "| " + " | ".join(parts) + " |"

        sep = "| " + " | ".join("-" * w for w in widths) + " |"
        lines = [f"### Reference: {ref} | Bucket: {bucket}", _fmt_row(grid[0]), sep]
        lines.extend(_fmt_row(r) for r in grid[1:])
        sections.append("\n".join(lines))

    return "\n\n".join(sections)
