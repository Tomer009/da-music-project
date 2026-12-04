# `pipeline/` — Modular DA-MUSIC & Classical DOA Blocks

Every block in `pipeline/` lives in its own compact, single-responsibility file with an explicit tensor contract and dedicated unit tests under `tests/`.

## Current Status
- **Block 1 (Complete):** [preprocess.py](file:///Users/tomerbachar/Desktop/DA_MUSIC/pipeline/preprocess.py) (pure DSP) + [dataset.py](file:///Users/tomerbachar/Desktop/DA_MUSIC/pipeline/dataset.py) (`H5SeismicDataset`) + [inspect_preprocess.py](file:///Users/tomerbachar/Desktop/DA_MUSIC/pipeline/inspect_preprocess.py) (diagnostic CLI & plotter)
- **Block 2 (Complete):** `doa/` classical broadband 2D DOA blocks (see [doa/README.md](file:///Users/tomerbachar/Desktop/DA_MUSIC/doa/README.md)) + [metrics.py](file:///Users/tomerbachar/Desktop/DA_MUSIC/pipeline/metrics.py) (algorithm-agnostic circular metrics) + [runner.py](file:///Users/tomerbachar/Desktop/DA_MUSIC/pipeline/runner.py) (batched evaluation CLI)
- **Upcoming (Block 3):** Neural DA-MUSIC models & training loop reusing `doa/subspace/evd.py`, `doa/spectrum/seismic_2d.py`, and `pipeline/metrics.py`.

---

## Block 1: `preprocess.py` & `dataset.py`

### Ordered DSP Flow (`preprocess_waveforms`)
1. **Station / Subarray Filter (`_apply_station_filter`):** Optional `keep_stations` / `drop_stations` sliced consistently across `waveforms`, `station_mask`, and `station_names` (`dataset.py` slices `geom_enu_km` once via `resolve_station_indices`). Any masked channel (`station_mask == False`) is sanitized to exact `0.0` before DSP.
2. **Detrend (`float64`):** Linear detrend (removes slope + mean) on the full 60 s window (prevents IIR accumulator drift).
3. **Taper BEFORE Bandpass:** Tukey cosine taper (`alpha=0.10` → 5% on each end = `[-30, -27]` s and `[+27, +30]` s). Both `noise_win=(-25, -3)` s and `signal_win=(-0.5, 3.5)` s sit completely inside the flat `1.0` plateau, preventing filter edge ringing without distorting the P arrival.
4. **Zero-Phase Butterworth Bandpass:** 4-pole-per-edge SOS filter applied forward + backward (`sosfiltfilt`) so inter-station arrival delays $\tau_m$ and `p_sample_idx` suffer **zero phase shift**. Default `1.5–6.0 Hz` (override with `0.8–3.0 Hz` for teleseismic P studies).
5. **Exact Window Slicing (`_slice_window`):** Cuts `signal_win` (`(-0.5, 3.5)` s → `160` samples @ 40 Hz) and optional `noise_win` (`(-25.0, -3.0)` s → `880` samples @ 40 Hz).
6. **Mask-Safe Normalization (`_normalize_waveforms`):** Computed strictly over valid stations (`station_mask == True`); the same scale is applied to `noise` so SNR ratios stay physically consistent.

| Mode | Formula (valid stations $m \in V_i$) | Best Use Case |
|---|---|---|
| `"event_rms"` *(default)* | $\sigma_i = \sqrt{\frac{1}{|V_i|T}\sum_{m\in V_i, t} x_{i,m,t}^2}$ | Removes 4-decade GERES amplitude swings while preserving relative station gains and covariance subspace ($R \to R/\sigma_i^2$). |
| `"channel_rms"` | Per-station unit RMS | Equalizes station gains ($\hat{R}_{mm}=1$, correlation matrix); useful ablation vs `event_rms`. |
| `"noise_rms"` | Per-station pre-P noise RMS | Causal diagonal pre-whitening into SNR units (requires `noise_win`). |
| `"none"` | Unscaled | Raw physical units for classical checks. |

### Dataset Contract (`H5SeismicDataset`)
Preprocesses selected events once in L2-friendly chunks (`_CHUNK_SIZE=64`) and keeps compact `float32` PyTorch tensors in RAM (with a `max_cache_gb=4.0` safety guard; pass `include_noise=False` in neural training to save ~85% RAM, and use `DataLoader(..., num_workers=0)` on macOS).

Default filtering: **`phases=("P", "Pn")`** (excludes noise triggers `N` and ambiguous `tx`), with evaluation buckets:
- **`"all"`**: all selected phases
- **`"clean"`**: `beam_snr >= 4.0`, `coherence >= 0.5`, and `~clipped`
- **`"hard"`**: `beam_snr < 4.0`

Each `ds[i]` returns a PyTorch `DataLoader`-ready dictionary:
```python
{
    "x":            Tensor(M, T_sig),   # float32 preprocessed signal window
    "noise":        Tensor(M, T_noi),   # float32 preprocessed noise window (optional)
    "station_mask": Tensor(M,),         # bool (True = active sensor)
    "geom_enu_km":  Tensor(M, 3),       # float32 [East, North, Up] in km
    "true_baz_rad": Tensor(),           # float32 scalar ground truth in [0, 2*pi)
    "meta": {                           # NEVER fed into neural models!
        "event_id", "origin_id", "iphase", "split",
        "beam_snr", "coherence", "clipped",
        "idc_az_rad", "idc_slow_skm",   # Benchmark evaluation ONLY
    },
}
```

---

## Block 2: `metrics.py` & `runner.py`

### Algorithm-Agnostic Evaluation (`metrics.py`)
Pure NumPy/PyTorch circular DOA metric module with zero HDF5 or DataLoader coupling (accepts NumPy arrays or CPU/MPS PyTorch tensors):
- `wrap_error_rad(pred_rad, ref_rad)`: signed circular difference in $[-\pi, \pi)$ (`float64`, NaN-safe, zero warnings).
- `bucket_masks(beam_snr, coherence, clipped)`: `"all"`, `"clean"`, and `"hard"` masks sharing exact `CLEAN_MIN_BEAM_SNR` / `CLEAN_MIN_COHERENCE` constants with `H5SeismicDataset`.
- `compute_doa_metrics(...)`: `n`, `rmspe_rad`, `rmspe_deg`, `med_abs_deg`, `bias_deg`, `within_10_pct`, optional chordal `rmce` & `theta_eq_deg`, and optional `n_slow` & `slow_mae_skm`.
- `evaluate_predictions(...)` & `format_metrics_table(rows)`: evaluates all methods across QC buckets against both `true_baz_rad` (with an `"IDC"` comparison row) and `idc_az_rad`/`idc_slow_skm`, rendering aligned Markdown tables.

### Classical Evaluation CLI (`runner.py`)
Runs batched classical 2D DOA evaluation (`BartlettBeamformer`, `CaponBeamformer`, `BroadbandMUSIC`) on any split of a canonical HDF5 file (defaults to `--split val` so `test` stays untouched during tuning), prints formatted tables, and optionally exports CSV via `--out-csv` and the printed report via `--out-log`.

---

## Quick Verification Commands

```bash
# Run Block 1 & Block 2 unit tests
.venv/bin/pytest tests/test_preprocess.py tests/test_doa.py tests/test_metrics.py -v

# Print dataset split/bucket stats + save 3-panel diagnostic PNG
.venv/bin/python -m pipeline.inspect_preprocess --h5 data/geres/geres_raw.h5 --plot

# Try teleseismic 0.8-3.0 Hz band and drop GEC4
.venv/bin/python -m pipeline.inspect_preprocess --h5 data/geres/geres_raw.h5 --fmin 0.8 --fmax 3.0 --drop-stations GEC4 --plot

# Evaluate classical 2D DOA baselines on the validation split (auto CPU/MPS)
.venv/bin/python -m pipeline.runner --h5 data/geres/geres_raw.h5 --split val --out-csv results/val_classical.csv --out-log results/val_classical.log

# Teleseismic band / harmonic MUSIC ablation on pilot dataset
.venv/bin/python -m pipeline.runner --h5 data/geres/geres_pilot_200.h5 --split all --fmin 0.8 --fmax 3.0 --music-mode harmonic
```
