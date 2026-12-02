# DA-MUSIC on Real GERES Seismic Array Data

A clean, modular, block-by-block research pipeline for **Deep Augmented MUSIC (DA-MUSIC)** and classical subspace Direction-of-Arrival (DOA) estimation on the **25-element GERES seismic array** (all **8,056** recorded events stored losslessly in raw HDF5).

**Authors:** Tomer Bachar & Ayala Levakov  
**Academic Supervisor:** Prof. Tirza Routtenberg  
**Institution:** School of Electrical and Computer Engineering, Ben-Gurion University of the Negev

---

## Design Philosophy
- **1 Block = 1 Single-Responsibility File:** Every stage has an explicit tensor contract, dedicated unit tests, and its own README for line-by-line review.
- **Raw Storage vs. Runtime DSP:** Raw waveforms (`[-30 s, +30 s)` around `arrival.time`) are packed once into a canonical HDF5 file (`data_prep/`). Filtering, windowing, subarray selection, and normalization happen cleanly at runtime (`pipeline/preprocess.py`).
- **Zero Data Leakage:** Models train strictly against geodesic ground-truth back-azimuth (`true_baz_rad` pointing **GERES → epicenter**). IDC expert-bulletin estimates (`idc_az_rad`, `idc_slow_skm`) live strictly in `meta` for benchmark comparison only.
- **Frozen Origin-Grouped Splits:** Train (80%) / Val (10%) / Test (10%) splits are grouped by `origin_id` and stratified across 12 azimuth sectors.
- **Default Benchmark Protocol:** `P + Pn` arrivals (excluding `N` noise triggers and `tx`), reported across **All / Clean (`beam_snr >= 4, coherence >= 0.5, ~clipped`) / Hard-LowSNR (`beam_snr < 4`)** buckets.

---

## Repository Layout

```text
DA_MUSIC/
├── data_prep/               # Pre-pipeline raw-to-HDF5 storage layer (see data_prep/README.md)
│   ├── schema.py            # Canonical 3-tier HDF5 contract, stratified splits, validator
│   ├── geres_to_h5.py       # Stage 1: pure lossless GERES miniSEED + CSV -> raw HDF5 converter
│   ├── compute_qc.py        # Stage 2: reusable QC tagger (beam_snr, coherence) on any raw HDF5
│   └── geres_geometry.csv   # Authoritative 25-station FDSN IM ENU coordinates [km]
├── pipeline/                # Data loading, preprocessing & experiment plumbing (see pipeline/README.md)
│   ├── preprocess.py        # Block 1: pure DSP (detrend, taper, zero-phase bandpass, slice, norm)
│   ├── dataset.py           # Block 1: H5SeismicDataset (PyTorch/NumPy loader + bucket filters)
│   ├── inspect_preprocess.py# Block 1: diagnostic CLI & 3-panel visual sanity-check plotter
│   ├── metrics.py           # Block 2: algorithm-agnostic circular DOA & slowness metrics
│   └── runner.py            # Block 2: batched classical DOA baseline evaluation runner & CLI
├── doa/                     # Plug-and-play DOA algorithm building blocks & models (see doa/README.md)
│   ├── covariance/          # Block 2: differentiable Welch CSD covariance (welch.py); Block 3: neural cov
│   ├── subspace/            # Block 2: mask-safe differentiable Hermitian EVD (evd.py)
│   ├── spectrum/            # Block 2: 2D (az, slowness) Bartlett, Capon/MVDR, Broadband MUSIC (seismic_2d.py)
│   ├── peaks/               # Block 2: global 2D argmax peak picker (argmax.py); Block 3: learned heads
│   └── algorithms/          # Block 2: unified nn.Module classical wrappers (classical.py)
├── tests/                   # Per-block unit tests (run via pytest)
├── docs/                    # Paper & audit notes
├── legacy_reference/        # Original TVT23 reference code (read-only reference)
└── _archive/                # Archived early synthetic codebase (also tagged v0-synthetic-archive)
```

---

## Quick Start (First Test & Visual Inspection)

```bash
# 1. Run the full unit test suite
.venv/bin/pytest -v

# 2. Stage 1: Pure raw conversion -> canonical raw HDF5 (~20 s, ~1.29 GB; run once ever)
.venv/bin/python -m data_prep.geres_to_h5 --max-events 0 --out data/geres/geres_raw.h5

# 3. Stage 2: Compute reference QC tags on the HDF5 (~10 s; re-run anytime with new --fmin/--fmax)
.venv/bin/python -m data_prep.compute_qc --h5 data/geres/geres_raw.h5

# 4. Inspect dataset stats, verify Block 1 preprocessing, and generate a 3-panel diagnostic plot
.venv/bin/python -m pipeline.inspect_preprocess --h5 data/geres/geres_raw.h5 --plot

# 5. Evaluate classical 2D DOA baselines (Bartlett, Capon, Broadband MUSIC) on the validation split
.venv/bin/python -m pipeline.runner --h5 data/geres/geres_raw.h5 --split val
```

Open `data/geres/preprocess_check.png` to inspect:
1. Raw vs. zero-phase bandpass-filtered 60 s trace with `noise_win`, `signal_win`, and `P (t=0)` shaded.
2. Preprocessed 25-station signal-window image showing coherent plane-wave moveout (and masked `GEC4` cleanly zeroed).
3. Station availability across all selected `P + Pn` events.

---

## Key References
- J. P. Merkofer, G. Revach, N. Shlezinger, T. Routtenberg, and R. J. G. van Sloun, *"DA-MUSIC: Data-Driven DoA Estimation via Deep Augmented MUSIC Algorithm,"* IEEE TVT, 2023. ([arXiv:2109.10581](https://arxiv.org/abs/2109.10581))
- H.-P. Harjes, *"Design and siting of a new regional array in central Europe,"* BSSA, vol. 80, pp. 1801–1817, 1990. (GERES array design)
