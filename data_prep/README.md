# `data_prep/` — Pre-Pipeline Raw Storage & Canonical HDF5 Schema

`data_prep/` is **not** a DSP or ML block — it is a one-time storage conversion layer that packs raw external datasets (such as GERES miniSEED archives + CSS3.0 CSV tables) into a single, standardized, fast-to-read **raw HDF5** file.

> **Why store raw waveforms instead of pre-filtered `.npz` files?**
> Baking a bandpass filter (e.g. `1.5–6.0 Hz`) or a 4-second cut onto disk forces you to re-parse the 3.4 GiB `.tar.gz` every time you test a new frequency band (`0.8–3.0 Hz`), a longer window, or learned raw-waveform features. Storing raw un-filtered `[-30 s, +30 s)` windows (`2,400` samples at `40 Hz`, centered on `arrival.time`) takes ~1.3 GB on disk and lets `pipeline/preprocess.py` run any DSP experiment on the fly.

---

## Files

| File | Role |
|---|---|
| [schema.py](file:///Users/tomerbachar/Desktop/DA_MUSIC/data_prep/schema.py) | Defines the canonical 3-tier HDF5 contract, origin-grouped azimuth-stratified splitting (`assign_stratified_splits`), typed HDF5 accessors, and strict validation (`validate_h5`). |
| [geres_to_h5.py](file:///Users/tomerbachar/Desktop/DA_MUSIC/data_prep/geres_to_h5.py) | **Stage 1 (Pure Raw Conversion):** Streams `GERES2025data.tar.gz` + CSS3.0 CSVs into `geres_raw.h5` (~20 s, ~20 MB RAM, `(1, M, T)` LZF chunks). Zero SciPy/DSP — run once ever. |
| [compute_qc.py](file:///Users/tomerbachar/Desktop/DA_MUSIC/data_prep/compute_qc.py) | **Stage 2 (Reusable QC Enricher):** Opens any canonical `.h5` in `"r+"` mode and writes `beam_snr`, `coherence`, and `extra/single_snr` with configurable `--fmin`, `--fmax`, `--max-lag`, and windows (~5 s, never touches `.tar.gz`). |
| [geres_geometry.csv](file:///Users/tomerbachar/Desktop/DA_MUSIC/data_prep/geres_geometry.csv) | Authoritative 25-element GERES survey coordinates (`East, North, Up` in km, FDSN `IM` network, 3.92 km aperture). |

---

## Canonical 3-Tier HDF5 Contract

Every downstream block in `pipeline/` reads **only** this contract, so future arrays/formats drop straight in once converted.

### Tier 1 — Core (Required)
| Dataset / Attr | Shape | Dtype | Description |
|---|---|---|---|
| `waveforms` | `(N, M, T)` | `float32` | Raw un-filtered ADC counts (`0.0` where `station_mask == False`). Exact for `|x| <= 2^24` (GERES2025 converted max is `5.19e6`). |
| `geom_enu_km` | `(M, 3)` | `float32` | Sensor coordinates `[East, North, Up]` in km relative to array reference `(48.845°N, 13.702°E, 1132 m)`. |
| `true_baz_rad` | `(N,)` | `float32` | Geodesic array-to-event back-azimuth in `[0, 2π)` rad, clockwise from North (`0=N, π/2=E`). **Training ground truth.** |
| `split` | `(N,)` | `int8` | Frozen split ID: `0=train` (80%), `1=val` (10%), `2=test` (10%), grouped by `origin_id` and stratified over 12 azimuth sectors. |
| `attrs["fs"]` | scalar | `float` | Sampling frequency in Hz (`40.0` for GERES). |
| `attrs["p_sample_idx"]` | scalar | `int` | Sample index of `arrival.time` inside `[0, T)` (`1200` for `[-30, +30)` s at `40 Hz`). |

### Tier 2 — Standard Optional (Used Automatically When Present)
| Dataset | Shape | Dtype | Description |
|---|---|---|---|
| `station_mask` | `(N, M)` | `bool` | `True` where sensor `m` had an intact gapless trace over `[-30, +30)` s (across all 8,056 GERES2025 events, `GEC4` is active `88.6%` / absent `11.4%`; in the first 200-event pilot it is absent `92.5%`). |
| `station_names` | `(M,)` | `utf-8` | Canonical station names (`GEA0..GEA3`, `GEB1..GEB5`, `GEC1..GEC7` with `GEC2B`, `GED1..GED9`). |
| `idc_az_rad` | `(N,)` | `float32` | IDC expert-bulletin azimuth `[0, 2π)` rad. **Benchmark comparison ONLY — NEVER neural model input.** |
| `idc_slow_skm` | `(N,)` | `float32` | IDC slowness converted from `s/deg` to `s/km` (`÷ 111.195`). **Benchmark comparison ONLY — NEVER neural model input.** |
| `iphase` | `(N,)` | `utf-8` | Phase label (`P`, `Pn`, `tx`, `N`, etc.). All phases are stored; `pipeline/dataset.py` filters (`P + Pn` by default). |
| `beam_snr` | `(N,)` | `float32` | Reference delay-and-sum beam SNR computed on a temporary `1.5–6.0 Hz` filtered copy (non-circular shift). |
| `coherence` | `(N,)` | `float32` | Reference mean peak normalized cross-correlation across stations `[0, 1]` on the temporary filtered copy. |
| `clipped` | `(N,)` | `bool` | `True` if any valid raw sample hit `>= 98%` of `int32` full scale. |
| `event_id` / `origin_id` | `(N,)` | `int64` | CSS3.0 `arid` and `orid` identifiers (`-1` if unknown). |

### Tier 3 — Extras (`/extra/<name>`)
Dataset-specific analysis columns (`dist_deg`, `ev_depth_km`, `ev_mb`, `single_snr`, `idc_snr`, `p_offset_s`, `n_channels`) stored under `/extra/` without changing the core contract.

---

## Coordinate & Sign Conventions

- **Back-azimuth $\theta \in [0, 2\pi)$:** Clockwise from North, pointing **from the array toward the earthquake epicenter** (`gps2dist_azimuth(array_lat, array_lon, event_lat, event_lon)`).
- **Horizontal slowness vector:** $\mathbf{s} = u\,[\sin\theta,\, \cos\theta]^T$ (East, North) in `s/km`.
- **Plane-wave arrival delay at station $\mathbf{r}_m = [e_m, n_m]^T$:** $\tau_m = -\mathbf{s}\cdot\mathbf{r}_m$ (so $x_m(t) = s_0(t - \tau_m)$ arrives earlier at stations closer to the source).
- **Frequency-domain steering vector (standard `np.fft.rfft` $e^{-j2\pi ft}$ and $R = X X^H$):** $a_m(f) = \exp(-j\,2\pi f\,\tau_m) = \exp(+j\,2\pi f\,\mathbf{s}\cdot\mathbf{r}_m)$ (verified via Bartlett $a^H R a$ on clean GERES events: `5.2°` median error vs `true_baz_rad`).

---

## Commands

```bash
# 1. Run data_prep unit tests
.venv/bin/pytest tests/test_data_prep.py -v

# 2. Stage 1 — Pure lossless conversion: all 8,056 GERES events (~20 s, ~1.29 GB; run once ever)
#    (Use --max-events 200 --out data/geres/geres_pilot_200.h5 for a 1-second pilot)
.venv/bin/python -m data_prep.geres_to_h5 --max-events 0 --out data/geres/geres_raw.h5

# 3. Stage 2 — Attach (or recompute) reference QC tags directly on the H5 (~10 s, never touches .tar.gz)
.venv/bin/python -m data_prep.compute_qc --h5 data/geres/geres_raw.h5
```
