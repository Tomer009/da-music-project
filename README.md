# DA-MUSIC: Deep-Augmented Direction-of-Arrival Estimation

A modern, modular research framework for hybrid Model-Based / Data-Driven (MB/DD) Direction of Arrival (DoA) estimation.

**Authors / Researchers:** Tomer Bachar & Ayala  
**Academic Supervisor:** Prof. Tirza Routtenberg  
**Institution:** School of Electrical and Computer Engineering, Ben-Gurion University of the Negev  

---

## 📌 Project Overview

This repository houses our 4th-year Electrical Engineering capstone project focused on **Deep Augmented MUSIC (DA-MUSIC)**. The project bridges classical statistical array signal processing and modern deep learning across three primary phases:

1. **Foundations & Baseline Reproduction**:
   - Deep mathematical study of subspace methods (MUSIC, Beamforming, CSS).
   - Replicating narrowband, broadband, and real-world seismic benchmarks from Merkofer et al. (IEEE TVT 2023).
2. **Forensic Diagnostic & Audit**:
   - Investigating performance bottlenecks, numerical gradient stability in EVD backpropagation, and seismic physical modeling assumptions.
3. **Architectural & Algorithmic Innovation**:
   - Modernizing the model architecture with Spatio-Temporal Attention / Transformers, Complex-Valued Neural Networks (CVNNs), and stable differentiable subspace learning.

---

## 🗂️ Project Structure

```
da-music-project/
├── legacy_reference/         # Original TVT23 reference implementation (for auditing & baseline checks)
├── configs/                  # Experiment configuration files (YAML)
├── src/                      # Modern, modular simulation & modeling framework
│   ├── arrays/               # Sensor geometries (ULA, UCA, GERES seismic array)
│   ├── signals/              # Synthetic signal & noise generators (narrowband, OFDM broadband)
│   ├── models/               # Pluggable neural & classical components
│   │   ├── covariance/       # Surrogate covariance estimators (Sample Cov, GRU, Attention)
│   │   ├── subspace/         # Differentiable EVD & subspace projection
│   │   ├── spectrum/         # Spatial pseudo-spectrum computation
│   │   └── peak_finders/     # Classical & learned peak decoders
│   ├── losses/               # Differentiable permutation-invariant RMSPE & subspace losses
│   └── evaluation/           # Benchmark sweeps, metric calculation, and visualization
├── tests/                    # Unit & regression tests for physical and neural components
├── experiments/              # Executable experiment scripts
├── notebooks/                # Exploratory analysis and visual reports
└── docs/                     # Research notes, meeting logs, and mathematical derivations
```

---

## 🔬 Key Reference Literature
* Julian P. Merkofer, Guy Revach, Nir Shlezinger, Tirza Routtenberg, Ruud J. G. van Sloun, *"DA-MUSIC: Data-Driven DoA Estimation via Deep Augmented MUSIC Algorithm"*, IEEE Transactions on Vehicular Technology (TVT), 2023. ([arXiv:2109.10581](https://arxiv.org/abs/2109.10581))
* Original reference repository: [`https://github.com/DA-MUSIC/TVT23`](https://github.com/DA-MUSIC/TVT23)
