# ✅ DA-MUSIC Research & Engineering To-Do List

A living, prioritized roadmap for Tomer & Ayala's 4th-Year EE Project.

---

## 🎯 Phase 1: Foundations & Baseline Verification

- [x] **Repository & Clean Environment Setup**
  - [x] Initialize Git repository linked to `https://github.com/Tomer009/da-music-project`.
  - [x] Setup isolated virtual environment with modern PyTorch (complex numbers & MPS acceleration).
  - [x] Migrate legacy TVT23 code to `legacy_reference/`.
- [x] **Layer 0: Array Physics Module (`src/arrays/`)**
  - [x] Implement `BaseArray`, `UniformLinearArray`, `PlanarArray`, `UniformCircularArray`.
  - [x] Implement 25-station `GERESArray` with apparent slowness parameterization.
  - [x] Unit test suite: 26/26 tests passing.
- [x] **Layer 1: Signal Simulation Framework (`src/signals/`)**
  - [x] Implement narrowband generator (uncorrelated & fully coherent multipath).
  - [x] Implement broadband generator (Scenarios 1, 2, 3 OFDM).
  - [x] Unit test suite: 23/23 tests passing.
- [x] **Layer 2: Model-Based Subspace Baselines (`src/baselines/`)**
  - [x] Implement vectorized ascending-eigenspace Classical MUSIC.
  - [x] Implement Forward-Backward Spatial Smoothing (FBSS) for coherent sources.
  - [x] Implement Bartlett & MVDR Beamformers.
  - [x] Implement Broadband Incoherent MUSIC with true frequency-dependent steering vectors.
  - [x] Implement Differentiable Hungarian Permutation-Invariant RMSPE loss.
  - [x] Unit test suite: 26/26 tests passing.
- [x] **Layer 3: Modern DA-MUSIC Neural Framework (`src/models/`)**
  - [x] Implement Hermitian PSD Cholesky/Gram GRU covariance estimator.
  - [x] Implement Spatio-Temporal Attention covariance estimator.
  - [x] Implement Stable EVD with correct column eigenvector weighting.
  - [x] Implement MLP & Classical differentiable peak finders.
  - [x] Unit test suite: 20/20 tests passing.
- [x] **Layer 4: Training Engine & Benchmark Runner (`src/training/`)**
  - [x] Implement streaming on-the-fly & cached `SyntheticDataset`.
  - [x] Implement `DAMusicTrainer` with gradient clipping and scheduler support.
  - [x] Implement Table II Narrowband Benchmark executable script.
  - [x] Unit test suite: 15/15 tests passing.
- [ ] **Paper Baseline Replication**
  - [ ] Train DA-MUSIC (GRU) on Narrowband Table II scenarios ($D=2, 3, 4, 5$).
  - [ ] Train DA-MUSIC on Broadband Scenarios 1, 2, 3 (Table IV & Figs 15–20).
  - [ ] Generate comparative plots: RMSPE vs SNR ([-20, 20] dB), RMSPE vs Snapshots $T$ ([10, 200]).

---

## 🔍 Phase 2: Forensic Audit & Diagnostic Study (Tirza's Concerns)

- [x] **Static Codebase Autopsy**
  - [x] Documented in `docs/FORENSIC_AUDIT_REPORT.md` (broken loss gradient, unsorted eigenvalues, non-Hermitian covariance, hardcoded $f=1$ Hz bug, double-projected slowness).
- [ ] **Empirical Ablation Experiments**
  - [ ] Quantify the impact of Hermitian PSD enforcement vs. unconstrained matrices.
  - [ ] Quantify the impact of true subband frequency steering vs. hardcoded $f=1$ Hz.
  - [ ] Measure EVD gradient norms $\left\|\nabla_R \mathcal{L}\right\|$ during training with and without eigenvalue separation guards.
- [ ] **GERES Seismic Data Pipeline Investigation**
  - [ ] Talk with Malak to acquire raw Soreq / GERES event MAT files and IDC bulletin labels.
  - [ ] Audit station coordinate metadata for misplaced / perturbed sensor locations.
  - [ ] Ingest and inspect raw GERES recordings with our modular data loader.
  - [ ] Evaluate classical MUSIC and beamformer using direct horizontal apparent slowness $(p_x, p_y)$.
  - [ ] Benchmark DA-MUSIC against spatially colored seismic noise fields using `SpatiallyColoredNoiseGenerator`.
  - [ ] Study 2D array geometric layouts (Rings A, B, C, D) and subarray selections for optimal seismic beamforming.

---

## 🚀 Phase 3: Innovation & State-of-the-Art Advances

- [ ] **Spatio-Temporal Transformer / Attention Model**
  - [ ] Benchmark `SpatioTemporalAttentionCovariance` against `GRUCovarianceEstimator`.
  - [ ] Evaluate low-snapshot regime ($T = 10, 20, 50$).
- [ ] **Complex-Valued Neural Networks (CVNNs)**
  - [ ] Explore native complex activation functions (ModReLU, ComplexBatchNorm) without splitting into 2M real/imag channels.
- [ ] **Theoretical Benchmarking with Periodic CRB (PCRB)**
  - [ ] Implement the Periodic Cramér-Rao Bound (Routtenberg & Tabrikian) as the theoretical lower bound on all evaluation figures.
- [ ] **Final Project Report & Paper Preparation**
  - [ ] Compile comprehensive evaluation figures and comparative tables.
  - [ ] Prepare presentation slides for final EE project defense and meeting with Tirza.
