# ❓ Open Research Questions & Investigation Hypotheses

This document tracks unresolved scientific questions, hypotheses to test, and key inquiry points for our meetings with **Prof. Tirza Routtenberg** and **Ayala**.

---

## 🔬 Category 1: Real-World Seismic Data & Modeling (GERES / Soreq)

### Question 1.1: Why was the real seismic error capped at ~0.62 rad (~36°)?
* **Background**: In Table V of the paper, DA-MUSIC achieved 0.6269 rad, which is better than classical MUSIC (1.24 rad), but noticeably worse than IDC analyst bulletin precision (0.42 rad / 24°).
* **Investigation Hypotheses**:
  1. **Misplaced / Perturbed Sensors**: Were the physical GERES station coordinates recorded in the dataset slightly offset or inaccurate? How does sensor position perturbation degrade the beam pattern?
  2. **Spatially Colored Seismic Noise**: Real seismic noise (ambient microseisms, geological tremors) is correlated across nearby stations, violating the AWGN ($\sigma^2 \mathbf{I}$) assumption.
  3. **Double-Projected Slowness**: The legacy code multiplied by apparent slowness *and* $\sin\theta$ simultaneously, distorting travel-time delays.
  4. **Hardcoded Elevation (-45°)**: Real seismic waves arrive at steep, event-specific incidence angles. Treating all arrivals as 45° introduces massive phase mismatch.
  5. **Extreme Temporal Compression**: Squeezing 12,000 snapshots into a single 16-element GRU hidden state loses station cross-correlation dynamics.
  6. **Ground Truth Label Noise**: The IDC bulletin labels have $\pm 20^\circ$ analyst uncertainty. Is the model hitting the noise ceiling of the catalog labels?

### Question 1.2: Geometric Design of 2D Seismic Arrays
* How does the spatial geometry of the 25 GERES stations (concentric rings A, B, C, D) impact resolution?
* Which subarray configurations optimize beam resolution while suppressing grating lobes?

### Question 1.3: Should we parameterize seismic DoA in Horizontal Slowness $(p_x, p_y)$ rather than Azimuth $(\theta)$?
* **Physics Insight**: Seismologists almost never estimate $(\theta, \phi)$ directly; they estimate the 2D apparent slowness vector $\mathbf{s} = [p_x, p_y]$ in $\text{s/km}$.
* **Hypothesis**: Reformulating the output head to predict $(p_x, p_y)$ eliminates spherical singularity at the poles and matches array plane wavefront delays $\tau_m = x_m p_x + y_m p_y$.

---

## 🧠 Category 2: Neural Architecture & Gradient Mechanics

### Question 2.1: Did EVD Gradient Degeneracy Silently Destabilize Training?
* **Math Context**: In backpropagation through eigendecomposition, the gradient of eigenvector $\mathbf{v}_i$ contains terms proportional to:
  $$\frac{1}{\lambda_i - \lambda_j} \quad \text{for } j \ne i$$
* **Problem**: In array processing, the $M-D$ noise eigenvalues naturally cluster near $\sigma^2$ ($\lambda_i \approx \lambda_j$).
* **Question**: Did the authors experience gradient explosions or silent NaN clamping during training? How does our gradient norm clipping + diagonal eigenvalue separation regularizer affect convergence?

### Question 2.2: How does Spatio-Temporal Self-Attention compare against the GRU?
* **Hypothesis**: A GRU is fundamentally sequential and causal, but snapshots in array processing are stationary spatial observations where snapshot order does not carry sequential causality.
* **Proposal**: Multi-Head Self-Attention across snapshots computes an adaptive, data-driven covariance without sequential vanishing gradients. Can attention outperform GRU on low-snapshot ($T < 50$) regimes?

---

## 📐 Category 3: Algorithmic & Loss Formulation

### Question 3.1: Hungarian Assignment vs. Modulo Loss Discontinuities
* **Problem**: In the original paper, modulo arithmetic $\bmod \pi$ produced non-differentiable step jumps at the boundary angles ($-\pi/2, \pi/2$).
* **Question**: Does using smooth continuous periodic losses (e.g. cosine distance $1 - \cos(\theta - \hat{\theta})$ or Hungarian optimal matching) provide smoother gradient trajectories for multi-source training?

### Question 3.2: Can we eliminate the EVD step entirely?
* **Theoretical Inquiry**: EVD has complexity $O(M^3)$ and gradient singularities. Could the neural network directly predict the **noise subspace projection operator** $\mathbf{\Pi}_N = \mathbf{I} - \mathbf{E}_S \mathbf{E}_S^H$ or predict angles directly using learned spatial filters?
