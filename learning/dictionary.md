# 📚 Array Signal Processing & DA-MUSIC Dictionary

A living reference dictionary for Tomer & Ayala's 4th-Year EE Project on **Deep-Augmented MUSIC (DA-MUSIC)**.

---

## 📡 1. Array Signal Processing & Physics Foundations

### **DoA (Direction of Arrival)**
* **Definition**: The spatial direction $(\theta, \phi)$ from which an electromagnetic or acoustic wavefront impinges upon a sensor array.
* **Notation**: $\theta$ (azimuth, usually $\in [-\pi/2, \pi/2]$ or $[0, 2\pi)$), $\alpha$ or $\phi$ (elevation).
* **Significance**: The primary parameter to estimate in radar, sonar, seismic monitoring, and wireless communications.

### **ULA (Uniform Linear Array)**
* **Definition**: A 1D array of $M$ identical sensor elements positioned along a straight line with uniform inter-element spacing $\Delta m$.
* **Standard Spacing**: $\Delta m = \lambda_{\min} / 2$ to prevent spatial aliasing (the spatial Nyquist criterion).
* **Steering Vector**: $\mathbf{a}(\psi) = [1, e^{-j \pi \sin\psi}, \dots, e^{-j \pi (M-1) \sin\psi}]^T$ (when $\Delta m = \lambda/2$).

### **Spatial Nyquist Criterion & Spatial Aliasing (Grating Lobes)**
* **Concept**: If sensor spacing $\Delta m > \lambda/2$, phase shifts between sensors exceed $2\pi$, causing ambiguous spatial peaks (grating lobes) where the array cannot distinguish between two distinct directions.

### **Steering Vector (Array Manifold Vector)**
* **Definition**: A complex vector $\mathbf{a}(\theta) \in \mathbb{C}^M$ characterizing the relative phase shifts and amplitudes observed across the $M$ array sensors due to a plane wave arriving from angle $\theta$.
* **Formula**: $a_m(\theta, f) = \exp(-j 2\pi f \tau_m(\theta)) = \exp\left(-j \frac{2\pi f}{c} \mathbf{r}_m \cdot \mathbf{u}(\theta)\right)$.

### **Snapshots ($T$)**
* **Definition**: The number of temporal samples $t = 1, \dots, T$ recorded simultaneously across the $M$ sensors.
* **Impact**:
  * As $T \to \infty$, the sample covariance $\hat{\mathbf{R}}_X = \frac{1}{T} \mathbf{X} \mathbf{X}^H$ converges to the true ensemble covariance $\mathbf{R}_X$.
  * For low $T$ (e.g. $T < 20$), sample covariance deviates significantly from $\mathbf{R}_X$, degrading classical algorithms.

---

## 🧮 2. Subspace Methods & Linear Algebra

### **Signal Subspace vs. Noise Subspace**
* **Ensemble Covariance**: $\mathbf{R}_X = \mathbf{A} \mathbf{R}_S \mathbf{A}^H + \sigma^2 \mathbf{I}$.
* **Signal Subspace ($\mathbf{E}_S \in \mathbb{C}^{M \times D}$)**: Spanned by the columns of the steering matrix $\mathbf{A}(\boldsymbol{\theta})$ (the $D$ eigenvectors corresponding to the $D$ largest eigenvalues).
* **Noise Subspace ($\mathbf{E}_N \in \mathbb{C}^{M \times (M-D)}$)**: The orthogonal complement of the signal subspace (the $M-D$ eigenvectors corresponding to minimal eigenvalues $\approx \sigma^2$).
* **Orthogonality Condition**: $\mathbf{E}_N^H \mathbf{a}(\theta_d) = \mathbf{0}$ for every true source angle $\theta_d$.

### **EVD (Eigenvalue Decomposition)**
* **Definition**: Factorizing a Hermitian matrix $\mathbf{R} = \mathbf{V} \boldsymbol{\Lambda} \mathbf{V}^H$ where $\boldsymbol{\Lambda} = \operatorname{diag}(\lambda_1, \dots, \lambda_M)$ and $\mathbf{V} = [\mathbf{v}_1, \dots, \mathbf{v}_M]$.
* **Sorting Convention**: In Hermitian solvers (`torch.linalg.eigh`), eigenvalues are sorted in **ascending order**:
  $$\lambda_1 \le \lambda_2 \le \dots \le \lambda_{M-D} \le \dots \le \lambda_M$$
  * Minimal $M-D$ eigenvalues: Noise subspace $\mathbf{E}_N = \mathbf{V}[:, :M-D]$.
  * Maximal $D$ eigenvalues: Signal subspace $\mathbf{E}_S = \mathbf{V}[:, M-D:]$.

### **MUSIC (Multiple Signal Classification)**
* **Principle**: Explores the orthogonality between steering vectors and the noise subspace.
* **Spatial Pseudo-Spectrum**:
  $$P_{\text{MUSIC}}(\psi) = \frac{1}{\mathbf{a}^H(\psi) \mathbf{E}_N \mathbf{E}_N^H \mathbf{a}(\psi)} = \frac{1}{\|\mathbf{E}_N^H \mathbf{a}(\psi)\|^2}$$
* **Peaks**: When $\psi \to \theta_d$, the denominator approaches 0, producing sharp pseudo-spectrum peaks at true DoAs.

### **Beamforming (Conventional / Bartlett & MVDR / Capon)**
* **Bartlett**: $P_{\text{CBF}}(\psi) = \frac{\mathbf{a}^H(\psi) \mathbf{R} \mathbf{a}(\psi)}{\mathbf{a}^H(\psi)\mathbf{a}(\psi)}$. Steers beam in direction $\psi$; wide mainlobe, poor resolution.
* **Capon / MVDR**: $P_{\text{MVDR}}(\psi) = \frac{1}{\mathbf{a}^H(\psi) \mathbf{R}^{-1} \mathbf{a}(\psi)}$. Minimizes total power while constraining unit gain in direction $\psi$; sharper than Bartlett, but sensitive to steering mismatches.

---

## ⚡ 3. Signal Coherence & Broadband Extensions

### **Coherent Signals vs. Incoherent (Uncorrelated) Signals**
* **Incoherent**: Incident signals $s_1(t), \dots, s_D(t)$ are statistically independent. The source covariance matrix $\mathbf{R}_S$ is full rank ($\operatorname{rank}(\mathbf{R}_S) = D$). Classical MUSIC succeeds.
* **Coherent (Multipath / Jamming)**: Incident signals are exact replicas of each other with deterministic attenuation and phase shifts ($s_d(t) = c_d s_1(t)$). $\operatorname{rank}(\mathbf{R}_S) = 1$.
  * **Failure Mechanism**: The signal subspace collapses to dimension 1. Classical MUSIC treats the remaining $D-1$ signal dimensions as noise, failing to resolve the sources.

### **Spatial Smoothing (FBSS: Forward-Backward Spatial Smoothing)**
* **Classical Solution to Coherent Signals**: Divides an $M$-element ULA into $P$ overlapping subarrays of size $L$.
* Averages subarray covariances $\mathbf{R}_f$ and backward conjugate $\mathbf{R}_b = \boldsymbol{\Pi} \mathbf{R}_f^* \boldsymbol{\Pi}$, restoring rank up to $P$ coherent signals at the expense of reducing effective aperture from $M$ to $L$.

### **Broadband Signals & CSS (Coherent Signal Subspace)**
* **Narrowband**: Bandwidth is small enough that propagation delay across array aperture is negligible compared to carrier period ($B \cdot \tau_{\max} \ll 1$).
* **Broadband**: Delay cannot be approximated by a single phase shift. Requires frequency decomposition (STFT / subbands).
* **CSS Focusing**: Uses transformation matrices $\mathbf{T}_b$ to focus subband covariances $\mathbf{R}(f_b)$ to a single focusing frequency $f_0$: $\mathbf{R}_{\text{focus}} = \sum \alpha_b \mathbf{T}_b \mathbf{R}(f_b) \mathbf{T}_b^H$.

---

## 🌍 4. Geophysics & Seismic Array Terms (GERES / Soreq)

### **GERES Array (German Experimental Seismic System)**
* **Location**: Bavarian Forest, Germany (IMS Station PS19).
* **Layout**: 25 vertical short-period seismometer stations arranged in 4 concentric rings (A, B, C, D) around a central site (GEA0). Aperture $\approx 4\text{ km}$.
* **Sampling Rate**: $40\text{ Hz}$.

### **Slowness Vector ($s$ or $\mathbf{p}$)**
* **Definition**: Reciprocal of velocity, representing wave propagation delay per unit distance.
* **Apparent Horizontal Slowness**: $\mathbf{s} = [p_x, p_y]^T$ (typically in $\text{s/km}$ or $\text{s/m}$).
  * Magnitude: $u = \|\mathbf{s}\| = \frac{\sin\theta_{\text{inc}}}{v_{\text{medium}}}$ where $\theta_{\text{inc}}$ is incidence angle.
  * Back-Azimuth ($\theta$): Direction from array to seismic epicenter: $\theta = \operatorname{atan2}(p_x, p_y)$.
* **Travel Delay**: $\tau_m = \mathbf{r}_m \cdot \mathbf{s} = x_m p_x + y_m p_y$.

---

## 🧠 5. Deep Learning & DA-MUSIC Architecture Terms

### **Surrogate (Pseudo) Covariance Matrix ($\tilde{\mathbf{R}}$)**
* Instead of computing empirical $\frac{1}{T}\mathbf{X}\mathbf{X}^H$, a neural network (e.g., GRU or Transformer) maps measurements $\mathbf{X}$ to a learned matrix $\tilde{\mathbf{R}}$.
* **Physical Constraint**: Must be Hermitian Positive Semi-Definite (PSD) ($\tilde{\mathbf{R}} = \tilde{\mathbf{R}}^H$, $\mathbf{z}^H \tilde{\mathbf{R}} \mathbf{z} \ge 0$).

### **RMSPE (Root Mean Square Periodic Error)**
* **Definition**: A metric accounting for periodic angular wrapping ($\bmod \pi$ or $\bmod 2\pi$) and permutation invariance across $D$ estimated sources:
  $$\text{RMSPE}(\boldsymbol{\theta}, \hat{\boldsymbol{\theta}}) = \min_{P \in \mathcal{P}_D} \sqrt{\frac{1}{D} \sum_{d=1}^D (\bmod_\beta(\theta_d - (P\hat{\theta})_d))^2}$$

### **Periodic Cramér-Rao Bound (PCRB)**
* The theoretical lower bound on variance of any periodic unbiased estimator (developed by Prof. Tirza Routtenberg & Prof. Joseph Tabrikian). Acts as the theoretical gold standard on performance plots.
