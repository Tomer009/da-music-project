# 📚 Array Signal Processing & DA-MUSIC Dictionary

A living reference dictionary for Tomer & Ayala's 4th-Year EE Project on **Deep-Augmented MUSIC (DA-MUSIC)**.

---

## 📡 1. Signal Processing & Array Physics

### **DoA (Direction of Arrival)**
* **Definition**: The geometric angle $(\theta, \phi)$ from which an incoming wavefront hits the array.
* **Notation**: $\theta$ (azimuth, usually in $[-\pi/2, \pi/2]$ or $[0, 2\pi)$), $\alpha$ or $\phi$ (elevation).

### **Impinging (Impinging Wavefronts / Signals)**
* **Plain Meaning**: "Hitting" or "striking" the array from the outside.
* **Physics Meaning**: Waves radiating from distant emitters (e.g. radar reflections, acoustic speakers, seismic earthquake epicenters) that travel through the medium and physically collide with/are detected by the array sensors.

### **Wavefront**
* **Definition**: The continuous spatial surface connecting all points of a wave having identical phase at a given instant. In far-field scenarios, spherical wavefronts flatten out and arrive as **plane waves**.

### **Far-Field Region**
* **Definition**: The region where the distance $r$ from the source to the array is much larger than the array aperture $D_{\text{array}}$ ($r \gg \frac{2 D_{\text{array}}^2}{\lambda}$).
* **Consequence**: Waves arrive as parallel straight lines (plane waves). If sources were in the "near-field", waves would arrive curved (spherical), requiring estimation of both *distance* and *angle*.

### **Snapshots ($T$)**
* **Definition**: The number of simultaneous time samples $t = 1, \dots, T$ collected across all sensors.
* **Impact**:
  * Large $T$ ($T \to \infty$): The empirical covariance $\frac{1}{T}\mathbf{X}\mathbf{X}^H$ converges to the true ensemble covariance.
  * Low $T$ ($T < 20$): Empirical covariance is noisy and biased; classical algorithms degrade sharply.

### **Narrowband vs. Broadband (Why Delays become Phase Shifts)**
* **Narrowband**: Bandwidth $B$ is very small compared to carrier frequency $f_c$ ($B \ll f_c$). Time delay $\tau$ across the array causes a simple phase shift: $s(t - \tau) \approx s(t) e^{-j 2\pi f_c \tau}$.
* **Broadband**: Signals span many frequencies ($B \sim f_c$). A single constant phase shift is no longer valid. In the time domain, propagation delay is a time shift $s(t - \tau)$ (convolution in time), which translates in the frequency domain to a frequency-dependent phase: $S(f) e^{-j 2\pi f \tau}$. Multiple frequencies arrive simultaneously, each experiencing a different phase shift across the sensors!

### **Closely Spaced Signals**
* Two signals whose angle difference $\Delta \theta = |\theta_1 - \theta_2|$ is smaller than the beamwidth of the array aperture ($\approx \frac{\lambda}{M \Delta m}$). Classical beamformers merge them into one blurry peak; MUSIC can separate them only at high SNR and sufficient snapshots.

### **Unbiased Estimator ("Unbiased compared to what?")**
* An estimator $\hat{\theta}$ is **unbiased** if its expected value equals the true angle: $\mathbb{E}[\hat{\theta}] = \theta_{\text{true}}$.
* "Asymptotically unbiased" means as the number of snapshots $T \to \infty$, the systematic error (bias) goes to zero.

---

## 🧮 2. Subspace Methods & Linear Algebra

### **Model-Based (MB) vs. Data-Driven (DD)**
* **MB (Model-Based)**: Derives an algorithm entirely from mathematical physics equations and statistical assumptions (e.g. assuming AWGN, plane waves, known sensor positions, uncorrelated signals). Examples: MUSIC, ESPRIT, Bartlett Beamformer.
  * *Why they also use data*: They take measured sensor readings $\mathbf{X}$ as input, but their calculation rules are 100% analytically fixed by the model.
* **DD (Data-Driven)**: Learns the mapping from inputs to outputs from a dataset of training examples using neural networks without needing exact closed-form physical equations.
* **Hybrid MB/DD (like DA-MUSIC)**: Combines the best of both: uses deep learning to learn the fragile parts (covariance estimation) while preserving the interpretable physical backbone (EVD, steering vectors, spectrum).

### **Surrogate (Surrogate Covariance Matrix)**
* **Plain Meaning**: A "stand-in", "proxy", or "substitute".
* **DA-MUSIC Meaning**: Instead of calculating the raw empirical covariance $\hat{\mathbf{R}} = \frac{1}{T}\mathbf{X}\mathbf{X}^H$ (which collapses when signals are coherent or broadband), a neural network predicts a **surrogate** (pseudo) covariance matrix $\tilde{\mathbf{R}}$. It mimics a clean, decorrelated covariance matrix specifically tailored to make downstream MUSIC succeed.

### **Coherent Signal Subspace (CSS)**
* **Definition**: A coherent broadband array processing technique. It breaks broadband signals into frequency bins, then uses mathematical focusing transformation matrices $\mathbf{T}_b$ to transform and align the signal subspaces of all bins into a single surrogate narrowband covariance matrix at a reference frequency $f_0$.

### **Spatial Smoothing (FBSS)**
* **Definition**: Dividing an array into overlapping subarrays and averaging their covariance matrices. This breaks the correlation of coherent signals and restores the rank of the signal covariance matrix.

### **FTMR (Full-Row Toeplitz Matrix Reconstruction)**
* A mathematical technique (used in paper citation [28]) that reconstructs a Toeplitz-structured covariance matrix to decorrelate coherent signals before running EVD.

---

## 🧠 3. Machine Learning & Neural Network Architectures

### **Model-Agnostic**
* A neural network or algorithm that **makes no assumptions** about the underlying physical model or array geometry. It treats the physical system as an arbitrary black box.

### **Dense NN (DNN / MLP / Fully Connected)**
* Standard neural network where every neuron in layer $l$ is connected to every neuron in layer $l+1$. Good for general non-linear transformations, but has many parameters and does not exploit spatial/temporal locality.

### **Convolutional NN (CNN)**
* A neural network using sliding filters (kernels) to exploit spatial or temporal translation invariance and local neighborhood structure.

### **Sparse-Connected NN**
* A neural network where connections between layers are pruned or restricted, so neurons only connect to a small subset of inputs (reducing parameters and preventing overfitting).

### **U-Net Architecture**
* An encoder-decoder architecture with "skip connections" that transfer high-resolution feature maps from contracting layers directly to expanding layers. Originally designed for biomedical image segmentation; in DoA, used to map raw sensor maps directly to continuous angular spatial spectra.

### **ResNet (Residual Neural Network)**
* A deep CNN using "residual skip connections" ($\mathbf{y} = \mathcal{F}(\mathbf{x}) + \mathbf{x}$), allowing gradients to flow directly through hundreds of layers without vanishing or exploding.

### **Multi-Label Classification vs. Continuous Regression in DoA**
* **Continuous Regression**: The network outputs $D$ real numbers directly: $\hat{\theta} = [12.4^\circ, -45.1^\circ]$.
* **Multi-Label Classification**: The angular domain $[-90^\circ, 90^\circ]$ is divided into a discrete grid of $R$ bins (e.g. 360 bins of $0.5^\circ$). The network outputs $R$ probabilities between 0 and 1. The labels are the **locations/bins** where sources are present (e.g. bin 45 and bin 120 are "1", all other bins are "0").
* *The "However" drawback in [18]*: If you have multiple sources and want fine angular resolution, the grid must be very dense (thousands of classes), and resolving closely-spaced sources on a discrete grid becomes computationally heavy and limited by bin quantization.

### **Discrete MUSIC Spectrum Regression (Citations [25], [26])**
* Instead of predicting angles directly, the CNN is trained to take the sample covariance matrix and output the **curve of the MUSIC pseudo-spectrum** $P(\theta)$ across discrete grid points.
* *Why this inherits drawbacks*: If you train a network using classical MUSIC spectrum as its ground-truth target label, the network learns all of MUSIC's weaknesses (it fails whenever classical MUSIC fails, such as on coherent sources!).
