# Forensic Code & Physical Modeling Audit: Reference TVT23 Repository

**Audited Repository:** [DA-MUSIC/TVT23](https://github.com/DA-MUSIC/TVT23)  
**Authors of Original Code:** Merkofer et al. (IEEE TVT 2023)  
**Auditors:** Tomer Bachar & Ayala (BGU EE Project)  

---

## 1. Executive Summary

This forensic audit investigates the reference implementation of **Deep Augmented MUSIC (DA-MUSIC)** to determine why real-world seismic performance (GERES/Soreq) and broadband synthetic benchmarks were suboptimal. 

Our investigation uncovered **critical mathematical, autodiff, and physical modeling flaws** that explain the observed bottlenecks:
1. **Broken Gradient Flow in Permutation Loss (`perm_rmse`)**: A NumPy array conversion silently detaches the TensorFlow computational graph, resulting in zero autograd gradients ($\nabla_{\hat{\theta}} \mathcal{L} = 0$).
2. **Unsorted Eigenvalue Decomposition (`tf.linalg.eig` & `scipy.linalg.eig`)**: Neither solver guarantees eigenvalue ordering, leading to arbitrary scrambling of signal and noise subspaces.
3. **Unconstrained Covariance Matrices**: The surrogate covariance generator lacks Hermiticity ($R = R^H$) and Positive Semi-Definiteness ($R \succeq 0$) constraints, resulting in non-physical complex eigenvalues and non-orthogonal eigenvectors.
4. **Hardcoded Frequency in Broadband MUSIC**: Subband frequency was commented out and hardcoded to $f=1\text{ Hz}$ across all subbands in `broadbandMUSIC.py`.
5. **Physical Coordinate & Slowness Errors in GERES Seismic Data**: Elevation was arbitrarily fixed to $-45^\circ$, horizontal slowness was double-projected, and 12,000 snapshots were compressed into a single 16-element hidden vector.

---

## 2. Detailed Findings

### A. Broken Gradient Flow in `losses.py` (lines 231–243)
```python
num_samples = trueDoA.shape[0]
num_sources = trueDoA.shape[1]

allPerms = np.zeros((num_samples, np.math.factorial(num_sources), num_sources))
for i in range(num_samples):
    allPerms[i] = permutations(list(predDoA[i]))

diff = tf.math.floormod(((Subtract()([allPerms, trueDoA])) + angles[0, -1] / 2),
                        (angles[0, -1] - angles[0, 0])) - angles[0, -1] / 2
```
* **Mechanism**: Initializing `allPerms` as a NumPy array (`np.zeros`) and assigning tensor slices extracts raw float values, severing TensorFlow's backward graph.
* **Impact**: End-to-end backpropagation through `predDoA` is completely disabled.

### B. Unsorted Eigenspaces in `models.py` & Baselines
* `tf.linalg.eig` computes general non-Hermitian eigensystems without sorting. Slicing `[:, :, d:]` extracts arbitrary eigenvectors.
* When `tf.linalg.eigh` is used, eigenvalues are sorted in *ascending* order ($\lambda_1 \le \lambda_2 \le \dots$), meaning the noise subspace corresponds to columns `[:M-D]`, not `[d:]`.

### C. Non-Hermitian Covariance Generation
The network architecture:
```python
y = GRU(2 * m)(y)
y = Dense(2 * m * m)(y)
y = Reshape((2 * m, m))(y)
y = tf.complex(y[:, :m], y[:, m:])
```
outputs an unconstrained complex matrix. In array processing, spatial covariance must satisfy:
$$R = R^H, \quad z^H R z \ge 0 \quad \forall z \in \mathbb{C}^M$$
Without this, orthogonality between signal and noise subspaces is mathematically lost.

### D. Hardcoded Frequency in Broadband MUSIC (`broadbandMUSIC.py`, line 102)
```python
# a = build_steering_vect(array, continuum[0][j], freqs[(ind + len(fs) // NUMS)], ...)
a = build_steering_vect(array, continuum[0][j], 1, slow=slow)
```
The subband frequency was commented out, evaluating all subbands at $f = 1\text{ Hz}$, eliminating frequency-dependent phase shifts across broadband channels.

### E. Seismic Real Data Modeling Mismatches (`soreqData.py`)
1. **Slowness Double-Projection**: In seismology, catalog slowness is horizontal apparent slowness $p = \frac{\sin\theta}{v}$. Dividing by $v = 1/s$ and then multiplying by $\sin\theta$ multiplies by $\sin^2\theta$, corrupting physical delay vectors.
2. **Hardcoded Elevation**: Elevation is locked to $-45^\circ$, ignoring true wave incidence angles.
3. **Severe Compression**: Squeezing 12,000 snapshots of 18 seismic channels through a single GRU state of dimension 16 discards station cross-correlations and stationary signal statistics.

---

## 3. Recommended Remediation in New Architecture

1. **Modern PyTorch Implementation**: Use native complex autograd and `torch.linalg.eigh` (Hermitian solver guaranteeing real, sorted eigenvalues and stable gradients).
2. **Guaranteed Hermitian Positive Semi-Definiteness**: Parameterize covariance via Cholesky factor ($R = L L^H + \epsilon I$) or self-attention spatial gram matrices ($R = X X^H$).
3. **Differentiable Hungarian Matching**: Compute permutation assignments cleanly in the forward pass while preserving full gradient flow on matched angle pairs.
4. **Subspace Distance Loss**: Supervise subspace recovery via projection matrix distance $\|E_n E_n^H - \hat{E}_n \hat{E}_n^H\|_F^2$, invariant to individual eigenvector phase ambiguities.
5. **Horizontal Slowness Parameterization**: In seismic array processing, perform estimation directly in $(p_x, p_y)$ apparent slowness space.
