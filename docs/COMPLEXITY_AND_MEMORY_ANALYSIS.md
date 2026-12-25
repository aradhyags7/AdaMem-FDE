# Phase XI-E: Asymptotic Complexity & Explicit Memory Accounting

## 1. Purpose and Correction of Legacy Claims

Earlier summaries described AdaMem-FDE as having unconditional "$O(N \bar{K})$ time" and "$O(K)$ memory". Both claims conflate subcomponents and ignore non-trivial terms. This audit derives complete runtime and storage expressions covering every buffer in both the native Rust forward engine (`rust/adamem-core`) and the PyTorch training adjoint (`core/adjoint/adamem_adjoint.py`), and validates them against `results/phase11e_complexity.json`.

---

## 2. Exact Time Complexity

Let $N$ denote the number of discrete time steps, $d$ the state dimension, $B$ the training batch size, $\bar{K} = \frac{1}{N}\sum_{n=0}^{N-1} K_n$ the time-averaged active mode count, $K_{\max}$ the peak mode count, $N_{\mathrm{check}} \le N$ the number of error-check steps, $N_{\mathrm{adapt}}$ the number of adaptation events, and $C_f$ the wall-clock cost of a single vector-field evaluation $f_\theta(z, t)$.

### 2.1 Forward Integration Time

$$T_{\mathrm{fwd}} = \underbrace{O\!\left(N\left(C_f + \bar{K} d\right)\right)}_{\text{ETD-RK2 + } f_\theta \text{ evaluations}} + \underbrace{O\!\left(N_{\mathrm{check}}\, C_{\mathrm{est}}(K, d)\right)}_{\text{error monitoring}} + \underbrace{O\!\left(N_{\mathrm{adapt}}\left(K_{\max}^3 + d K_{\max}^2\right)\right)}_{\text{SOE rebuild, LU } R_\sigma \text{, } m \leftarrow R m}$$

where $C_{\mathrm{est}}$ depends on the estimator implementation:
- Legacy projected mode (unoptimized): $O(d K_{\max}^2)$ + heap allocations.
- Precomputed linear-functional projected mode (`delta_v`): $O(d K_{\max})$, zero allocations; with periodic checking stride $M$, $N_{\mathrm{check}} = \lceil N / M \rceil$.
- Independent shadow mode (`K_sh = K + delta_sh`): $O(N d (K + \Delta_{\mathrm{sh}}))$ per-step exponential updates using cached `(shadow_e, shadow_p1, shadow_p2)`.
- Non-uniform grids (e.g., Phase IX graded meshes): add $O(N \bar{K})$ ETD operator recomputations (`exp`, divisions) because $(E, \varphi_1, \varphi_2)$ cannot be cached across changing $\Delta t_n$.

### 2.2 Backward Adjoint Time (`_backward_discrete`)

$$T_{\mathrm{bwd}} = \underbrace{O\!\left(N\left(C_{\mathrm{VJP}} + \bar{K} d\right)\right)}_{\text{forward replay + reverse ETD-RK2}} + \underbrace{O\!\left(N_{\mathrm{adapt}}\, d K_{\max}^2\right)}_{\text{transpose jumps } R^\top a_m} + \underbrace{\mathbf{1}_{\beta\text{-learn}} \, O(N K_{\max}^2 C_{\mathrm{SOE}})}_{\text{local autograd w.r.t. } \beta}$$

where $C_{\mathrm{VJP}}$ is the cost of re-evaluating $f_\theta$ and computing reverse-mode VJPs wrt $(z, \theta)$ per step (2 evaluations per ETD-RK2 step: $z_n$ and $z_{\mathrm{pred}}$).

---

## 3. Explicit Storage Component Accounting

We must distinguish four separate memory regimes:

### 3.1 Solver Instantaneous Working Memory (Inference)
- Active ETD-RK2 buffers ($m, m_{\mathrm{pred}}, E, \varphi_1, \varphi_2, \lambda, w$): $O(d K_{\max} + K_{\max})$.
- Shadow estimator buffers: $O(K_{\max}^2)$ for `r_to_shadow` (projected) or $O(d(K_{\max} + \Delta_{\mathrm{sh}}))$ for `shadow_state` (independent).
- **Working memory total:** $O(d K_{\max} + K_{\max}^2)$ — independent of horizon $N$!
- **Measured on Duffing ($d=2, K_{\max} \le 48$):** `3,840`–`14,400` bytes (`3.75`–`14.1 KB`) across $N = 100 \dots 100{,}000$.

### 3.2 Output Trajectory & Event Logs (Inference)
- Trajectory array `z`: **$O(N d)$** (`8 * (N + 1) * d` bytes in `f64`).
- Adaptation event list (`R` matrices of size $K_{\mathrm{new}} \times K_{\mathrm{old}}$): **$O(N_{\mathrm{adapt}} K_{\max}^2)$**.
- **Critical bound:** Whenever $N > K_{\max}$, output trajectory storage $O(N d)$ **dominates** solver working memory $O(d K_{\max})$. At $N = 100{,}000$ on Duffing ($d=2$), `trajectory_output_bytes = 1,600,016 B` (`1.53 MB`), which is **`135.9×`** larger than `working_bytes = 11,776 B` (and at $N = 50{,}000$, `208.3×` larger). Thus "$O(K)$ memory" holds **only for the instantaneous memory bank**, never for full-trajectory output.

### 3.3 Neural FDE Training Memory (Forward Saved State + Backward Replay)
- **Before `.backward()` (Forward Retained State):**
  - `Direct Autograd` (unrolled ETD-RK2): retains full MLP hidden activations and SOE intermediate nodes across all $2N$ evaluations: **$O(N B (H_{\mathrm{MLP}} \cdot L + d \bar{K}))$**.
  - `AdaMemAdjointFunction` (`adjoint_mode="discrete"`): saves `z_traj` ($O(N B d)$) and `events` ($O(N_{\mathrm{adapt}} K_{\max}^2)$). (After Phase XI-E optimization, redundant `ctx.m_history` retention was restricted strictly to legacy `continuous` mode with learnable $\beta$).
- **During `.backward()` (Peak Replay Buffer):**
  - `_backward_discrete` replays the forward ETD trajectory into `step_records` containing `(m_curr, m_pred, z_pred)` per step, using **$O(N B d \bar{K})$** working tensors (plus single-step MLP activations $O(B H_{\mathrm{MLP}})$, NOT $O(N B H_{\mathrm{MLP}})$).
  - Note: Recomputing `m_curr` strictly backwards from $m_N$ via $E^{-1} = e^{+\lambda \Delta t_n}$ is numerically unstable for stiff poles ($\lambda \Delta t_n \gg 1$), so an $O(N)$ vs $O(\sqrt{N})$ trade-off applies unless binomial checkpointing is added over forward segments.

---

## 4. Empirical Scaling Measurements (`results/phase11e_complexity.json`)

### 4.1 Native Rust Horizon Scaling ($N = 100 \dots 100{,}000$, Duffing $\beta=0.80, d=2$)

- **Time Scaling Exponents ($\log t$ vs $\log N$, $N \ge 1000$):**
  - `FullHistory` ABM ($N \in [500, 5000]$): **`2.03`** (confirms quadratic $O(N^2)$).
  - `FixedSOE (K=24)`: **`1.00`** (confirms exact linear $O(N)$).
  - `Adaptive_Projected`: **`0.83`**; `Adaptive_Stride16`: **`0.89`**; `Adaptive_Independent`: **`0.90`** (slightly $< 1$ on $[10^3, 10^5]$ because $O(N_{\mathrm{adapt}} K_{\max}^3)$ reconfiguration setup overhead dominates small $N$ and amortizes as $N \to 10^5$).
- **Projection Construction Scaling wrt $K$ ($K \in [16, 96]$):** Empirical power-law exponent in Rust is **`2.56`** (reflecting the blend of $O(K^2)$ Cauchy-Gram entry assembly and $O(K^3)$ dense LU solve at moderate $K$).

### 4.2 Neural FDE Live PyTorch Tensor Storage Before `.backward()` (`batch=16, d=4, float32`)

| Network Width $H$ | Steps $N$ | Direct Autograd Saved Tensors | AdaMem Discrete Saved State | Memory Reduction Ratio |
| :---: | :---: | :---: | :---: | :---: |
| 32 | 40 | 528.9 KB | 52.4 KB | **10.1×** |
| 32 | 100 | 1,317.8 KB | 82.6 KB | **16.0×** |
| 32 | 200 | 2,608.4 KB | 140.5 KB | **18.6×** |
| 32 | 400 | 5,192.1 KB | 233.8 KB | **22.2×** |
| 128 | 40 | 2,208.1 KB | 300.6 KB | **7.3×** |
| 128 | 100 | 5,166.0 KB | 329.0 KB | **15.7×** |
| 128 | 200 | 10,054.8 KB | 385.0 KB | **26.1×** |
| 128 | 400 | **19,836.6 KB** | **482.0 KB** | **41.2×** |

(Note: Total Python `tracemalloc` heap stabilized at ~2.3 MB across all runs after initial PyTorch JIT/dispatcher warmup of ~32.7 MB on the very first invocation.)

## 5. Visual Summary

Generated white-background publication figure: `results/phase11e_complexity.png` (archived to `paper/figures/phase11e_complexity.png`).
