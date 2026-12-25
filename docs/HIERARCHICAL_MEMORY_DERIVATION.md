# Phase XII-B: Hierarchical Multiresolution Sum-of-Exponentials Derivation & Comparison

## 1. Mathematical Formulations

### 1.1 Candidate A — Nested Log-Laplace Trapezoidal Hierarchy (`NestedTrapezoidalSOE`)
For $0 < \beta < 1$ and $\gamma = 1 - \beta$, applying the Laplace transform identity $\tau^{\beta - 1} = \frac{1}{\Gamma(\gamma)} \int_0^\infty \lambda^{\gamma - 1} e^{-\lambda \tau}\,d\lambda$ with substitution $\lambda = e^u$ ($d\lambda = e^u du$) gives:
$$k_\beta(\tau) = \frac{\tau^{\beta - 1}}{\Gamma(\beta)} = \frac{1}{\Gamma(\beta)\Gamma(\gamma)} \int_{-\infty}^{\infty} e^{-\tau e^u + \gamma u}\,du.$$
Discretizing over $[u_{\min}, u_{\max}]$ with $M_\ell = 2^\ell M_0$ uniform subintervals ($h_\ell = (u_{\max} - u_{\min})/M_\ell$) produces strictly nested pole sets:
$$\Lambda_0 \subset \Lambda_1 \subset \cdots \subset \Lambda_L, \qquad \lambda_k^{(\ell)} = e^{u_{\min} + k h_\ell}, \qquad w_k^{(\ell)} = \frac{h_\ell}{\Gamma(\gamma)} \alpha_k e^{\gamma u_k^{(\ell)}},$$
where $\alpha_0 = \alpha_{M_\ell} = \frac{1}{2}$ and $\alpha_k = 1$ otherwise.
- **Coarsening ($\ell \to \ell - 1$):** Keep even-indexed states $m_{2j}^{(\ell)}$ unchanged and double weights — **$O(dK)$ with zero Gram solve**.
- **Refinement ($\ell - 1 \to \ell$):** Keep even-indexed states identically (halving weights); populate newly activated odd midpoint poles via interpolation, finite-horizon Cauchy-Gram $R_\sigma^{(t_j)}$, or `DyadicMomentArchive`.
- **Exact IR Remainder ($\lambda_0 = 0$):** Because $\int_0^{\lambda_{\min}} \frac{\lambda^{\gamma - 1}}{\Gamma(\gamma)} e^{-\lambda \tau} d\lambda = \frac{\lambda_{\min}^\gamma}{\Gamma(1+\gamma)} + O(\lambda_{\min}^{1+\gamma} T)$, adding $w_0 = \frac{\lambda_{\min}^\gamma}{\Gamma(1+\gamma)}$ at $\lambda_0 = 0$ removes the high-$\beta$ clamp floor completely.

### 1.2 Candidate B — Hybrid Local-History + Distant Nested SOE (`HybridLocalDistantSolver`)
Split at $\delta = L \Delta t$:
$$I^\beta f(t_n) = \underbrace{\frac{1}{\Gamma(\beta)} \int_{t_n - \delta}^{t_n} (t_n - s)^{\beta - 1} f(s)\,ds}_{\text{Exact product-trapezoidal over } L\text{-step ring buffer}} + \underbrace{\frac{1}{\Gamma(\beta)} \sum_{k=1}^K \left(w_k e^{-\lambda_k \delta}\right) \tilde{m}_k(t_n - \delta) + \frac{w_0}{\Gamma(\beta)} m_0(t_n - \delta)}_{\text{Delayed smooth SOE on } [\delta, T]},$$
where $\tilde{m}_k(t_n - \delta) = \int_0^{t_n - \delta} e^{-\lambda_k(t_n - \delta - s)} f(s)\,ds$ is fed by the forcing intervals exiting the ring buffer. This removes the weak singularity from the SOE, shrinks $\lambda_{\max}$ by $L\times$, and drops poles whose damped weights $w_k e^{-\lambda_k \delta} < 10^{-15} \max |w_j|$.

### 1.3 Candidate C — Dyadic Temporal Block-Moment Archive (`DyadicMomentArchive`)
Partitions $[0, t]$ into at most $\lceil \log_2 N \rceil + 1$ dyadic blocks $I_b = [a_b, b_b]$ storing Legendre-basis moments $(m_0, m_1, m_2)$ of $f(s)$ (exact for quadratic forcing on each block; binary-counter merge gives $O(d)$ amortized update and $O(d \log N)$ memory). Reconstructing any pole $\lambda_j$ at time $t_{\mathrm{now}}$ evaluates closed-form shifted exponential-Legendre integrals $\int_{-1}^1 e^{\alpha(\xi - 1)} P_p(\xi)\,d\xi$ with Taylor stabilization for $|\alpha| < 10^{-2}$.

---

## 2. Empirical Results (`results/phase12b_hierarchical_soe.json`)

### 2.1 Kernel Max Relative Error ($\beta = 0.75, \Delta t = 0.02, T = 5.0$)
| Modes $K$ | Phase XI GL-4 | Cand-A Nested Trap + IR | Cand-B Hybrid ($L=8$, $[\delta, T]$) | Gain (Cand-B vs GL-4) |
| :---: | :---: | :---: | :---: | :---: |
| $\sim 8$ | `3.84e-01` | `4.88e-02` | `3.50e-02` | `11.0x` |
| $\sim 12$ | `1.74e-01` | `8.72e-03` | `5.49e-03` | `31.7x` |
| $\sim 16$ | `7.85e-02` | `1.74e-03` | `1.00e-03` | `78.5x` |
| $\sim 24$ | `1.96e-02` | `1.63e-04` | `1.05e-04` | **`186.7x`** |
| $\sim 32$ | `5.50e-03` | `6.17e-05` | `5.09e-05` | `108.1x` |
| $\sim 48$ | `7.02e-04` | `2.67e-05` | `2.24e-05` | `31.3x` |

### 2.2 State Refinement & `33 -> 9 -> 33` Cycle Error (6 Forcings)
| Midpoint Init Method | `9 -> 17` Mean Err | `17 -> 33` Mean Err | `33 -> 9 -> 33` Mean (Max) | Median Build/Refine Time |
| :--- | :---: | :---: | :---: | :---: |
| `linear_interp` (in $u$) | `1.21e-01` | `3.48e-02` | `1.24e-01` (`5.31e-01`) | `71.3 us` |
| `cubic_interp` (in $u$) | `1.04e-01` | `2.01e-02` | `1.04e-01` (`4.90e-01`) | `90.3 us` |
| `gram` (Phase XI $R_\sigma$) | `3.08e-03` | `1.20e-03` | `4.91e-03` (`1.81e-02`) | `158.6 us` |
| **`archive` (Cand-C)** | **`1.25e-04`** | **`1.47e-04`** | **`1.74e-04` (`5.56e-04`)** | `452.2 us` |

**Honest negative finding:** Direct log-pole interpolation (`linear_interp`, `cubic_interp`) fails on localized pulses/oscillatory forcings (`10–12%` mean, `49–53%` max error) because narrow forcing spectra vary steeply in $u$. By contrast, `DyadicMomentArchive` reduces cycle error **`28.2×` below Phase XI Gram** with only $O(d \log N)$ storage.

### 2.3 End-to-End Exact Mittag-Leffler Trajectory Error ($\beta=0.75, T=5.0, N=250$)
| Target $K$ | Phase XI GL-4 | Cand-B Hybrid ($L=8$, active $K$) | Improvement |
| :---: | :---: | :---: | :---: |
| `8` | `7.308e-02` | `1.187e-02` (`K=8`) | `6.2x` |
| `12` | `3.834e-02` | `1.667e-03` (`K=12`) | `23.0x` |
| `16` | `1.659e-02` | `2.765e-04` (`K=16`) | **`60.0x`** |
| `24` | `2.976e-03` | `1.565e-04` (`K=24`) | `19.0x` |

## 3. Selection Decision

**Selected architecture for Phases XII-C through XII-K:** **Hybrid Local-History + Nested Log-Laplace Trapezoidal SOE with Exact $\lambda_0 = 0$ IR Remainder (`Cand-B`)**, paired selectively with **`DyadicMomentArchive` (`Cand-C`)** for recoverable memory reconstruction when modes expand after pruning.

Figure: `results/phase12b_hierarchical_soe.png` (mirrored to `paper/figures/phase12b_hierarchical_soe.png`).
