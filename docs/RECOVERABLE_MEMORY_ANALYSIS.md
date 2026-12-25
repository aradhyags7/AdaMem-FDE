# Phase XII-C: Recoverable Memory & Information-Preserving Pruning Analysis

## 1. Three-Tier Memory Hierarchy
1. **Tier 1 (Active SOE Memory):** $K_n$ nested log-Laplace modes contributing directly to $I^\beta_{\mathrm{history}}(t_n)$ ($O(d K_n)$ storage & step update).
2. **Tier 2 (Recent Ring Buffer):** Exact forcing values over the last $L$ steps ($O(L d)$ storage, handling the weak singularity near $\tau = 0$).
3. **Tier 3 (Compressed Archive — `DyadicMomentArchive`):** Binary-counter sequence of at most $\lceil \log_2 N \rceil + 1$ dyadic blocks $I_b = [a_b, b_b]$, each storing degree-2 Legendre moments $(m_0, m_1, m_2) \in \mathbb{R}^{3d}$ ($O(d \log N)$ storage, $O(d)$ amortized update).

## 2. Theoretical Error & Adjoint Properties
- **Recoverability Condition & Error Bound:** Because $(m_0, m_1, m_2)$ preserves quadratic polynomials exactly on each block $I_b$, reconstructing any pruned or newly inserted mode $\lambda_j$ satisfies:
  $$\left|m_j(t_n) - \widehat{m}_j^{\mathrm{arch}}(t_n)\right| \le \sum_{b=1}^{B} \frac{C |I_b|^4}{4!} \|f^{(3)}\|_{L^\infty(I_b)} e^{-\lambda_j(t_n - b_b)} \quad (\text{Peano residual}).$$
  High-frequency forcing satisfying $\omega |I_b| \gg 1$ inside merged ancient blocks is **irrecoverably lost**.
- **Exact Reconstruction Adjoint:** Each push, binary-counter merge, and exponential-moment evaluation is strictly linear in forcing history $f = (f_0, \dots, f_N)$, yielding a well-defined transpose map $\mathcal{A}^\top$ verified against explicit matrix construction to **`1.533e-15`** relative duality error.

## 3. Empirical Results (`results/phase12c_recoverable_memory.json`)

### 3.1 `33 -> 9 -> 33` Prune-Expand Cycle Error ($T=6.0, N=600, \beta=0.75$, 4 Archive Blocks)
| Forcing | Zero-Pad Err | Phase XI Gram Err | Dyadic Archive Err (Conv Err) | Winner |
| :--- | :---: | :---: | :---: | :--- |
| `localized_early_pulse` | `8.55e-01` | **`2.53e-03`** | `3.12e-03` (`7.08e-03`) | Gram (early pulse inside wide merged block) |
| `localized_late_pulse` | `8.56e-01` | `6.18e-03` | **`2.40e-03`** (`3.50e-03`) | Archive (`2.6x`) |
| `high_freq_oscillation` | `8.83e-01` | `1.45e-01` | **`1.62e-02`** (`4.99e-04`) | Archive (`9.0x`) |
| `chirp_accelerating` | `8.55e-01` | `5.19e-03` | **`9.76e-04`** (`1.13e-03`) | Archive (`5.3x`) |
| `multiscale_transient` | `8.55e-01` | `2.45e-04` | **`1.18e-04`** (`2.42e-04`) | Archive (`2.1x`) |
| `smooth_decay` | `8.55e-01` | `4.24e-04` | **`2.19e-04`** (`4.60e-04`) | Archive (`1.9x`) |

### 3.2 High-Frequency Loss Limit & Compression Ratio
- **High-frequency limit:** At $\omega = 80$ on $T=6.0$, archived convolution error rises to `1.387e-1` (`13.87%`), confirming the Peano sub-block loss limit.
- **Compression ($N=10{,}000, d=2$):** `5` blocks (`400 B`) vs `160,016 B` full history = **`400.0×` compression** (Python reference push cost: `344.1 ms`; native Rust implementation in Phase XII-J drops this to sub-millisecond).
- **Honest cost conclusion:** Maintaining a dyadic archive is worthwhile only when $K_{\max}$ is large ($d \gg 1$ or tight tolerances needing many modes across changing phases) where pruning saves substantial active state work; for small $K \le 24$, simply keeping a fixed nested SOE bank is cheaper than archive reconstruction.

Figure: `results/phase12c_recoverable_memory.png` (mirrored to `paper/figures/phase12c_recoverable_memory.png`).
