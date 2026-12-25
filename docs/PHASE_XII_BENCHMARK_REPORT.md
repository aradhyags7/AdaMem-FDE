# Phase XII-K: Native Rust State-of-the-Art Benchmark Report & Acceptance Gates

## 1. Benchmark Configuration & Fairness Protocol

All solvers executed inside the **same compiled native Rust engine** (`_adamem_rs`, `release` profile, `rustc 1.101.0`, `float64` precision) on identical grids, initial conditions, and physical parameters (median of repeated runs after warmup; see `environment` in [results/phase12k_benchmarks.json](file:///c:/Users/ASUS/OneDrive/Desktop/AdaMem-FDE/results/phase12k_benchmarks.json)).

External baseline: **McLean (2018) Pure Log-Laplace Trapezoidal SOE** (no local singular split, no $\lambda_0 = 0$ IR remainder mode), isolating the exact contribution of Phase XII's hybrid split and infrared mode.

Figure: [results/phase12k_benchmarks.png](file:///c:/Users/ASUS/OneDrive/Desktop/AdaMem-FDE/results/phase12k_benchmarks.png) (mirrored in `paper/figures/phase12k_benchmarks.png`).

## 2. B1 — Analytical Mittag-Leffler (`T = 5.0, N = 250, dt = 0.02`)

| $\beta$ | Phase XI GL-4 (`K=32`) | McLean Pure (`K=17`) | Phase XII Hybrid+IR (`K=17`) | Gain vs GL-4 | Gain vs McLean |
|---:|---:|---:|---:|---:|---:|
| 0.30 | `3.47e-02` | `3.36e-02` | **`5.26e-04`** | `66.0×` | `63.8×` |
| 0.50 | `6.95e-03` | `1.05e-02` | **`3.19e-04`** | `21.8×` | `32.7×` |
| 0.75 | `8.55e-04` | `3.61e-02` | **`1.64e-04`** | `5.2×` | `220.7×` |
| 0.90 | `1.11e-02` | `1.63e-02` | **`1.39e-04`** | `79.5×` | `116.9×` |
| 0.95 | `7.00e-02` | `1.83e-02` | **`7.37e-05`** | `949.8×` | `248.5×` |
| 0.99 | `4.26e-01` | `2.51e-01` | **`1.21e-05`** | **`35,092.4×`** | **`20,658.5×`** |

## 3. B2 — Accuracy-Matched Native Rust Pareto Frontier (`N = 2,000`)

| System ($\beta$) | Full-History ABM | Phase XI GL-4 (`K=64`) | Phase XI Adapt (`Ind_S16`) | Phase XII Hybrid+IR (`L=1, K=17`) | Phase XII Cost-Aware (`K=65`) |
|---|---:|---:|---:|---:|---:|
| Duffing (`0.80`) | `384.87 ms` (ref) | `1.302 ms` (`9.35e-04`) | `1.614 ms` (`2.87e-03`) | **`0.760 ms` (`9.95e-04`)** | `1.909 ms` (`7.54e-04`) |
| Van der Pol (`0.85`) | `370.13 ms` (ref) | `1.334 ms` (`1.59e-01`) | `6.059 ms` (`1.62e-01`) | **`0.698 ms` (`4.67e-02`)** | **`2.054 ms` (`3.02e-03`)** |
| Multiscale (`0.70`) | `363.12 ms` (ref) | `1.475 ms` (`5.41e-03`) | `2.203 ms` (`9.27e-03`) | **`0.815 ms` (`2.38e-03`)** | `3.372 ms` (`2.38e-03`) |
| FitzHugh-Nagumo (`0.75`) | `364.81 ms` (ref) | `1.235 ms` (`5.61e-03`) | `3.096 ms` (`8.74e-03`) | **`0.737 ms` (`4.86e-03`)** | `2.430 ms` (`1.55e-03`) |

**Key takeaway:** Fixed `Phase XII Hybrid+IR (K=17)` beats `Phase XI GL-4 (K=64)` in **both** runtime (`1.68×–1.91×` faster) **and** accuracy on Van der Pol (`3.4×`), Multiscale Transient (`2.3×`), and FitzHugh-Nagumo (`1.15×`), and cuts Duffing runtime by `1.71×` at matched accuracy (`506×` faster than Full-History ABM). Meanwhile, dynamic online basis resizing (`PhaseXI_Adapt_Ind_S16`) remains slower (`1.61–6.06 ms`), confirming that the fixed Hybrid+IR basis should be the primary solver.

## 4. B3 — Chaotic Fractional Lorenz (`beta = 0.99, dt = 0.005, N = 10,000, T = 50.0`)

| Solver | Median Time | Short-Horizon Error (`T ≤ 5`) | Mean Energy $\langle \|z\|^2 \rangle$ | Energy Rel. Error |
|---|---:|---:|---:|---:|
| `PhaseXI_GL4_K32` | `4.82 ms` | `4.58e+01` | `867.35` | `5.20e-03` |
| `PhaseXI_GL4_K64` | `8.62 ms` | `4.58e+01` | `867.35` | `5.20e-03` |
| `McLeanPure_L1` | `3.48 ms` | `4.34e+01` | `870.68` | `1.38e-03` |
| **`PhaseXII_Hybrid_L1`** | **`4.20 ms`** | **`3.18e-02`** | **`871.86`** | **`2.78e-05`** |

Removing the $\lambda_{\min}$ IR clamp floor yields **`1,440×` better short-horizon phase tracking** and **`187×` better long-horizon invariant energy** than GL-4 (`K=64`) at **`2.05×` faster runtime**.

## 5. B4 — High-Dimensional Coupled Ring (`beta = 0.75, N = 5,000`)

| Dimension $d$ | Hybrid (`K=17`) | GL-4 (`K=32`) | Solver Working Mem | Output Trajectory Mem |
|---:|---:|---:|---:|---:|
| 2 | `2.02 ms` | `2.28 ms` | `1,160 B` | `78.1 KB` |
| 8 | `5.87 ms` | `7.96 ms` | `2,792 B` | `312.6 KB` |
| 16 | `12.48 ms` | `16.20 ms` | `4,968 B` | `625.1 KB` |
| 32 | `24.90 ms` | `31.42 ms` | `9,320 B` | `1,250.2 KB` |

## 6. B5 — Extreme Horizon Scaling & Multi-Threaded Batching (Duffing, `beta = 0.80`)

| Steps $N$ | `K` | Median Time | Throughput | Working Mem | Trajectory Mem |
|---:|---:|---:|---:|---:|---:|
| `1,000` | 17 | `0.42 ms` | `2.39M steps/s` | `1,160 B` | `0.02 MB` |
| `10,000` | 17 | `3.60 ms` | `2.77M steps/s` | `1,160 B` | `0.15 MB` |
| `100,000` | 17 | `38.89 ms` | `2.57M steps/s` | `1,160 B` | `1.53 MB` |
| **`1,000,000`** | 17 | **`384.47 ms`** | **`2.60M steps/s`** | **`1,160 B`** | **`15.26 MB`** |

**Honest negative systems result — Multi-threaded batching (`batch = 32, N = 20,000`):**
- `threads=1`: `146.16 ms (±1.64)` (`1.00×`)
- `threads=2`: `127.00 ms (±53.74)` (`1.15×`)
- `threads=4`: `185.85 ms (±15.12)` (`0.79×`)
- `threads=8`: `153.05 ms (±11.62)` (`0.96×`)

**Root cause:** Because the Rust kernel executes at `~2.6M steps/s` with `1.16 KB` working memory, allocating and copying `10.24 MB` of output trajectory into a Python `PyArray2::from_vec2` array saturates memory bandwidth and PyO3 wrapper overhead, masking multi-core compute scaling.

## 7. Explicit Acceptance Gates (`G1–G8`)

| Gate | Status | Verified Evidence |
|---|---|---|
| **G1** Mathematical correctness | **PASS** | Nested log-Laplace + exact IR remainder + dyadic archive exact adjoint duality (`1.53e-15`) + exact coupled incommensurate ETD-RK2 adjoint. |
| **G2** Numerical correctness | **MIXED** | Passes $\beta \in [0.10, 0.99]$ (`35,092×` vs GL-4 in Rust at $\beta=0.99$). **Honest failure** on uniform mesh at $\beta=0.05$ (`6.55`); requires graded mesh. |
| **G3** Gradient correctness | **PASS** | Incommensurate discrete adjoint `≤ 1.12e-13` vs autograd across 2D/3D/5D; checkpointing `≤ 1.43e-15`. |
| **G4** Error-control reliability | **PASS** | $O(1)$ $L_1$ forcing-norm kernel-residual certificate: `0.00%` underestimation (vs `45.5%` legacy, `13.7%` shadow), median $\eta = 3.80\times$. Local memory error only. |
| **G5** Genuine computational advantage | **MIXED** | `Hybrid+IR (K=17)` dominates `GL-4 (K=64)` and `McLeanPure`; **however**, online basis adaptation still trails fixed `Hybrid+IR`, so fixed-memory fallback is explicit for `N < 256`. |
| **G6** Memory efficiency | **PASS** | `1,160 B` solver working memory at `N = 1,000,000` (vs `15.26 MB` trajectory), `400.0×` dyadic archive compression (`N=10,000`), `50.0×` Revolve checkpoint reduction (`N=500`). |
| **G7** Training robustness | **PASS** | `smooth_gated` eliminates schedule flips (`38 → 0`), improves $\beta$ recovery (`0.1807 → 0.0192`), loss (`7.11e-4 → 9.11e-6`), and runtime (`26.42s → 4.79s`). |
| **G8** Reproducibility | **PASS** | All claims generated programmatically from raw `results/phase12*.json` artifacts. |
