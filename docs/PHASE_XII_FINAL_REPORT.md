# AdaMem-FDE — Phase XII Final Engineering & Research Report

**Branch:** `phase12-nextgen` | **Baseline:** `phase11-baseline` (`47cb6b6`) | **Precision:** `float64` (CPU, PyTorch 2.14, Rust `rustc 1.101.0`).

## 1. Executive Summary

Phase XII transformed AdaMem-FDE from a mathematically audited prototype into a high-accuracy, rigorously verified fractional-memory framework across milestones **XII-A through XII-K**. Every reported metric traces directly to raw machine-readable artifacts in `results/phase12*.json`, and **failed/mixed acceptance gates are reported without weakening**.

**Core Scientific Breakthrough:** Combining a **strictly nested log-Laplace trapezoidal SOE** (McLean-style) on $[\delta, T]$, an **exact $L$-step product-trapezoidal local ring buffer** (eliminating weak-singularity quadrature strain), and an **exact $\lambda_0 = 0$ infrared remainder mode** (removing the $\lambda_{\min}$ clamp floor) inside a zero-allocation pure-Rust engine (`HybridLocalDistantSolver`) delivers:
- **`35,092×` better accuracy** than Phase XI GL-4 (`K=32`) and **`20,659×` better** than McLean (2018) pure SOE at $\beta=0.99$ (`K=17`).
- **`1.68×–1.91×` faster AND more accurate** than Phase XI GL-4 (`K=64`) on Van der Pol, Multiscale Transient, and FitzHugh-Nagumo (`506×` faster than Full-History ABM at `N=2,000`).
- **`1,440×` better short-horizon chaotic phase tracking** and **`187×` better long-horizon invariant energy** on Fractional Lorenz ($\beta=0.99, N=10,000$).
- **`N = 1,000,000` steps in `384.47 ms`** (`2.60M steps/s`) using **`1,160 B`** of constant solver working memory (`15.26 MB` output trajectory).

## 2. Deliverable Inventory (XII-A – XII-K)

| Milestone | Key Module / Script | Documentation | Core Verified Result |
|---|---|---|---|
| **XII-A** | Literature & design | [PHASE_XII_RESEARCH_AND_DESIGN.md](file:///c:/Users/ASUS/OneDrive/Desktop/AdaMem-FDE/docs/PHASE_XII_RESEARCH_AND_DESIGN.md) | Prior-art matrix (11 methods), novelty boundaries, G1–G8 |
| **XII-B** | `core/soe/hierarchical_soe.py` | [HIERARCHICAL_MEMORY_DERIVATION.md](file:///c:/Users/ASUS/OneDrive/Desktop/AdaMem-FDE/docs/HIERARCHICAL_MEMORY_DERIVATION.md) | `33→9→33` archive recovery `1.74e-4` (`28.2×` < Gram) |
| **XII-C** | `DyadicMomentArchive` | [RECOVERABLE_MEMORY_ANALYSIS.md](file:///c:/Users/ASUS/OneDrive/Desktop/AdaMem-FDE/docs/RECOVERABLE_MEMORY_ANALYSIS.md) | `400.0×` compression (`N=10^4`); adjoint duality `1.53e-15` |
| **XII-D** | $O(1)$ $L_1$ certificate | [ERROR_CERTIFICATION_ANALYSIS.md](file:///c:/Users/ASUS/OneDrive/Desktop/AdaMem-FDE/docs/ERROR_CERTIFICATION_ANALYSIS.md) | `0.00%` underestimation (median $\eta=3.80\times$) |
| **XII-E** | Cost-aware controller | [COST_AWARE_CONTROLLER.md](file:///c:/Users/ASUS/OneDrive/Desktop/AdaMem-FDE/docs/COST_AWARE_CONTROLLER.md) | Cuts burst churn `48/47 → 2/1` (`784 → 2` violations) |
| **XII-F** | Robust kernel $\beta\in[0.05,0.99]$ | [ROBUST_KERNEL_APPROXIMATION.md](file:///c:/Users/ASUS/OneDrive/Desktop/AdaMem-FDE/docs/ROBUST_KERNEL_APPROXIMATION.md) | `38,621×` Python gain at $\beta=0.99$; honest $\beta=0.05$ limit |
| **XII-G** | Schedule-stable training | [SCHEDULE_STABLE_TRAINING.md](file:///c:/Users/ASUS/OneDrive/Desktop/AdaMem-FDE/docs/SCHEDULE_STABLE_TRAINING.md) | `smooth_gated`: `0` flips, $\beta$ err `0.0192`, `5.5×` faster |
| **XII-H** | Incommensurate discrete adjoint | [INCOMMENSURATE_DISCRETE_ADJOINT.md](file:///c:/Users/ASUS/OneDrive/Desktop/AdaMem-FDE/docs/INCOMMENSURATE_DISCRETE_ADJOINT.md) | `3.39e-15`–`1.12e-13` vs autograd (2D/3D/5D) |
| **XII-I** | `core/adjoint/checkpointing.py` | [CHECKPOINTING_ANALYSIS.md](file:///c:/Users/ASUS/OneDrive/Desktop/AdaMem-FDE/docs/CHECKPOINTING_ANALYSIS.md) | `50.0×` peak buffer reduction (Revolve `C=4`), `≤1.43e-15` |
| **XII-J** | `rust/adamem-core/src/hybrid_soe.rs` | (this report) | Pure-Rust zero-alloc ring buffer, `<1e-13` Python parity |
| **XII-K** | `experiments/run_phase12k_benchmarks.py` | [PHASE_XII_BENCHMARK_REPORT.md](file:///c:/Users/ASUS/OneDrive/Desktop/AdaMem-FDE/docs/PHASE_XII_BENCHMARK_REPORT.md) | `10^6` steps in `384.47 ms`, G1–G8 (`6 PASS, 2 MIXED`) |

## 3. Honest Limitations & Negative Results

1. **Dynamic online basis resizing still trails a fixed Hybrid+IR basis (G5: MIXED):** When the nested Hybrid+IR basis already reaches `1e-4–1e-5` accuracy at `K=17`, runtime resizing (`PhaseXI_Adapt_Ind_S16`) adds overhead without beating the fixed configuration. The cost-aware solver explicitly falls back to a fixed nested level for `N < 256`.
2. **Uniform-mesh extreme low order $\beta = 0.05$ fails (G2: MIXED):** Uniform `dt = 0.02` cannot resolve the $t^{0.05}$ initial boundary layer (`err = 6.55`); graded meshes remain mandatory for $\beta \ll 0.1$.
3. **Multi-threaded batching is memory-bandwidth / PyO3-copy bound:** Returning `32 × 20,001 × 2` trajectories (`10.24 MB`) via `PyArray2::from_vec2` yielded `1.15×` (2t), `0.79×` (4t), and `0.96×` (8t).
4. **High-frequency history above block Nyquist is irrecoverable:** Discarded forcing at $\omega = 80$ inside merged dyadic archive blocks yields `13.87%` convolution error.
5. **Checkpointing trades compute for RAM:** Direct autograd remains fastest (`954.7 ms` at `N=500`) whenever the computation graph fits in RAM.
6. **Local vs. global error guarantee:** The $O(1)$ $L_1$ certificate rigorously bounds local memory approximation error, not global nonlinear trajectory divergence.

## 4. Scientific Positioning: Established Methods vs. Integrated Contributions

- **Established techniques reused:** Log-Laplace trapezoidal quadrature (McLean 2018), local/distant convolution splitting (Baffet & Hesthaven 2017; Jiang et al. 2017), product-trapezoidal weights (Diethelm 2002), Tikhonov regularization, Revolve binomial checkpointing (Griewank & Walther 2000).
- **Phase XII research & systems contributions:** (1) Unified strictly nested Hybrid Local+Distant SOE with exact $\lambda_0=0$ IR mode eliminating the high-$\beta$ clamp floor; (2) $O(d\log N)$ Legendre `DyadicMomentArchive` with verified exact adjoint duality (`1.53e-15`); (3) zero-extra-mode hierarchical estimator + $O(1)$ $L_1$ kernel-residual certificate; (4) cost-aware break-even controller with explicit fixed-memory fallback; (5) exact coupled 2-stage ETD-RK2 discrete adjoint for incommensurate multi-order Neural FDEs; (6) smooth-gated schedule-stable fractional-order training; (7) zero-allocation circular-ring-buffer native Rust engine achieving `2.60M steps/s`.
