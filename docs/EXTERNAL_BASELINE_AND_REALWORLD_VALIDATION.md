# Phase XIII-H: External Baselines & Real-World Validation Audit

Source: [results/phase13i_benchmarks.json](file:///c:/Users/ASUS/OneDrive/Desktop/AdaMem-FDE/results/phase13i_benchmarks.json) | Figure: [results/phase13i_benchmarks.png](file:///c:/Users/ASUS/OneDrive/Desktop/AdaMem-FDE/paper/figures/phase13i_benchmarks.png).

## 1. Fair External Baselines (Held-Out Mittag-Leffler, `β = 0.92, T = 10.0, N = 1,000, float64`)

All baselines execute inside the **same compiled release Rust binary** on identical hardware, grid, and initial condition (median of 5 runs after warmup; 2 runs for $O(N^2)$ ABM):

| Method (Literature Reference) | Median Time | Std (ms) | Max Interior Err | Speedup vs ABM |
|---|---:|---:|---:|---:|
| `Diethelm2002_ABM` (Full-History PC) | `36.642 ms` | `0.600` | `1.027e-05` | `1.0×` |
| `McLean2018_PureSOE_L2` (No split, no IR) | `0.092 ms` | `0.027` | `2.643e-03` | `398×` |
| `Jiang2017_FL1_NoIR_L2` (Local+SOE, no IR) | `0.143 ms` | `0.004` | `2.419e-03` | `256×` |
| `PhaseXI_GL4_K64` (Dyadic GL-4) | `0.138 ms` | `0.001` | `2.288e-02` | `266×` |
| `PhaseXII_HybridIR_L2` (Single-rate) | `0.140 ms` | `0.002` | `1.980e-05` | `262×` |
| **`PhaseXIII_Multirate_L2_M16`** | **`0.050 ms`** | `0.004` | **`1.977e-05`** | **`733×`** |

**Isolation of contributions:**
- Adding the exact $\lambda_0 = 0$ IR mode cuts error **`122.4×`** (`2.419e-03 → 1.980e-05`) relative to `Jiang2017_FL1_NoIR_L2` at identical speed (`0.143 ms → 0.140 ms`).
- Adding Candidate B aggregated-forcing multirate (`M = 16`) cuts runtime **`2.80×`** (`0.140 ms → 0.050 ms`) with **identical accuracy** (`1.977e-05` vs `1.980e-05`).

## 2. Real-World Dataset Audit (Honest Status)

No publicly measured relaxation CSV (e.g., NASA PCoE `B0005.mat` or EIS/viscoelastic time series) is bundled locally in this repository. Consistent with strict scientific integrity requirements, **no synthetic trajectory was substituted or labeled as real-world data**. Gate **G8** is therefore explicitly graded **`MIXED`**.
