# Phase XIII-F: High-Dimensional & Heterogeneous Fractional Systems

Source: [results/phase13f_high_dim.json](file:///c:/Users/ASUS/OneDrive/Desktop/AdaMem-FDE/results/phase13f_high_dim.json) | Figure: [results/phase13f_high_dim.png](file:///c:/Users/ASUS/OneDrive/Desktop/AdaMem-FDE/paper/figures/phase13f_high_dim.png).

## 1. Coupled Nonlinear Ring Scaling (`d = 2..256, N = 1,000, beta = 0.75`)

| Dimension `d` | GL-4 (`K=32`) | Hybrid+IR L2 (`K=33`) | Multirate L2 (`7/26`) | Speedup vs Hybrid L2 | Max Diff | Working Mem |
|---:|---:|---:|---:|---:|---:|---:|
| `2` | `0.23 ms` | `0.66 ms` | `0.10 ms` | `6.46×` | `2.29e-07` | `0.9 KB` |
| `8` | `0.63 ms` | `0.69 ms` | `0.45 ms` | `1.53×` | `1.39e-06` | `3.5 KB` |
| `16` | `1.17 ms` | `1.38 ms` | `0.75 ms` | `1.84×` | `1.50e-06` | `7.0 KB` |
| `32` | `2.23 ms` | `2.34 ms` | `1.54 ms` | `1.52×` | `1.46e-06` | `14.0 KB` |
| `64` | `4.48 ms` | `4.35 ms` | `3.04 ms` | `1.43×` | `1.51e-06` | `28.0 KB` |
| `128` | `9.41 ms` | `10.18 ms` | `6.44 ms` | `1.58×` | `1.50e-06` | `56.0 KB` |
| **`256`** | `21.97 ms` | `33.24 ms` | **`17.96 ms`** | **`1.85×`** | `1.51e-06` | `112.0 KB` |

Empirical log-log scaling exponents: **Hybrid+IR L2 = `O(d^0.82)`**, **Multirate L2 = `O(d^1.03)`** (near-exact linear scaling in state dimension!).

## 2. Shared-Pole vs. Independent-Pole Audit (`beta_ref = 0.725`)

| Coordinate `β_i` | Shared-Pole LSQ Max Rel. Err | Independent SOE Max Rel. Err |
|---:|---:|---:|
| `0.550` | `4.20e-03` | **`2.62e-03`** |
| `0.650` | `2.55e-03` | **`1.81e-03`** |
| `0.725` | `1.62e-03` | **`1.37e-03`** |
| `0.800` | **`9.42e-04`** | `1.06e-03` |
| `0.900` | **`3.39e-04`** | `6.80e-04` |

**Recommendation:** Sharing a common pole bank across moderate `β` spreads (`Δβ ≤ 0.25`) is viable within `0.03%–0.42%` relative kernel error and enables unified matrix updates; for wide heterogeneous spreads or tight tolerances (`< 1e-3`), independent per-coordinate SOE banks remain preferable.
