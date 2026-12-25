# Phase XIII-E: Extreme Fractional Order Numerics (`beta in [0.01, 0.999]`)

Source: [results/phase13e_extreme_orders.json](file:///c:/Users/ASUS/OneDrive/Desktop/AdaMem-FDE/results/phase13e_extreme_orders.json) | Figure: [results/phase13e_extreme_orders.png](file:///c:/Users/ASUS/OneDrive/Desktop/AdaMem-FDE/paper/figures/phase13e_extreme_orders.png).

## Mittag-Leffler Benchmark (`T=2.0, N=250`)

| $\beta$ | Power `r` | Uniform Hybrid+IR (int) | Power-Graded (global) | Geo-Startup (`t₁=1e-12`, all / int) | `d/dβ` Rel. Err |
|---:|---:|---:|---:|---:|---:|
| `0.010` | `199.0` | `8.53e-01` | **UNDERFLOW** | `8.53e-01` / `8.53e-01` | N/A |
| `0.025` | `79.0` | `3.34e-02` | `3.32e-02` | `3.34e-02` / `3.34e-02` | `1.05e+00` |
| `0.050` | `39.0` | `3.43e-04` | `3.69e-03` | `1.89e-03` / **`2.11e-05`** | `1.04e-01` |
| `0.100` | `19.0` | `3.83e-04` | `2.08e-03` | `3.01e-04` / **`1.15e-05`** | `2.15e-01` |
| `0.200` | `9.0` | `4.38e-04` | `5.27e-04` | **`1.97e-05`** / **`1.97e-05`** | `2.50e-01` |
| `0.300` | `5.7` | `3.91e-04` | **`2.75e-06`** | `4.02e-05` / `4.02e-05` | `5.86e-02` |
| `0.500` | `3.0` | `2.04e-04` | **`2.30e-06`** | `9.65e-05` / `9.65e-05` | `1.12e-03` |
| `0.700` | `1.9` | `1.30e-04` | **`2.18e-06`** | `1.81e-04` / `1.81e-04` | `1.35e-03` |
| `0.850` | `1.4` | `1.47e-04` | **`2.28e-06`** | `2.73e-04` / `2.73e-04` | `1.65e-03` |
| `0.950` | `1.1` | `7.66e-05` | **`2.27e-06`** | `3.48e-04` / `3.48e-04` | `1.75e-03` |
| `0.990` | `1.0` | `6.22e-06` | **`2.06e-06`** | `3.81e-04` / `3.81e-04` | `1.75e-03` |
| `0.999` | `1.0` | `2.26e-06` | **`1.97e-06`** | `3.88e-04` / `3.88e-04` | N/A |

## Operating-Range Policy & Honest Failure Regime

- **β ∈ [0.05, 0.25):** Geometric-startup (`t₁ = 1e-12`) avoids power-graded underflow and cuts interior error by **`16.3×` (`β=0.05`) to `33.3×` (`β=0.10`)** versus uniform Hybrid+IR.
- **β ∈ [0.30, 0.999]:** Power-graded meshes achieve **`1.97e-06 – 2.75e-06`** global accuracy, while uniform Hybrid+IR / Multirate Hybrid+IR hits `2.26e-06 – 3.91e-04` at $O(NK)$ linear cost.
- **Honest failure regime (`β ≤ 0.025`):** Because `1e-12^0.01 = 0.759`, most of the Mittag-Leffler drop occurs at `t ≪ 1e-12`, outside `float64` time-grid resolution. Standard time-stepping fails (`err = 0.853` at `β=0.01`) unless reformulated analytically via change of variable $\tau = t^\beta$. Do not claim uniform accuracy on all of $(0, 1)$.
