# Phase XIII-I/J: Comprehensive Benchmark Report & Acceptance Gates (G1–G10)

Source: [results/phase13i_benchmarks.json](file:///c:/Users/ASUS/OneDrive/Desktop/AdaMem-FDE/results/phase13i_benchmarks.json) | Figure: [results/phase13i_benchmarks.png](file:///c:/Users/ASUS/OneDrive/Desktop/AdaMem-FDE/paper/figures/phase13i_benchmarks.png).

## 1. Held-Out Gate G5 Validation (Unseen Configurations, Release Rust)

| Held-Out Configuration | `K` (`fast`/`slow`) | Phase XII Hybrid+IR | Phase XIII Multirate (`M=16`) | Speedup | Max Rel. Diff | Working Mem |
|---|---:|---:|---:|---:|---:|---:|
| `VDP_mu2_20k_L3_M16` (`β=0.88`) | `65` (`13`/`52`) | `4.53 ms` | **`1.70 ms`** | **`2.65×`** | `2.48e-05` | `2,240 B` |
| `Ring24_5k_L3_M16` (`β=0.82`) | `65` (`13`/`52`) | `13.96 ms` | **`6.79 ms`** | **`2.06×`** | `1.03e-07` | `26,880 B` |
| **`Duffing_1M_L2_M16` (`β=0.80`)** | `33` (`7`/`26`) | `202.05 ms` | **`87.64 ms`** | **`2.31×`** | `2.63e-08` | `896 B` |
| `Lorenz_10k_b99_L2_M16` (`β=0.99`) | `33` (`8`/`25`) | `2.06 ms` | **`1.06 ms`** | **`1.93×`** | `1.35e-08` | `1,344 B` |

Every held-out configuration exceeds the pre-registered `1.25×` Gate G5 speedup threshold (`1.93×–2.65×`), with `Duffing N=1,000,000` completing in **`87.64 ms` (`11.41M steps/s`)**!

## 2. Pre-Registered Acceptance Gates (`G1–G10`): `8 PASS, 2 MIXED, 0 FAIL`

| Gate | Status | Evidence Summary |
|---|---|---|
| **G1** Math correctness | **PASS** | Variation-of-constants aggregated-forcing multirate, triangular moment-shift adjoint, discrete Volterra Grönwall. |
| **G2** Extreme-order accuracy | **MIXED** | `GeoStart` fixes `β=0.05` (`2.11e-5` int, `16.3×` gain) & `β=0.10` (`1.15e-5`, `33.3×`). Honest failure at `β=0.01` (`0.853`). |
| **G3** Gradient correctness | **PASS** | Multirate discrete adjoint vs `float64` autograd: `1.007e-16` (params), `3.068e-17` (`z₀`). |
| **G4** Global error certification | **PASS** | Discrete Grönwall: `100%` ML coverage (`1.9×–2.5×` tighter than cont. ML), `99.8%` Duffing, chaotic Lorenz window `0.2483 s`. |
| **G5** Adaptive speedup (`≥1.25×`) | **PASS** | `4/4` held-out unseen configs pass (`1.93×–2.65×`); Phase XIII-G tight-tol Duffing `100k` reaches `2.74×`. |
| **G6** Actual memory efficiency | **PASS** | Zero-copy GIL-free batching `2.07×` faster vs P12 (`3.19×` scaling at 4t); `896 B` working memory at `N=10^6`. |
| **G7** High-dim scalability | **PASS** | `O(d^1.03)` up to `d=256` (`17.96 ms` vs `33.24 ms` Hybrid L2, `1.85×` faster). |
| **G8** External competitiveness | **MIXED** | Beats Diethelm ABM (`733×`), McLean (`134×` err), Jiang FL1 (`2.86×` faster, `122×` err); no local real-world CSV. |
| **G9** Reproducibility | **PASS** | All claims generated programmatically from `results/phase13*.json` into `table10.tex` & `claims_manifest.json`. |
| **G10** Non-clairvoyant fallback | **PASS** | `core/solvers/auto_selector.py` routes purely from `(β, dt, N, d, tol, require_autograd)`. |
