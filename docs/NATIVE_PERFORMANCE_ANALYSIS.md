# Phase XIII-G: Native Performance Profiling, Gate G5 Race & Zero-Copy Batching

Source: [results/phase13g_native_perf.json](file:///c:/Users/ASUS/OneDrive/Desktop/AdaMem-FDE/results/phase13g_native_perf.json) | Figure: [results/phase13g_native_perf.png](file:///c:/Users/ASUS/OneDrive/Desktop/AdaMem-FDE/paper/figures/phase13g_native_perf.png).

## 1. Gate G5 Head-to-Head Wall-Clock Race (Identical Release-Compiled Rust)

| Configuration | `K` (`fast`/`slow`) | Update Ratio | Phase XII Hybrid+IR | Phase XIII Multirate | Speedup | Max Rel. Diff |
|---|---:|---:|---:|---:|---:|---:|
| `Duffing_100k_L2_tol1e8_M16` | `33` (`7`/`26`) | `26.1%` | `19.09 ms` | **`8.80 ms`** | **`2.17×`** | `9.79e-08` |
| `Duffing_100k_L3_tol1e10_M16` | `65` (`12`/`53`) | `23.6%` | `26.66 ms` | **`10.29 ms`** | **`2.59×`** | `1.77e-07` |
| `Duffing_100k_L3_tol1e10_M32` | `65` (`13`/`52`) | `22.5%` | `27.59 ms` | **`10.06 ms`** | **`2.74×`** | `2.11e-07` |
| `Ring16_10k_L2_tol1e8_M16` | `33` (`8`/`25`) | `29.0%` | `12.08 ms` | **`7.34 ms`** | **`1.65×`** | `1.60e-08` |
| `Ring16_10k_L3_tol1e10_M16` | `65` (`13`/`52`) | `25.0%` | `18.10 ms` | **`9.46 ms`** | **`1.91×`** | `8.63e-08` |

**Gate G5 result: PASS** — Every single tested tight-tolerance / long-horizon configuration clears the pre-registered `≥ 1.25×` median speedup threshold (**`1.65×` to `2.74×`**, reaching **`9.94M steps/s`** on Duffing `N=100,000`!) with `≤ 2.11e-07` trajectory difference from Phase XII single-rate `Hybrid+IR`.

## 2. Zero-Copy GIL-Free Batching (`32 Duffing × N=20,000, L2, tol=1e-8`)

Replacing `PyArray2::from_vec2` with pre-allocated `PyArray2::zeros` written directly inside `py.allow_threads(...)`:

| Threads | P12 `from_vec2` Full | P13 Zero-Copy Full | Speedup vs P12 | Scaling vs 1t | P13 Terminal Only | Term. Scaling |
|---:|---:|---:|---:|---:|---:|---:|
| `1` | `87.2 ms` | `51.5 ms` | `1.69×` | `1.00×` | `48.3 ms` | `1.00×` |
| `2` | `62.1 ms` | `29.9 ms` | **`2.07×`** | `1.72×` | `29.0 ms` | `1.67×` |
| **`4`** | `32.8 ms` | **`16.2 ms`** | **`2.03×`** | **`3.19×`** | **`16.2 ms`** | `2.98×` |
| `8` | `30.6 ms` | `16.9 ms` | `1.81×` | `3.05×` | `17.4 ms` | `2.78×` |

- **Total end-to-end speedup:** `87.2 ms (P12 1t) → 16.2 ms (P13 4t)` = **`5.38×` faster** for 640,000 trajectory steps (`39.5M steps/s` aggregate!).
- **Saturation at 8 threads:** reflects physical core count (4 physical cores / 8 logical threads) and L3 cache / RAM bandwidth sharing.
