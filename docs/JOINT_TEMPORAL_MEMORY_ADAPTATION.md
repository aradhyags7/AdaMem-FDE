# Phase XIII-D: Joint Temporal and Memory Adaptation (6-Way Ablation)

Source: [results/phase13d_joint_adaptation.json](file:///c:/Users/ASUS/OneDrive/Desktop/AdaMem-FDE/results/phase13d_joint_adaptation.json) | Figure: [results/phase13d_joint_adaptation.png](file:///c:/Users/ASUS/OneDrive/Desktop/AdaMem-FDE/paper/figures/phase13d_joint_adaptation.png).

## Mandatory 6-Way Ablation (Multiscale Burst, `beta=0.75, T=5.0`)

| Configuration | Backend | Accepted (Rej.) | RHS Evals | Active `K` | Mode Updates | Max Rel. Err | Runtime (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `1_fixed_time_fixed_mem` | Rust Hybrid+IR | `1000` (`0`) | `2000` | `17.0` | `33,728` | `1.12e-03` | `0.42` |
| `2_adapt_time_fixed_mem` | Python step-dbl | `148` (`16`) | `984` | `17.0` | `16,728` | `2.87e-03` | `127.48` |
| `3_fixed_time_adapt_mem` | Rust Phase XI/XII | `1000` (`0`) | `2000` | `30.0` | `59,976` | `1.13e-02` | `5.04` |
| **`4_fixed_time_multirate`** | **Rust Cand-B (`M=16`)** | `1000` (`0`) | `2000` | `17.0` | **`9,548`** | **`1.12e-03`** | **`0.45`** |
| `5_adapt_time_multirate` | Python proto | `148` (`16`) | `984` | `17.0` | **`4,920`** | `2.87e-03` | `150.56` |
| `6_joint_adaptive` | Python proto | `148` (`16`) | `984` | `17.0` | **`4,920`** | `1.87e-03` | `74.89` |

## Key Findings

1. **Transactional step rollback verified:** All 16 rejected candidate steps left committed memory states `m, m0` and trajectory buffers bit-for-bit intact (`rollback_ok = True`).
2. **Multiplicative work reduction:** Adaptive stepping alone cuts accepted steps by `6.76×` (`1000 → 148`) and mode updates by `2.02×`; combining adaptive stepping with multirate memory cuts mode updates by **`6.86×` (`33,728 → 4,920`)**.
3. **Implementation caveat:** Configs 2, 5, and 6 ran in Python to prototype rollback semantics, so their wall-clock times reflect interpreter overhead rather than native speed. At small `K=17, N=1000` in Rust, single-rate (`0.42 ms`) and multirate (`0.45 ms`) are tied within call overhead; multirate wall-clock speedups (`1.65×–2.74×`) emerge at larger `K` and `N` (see Phase XIII-G).
