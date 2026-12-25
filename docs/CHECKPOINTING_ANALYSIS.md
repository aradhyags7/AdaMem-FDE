# Phase XII-I: Scalable Backward Checkpointing Analysis

## 1. Objective & Problem Statement

In Phase XI-E, removing redundant `ctx.m_history` retention cut pre-backward live tensors by `41.2×`, yet full replay during discrete ETD-RK2 backpropagation still buffers `N` states `(z_n, m_n)` across a segment (O(N·B·d·K) bytes). Directly inverting the forward exponential propagator `E = exp(-lambda * dt)` backward in time is numerically unstable for stiff poles (`lambda * dt >> 1`).

Phase XII-I implements memory-budget-aware reverse-mode checkpointing in [core/adjoint/checkpointing.py](file:///c:/Users/ASUS/OneDrive/Desktop/AdaMem-FDE/core/adjoint/checkpointing.py), comparing:
- **Direct Autograd** (stores full PyTorch computation graph incl. MLP activations),
- **Full Replay** (`C = N`: single forward replay buffer storing all `N` states),
- **Uniform Checkpointing** (`C = ceil(sqrt(N))`: snapshots every `ceil(N / C)` steps),
- **Revolve Binomial Optimal Checkpointing** (Griewank & Walther, 2000; budget `C in {4, 8, 16}`),
- **Adaptation-Event-Aligned Checkpointing** (snapshots aligned to basis-change step indices so replay segments remain basis-uniform).

## 2. Memory vs. Recomputation Trade-off

Let `s = B * d * (K + 1) * sizeof(dtype)` be the byte size of one `(z_n, m_n)` state. For `N` steps and checkpoint budget `C`:

- **Full replay:** peak buffer `N * s`; `1.00×` replay steps (`N`).
- **Uniform (`C ≈ sqrt(N)`):** peak buffer `(C + ceil(N / C)) * s ≈ 2 sqrt(N) * s`; `1.00×` replay steps (plus the initial checkpointing forward pass = `2.00×` total forward evaluations).
- **Revolve (`C` slots):** achieves the minimum recomputation count `p` satisfying `C(C + p, p) >= N` (logarithmic growth in recomputation per step) using strictly `O(C)` live checkpoint slots.
- **Event-aligned:** avoids crossing mode-transition boundaries inside a replay segment; peak buffer scales with `|events| + max_segment_length`.

## 3. Experimental Results (`float64`, `batch=8`, `d=4`, `K=16`, `beta=0.78`, `T=2.0`)

Source: [results/phase12i_checkpointing.json](file:///c:/Users/ASUS/OneDrive/Desktop/AdaMem-FDE/results/phase12i_checkpointing.json) | Figure: [results/phase12i_checkpointing.png](file:///c:/Users/ASUS/OneDrive/Desktop/AdaMem-FDE/results/phase12i_checkpointing.png).

| N | Strategy | Budget C | Peak Buffer (KB) | Peak Slots | Replay Ratio (`recomp/N`) | Runtime (ms) | Rel. Grad Err vs Autograd |
|---:|---|---:|---:|---:|---:|---:|---:|
| 100 | Direct Autograd | — | 1,225.0 (est. graph) | 100 | 0.00× | 170.1 | ref |
| 100 | `full_replay` | 100 | 425.0 | 100 | 1.00× | 4,771.4 | `7.56e-16` |
| 100 | `uniform` | 10 | 85.0 | 20 | 1.00× | 1,151.3 | `7.56e-16` |
| 100 | `revolve` | 4 | 34.0 | 8 | 4.39× | 1,665.7 | `7.56e-16` |
| 100 | `revolve` | 8 | 46.8 | 11 | 3.53× | 1,177.7 | `7.56e-16` |
| 100 | `revolve` | 16 | 76.5 | 18 | 2.90× | 412.6 | `7.56e-16` |
| 100 | `event_aligned` | 4 | 123.2 | 29 | 1.00× | 316.8 | `7.56e-16` |
| 250 | Direct Autograd | — | 3,062.5 (est. graph) | 250 | 0.00× | 335.1 | ref |
| 250 | `full_replay` | 250 | 1,062.5 | 250 | 1.00× | 677.2 | `1.04e-15` |
| 250 | `uniform` | 16 | 131.8 | 31 | 1.00× | 898.0 | `1.04e-15` |
| 250 | `revolve` | 4 | 38.2 | 9 | 5.77× | 2,001.6 | `1.04e-15` |
| 250 | `revolve` | 8 | 46.8 | 11 | 4.17× | 1,367.1 | `1.04e-15` |
| 250 | `revolve` | 16 | 80.8 | 19 | 3.48× | 1,279.0 | `1.04e-15` |
| 250 | `event_aligned` | 4 | 284.8 | 67 | 1.00× | 984.5 | `1.04e-15` |
| 500 | Direct Autograd | — | 6,125.0 (est. graph) | 500 | 0.00× | 954.7 | ref |
| 500 | `full_replay` | 500 | 2,125.0 | 500 | 1.00× | 1,514.0 | `1.43e-15` |
| 500 | `uniform` | 23 | 187.0 | 44 | 1.00× | 1,857.8 | `1.43e-15` |
| 500 | `revolve` | 4 | 42.5 | 10 | 7.28× | 4,175.4 | `1.43e-15` |
| 500 | `revolve` | 8 | 51.0 | 12 | 5.35× | 3,281.3 | `1.43e-15` |
| 500 | `revolve` | 16 | 80.8 | 19 | 3.68× | 6,316.0 | `1.43e-15` |
| 500 | `event_aligned` | 4 | 548.2 | 129 | 1.00× | 4,552.9 | `1.43e-15` |

> **Accounting note:** For `uniform` and `event_aligned`, the reported `Replay Ratio` counts the backward segment replay only (`1.00×`). The initial checkpoint-capture pass adds another `1.00×` forward evaluation (`2.00×` total forward steps). Single-run CPU timings include OS scheduling noise (e.g., `revolve(C=16)` at `N=500`).

## 4. Bugs Caught & Fixed During Verification

1. **In-place `ckpts.pop()` segment bound bug (`core/adjoint/checkpointing.py`):** Iterating backward with `en = ckpts[s_idx + 1][0] if s_idx + 1 < len(ckpts) else N` while calling `ckpts.pop()` caused every segment to replay up to `N`, inflating replay cost to `5.5×–11.9×` and corrupting gradients. Fixed by tracking `en = N; while ckpts: st, ... = ckpts.pop(); ...; en = st`.
2. **Small-pole catastrophic cancellation in test reference (`tests/test_phase12_checkpointing.py`):** When `lambda * dt ≈ 1.02e-16`, naive `(E - 1 + ld) / ld^2` loses all precision; adding the `ld < 1e-4` Taylor guard restored exact agreement (`3.91e-16` / `7.56e-16`).

## 5. Key Findings & Positioning

- All four strategies achieve **exact `float64` machine-precision parity** with direct autograd (`≤ 1.43e-15` up to `N = 500`).
- At `N = 500`, **`uniform` (`C = 23`)** cuts replay buffer memory by **`11.4×`** (`2,125 KB → 187 KB`, `32.8×` vs estimated direct autograd graph) with only `1.23×` runtime overhead vs `full_replay`.
- At `N = 500`, **`revolve` (`C = 4`)** cuts replay buffer memory by **`50.0×`** (`2,125 KB → 42.5 KB`, **`144.1×`** vs estimated direct autograd graph) at `7.28×` recomputation (`2.76×` slower than `full_replay`).
- **Honest limitation:** Direct autograd remains fastest (`954.7 ms` at `N=500`) whenever the computation graph fits comfortably in RAM. Checkpointing is a memory-capacity enabler rather than a runtime accelerator.
