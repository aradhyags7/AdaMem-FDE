# Phase XII-G: Schedule-Stable Differentiable Training

## 1. Root Cause from Phase XI-F
Under free-schedule adaptation, discrete mode-switching thresholds ($\widehat{\epsilon}_M(t_n) = \epsilon_{\mathrm{tol}}$) trigger discontinuous jumps in the forward trajectory and loss wrt $\beta$ (38 schedule flips in 50 epochs), trapping Adam near $\beta \approx 0.54$ (`loss = 7.11e-4`, target $\beta^* = 0.72$).

## 2. Gradient Semantics Distinction
- **Fixed-schedule exact discrete gradients** (`frozen_schedule`, inside intervals of `two_timescale`): exact reverse-mode derivatives of the discrete solver.
- **Piecewise-defined gradients** (`free_schedule`, `schedule_aware_reset`): exact strictly inside open schedule regimes; discontinuous across switching boundaries.
- **Continuous gating derivatives** (`smooth_gated`): $C^\infty$ smooth wrt both $\beta$ and gate logits on the nested trapezoidal hierarchy, though gated odd modes still execute unless hard-pruned at inference.

## 3. Empirical Results (`results/phase12g_schedule_stable.json`, $\beta^* = 0.72$, 50 epochs)
| Strategy | Final $\beta$ | $|\hat{\beta} - \beta^*|$ | Final MSE | Schedule Flips | Runtime (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `free_schedule` (baseline) | `0.5393` | `0.1807` | `7.11e-04` | `38` | `26.42` |
| `frozen_schedule` | `0.6914` | `0.0286` | `2.54e-05` | `0` | `9.02` |
| `two_timescale` (`T_inner=10`) | `0.6913` | `0.0287` | `2.54e-05` | `3` | `8.91` |
| **`smooth_gated` (Nested Trap)** | **`0.7008`** | **`0.0192`** | **`9.11e-06`** | **`0`** | **`4.79`** |
| `schedule_aware_reset` | **`0.7029`** | **`0.0171`** | `3.23e-05` | `36` | `8.33` |

Optimizer comparison on `frozen_schedule`: Adam (`0.6914`, `2.54e-5`), SGD (`0.6763`, `5.14e-5`), L-BFGS (`0.6968`, `2.42e-5`).

## 4. Practical Recommendation
For inverse order recovery ($\beta$ or $\vec{\beta}$), use **`smooth_gated` nested SOE** or **`two_timescale` / `frozen_schedule`** optimization instead of free-schedule per-epoch threshold checks.

Figure: `results/phase12g_schedule_stable.png` (mirrored to `paper/figures/phase12g_schedule_stable.png`).
