# Phase XII-F: Robust Fractional Kernel Approximation ($\beta \in [0.05, 0.99]$)

## 1. Mathematical Remediation of High- and Low-Order Regimes
Phase XI revealed a severe infrared floor caused by clamping $\lambda_{\min} \ge 10^{-15}$ in `dyadic_quadrature`, omitting $\frac{1}{\Gamma(1-\beta)}\int_0^{\lambda_{\min}} \lambda^{-\beta} e^{-\lambda\tau} d\lambda = \frac{\lambda_{\min}^{1-\beta}}{\Gamma(2-\beta)} + O(\lambda_{\min}^{2-\beta} T)$. Simultaneously, representing the weak singularity down to $\tau = \Delta t$ forced large $\lambda_{\max}$ and poor accuracy near $\beta \to 0$.

Phase XII combines:
1. **Exact Local Product-Trapezoidal Ring Buffer ($L = 8$ steps, $\delta = L\Delta t$):** Resolves the near-singular kernel on $[t_n - \delta, t_n]$ without exponential modes.
2. **Smooth Distant Nested Log-Laplace Trapezoidal SOE on $[\delta, T]$:** Achieves exponential convergence with damped weights $w_k e^{-\lambda_k \delta}$.
3. **Exact Zero-Pole IR Remainder ($\lambda_0 = 0, w_0 = \lambda_{\min}^{1-\beta}/\Gamma(2-\beta)$):** Eliminates the infrared truncation floor for all $\beta \in (0, 1)$, especially $\beta \to 1$.

## 2. Empirical Validation vs. Exact Mittag-Leffler $E_\beta(-t^\beta)$ (`results/phase12f_robust_kernel.json`)

Parameters: $T = 5.0$, $N = 250$ ($\Delta t = 0.02$), Phase XI GL-4 ($K=32$) vs. Phase XII Hybrid+IR ($L=8$, $K=25$ active modes).

| $\beta$ | GL-4 Kernel Err ($K=32$) | Phase XII Kernel Err ($K=25$) | GL-4 Interior Err ($t \ge 8\Delta t$) | Phase XII Interior Err | Gain |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `0.05` | `2.62e-04` | `3.03e-04` | `6.55e+00` | `6.30e+00` | `1.0x` *(uniform grid fails)* |
| `0.10` | `3.02e-04` | `2.66e-04` | `2.08e-01` | `1.23e-02` | `17.0x` |
| `0.20` | `3.89e-04` | `2.02e-04` | `1.02e-01` | `9.58e-04` | `106.1x` |
| `0.30` | `5.70e-04` | `1.50e-04` | `5.18e-02` | `8.18e-04` | `63.3x` |
| `0.50` | `1.66e-03` | `8.04e-05` | `1.32e-02` | `4.46e-04` | `29.6x` |
| `0.70` | `6.79e-03` | `8.28e-05` | `2.47e-03` | `1.60e-04` | `15.4x` |
| `0.85` | `9.51e-03` | `1.60e-04` | `1.82e-03` | `4.89e-05` | `37.2x` |
| `0.90` | `4.01e-02` | `1.54e-04` | `1.11e-02` | `2.80e-05` | **`395.5x`** |
| `0.95` | `1.98e-01` | `8.51e-05` | `7.00e-02` | `1.33e-05` | **`5,284.7x`** |
| `0.99` | `7.24e-01` | **`6.75e-06`** | `4.26e-01` | **`1.10e-05`** | **`38,621.1x`** |

## 3. Discretization Convergence & Honest Limitations
- Empirical step-refinement slopes ($N \in \{100, 200, 400, 800\}$):
  - $\beta = 0.50$: global slope `-0.57`, interior slope `-0.75`.
  - $\beta = 0.75$: global slope `-1.28`, interior slope `-1.32`.
  - $\beta = 0.95$: global slope `-0.84`, interior slope `-0.84`.
- **Do not claim uniform $O(N^{-2})$:** On uniform grids, the Caputo initial singularity $z(t) - z(0) \sim t^\beta$ limits convergence rate below $2$.
- **Extreme low order ($\beta = 0.05$):** At uniform $\Delta t = 0.02$, $\Delta t^{0.05} = 0.822$, so the solution drops sharply within the first step; accurate $\beta \le 0.10$ integration requires strong grading or analytical boundary-layer treatment.

Figure: `results/phase12f_robust_kernel.png` (mirrored to `paper/figures/phase12f_robust_kernel.png`).
