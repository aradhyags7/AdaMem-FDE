# Phase XI-C: Adaptive Error Estimator Validation & Sensitivity Audit

## 1. Objective and Structural Finding

This audit investigates whether the embedded shadow-mode estimator in `core/controllers/embedded_controller.py` and `rust/adamem-core/src/controller.rs` genuinely measures fractional memory quadrature truncation error or merely measures algebraic disagreement between two representations built from the same compressed state.

### 1.1 Algebraic Diagnosis of the Legacy Projected Estimator

In the legacy implementation (`estimator_mode="projected"`), at each step boundary $n$ the active auxiliary state $m_n \in \mathbb{R}^{d \times K}$ is projected via $R_{\mathrm{sh}} = H_{\mathrm{sh}}(G^- + \sigma I)^{-1}$ onto a shadow basis $(\lambda^{\mathrm{sh}}, w^{\mathrm{sh}})$ of size $K_{\mathrm{sh}} = K + \max(4, \Delta K)$ generated at tolerance $0.1\,\epsilon_{\mathrm{tol}}$:

$$\hat{I}_{\mathrm{sh}}^{\mathrm{proj}}(t_n) = \frac{1}{\Gamma(\beta)} w_{\mathrm{sh}}^\top R_{\mathrm{sh}} m_n, \qquad \hat{\mathcal{E}}_n^{\mathrm{proj}} = \frac{\|I_K(t_n) - \hat{I}_{\mathrm{sh}}^{\mathrm{proj}}(t_n)\|}{\|z_n\| + 1}.$$

Algebraically:

$$\hat{\mathcal{E}}_n^{\mathrm{proj}} = \frac{1}{\Gamma(\beta)(\|z_n\| + 1)} \left\| \left(w_{\mathrm{sh}}^\top R_{\mathrm{sh}} - w^\top\right) m_n \right\|.$$

Three fundamental flaws arise directly from this formula:

1. **Zero Independent Historical Information:** Because $m_n$ is the sole input, $\hat{I}_{\mathrm{sh}}^{\mathrm{proj}}$ has no independent quadrature of historical forcing $f(z(s), s)$ outside $\mathrm{span}\{e^{-\lambda_k^- \tau}\}$. Any forcing component orthogonal to the coarse $K$-mode subspace that was missed by $m_n$ is also invisible to $R_{\mathrm{sh}} m_n$.
2. **Support-Boundary Shift Artifact ($0.1\,\epsilon_{\mathrm{tol}}$ vs $\epsilon_{\mathrm{tol}}$):** Generating $\lambda^{\mathrm{sh}}$ at $0.1\,\epsilon_{\mathrm{tol}}$ widens $[u_{\min}, u_{\max}]$ outward relative to the active SOE domain, while `r_to_shadow` projects on $[0, T]$ against $w_{\mathrm{sh}}$ rather than matching weighted fractional kernel residuals. Consequently, the effectivity index $\eta_n = \hat{\mathcal{E}}_n / \mathcal{E}_n^{\mathrm{true}}$ suffers severe oscillation and frequent underestimation.
3. **Irreducible High-$\beta$ IR Clamp Floor ($\lambda_{\min} \ge 10^{-15}$):** Both Python and Rust dyadic generators clamp $u_{\min} = \ln\max(10^{-15}, ((1-\beta)\epsilon_{\mathrm{tol}})^{1/(1-\beta)}/T)$. At $\beta \ge 0.85$, $((1-\beta)\epsilon_{\mathrm{tol}})^{1/(1-\beta)}$ falls below $10^{-15}$, omitting the infrared interval $[0, \lambda_{\min}]$ whose analytical kernel contribution is

$$\frac{1}{\Gamma(1-\beta)} \int_0^{\lambda_{\min}} \lambda^{-\beta} e^{-\lambda\tau}\,d\lambda = \frac{\lambda_{\min}^{1-\beta}}{\Gamma(2-\beta)} + O(\lambda_{\min}^{2-\beta} T).$$

Neither $K$-mode expansion nor projected shadow modes can eliminate this clamp floor (explaining the Phase IX $\beta=0.85$ negative result).

---

## 2. Independent Embedded Shadow Estimator (Zero Extra $f_\theta$ Calls)

To provide an unbiased quadrature error estimate at zero additional neural vector-field evaluations, we derived and implemented `estimator_mode="independent"` in both Python (`MemoryErrorController`, `AdaptiveSOEFDESolver`) and Rust (`adamem_core::controller::MemoryErrorController`, `adamem_core::solvers::AdaptiveSOEFDESolver`):

- Maintain an independent shadow bank $m_n^{\mathrm{sh}} \in \mathbb{R}^{d \times K_{\mathrm{sh}}}$ ($K_{\mathrm{sh}} = K + \max(8, \Delta K)$) on the **matched** $[u_{\min}(\epsilon_{\mathrm{tol}}), u_{\max}(\epsilon_{\mathrm{tol}})]$ frequency support.
- Update $m^{\mathrm{sh}}$ at each forward ETD-RK2 step using the **already computed** $(F_{\mathrm{curr}}, F_{\mathrm{pred}})$ evaluations (**zero extra vector-field calls**; verified by `test_independent_shadow_zero_extra_rhs_evals`).
- Keep the active state $m_n$ strictly governed by $m_n^+ = R^{(t_j)} m_n^-$ during adaptations so Phase XI-B's exact discrete adjoint transpose rule remains exact, while independently transitioning $m^{\mathrm{sh}}$ via $R_{\mathrm{sh}}^{(t_j)}$.

---

## 3. Empirical Validation (`results/phase11c_error_estimator.json`)

Six benchmark systems (`MittagLeffler_0.75`, `Duffing_0.80`, `VanDerPol_0.85`, `HighBeta_0.90`, `LocalizedPulse_0.65`, `MultiscaleSwitch_0.70`) were evaluated across $\epsilon_{\mathrm{tol}} \in \{10^{-2}, 10^{-3}, 10^{-4}\}$ ($18$ configurations total) against two independent ground-truth references:
- **True SOE Quadrature Error** $\mathcal{E}_n^{\mathrm{SOE}}$ against a $128$-mode high-resolution SOE bank on $[u_{\min}, u_{\max}]$.
- **Exact Caputo Product-Integral Error** $\mathcal{E}_n^{\mathrm{Caputo}}$ using piecewise-linear product trapezoidal quadrature on the same $(F_j)$ sequence (capturing UV $\lambda > \lambda_{\max}$ and IR $\lambda < \lambda_{\min}$ truncation).

### 3.1 Aggregate Summary Across All 18 Runs

| Estimator Configuration | Median $\eta$ | Mean $p_{10}(\eta)$ | Mean $p_{90}(\eta)$ | Underestimation Freq | Tolerance Violation Freq | False Expands | False Prunes | Chatter Flips |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Legacy Projected (`grace=3, cd=6/8`) | 1.046 | 0.452 | 5.187 | **45.5%** | **38.1%** | 27 | 4 | 6 |
| Independent Shadow (`grace=3, cd=6/8`) | 1.181 | **0.978** | **1.544** | **13.7%** | 31.7% | 29 | 3 | 9 |
| Independent Responsive (`grace=1, cd=2/6`) | 1.168 | 0.900 | 1.695 | 19.1% | **13.7%** | 38 | 3 | 12 |

Key findings from `results/phase11c_error_estimator.json`:

1. **Effectivity Calibration:** Legacy projected estimation spans an $11.5\times$ $p_{10}\text{--}p_{90}$ spread (`0.452` to `5.187`; on `LocalizedPulse_0.65` at $\epsilon_{\mathrm{tol}}=10^{-3}$, `0.27` to `10.58`; on `MultiscaleSwitch_0.70`, median `4.15`). Independent shadow estimation narrows the mean $p_{10}\text{--}p_{90}$ band to **`[0.978, 1.544]`** ($1.58\times$ spread) and reduces underestimation frequency from **`45.5%` to `13.7%`** ($3.3\times$ reduction).
2. **Why Tolerance Violations Persist Under Standard Cooldowns:** Even with accurate estimation (`under = 3%-11%` on Mittag-Leffler, Duffing, Van der Pol at `tol=1e-3`), standard `grace=3, expand_cooldown=6` delays $K$ expansion by $7$ steps per $+\Delta K=4$ increment while early missed history is permanently lost (Phase XI-A). Responsive timing (`grace=1, expand_cooldown=2`) cuts tolerance violation frequency from **`38.1%` down to `13.7%`** (Duffing `25% -> 3%`, Van der Pol `31% -> 9%`, LocalizedPulse `21% -> 3%`, MultiscaleSwitch `30% -> 8%`), at the cost of higher false-expand triggers (`29 -> 38`) when $\hat{\mathcal{E}}_n \approx 1.18\,\mathcal{E}_n^{\mathrm{true}}$ triggers near $0.9\,\epsilon_{\mathrm{tol}}$.
3. **Sensitivity Sweep (`MultiscaleSwitch_0.70`, `tol=1e-3`, `patience=3`):** Decreasing `expand_cooldown` monotonically cuts violation rate (`cd=12: 30.3%`, `cd=6: 24.4%`, `cd=2: 7.6%`, `cd=0: 5.0%` for `grace=1`), while `grace_steps` $\in \{0, 1, 3, 6\}$ mainly shifts initial error before the first expansion (`max_true_soe_err = 2.68e-3` at `grace=1, cd=0` vs `6.15e-3` at `grace=6, cd=12`).

### 3.2 High-$\beta$ IR Clamp Verification (`ir_clamp_analysis`, $K=48, \Delta t=0.05, T=5.0, \epsilon_{\mathrm{tol}}=10^{-3}$)

| $\beta$ | $\lambda_{\min}$ (clamped) | Theoretical IR Floor $\lambda_{\min}^{1-\beta}/\Gamma(2-\beta)$ | Raw $K=48$ Max Rel Kernel Err | With Exact $\lambda_0=0$ Remainder Mode |
| :---: | :---: | :---: | :---: | :---: |
| 0.50 | $5.00\times 10^{-8}$ | $2.52\times 10^{-4}$ | $5.80\times 10^{-4}$ | $1.95\times 10^{-4}$ |
| 0.70 | $3.61\times 10^{-13}$ | $2.06\times 10^{-4}$ | $4.52\times 10^{-4}$ | $1.87\times 10^{-4}$ |
| 0.80 | $1.00\times 10^{-15}$ | $1.09\times 10^{-3}$ | $1.64\times 10^{-3}$ | $3.16\times 10^{-4}$ |
| 0.85 | $1.00\times 10^{-15}$ | $6.03\times 10^{-3}$ | $7.78\times 10^{-3}$ | $2.17\times 10^{-4}$ |
| 0.90 | $1.00\times 10^{-15}$ | $3.32\times 10^{-2}$ | $3.91\times 10^{-2}$ | **$1.32\times 10^{-4}$ ($296\times$ lower)** |
| 0.95 | $1.00\times 10^{-15}$ | $1.83\times 10^{-1}$ | $1.98\times 10^{-1}$ | **$6.01\times 10^{-5}$ ($3{,}295\times$ lower)** |

### 3.3 Local Memory Error vs Global Trajectory Error

Local memory tolerance control does **not** guarantee global trajectory error bounded by $\epsilon_{\mathrm{tol}}$:
- **Continuous stability:** Global FDE trajectory error obeys a fractional Grönwall integral amplification $\int_0^t (t-s)^{\beta-1} L \|e(s)\|\,ds$ alongside ETD-RK2 time-stepping and UV ($\lambda > \lambda_{\max}$) near-singularity truncation.
- **Measured divergence at $\epsilon_{\mathrm{tol}}=10^{-3}$:** On `VanDerPol_0.85` (`independent_responsive`), max local SOE error is `2.92e-3`, exact Caputo integral discrepancy is `6.03e-2`, and global trajectory error reaches **`3.17e-2`** ($31.7\times \epsilon_{\mathrm{tol}}$). On `MultiscaleSwitch_0.70`, global trajectory error reaches **`3.10e-2`** despite local SOE error `2.71e-3`. Any manuscript claim must therefore frame $\epsilon_{\mathrm{tol}}$ strictly as a **local SOE quadrature control threshold**, not a global solution error bound.

## 4. Visual Summary

Generated white-background publication figure: `results/phase11c_error_estimator.png` (archived to `paper/figures/phase11c_error_estimator.png`).
