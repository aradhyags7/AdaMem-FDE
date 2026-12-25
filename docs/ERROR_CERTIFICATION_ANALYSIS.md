# Phase XII-D: Low-Cost & Rigorous Error Certification Analysis

## 1. Error Estimators Compared

Starting from the exact distant-history convolution error identity:
$$e_M(t_n) = \int_0^{t_n - \delta} \left[ k_\beta(t_n - s) - \widehat{k}_\beta(t_n - s) \right] f_\theta(z(s), s)\,ds,$$
we evaluated three zero-extra-shadow-mode strategies against both Phase XI baselines across 6 dynamical systems and 2 refinement levels (`results/phase12d_error_certification.json`):

1. **Hierarchical Embedded Even-vs-Full (Empirical Indicator, $O(dK)$ via precomputed $\Delta w_{\mathrm{hier}}$, 0 extra modes):**
   $$\widehat{\mathcal{E}}_n^{\mathrm{hier}} = \frac{\|\Gamma(\beta)^{-1} m^{(\ell)} \Delta w_{\mathrm{hier}}\|_2}{\|z_n\|_2 + 1}, \qquad \Delta w_{\mathrm{hier}, 2j} = w_{2j}^{(\ell)} - w_j^{(\ell-1)}, \quad \Delta w_{\mathrm{hier}, 2j+1} = w_{2j+1}^{(\ell)}.$$
2. **Deterministic $L_1$-Forcing Kernel-Residual Certificate (Rigorous Upper Bound, $O(1)$ scalar cost):**
   $$\|e_M(t_n)\|_2 \le \underbrace{\left(\sup_{\tau \in [\delta, T]} |k_\beta(\tau) - \widehat{k}_\beta(\tau)|\right)}_{\varepsilon_K^{\mathrm{abs}} \text{ precomputed a priori}} \cdot \underbrace{\int_0^{t_n - \delta} \|f(s)\|_2\,ds}_{S_n = S_{n-1} + \frac{\Delta t}{2}(\|F_{n-\delta-1}\|_2 + \|F_{n-\delta}\|_2)}.$$
3. **Relative-Kernel Proxy (Heuristic for Sign-Changing Forcing, $O(1)$):**
   $\varepsilon_K^{\mathrm{rel}} \|I^\beta_{\mathrm{history}}(t_n)\|_2 / (\|z_n\|_2 + 1)$ — *not* rigorous when $f(s)$ changes sign because cancellation shrinks $\|I^\beta f\|$ below $\int k_\beta \|f\|$.

## 2. Aggregate Comparison Across All 12 Runs (6 Systems $\times$ Levels 1–2)

| Estimator | Type | Extra Modes | Cost/Step | Underestimation Rate | Median Effectivity $\eta$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Phase XI Legacy Projected | Heuristic | $0$ | $O(dK)$–$O(dK^2)$ | `45.5%` | `1.05` (`p10..p90: [0.45, 5.19]`) |
| Phase XI Independent Shadow | Empirical | $+(K + 8)$ | $O(d(K+8))$ | `13.7%` | `1.18` (`p10..p90: [0.98, 1.54]`) |
| Phase XII Hier Even-vs-Full | Conservative empirical | **`0`** | $O(dK)$ (1 dot prod) | **`2.45%`** | `36.4×` (spectral gap) |
| Phase XII Rel-Kernel Proxy | Heuristic | **`0`** | $O(1)$ | `5.32%` | `1.86×` (fails on sign changes: `31%` Pulse) |
| **Phase XII $L_1$ Kernel Bound** | **Rigorous upper bound** | **`0`** | **$O(1)$ (1 scalar add)** | **`0.00%`** | **`3.80×`** (`2.5×`–`9.8×`!) |

## 3. Distinction Between Local Bound & Global Error
- The $L_1$ kernel-residual certificate rigorously upper-bounds the **local distant-history SOE quadrature error** $\|e_M(t_n)\|_2$ (up to time-stepping error in $F_j$).
- It does **not** alone bound global trajectory error, which additionally includes local product-integration error on $[t_n - \delta, t_n]$ and fractional Grönwall stability amplification across nonlinear vector fields.
- Because the $L_1$ certificate has **`0.00%` underestimation, $O(1)$ cost, zero extra memory, and tight `3.80×` median effectivity**, it strictly dominates both the Phase XI shadow modes and the hierarchical even-vs-full difference as the primary monitoring/certification mechanism in Phase XII-E.

Figure: `results/phase12d_error_certification.png` (mirrored to `paper/figures/phase12d_error_certification.png`).
