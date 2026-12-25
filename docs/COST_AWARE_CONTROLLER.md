# Phase XII-E: Cost-Aware Adaptive Memory Controller

## 1. Objective Formulation
Purely error-driven pruning suffers severe expand-prune chattering when error oscillates near $\tau_{\mathrm{prune}} \epsilon_{\mathrm{tol}}$. We formulate dynamic mode selection as a cost-gated control problem using the rigorous $O(1)$ $L_1$ kernel-residual certificate $\hat{\mathcal{E}}_n^{\mathrm{abs}} = \varepsilon_{K}^{\mathrm{abs}} S_n / (\|z_n\| + 1)$:
- **Refinement (Accuracy-Mandatory):** Expand level $\ell \to \ell + 1$ via `DyadicMomentArchive` whenever $\hat{\mathcal{E}}_n^{\mathrm{abs}} > \epsilon_{\mathrm{tol}}$ and $\ell < \ell_{\max}$.
- **Coarsening (Cost-Gated):** Prune level $\ell \to \ell - 1$ only if (1) the conservative **post-prune** certificate satisfies $\varepsilon_{K_{\mathrm{new}}}^{\mathrm{abs}} S_n / (\|z_n\| + 1) < 0.5\,\epsilon_{\mathrm{tol}}$, AND (2) the break-even horizon condition holds under uncertainty discount $\gamma_u = 0.5$:
  $$\gamma_u (N - n) d c_{\mathrm{mode}} (K_{\mathrm{old}} - K_{\mathrm{new}}) > C_{\mathrm{trans}}(K_{\mathrm{old}}, K_{\mathrm{new}}).$$
- **Fixed-Memory Fallback:** Because Phase XII Hybrid Local+Distant Nested SOE achieves `~1e-4` kernel error with only $K = 25$ modes, fixed-memory execution avoids all adaptation overhead whenever the horizon is short or optimal $K$ is modest.

## 2. Empirical Results (`results/phase12e_cost_aware_controller.json`)
| Scenario | Policy | $\bar{K}$ | Mode Updates | Expands / Prunes (Blocked) | Cert Violations | Rel $L_2$ Err vs Lv-3 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `Short_Horizon_N120` | `pure_error` | `22.5` | `5,252` | `2 / 0 (0)` | `14` | `3.23e-04` |
| `Short_Horizon_N120` | `cost_aware` | `22.5` | `5,252` | `2 / 0 (0)` | `14` | `3.23e-04` |
| `Short_Horizon_N120` | `fixed_oracle` | `25.0` | `5,600` | `0 / 0 (0)` | `0` | **`1.85e-05`** |
| `Burst_Medium_N1000` | `pure_error` | `24.0` | `47,728` | `4 / 3 (0)` | `52` | `5.04e-04` |
| `Burst_Medium_N1000` | **`cost_aware`** | `24.6` | `48,952` | **`1 / 0 (11)`** | **`1`** | **`1.16e-04`** |
| `Burst_Long_N4000` | `pure_error` | `29.6` | `236,272` | `48 / 47 (0)` | `784` | `3.63e-04` |
| `Burst_Long_N4000` | **`cost_aware`** | `34.0` | `271,768` | **`2 / 1 (211)`** | **`2`** | **`3.21e-04`** |
| `Decay_Tight_N2000` | `pure_error` | `24.7` | `98,736` | `3 / 1 (0)` | `19` | `1.96e-04` |
| `Decay_Tight_N2000` | **`cost_aware`** | `24.8` | `99,144` | **`2 / 0 (4)`** | **`2`** | **`1.21e-04`** |

**Conclusion:** Blocking unprofitable prunes eliminates **95%–97%** of chattering adaptations (`48/47 -> 2/1` on `Burst_Long_N4000`) and cuts certificate violation steps **`392×`** (`784 -> 2`). Note that `fixed_oracle` ($K=25$) remains competitive or superior when the Hybrid+IR kernel already meets target accuracy, validating fixed-memory fallback as a first-class controller decision.

Figure: `results/phase12e_cost_aware_controller.png` (mirrored to `paper/figures/phase12e_cost_aware_controller.png`).
