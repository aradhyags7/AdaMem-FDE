# Phase XII-H: Exact Incommensurate Multi-Order Discrete Adjoint

## 1. Derivation
For coupled multi-order dynamics ${}^C D_t^{\beta_i} z_i = f_i(z, t)$ ($i = 1, \dots, d$), each coordinate holds independent SOE parameters $(\lambda_{i,k}(\beta_i), w_{i,k}(\beta_i), \Gamma(\beta_i)^{-1})$ and ETD-RK2 operators $(E_{i,k}, \varphi_{1,i,k}, \varphi_{2,i,k})$. Reversing step $n$ from $(\bar{z}_{n+1}, \bar{m}_{n+1})$ propagates through:
1. State reconstruction $\bar{m}_n^{\mathrm{tot}} = \bar{m}_{n+1} + (\gamma \odot w) \odot \bar{z}_{n+1}$ and $\nabla_{z_0} \mathcal{L} \mathrel{+}= \bar{z}_{n+1}$.
2. Corrector split $\bar{F}_{\mathrm{pred}} = \Delta t_n \sum_k \varphi_{2,i,k} \bar{m}_{n,i,k}^{\mathrm{tot}}$, $\bar{F}_{\mathrm{curr}}^{\mathrm{corr}} = -\bar{F}_{\mathrm{pred}}$.
3. **Full coupled cross-coordinate VJP** through $F_{\mathrm{pred}} = f_\theta(z_{\mathrm{pred}}, t_{n+1})$ yielding $\bar{z}_{\mathrm{pred}}$ and parameter gradient accumulation (capturing all off-diagonal $\partial f_j / \partial z_i$ terms).
4. Predictor reconstruction & stage-1 pullback $\bar{m}_n^{\mathrm{out}} = E_n \odot \bar{m}_{\mathrm{pred}}$, followed by coupled VJP through $F_{\mathrm{curr}} = f_\theta(z_n, t_n)$.
5. **At $n = 0$:** $\nabla_{z_0} \mathcal{L} \mathrel{+}= \bar{z}_0$ (fixes initial-condition sensitivity from `1.94e-2`–`8.84e-2` down to `3.01e-16`–`5.94e-15`).
6. **`float64`-guarded per-coordinate $\beta_i$ chain rule:** differentiates cleanly through $(\Gamma(\beta_i)^{-1}, w_{i,k}, \lambda_{i,k}, E, \varphi_1, \varphi_2)$ without `float32` precision loss.

Implemented in `core/solvers/incommensurate_soe.py::IncommensurateAdaMemAdjointFunction._backward_discrete` (`adjoint_mode="discrete"`, default; `"continuous"` retained for ablation).

## 2. Numerical Verification (`results/phase12h_incommensurate_adjoint.json`, `float64`)
| System | Dim $d$ | $\vec{\beta}$ Discrete vs Autograd | $\vec{\beta}$ Discrete vs FD ($10^{-6}$) | $\vec{\beta}$ Legacy Continuous | $z_0$ Discrete vs Autograd | $z_0$ Legacy Continuous |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `FitzHughNagumo_2D` | 2 | **`1.47e-14`** | `9.63e-08` | `0.55%` | **`1.83e-15`** | `65.30%` |
| `Lorenz_Incomm_3D` | 3 | **`1.12e-13`** | `4.69e-08` | **`186.30%`** | **`5.94e-15`** | `85.92%` |
| `StiffCoupled_Neural_5D` | 5 | **`3.39e-15`** | `8.12e-09` | **`78.61%`** | **`3.01e-16`** | `10.00%` |

Verified automatically in `tests/test_phase12_incommensurate_adjoint.py` (3/3 passed with `test_incommensurate.py`).

Figure: `results/phase12h_incommensurate_adjoint.png` (mirrored to `paper/figures/phase12h_incommensurate_adjoint.png`).
