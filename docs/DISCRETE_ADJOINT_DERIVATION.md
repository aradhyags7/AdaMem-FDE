# Phase XI-B — Exact Discrete Adjoint Derivation & Verification

## 1. Summary of Findings

Auditing the legacy adjoint implementation ([adamem_adjoint.py](file:///c:/Users/ASUS/OneDrive/Desktop/AdaMem-FDE/core/adjoint/adamem_adjoint.py) `continuous` mode) against direct PyTorch automatic differentiation through the actual discrete ETD-RK2 graph and multi-step central finite differences ([run_phase11b_discrete_adjoint.py](file:///c:/Users/ASUS/OneDrive/Desktop/AdaMem-FDE/experiments/run_phase11b_discrete_adjoint.py)) identified the exact sources of residual gradient error:

1. **ETD-Euler vs. ETD-RK2 Discretization Mismatch (OTD vs. DTO Gap)**:
   * Forward integration advances with 2-stage ETD-RK2 (predictor at $t_n$ using $\phi_1$ + reconstructed $z_{\mathrm{pred}}$ + corrector at $t_{n+1}$ using $\phi_2$).
   * The legacy backward pass integrated a 1-stage ETD-Euler continuous adjoint equation evaluating $f_\theta$ only at $z_n$, ignoring the predictor stage $z_{\mathrm{pred}}$ and $\phi_2$ corrector coupling.
2. **Observation Injection Ordering Across Jump Boundaries**:
   * Forward step $n$ executes `m_n^+ = R_n m_n^-` **first**, using $z_n$ (which was reconstructed at step $n-1$ with $\bm{w}^{(n-1)}$).
   * The legacy backward pass added observation gradients $\frac{\partial \mathcal{L}}{\partial z_n}$ using $\bm{w}^{(n)}$ **before** multiplying by $R_n^T$, instead of applying $R_n^T$ first and injecting $\frac{\partial \mathcal{L}}{\partial z_n}$ via $\bm{w}^{(n-1)}$ at step $n-1$.
3. **Omitted Fractional-Order Dependencies ($\lambda_k(\beta)$ and $R_n(\beta)$)**:
   * Legacy $\nabla_\beta \mathcal{L}$ differentiated only the algebraic reconstruction factor $w_k(\beta)/\Gamma(\beta)$, neglecting $\frac{\partial \lambda_k}{\partial \beta}$ inside $E_n, \phi_{1,n}, \phi_{2,n}$ and $\frac{\partial R_n}{\partial \beta}$ at transition jumps.
   * On scalar $\beta = 0.65$ (4 jumps), this caused **$5.15\%$** gradient error; on incommensurate FitzHugh-Nagumo ($\vec{\beta} = [0.70, 0.70]$), `IncommensurateAdaMemAdjointFunction` incurred **$18.13\%$** gradient error relative to direct autograd.
4. **Unbatched 1D Bug in Incommensurate Adjoint**:
   * `IncommensurateAdaMemAdjointFunction.backward` hardcoded `coupling_coeff.unsqueeze(0)` (`(1, d, K)`), raising a `RuntimeError` when `z0` was unbatched `(d,)`. This has been fixed in [incommensurate_soe.py](file:///c:/Users/ASUS/OneDrive/Desktop/AdaMem-FDE/core/solvers/incommensurate_soe.py).
5. **Non-Differentiability of Discrete Adaptation Decisions**:
   * Controller threshold crossings $\widehat{\epsilon}_M(t_n; \theta, \beta) = \epsilon_{\mathrm{tol}}$ induce piecewise-constant jumps in the active mode schedule $\{K_n\}$. Near a located crossing ($\beta \approx 0.663100$), $\pm 10^{-5}$ perturbations flip the schedule, producing a loss jump of $1.867 \times 10^{-3}$ and blowing up central FD to **$93.36$**. Exact discrete gradients are strictly conditioned on a **fixed adaptation schedule**.

---

## 2. Exact Discrete Reverse-Mode Equations

Given a fixed adaptation schedule $\{(K_n, \bm{\lambda}^{(n)}, \bm{w}^{(n)}, R_n)\}_{n=0}^{N-1}$ (with $R_n = I$ on non-event steps) and $\gamma_\beta = 1/\Gamma(\beta)$, forward step $n$ executes:
1. $m_n^+ = m_n^- R_n^T$
2. $F_n = f_\theta(z_n, t_n)$
3. $m_{\mathrm{pred}, n} = E_n m_n^+ + \Delta t_n \phi_{1, n} F_n$
4. $z_{\mathrm{pred}, n} = z_0 + \gamma_\beta \sum_{k=1}^{K_n} w_k^{(n)} m_{\mathrm{pred}, n, k}$
5. $F_{\mathrm{pred}, n} = f_\theta(z_{\mathrm{pred}, n}, t_{n+1})$
6. $m_{n+1}^- = m_{\mathrm{pred}, n} + \Delta t_n \phi_{2, n} \left( F_{\mathrm{pred}, n} - F_n \right)$
7. $z_{n+1} = z_0 + \gamma_\beta \sum_{k=1}^{K_n} w_k^{(n)} m_{n+1, k}^-$

Initialize $\bar{z}_N = \frac{\partial \mathcal{L}}{\partial z_N}$, $\bar{m}_N^- = \mathbf{0}$, $\bar{z}_0 = \frac{\partial \mathcal{L}}{\partial z_0}$, $\bar{\theta} = \mathbf{0}$. For $n = N-1$ down to $0$:
$$\begin{aligned}
\bar{z}_0 &\mathrel{+}= \bar{z}_{n+1}, & \bar{m}_{n+1}^{\text{tot}} &= \bar{m}_{n+1}^- + \gamma_\beta \, \bar{z}_{n+1} \otimes \bm{w}^{(n)}, \\
\bar{F}_{\mathrm{pred}} &= \Delta t_n \sum_k \phi_{2, n, k} \bar{m}_{n+1, k}^{\text{tot}}, & \bar{F}_n^{\text{corr}} &= -\bar{F}_{\mathrm{pred}}, \\
\bar{z}_{\mathrm{pred}} &= \left(\frac{\partial f_\theta(z_{\mathrm{pred}}, t_{n+1})}{\partial z_{\mathrm{pred}}}\right)^T \bar{F}_{\mathrm{pred}}, & \bar{\theta} &\mathrel{+}= \left(\frac{\partial f_\theta(z_{\mathrm{pred}}, t_{n+1})}{\partial \theta}\right)^T \bar{F}_{\mathrm{pred}}, \\
\bar{z}_0 &\mathrel{+}= \bar{z}_{\mathrm{pred}}, & \bar{m}_{\mathrm{pred}} &= \bar{m}_{n+1}^{\text{tot}} + \gamma_\beta \, \bar{z}_{\mathrm{pred}} \otimes \bm{w}^{(n)}, \\
\bar{m}_n^+ &= E_n \odot \bar{m}_{\mathrm{pred}}, & \bar{F}_n &= \bar{F}_n^{\text{corr}} + \Delta t_n \sum_k \phi_{1, n, k} \bar{m}_{\mathrm{pred}, k}, \\
\bar{z}_n &= \frac{\partial \mathcal{L}}{\partial z_n} + \left(\frac{\partial f_\theta(z_n, t_n)}{\partial z_n}\right)^T \bar{F}_n, & \bar{\theta} &\mathrel{+}= \left(\frac{\partial f_\theta(z_n, t_n)}{\partial \theta}\right)^T \bar{F}_n, \\
\bar{m}_n^- &= \bar{m}_n^+ R_n = R_n^T \bar{m}_n^+.
\end{aligned}$$
When $\beta$ is trainable, explicit dependence of $(\gamma_\beta, \bm{w}^{(n)}, E_n, \phi_{1,n}, \phi_{2,n}, R_n)$ on $\beta$ enters additively at step $n$ via $\langle \bar{z}_{n+1}, \partial_\beta z_{n+1}^{\mathrm{loc}}\rangle + \langle \bar{m}_{n+1}^-, \partial_\beta m_{n+1}^{\mathrm{loc}}\rangle + \langle \bar{z}_{\mathrm{pred}}, \partial_\beta z_{\mathrm{pred}}^{\mathrm{loc}}\rangle$ (holding upstream inputs fixed to prevent double counting).

---

## 3. Empirical Gradient Verification Results

From [phase11b_discrete_adjoint.json](file:///c:/Users/ASUS/OneDrive/Desktop/AdaMem-FDE/results/phase11b_discrete_adjoint.json) and [phase11b_discrete_adjoint.png](file:///c:/Users/ASUS/OneDrive/Desktop/AdaMem-FDE/paper/figures/phase11b_discrete_adjoint.png):

| Gradient Target | Exact Discrete Adjoint vs. Autograd | Legacy Continuous Adjoint vs. Autograd | Naive No-Jump vs. Autograd | Notes |
| :--- | :---: | :---: | :---: | :--- |
| Stiff Van der Pol $\mu$ ($\mu=1.5$, 4 jumps) | **$3.381 \times 10^{-9}$** | $30.75\%$ | $88.47\%$ | Rust vs PyTorch LU diff on $\kappa \sim 10^{10}$ explains $10^{-9}$ floor |
| Stiff Van der Pol initial state $z_0$ | **$1.764 \times 10^{-9}$** | $67.96\%$ | — | Observation-before-jump & stage-$z_{\mathrm{pred}}$ fix |
| Neural Duffing MLP (Seed 42–404) | **$2.07 \times 10^{-13}$ – $5.84 \times 10^{-11}$** | $0.90\%$ – $3.57\%$ | $61.90\%$ – $74.34\%$ | All MLP parameters simultaneously |
| Scalar $\beta = 0.65$ (fixed schedule, 4 jumps) | **$9.460 \times 10^{-8}$** | $5.145\%$ | — | Includes $\partial_\beta \lambda_k$ and $\partial_\beta R_n$ |
| Vector $\vec{\beta} = [0.70, 0.70]$ (FHN) | $4.280 \times 10^{-11}$ (Autograd vs FD) | $18.13\%$ (`IncommensurateAdjoint`) | — | Legacy omits $\partial_{\beta_i} \lambda_{i,k}$ |

### Central Finite-Difference Perturbation Analysis
On `scalar_beta = 0.65` with adaptation jumps ($R(\beta)$ solved with $\kappa \approx 10^{10}$), central FD shows the classic conditioning U-curve: relative error vs. exact autograd drops to `8.605e-4` at $h = 10^{-5}$, then **worsens** to `1.031e-2` ($h=10^{-6}$) and `1.112e-2` ($h=10^{-7}$) due to solver rounding noise divided by $2h$. Direct autograd and exact discrete adjoint avoid this cancellation instability completely.

---

## 4. Implementation & Test Status

* [adamem_adjoint.py](file:///c:/Users/ASUS/OneDrive/Desktop/AdaMem-FDE/core/adjoint/adamem_adjoint.py) now implements `adjoint_mode="discrete"` as default (preserving `"continuous"` for ablation).
* [incommensurate_soe.py](file:///c:/Users/ASUS/OneDrive/Desktop/AdaMem-FDE/core/solvers/incommensurate_soe.py) fixed the 1D unbatched `z0` broadcasting bug.
* Added regression tests in [test_discrete_adjoint.py](file:///c:/Users/ASUS/OneDrive/Desktop/AdaMem-FDE/tests/test_discrete_adjoint.py).
