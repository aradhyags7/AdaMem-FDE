# AdaMem-FDE — Phase XI: Mathematical Correctness, Discrete Adjoint Verification & Adaptive Efficiency Plan

## 1. Baseline Verification Status (Pre-Phase XI)

Before modifying any mathematical formulation or solver code, the complete repository, Git history (`76` commits from `5d70926` to `406f982`), manuscript (`paper/main.tex`), verification ledger (`VERIFICATION.md`), Python modules (`core/`, `models/`, `experiments/`), and Rust engine (`rust/adamem-core`, `rust/adamem-py`) were inspected and tested:

* **Rust Unit Tests (`cargo test --manifest-path rust/Cargo.toml -p adamem-core`)**: **9 passed, 0 failed** (0.01s).
* **Python + Rust Parity Suite (`pytest tests/`)**: **44 passed, 0 failed** (18.85s).
* **Important Caveat**: Passing the existing suite checks internal consistency and Python–Rust numerical equivalence, **not** first-principles mathematical correctness of the projection, discrete adjoint, error estimator, or algorithmic competitiveness against well-tuned fixed-SOE baselines.

---

## 2. Observed Discrepancies Between Manuscript (`paper/main.tex`) and Implementation

Inspection of `paper/main.tex` against `core/`, `rust/`, `experiments/`, and `results/` revealed concrete mathematical and factual discrepancies that Phase XI must resolve:

### 2.1 Memory Projection Operator ($R = G^{-1} C$ vs. $R = H (G^- + \sigma I)^{-1}$)
* **Manuscript (`paper/main.tex` Theorem 3.1 & Appendix A, lines 285–318 & 931–956)**:
  * Claims the optimization problem minimizes $\sum_{k=1}^{K^-} \| \phi_k^- - \sum_{j=1}^{K^+} R_{j,k} \phi_j^+ \|_{L_2}^2$, yielding $R = (G^+)^{-1} C$ with $G^+ \in \mathbb{R}^{K^+ \times K^+}$ (target Gram matrix) and $C \in \mathbb{R}^{K^+ \times K^-}$.
  * Note that expanding $\phi_k^- \approx \sum_j R_{j,k} \phi_j^+$ implies $m_k^- \approx \sum_j R_{j,k} m_j^+$ (i.e., $m^- \approx R^T m^+$), which maps target states **back** to source states rather than solving for $m^+$ from $m^-$.
  * Omits Tikhonov regularization ($\sigma I$).
* **Code (`core/soe/projection.py` & `rust/adamem-core/src/projection.py/.rs`)**:
  * Computes $G^-_{k,l} = (\lambda_k^- + \lambda_l^-)^{-1} \in \mathbb{R}^{K^- \times K^-}$ (source Gram matrix), $H_{j,k} = (\lambda_j^+ + \lambda_k^-)^{-1} \in \mathbb{R}^{K^+ \times K^-}$, and solves $R = H (G^- + \sigma I)^{-1}$ with $\sigma = 10^{-8}$, applying $m^+ = R m^-$.
  * While $H (G^-)^{-1}$ corresponds to projecting target basis functions $\phi_j^+$ onto the source span $\Phi^-$, the manuscript states the **opposite** Gram matrix ($G^+$ instead of $G^-$) and ignores regularization $\sigma I$ and the resulting conditioning/residual properties.
  * **Phase XI-A Action**: Derive both formulations from first principles, examine exact vs. regularized optimality, check conditioning of Cauchy matrices as $K$ increases, test what happens to the fractional convolution reconstruction $\sum w_j^+ m_j^+$ vs. individual states $m_j^+$ across expansion/pruning/repeated jumps, and correct either code or paper (or both) explicitly.

### 2.2 Continuous Adjoint vs. Discrete ETD-RK2 Step (`adamem_adjoint.py` vs. Algorithm 1)
* **Manuscript (`paper/main.tex` Eq. 19–20 & Algorithm 1)**: Presents a continuous adjoint ODE and states `grad_z` / `grad_theta` integration using $f_\theta(z_n, t_n)$.
* **Code (`core/adjoint/adamem_adjoint.py`)**:
  * Forward solver advances via **2-stage ETD-RK2** predictor-corrector (`f(z_n, t_n)` and `f(z_pred, t_{n+1})`, using `E`, `phi_1`, `phi_2`).
  * Backward `AdaMemAdjointFunction.backward` integrates with a **1-stage ETD-Euler** step using only `f(z_n, t_curr)`, `E`, `phi_1` (not differentiating through the predictor stage `z_pred` or `phi_2`, nor through parameter-dependent transition matrices or schedule switches).
  * Furthermore, `ctx.dt = float(dts[0].item())` is unused/legacy while `dt_n` is computed per step, and for `beta` sensitivities `dz_dbeta` only includes terminal + step observations without accounting for how $\lambda_k(\beta), w_k(\beta), R(\beta)$ vary inside forward state evolution.
  * **Phase XI-B Action**: Implement an exact differentiable PyTorch reference through every discrete ETD-RK2 operation, derive the exact discrete reverse-mode equations, compare all 5 gradient estimators, and dissect the residual gradient error sources ($1.70\% \pm 0.99\%$, $4.4\%\text{--}8.8\%$, $14.74\%$).

### 2.3 Embedded Error Estimator (`embedded_controller.py` vs. Manuscript Eq. 27)
* **Manuscript (`paper/main.tex` Eq. 27, lines 362–375)**: Writes $\widehat{\epsilon}_M(t_n) \coloneqq \| z_K(t_n) - z_{K+\Delta K}(t_n) \|_2$ and states cooldown $N_{\mathrm{cooldown}} = 3$.
* **Code (`core/controllers/embedded_controller.py` & `rust/adamem-core/src/controller.rs`)**:
  * Computes `diff / (||z_curr|| + 1.0)` where `m_shadow` is **not** independently integrated — it is computed by projecting the *already compressed* `m_state` via `R_to_shadow`! Thus $\widehat{\epsilon}_M$ only measures `|| (w^T - (w_shadow)^T R_to_shadow) m_state || / \Gamma(\beta)`, which cannot detect historical information already lost before or during `m_state` evolution.
  * Enforces `step_idx >= 3` startup grace and `cooldown = 6` (expand) / `8` (prune), not `3`.
  * **Phase XI-C Action**: Audit effectivity index, underestimation/overestimation, false events, and mismatch between local estimator and global trajectory error against an accurate reference; investigate and implement an improved estimator if warranted.

### 2.4 Benchmark & Discretization Discrepancies
* **Dyadic SOE truncation (`dyadic_quadrature.py` vs. `paper/main.tex` lines 224–226)**: Paper claims $u_{\min} = \ln(1/T)$, $u_{\max} = \ln(1/\dt_{\min})$; code uses tolerance-dependent limits $\ln(\max(10^{-15}, (\gamma \cdot \mathrm{tol})^{1/\gamma}/T))$ and $\ln(\max(1, \ln(1/\mathrm{tol})/\delta t))$ plus index downsampling/weight rescaling when `num_modes` is specified.
* **Phase I Error Norm (`run_phase1_validation.py` vs. Table 2 & Fig. 1)**: Table 2 header writes $\|e\|_\infty$ while `run_phase1_validation.py` computes relative $L_2$ norm (`||z - z_exact||_2 / ||z_exact||_2`). Also Table 2 shows `AdaMem (tol=1e-4)` error `1.014e-2` > `AdaMem (tol=1e-3)` error `7.443e-3` > `Fixed SOE (K=24)` error `2.699e-3` (and slower runtime `52.5 ms` vs `31.6 ms`), contradicting Fig. 1's caption ("strictly bounds error below tolerance", "decaying").
* **Phase VI Lorenz $\beta$ (`run_phase6_scaling.py` vs. `paper/main.tex` lines 690, 703)**: Script uses `beta = 0.99`; manuscript states `beta = 0.95`.
* **Complexity Claims (`Table 1` & Section 5.5 vs. Implementation)**: Paper claims $\mathcal{O}(\bar{K})$ spatial memory, whereas `FixedSOEFDESolver` precomputes $\mathcal{O}(NK)$ tensors, `AdaptiveSOEFDESolver` stores $\mathcal{O}(Nd)$ trajectory (`z`), optional $\mathcal{O}(Nd\bar{K})$ `m_history`, and $\mathcal{O}(N_{\mathrm{adapt}} K_{\max}^2)$ transition matrices $R$.
* **Test Count & Environment Strings**: Paper/README still reference `29/29` unit tests and `PyTorch 2.2` / `NumPy 1.26` while actual environment is `.venv` Python `3.11.15`, `torch 2.14.0`, `numpy 2.4.6`, `44` Python tests + `9` Rust tests.

---

## 3. Sequential Execution Plan

1. **Phase XI-A — Rigorous Memory Projection Audit**: First-principles mathematical derivation + independent forcing test suite + transition comparison (`(G^+)^{-1}C`, `H(G^-)^{-1}`, `H(G^- + \sigma I)^{-1}`, SVD/truncated pseudoinverse, weighted convolution-preserving projection, zero-padding, truncation) $\to$ `docs/PROJECTION_MATHEMATICAL_AUDIT.md`, code fixes (if warranted), tests, and `results/phase11a_projection_audit.*`.
2. **Phase XI-B — Exact Discrete Adjoint Verification**: Differentiable PyTorch discrete reference + exact discrete reverse-mode derivation + multi-seed gradient dissection across weights, physical params, $z_0$, scalar $\beta$, vector $\vec{\beta}$, and schedule sensitivity $\to$ `docs/DISCRETE_ADJOINT_DERIVATION.md`, code fixes, tests, and `results/phase11b_discrete_adjoint.*`.
3. **Phase XI-C — Adaptive Error Estimator Validation**: Effectivity audit against full-history/high-order truth + independent shadow-mode investigation + improved estimator (if warranted) $\to$ `docs/ERROR_ESTIMATOR_AUDIT.md`, tests, and `results/phase11c_error_estimator.*`.
4. **Phase XI-D — Accuracy-Matched Rust Adaptive vs. Fixed SOE**: Fair native Rust Pareto benchmarking across 6 systems (including multiscale transient systems), $K \in \{4..64\}$, multiple $\beta$, tolerances, horizons up to $N=10^5$, timing breakdowns, and peak memory $\to$ `results/phase11d_rust_pareto.*` + white-background figures.
5. **Phase XI-E — Complexity and Memory Accounting**: Exact space/time breakdown (`tracemalloc` / process RSS + analytical formulas) separating solver working state, trajectory output, and training checkpoints $\to$ `docs/COMPLEXITY_AND_MEMORY_ANALYSIS.md` + `results/phase11e_memory_accounting.*`.
6. **Phase XI-F — End-to-End Neural Training Benchmarks**: Real `NeuralFDE` training comparison (Direct Discrete Autograd vs. Custom Adjoint vs. Exact Discrete Adjoint, Fixed vs. Adaptive, CPU vs. GPU if available) $\to$ `results/phase11f_neural_training.*`.
7. **Manuscript Revision, Final Report & Validation**: Update `paper/main.tex`, regenerate tables via `scripts/generate_paper_tables.py`, update `VERIFICATION.md` & `claims_manifest.json`, compile `paper/main.pdf`, author `docs/PHASE_XI_FINAL_REPORT.md`, and run complete Rust + Python test suites before pushing validated commits.
