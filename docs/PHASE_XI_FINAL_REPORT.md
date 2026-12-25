# AdaMem-FDE — Phase XI Final Report: Mathematical Correctness, Discrete Adjoint Verification, and Adaptive Efficiency

**Repository:** `https://github.com/aradhyags7/AdaMem-FDE`  
**Audit Scope:** Phases XI-A through XI-F + Manuscript Remediation  
**Environment:** Windows 11, Intel64 Family 6 Model 186 Stepping 2 (8 CPU threads, CUDA unavailable), Python 3.11.15, PyTorch `2.14.0`/CPU, `rustc 1.101.0` (`x86_64-pc-windows-gnu`), `maturin 1.17.0`.

---

## Executive Summary

Phase XI was undertaken to test whether AdaMem-FDE is mathematically valid, gradient-exact, error-calibrated, and computationally advantageous after migrating its analytical core to native Rust (`_adamem_rs`). Rather than confirming uniformly positive claims, the audit uncovered three structural flaws, resolved them in code and manuscript, and established clear empirical boundaries separating legitimate mathematical guarantees from negative systems findings:

1. **Projection Fix (XI-A):** The original manuscript stated $R = (G^+)^{-1} C$ (`111.3%` error on $4 \to 8$) while the codebase solved $R = H(G^- + \sigma I)^{-1}$ on the unbounded domain $L_2([0,\infty))$, where $\kappa(G^-) \sim 10^{15}\text{--}10^{18}$ inflated state errors up to `551.6%`. Deriving and deploying the finite-horizon operator $R_\sigma^{(t_j)} = H^{(t_j)}(G^{-(t_j)} + \sigma_{\mathrm{rel}} d_{\max} I)^{-1}$ on $L_2([0, t_j])$ ($\sigma_{\mathrm{rel}} = 10^{-10}$) cut transition errors $27\times$–$332\times$ (`2.98%` on $4\to 8$, `0.015%–2.98%` across transitions).
2. **Exact Discrete Adjoint (XI-B):** Implementing the exact reverse-mode adjoint of both ETD-RK2 stages paired with $a_m^- = R^T a_m^+$ matches direct PyTorch backpropagation conditioned on a fixed adaptation schedule to machine precision (`3.38e-9` on stiff Van der Pol $\mu=1.5$, $\le 5.84\times 10^{-11}$ across 5 Neural Duffing seeds, `9.46e-8` on scalar $\beta=0.65$), eliminating the `30.8%–68.0%` bias of the legacy continuous ETD-Euler adjoint.
3. **Unbiased Shadow Estimator (XI-C):** The legacy projected estimator (`R_to_shadow @ m`) reduces algebraically to a linear functional of already-compressed states with zero independent historical quadrature (`45.5%` underestimation frequency, $[0.45, 5.19]$ $p_{10}\text{--}p_{90}$ effectivity spread). Adding an independent embedded shadow state updated from the same $(F_{\mathrm{curr}}, F_{\mathrm{pred}})$ evaluations tightens effectivity to $[0.98, 1.54]$ and cuts underestimation $3.3\times$ (`13.7%`) with zero extra $f_\theta$ calls.
4. **Negative Efficiency Result in Native Rust (XI-D):** When evaluated inside the identical Rust backend across 6 dynamical systems ($N=2{,}000$ and $N=100{,}000$) plus chaotic Lorenz ($N=20{,}000$), **accuracy-matched Fixed SOE outperforms Adaptive SOE in wall-clock runtime across all benchmarks** (`0.08×–0.82×` relative speed), even after precomputing $\Delta v$, caching shadow ETD exponentials, and striding error checks ($M=16$).
5. **Explicit Complexity Boundaries (XI-E):** While working state memory is $\mathcal{O}(d K_{\max} + K_{\max}^2)$ (`11.5 KB` at $N=10^5, d=2$), full output trajectories require $\mathcal{O}(Nd)$ (`1.53 MB`, `135.9×` larger) and backward discrete adjoint replay requires $\mathcal{O}(NBd\bar{K})$. Restricting `m_history` retention in forward pass cuts pre-backward PyTorch tensor storage $41.2\times$ (`482.0 KB` vs `19.8 MB` for autograd at $H=128, N=400$).
6. **End-to-End Neural Training Reality Check (XI-F):** Because PyTorch MLP evaluation/VJP consumes `38.1%–45.7%` of CPU step time, Rust's `93.0×` `dyadic_generate` and analytical solver speedups do **not** transfer to neural training (`273.3 ms` Adaptive Discrete Adjoint vs `127.8 ms` Fixed $K=32$ Autograd on Duffing Neural FDE). Moreover, adaptive schedule threshold switches (e.g., at $\beta \approx 0.55$) can trap free-schedule $\beta$ optimization (`0.5393` vs `0.6962` for Fixed-$K$ autograd).

---

## Detailed Findings by Milestone

### Phase XI-A — Memory Projection Mathematical Audit
*Detailed derivation & benchmarks in [PROJECTION_MATHEMATICAL_AUDIT.md](file:///C:/Users/ASUS/OneDrive/Desktop/AdaMem-FDE/docs/PROJECTION_MATHEMATICAL_AUDIT.md) (`results/phase11a_projection_audit.json`).*

- **Corrected Derivation:** From $m_k^-(t_j) = \int_0^{t_j} e^{-\lambda_k^- s} f(t_j-s)\,ds$, minimum-norm source reconstruction $\hat{f}^- = \sum_\ell c_\ell \phi_\ell^-$ solves $G^{-(t_j)} c = m^-$, and evaluating target inner products $m^+ = H^{(t_j)} c$ yields $R^{(t_j)} = H^{(t_j)} (G^{-(t_j)})^{-1}$, stabilized as $R_\sigma^{(t_j)} = H^{(t_j)}(G^{-(t_j)} + \sigma_{\mathrm{rel}} d_{\max} I)^{-1}$.
- **Quantitative Comparison ($4 \to 8$ transition across 8 forcings):**
  - Manuscript $(G^+)^{-1} C$: `111.31%` mean state error
  - Legacy $L_2([0,\infty))$ ($\sigma = 10^{-8}$): `79.98%` mean state error ($\kappa(G^-) \approx 2.30 \times 10^{15}$)
  - Finite-horizon $L_2([0, t_j])$ ($\sigma_{\mathrm{rel}} = 10^{-10}$): **`2.98%`** mean state error ($27\times$ reduction; down to `0.015%` at $16 \to 32$)
- **Irreversibility:** Discarding orthogonal high-frequency components during pruning ($32 \to 8$) makes subsequent expansion ($8 \to 32$) fundamentally lossy (`8.79e-3` error on a localized Gaussian pulse).

### Phase XI-B — Exact Discrete Adjoint Verification
*Full derivation in [DISCRETE_ADJOINT_DERIVATION.md](file:///C:/Users/ASUS/OneDrive/Desktop/AdaMem-FDE/docs/DISCRETE_ADJOINT_DERIVATION.md) (`results/phase11b_discrete_adjoint.json`).*

- **Fixed-Schedule Parity vs Direct PyTorch Autograd:**
  - Stiff Van der Pol ($\mu=1.5$): Discrete `3.38e-9` ($\mu$), `1.76e-9` ($z_0$) vs Continuous `30.75%` ($\mu$), `67.96%` ($z_0$).
  - 5-Seed Neural Duffing (`H=32`): Discrete `2.07e-13`–`5.84e-11` vs Continuous `0.90%–3.57%` vs Naive No-Jump `63.6%–74.0%`.
  - Scalar Fractional Order ($\beta=0.65$): Discrete `9.46e-8` vs Continuous `5.15%`.
- **Unresolved Item Recorded Honestly:** `IncommensurateAdaMemAdjointFunction` (`core/solvers/incommensurate_soe.py`) still uses a 1-stage ETD-Euler continuous adjoint and omits $d\lambda_i / d\beta_i$, yielding `18.13%` error wrt direct autograd and central FD (`4.28e-11`).
- **Threshold Non-Differentiability:** Varying $\beta$ across an adaptation threshold ($\beta \approx 0.663100$) produces a loss jump of `1.867e-3` and central FD blowup to `93.36`.

### Phase XI-C — Adaptive Error Estimator Validation
*Full audit in [ERROR_ESTIMATOR_AUDIT.md](file:///C:/Users/ASUS/OneDrive/Desktop/AdaMem-FDE/docs/ERROR_ESTIMATOR_AUDIT.md) (`results/phase11c_error_estimator.json`).*

- **Projected vs Independent Shadow (18 runs: 6 systems $\times$ 3 tolerances):**
  - Legacy Projected: `eff p10..p90 = [0.452, 5.187]`, underestimation `45.5%`, tolerance violations `38.1%`, false expands `27`, false prunes `4`, chatter flips `6`.
  - Independent Shadow (`K_sh = K + 8`, zero extra $f_\theta$ calls): `eff p10..p90 = [0.978, 1.544]`, underestimation `13.7%`, violations `31.7%` (down to `13.7%` with responsive cooldowns `1, 2`).
- **Local vs Global Tolerance:** Global error reaches `3.17e-2` on Van der Pol at $\epsilon_{\mathrm{tol}} = 10^{-3}$ due to fractional Grönwall integral amplification.
- **High-$\beta$ Clamp Floor Discovery:** Clamping $\lambda_{\min} \ge 10^{-15}$ imposes an irreducible $\lambda_{\min}^{1-\beta}/\Gamma(2-\beta)$ infrared kernel error (`0.60%` at $\beta=0.85$, `3.32%` at $0.90$, `18.27%` at $0.95$), explaining Phase IX's negative graded-mesh result at $\beta=0.85$. Adding a single analytical $\lambda_0 = 0$ remainder mode cuts $K=48$ kernel error at $\beta=0.95$ from `19.80%` to `0.0060%` (`3,295×`).

### Phase XI-D — Accuracy-Matched Rust Fixed vs Adaptive SOE
*Raw metrics in `results/phase11d_rust_pareto.json` (`results/phase11d_rust_pareto.png`).*

| System & Horizon | Matched Fixed SOE ($K$) | Fixed Time / Err | Adaptive Projected | Adaptive Independent | Adaptive FastStride16 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Mittag-Leffler ($\beta=0.65, N=2{,}000$) | $K=24/32$ | `0.149 ms` / `7.10e-3` | `0.705 ms` (`0.21x`) | `1.464 ms` (`0.11x`) | `0.357 ms` (`0.42x`) |
| Duffing ($\beta=0.80, N=2{,}000$) | $K=24$ | `0.204 ms` / `1.32e-3` | `1.026 ms` (`0.20x`) | `0.928 ms` (`0.35x`) | — |
| FitzHugh-Nagumo ($\beta=0.80, N=2{,}000$) | $K=32$ | `0.245 ms` / `1.54e-3` | `2.720 ms` (`0.09x`) | `2.630 ms` (`0.07x`) | — |
| Duffing ($\beta=0.80, N=100{,}000, \epsilon_{\mathrm{tol}}=10^{-4}$) | $K=64$ | `22.09 ms` / `7.01e-5` | `31.79 ms` (`0.69x`) | `35.84 ms` (`0.49x` vs $K=48$) | `27.07 ms` (`0.82x`) |
| Multiscale Transient ($\beta=0.75, N=100{,}000, \epsilon_{\mathrm{tol}}=10^{-4}$) | $K=48$ | `13.00 ms` / `2.91e-4` | `35.46 ms` (`0.29x` vs $K=24$) | `62.62 ms` (`0.21x`) | `26.21 ms` (`0.50x`) |
| Chaotic Lorenz ($T=40, N=20{,}000$, invariant std/rad) | $K=32$ | `3.93 ms` (`mean_err=0.000`) | `6.61 ms` (`0.59x`) | `8.97 ms` (`0.44x`) | — |

- **Negative Conclusion & Cause:** Even after precomputing $\Delta v = \Gamma(\beta)^{-1}(w - R_{\mathrm{sh}}^T w_{\mathrm{sh}})$, caching shadow ETD exponentials, and striding (`check_stride=16`) to cut controller overhead from `66%–80%` down to `10%–14%`, Adaptive SOE remains slower than oracle-matched Fixed SOE because $\bar{K} \approx K_{\mathrm{matched}}$ on smooth dynamics while `FixedSOE` incurs zero control or LU overhead. Naive truncation (`transition_mode="truncation"`) suffers `12.8%–47.2%` error, confirming that finite-horizon $R_\sigma^{(t_j)}$ is essential whenever $K$ varies dynamically.

### Phase XI-E — Complexity and Memory Accounting
*Full derivation in [COMPLEXITY_AND_MEMORY_ANALYSIS.md](file:///C:/Users/ASUS/OneDrive/Desktop/AdaMem-FDE/docs/COMPLEXITY_AND_MEMORY_ANALYSIS.md) (`results/phase11e_complexity.json`).*

- **Empirical Exponents:** Full-History `2.03`, Fixed $K=24$ `1.00`, Adaptive Projected `0.83`, Adaptive Stride16 `0.89`, Adaptive Independent `0.90`; Rust projection matrix build wrt $K$ ($K\ge 16$): `2.56`.
- **Training Memory Cleanup:** Eliminated redundant `ctx.m_history` retention under `adjoint_mode="discrete"` in `core/adjoint/adamem_adjoint.py`, cutting live pre-backward tensor storage at $H=128, N=400$ (`batch=16, d=4`) from `2,610.0 KB` down to `482.0 KB` vs `19,836.6 KB` for direct autograd (`41.2×` savings before backward replay `step_records` of size $\mathcal{O}(N B d \bar{K})$).

### Phase XI-F — End-to-End Neural FDE Training Benchmarks
*Raw metrics in `results/phase11f_neural_training.json` (`results/phase11f_neural_training.png`).*

- **Duffing Neural FDE (`N=60, B=16, H=64, 3 seeds x 40 epochs`):**
  - `DirectAutograd_FixedK32`: `step = 127.8 ms`, `live_fwd = 1,901.1 KB`, `test MSE = 1.02e-1`.
  - `Adaptive_DiscreteAdjoint`: `step = 273.3 ms` (`2.1×` slower on CPU), `live_fwd = 459.8 KB` (`4.1×` lower memory), `grad_err = 3.28e-3` (vs `3.03e-2` Continuous, `6.53e-1` Naive), `test MSE = 1.10e-1`.
  - `DirectAutograd_FullHistory`: `step = 135.3 ms` (still fast at short $N=60$ in vectorized PyTorch!).
- **`float32` Bug Found & Fixed:** Running `_differentiable_finite_horizon_projection` in `float32` caused Cauchy-Gram ill-conditioning ($\sigma_{\mathrm{rel}} = 10^{-10} < \epsilon_{f32}$) and `+7.167` gradient spikes. Upgrading the internal `is_beta_tensor` solve in `_backward_discrete` to `float64` eliminated spikes cleanly across $\beta \in [0.45, 0.78]$.
- **Schedule Cliff in Learnable $\beta$ ($\beta^*=0.72$):** Even with `float64` Cauchy-Gram solves, dynamic adaptation flips schedules at $\beta \approx 0.55$ (dropping from 5 expansions to 3), trapping free-schedule training at `0.5393` (`loss = 7.11e-4`) whereas fixed-schedule `DirectAutograd_FixedK24` smoothly converges to `0.6962` (`loss = 9.04e-6`).

---

## Remaining Limitations & Open Research Questions

1. **Incommensurate Discrete Adjoint:** `incommensurate_soe.py` should be upgraded from legacy 1-stage ETD-Euler to exact 2-stage ETD-RK2 with $d\lambda_i / d\beta_i$ sensitivity (currently `18.13%` gradient discrepancy).
2. **Smooth / Schedule-Locked Adaptation for Inverse Order Discovery:** Developing differentiable soft-gating over mode weights or locking the adaptation schedule after warmup would prevent threshold cliffs when optimizing fractional orders $\beta$.
3. **$O(\sqrt{N} B d \bar{K})$ Segmented Adjoint Checkpointing:** Because backward ETD-RK2 inversion via $E^{-1} = e^{+\lambda \Delta t}$ is unstable for stiff poles, segmented binomial checkpointing is needed if long-horizon ($N > 10^4$) Neural FDE training exceeds replay memory.
4. **High-$\beta$ Zero-Pole Remainder Integration in Production:** Folding the analytical $\lambda_0 = 0$ remainder mode into `DyadicSOEGenerator` / `AdaptiveSOEFDESolver` can eliminate the $\lambda_{\min} = 10^{-15}$ floor for $\beta \in [0.85, 1.0)$.
5. **GPU Evaluation:** Current hardware lacked CUDA (`torch.cuda.is_available() == False`); GPU kernels for batched MLP + SOE steps remain untested on this machine.
