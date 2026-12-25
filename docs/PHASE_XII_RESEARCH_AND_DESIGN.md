# Phase XII-A: Literature Investigation & Next-Generation Adaptive Fractional Memory Design

**Branch:** `phase12-nextgen` (branched from reproducible Phase XI baseline tag `phase11-baseline` = `47cb6b6`).  
**Objective:** Survey established numerical fractional calculus, exponential-sum approximation, diffusive-representation, checkpointing, and Neural FDE literature; identify genuine gaps vs. established results; and specify competing Phase XII architectures evaluated against explicit acceptance gates G1–G8.

---

## 1. Prior-Art Literature Comparison Matrix

| Method / Paper | Problem Solved | Mathematical Representation | Approximation Guarantee | Time / Active Memory Complexity | Dynamic Capacity? | Discarded History Recoverable? | Gradients Through Transitions? | Key Advantage / Limitation vs. AdaMem-FDE |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **Diethelm, Ford & Freed (2002)** ABM Predictor-Corrector | Caputo FDE initial-value problems | Direct piecewise-linear product quadrature over all $j \le n$ | $O(h^{\min(2, 1+\beta)})$ (smooth); $O(h^\beta)$ (weak singularity) | $O(N^2)$ time / $O(Nd)$ memory | No (full history) | Exact (all history kept) | Standard AD through dense loop | Gold-standard reference; prohibitive for $N \gtrsim 10^4$ |
| **Schädle, López-Fernández & Lubich (2006)** Fast & Oblivious CQ | Volterra / fractional convolutions from Laplace symbol $F(s)$ | Hyperbolic Talbot/contour quadrature over dyadic past-time blocks $B_\ell$ | Exponential in quadrature nodes per decade; rigorous contour bounds | $O(N \log N)$ time / $O(d \log N)$ active memory | Block-growing as $t$ advances | No (blocks compressed once past) | Not designed for adaptive neural backprop | Quasi-optimal; handles general sectorial $F(s)$; requires complex contour arithmetic |
| **Beylkin & Monzón (2005, 2010)** Exponential Sums | Power functions $r^{-\beta}$ & singular kernels | Poisson-summation / trapezoidal discretization + Hankel SVD reduction | Uniform relative error $\varepsilon$ with $K = O(\log(1/\varepsilon)\log(T/\delta))$ | $O(NK)$ time / $O(dK)$ active memory | Static (fixed $K$ for domain) | N/A | Static basis | Near-optimal pole count for fixed $[\delta, T]$; complex poles in general form |
| **Jiang, Zhang, Zhang & Zhang (2017)** Fast Caputo Evaluation | Time-fractional diffusion / Caputo derivative | Local step + uniform-abs-error SOE $\sum_{j=1}^K w_j e^{-s_j t}$ on $[\Delta t, T]$ | $\|t^{-1-\alpha} - \sum w_j e^{-s_j t}\| \le \varepsilon$; $K = O(\log\frac{1}{\varepsilon}(\log\log\frac{1}{\varepsilon}+\log\frac{T}{\Delta t}) + \log\frac{1}{\Delta t}(\log\log\frac{1}{\varepsilon}+\log\frac{1}{\Delta t}))$ | $O(NK)$ time / $O(dK)$ active memory | Static | N/A | Static basis | Fast, real positive poles, widely adopted; weak singularity near $0$ handled by direct local term |
| **Baffet & Hesthaven (2017)** Kernel Compression | Fractional integrals & FDEs | Split $I^\beta = I^\beta_{\text{local}} + I^\beta_{\text{history}}$; Laplace Gauss-Jacobi/rational compression | Rigorous *a priori* relative error bounds on $[\delta, T]$; high-order local quadrature | $O(NK)$ time / $O(dK)$ active memory | Static | N/A | Static basis | Removes near-singularity burden from SOE; sharp mode savings when $\delta = L\Delta t$ |
| **McLean (2018)** Exponential Sums for $t^{-\beta}$ | Power-law kernel $t^{-\beta}$ on $[\delta, T]$ | Uniform trapezoidal rule on log-Laplace integral $u \in \mathbb{R}$ | Analytic strip gives exponential convergence $O(e^{-c/h})$ in **relative** error | $O(NK)$ time / $O(dK)$ active memory | Naturally **nested** under $h \to h/2$! | N/A | Static / nested | Real positive poles, exact relative error, nested refinement, zero quadrature-domain shift |
| **Banjai & López-Fernández (2019)** High-Order RK-CQ | High-order fractional integrals / subdiffusion | Runge-Kutta CQ with contour/exponential compression | High-order (Radau IIA / Lobatto) convergence with uniform error control | $O(N \log N)$ or $O(NK)$ / $O(d \log N)$ | Block-adaptive | N/A | Not formulated for Neural FDEs | Very high order; complex-valued stage systems |
| **Montseny (1998) / Matignon (1996)** Diffusive Representation | Control & simulation of pseudo-differential memory | Continuous spectrum $\mu(\xi)$ of decoupled 1st-order ODEs | Converges as quadrature over $\xi \in (0, \infty)$ refines | $O(NK)$ time / $O(dK)$ state | Static typically | N/A | Standard ODE adjoint for fixed $\xi$ | Clean physical interpretation; stability criteria via spectral sectors |
| **Nakatsukasa, Sète & Trefethen (2018)** AAA Rational Approx. | Rational fit of $s^{-\beta}$ or Mittag-Leffler | Barycentric rational interpolation via greedy SVD | Near-best minimax convergence; avoids Froissart doublets | Small $K$ after offline fit ($O(m^3 K)$ build) | Adaptive degree offline | N/A | Partial-fraction poles depend smoothly on fit | Tiny pole count; non-nested online, complex poles possible |
| **Griewank & Walther (2000)** REVOLVE Checkpointing | Memory-bounded adjoint backprop | Binomial optimal snapshot schedule over sequential steps | Provably minimizes recomputation for $C$ checkpoint slots | $O(N \log N / \log C)$ recompute / $O(C)$ slots | Fixed checkpoint budget | Recomputes forward segments deterministically | Exact discrete reverse-mode AD | Solves backward replay memory without unstable $E^{-1}$ inversion |
| **Kang et al. (AAAI/NeurIPS 2024–2025)** Neural FDE Adjoint | Training Neural FDEs / NvoFDE / FADE | Fractional adjoint solved backward in time | Continuous adjoint; avoids storing full trajectory | Claimed $O(1)$ w.r.t. $N$ for continuous backward solve | Static / attention-based | Backward-in-time FDE solve | Continuous adjoint | Scalable memory; continuous-backward mismatch risk on stiff/nonlocal systems |
| **Coelho, Costa & Ferrás (2024–2025)** Neural FDEs | Learning vector field & order $\alpha$ jointly | Direct AD through fractional predictor-corrector | Solver discretization accuracy | $O(N^2)$ time / $O(N)$ memory | Static | Exact | Direct AD | Simple & exact gradients for $\alpha$; quadratic scaling bottleneck |
| **AdaMem-FDE (Phase XI baseline)** | Adaptive-memory Neural FDEs | Dyadic GL-4 SOE + ETD-RK2 + finite-$L_2[0,t_j]$ projection $R_\sigma$ + $R^T$ jump | Local shadow discrepancy; discrete adjoint exact to $10^{-11}$ (fixed schedule) | $O(N\bar{K} + N_{\text{check}}C_{\text{est}} + N_{\text{adapt}}K_{\max}^3)$ | Yes ($K$ changes dynamically) | **No** (prune-expand loss `8.79e-3`) | Exact discrete (fixed schedule); cliffs across switches | Validated math; **loses to matched Fixed SOE in Rust**, high estimator cost, IR clamp floor |

---

## 2. Diagnosis of Root Causes from Phase XI

Every failure mode documented in Phase XI maps directly to an architectural choice we can replace cleanly:

1. **Why Phase XI Fixed SOE Beat Adaptive SOE:**
   - GL-4 on $[u_{\min}(\text{tol}), u_{\max}(\text{tol})]$ is **non-nested**: changing $K$ changes *every* pole, forcing dense $O(K^3)$ Cauchy-Gram projection $R_\sigma$ and destroying historical information.
   - Without a **local-history split** ($I^\beta_{\text{recent}} + I^\beta_{\text{history}}$), SOE had to resolve the weak singularity all the way down to $\tau = \Delta t$, forcing large $K$ throughout the entire trajectory ($u_{\max} = \ln(\ln(1/\varepsilon)/\Delta t)$).
   - Error estimation either ran $O(dK)$–$O(dK^2)$ per step or duplicated the full state bank ($K + 8$ shadow modes $\implies 2K + 8$ total updates/step!).
2. **Why Pruning Was Irreversible:**
   - Dropping modes discarded orthogonal history in $\mathrm{span}\{\phi_k^-\}^\perp$ permanently. Storing no compact forcing archive meant reactivation had to extrapolate from lower-dimensional states.
3. **Why $\beta \to 1$ Stalled:**
   - Clamping $\lambda_{\min} \ge 10^{-15}$ omitted the IR integral $\int_0^{\lambda_{\min}} \frac{\lambda^{-\beta}}{\Gamma(1-\beta)} e^{-\lambda\tau} d\lambda = \frac{\lambda_{\min}^{1-\beta}}{\Gamma(2-\beta)} + O(\lambda_{\min}^{2-\beta} T)$ (`0.60%` at $\beta=0.85$, `3.32%` at $0.90$, `18.27%` at $0.95$).
4. **Why Learnable $\beta$ Stalled in Training:**
   - Discrete threshold crossings $\widehat{\epsilon}_M(t_n) = \epsilon_{\mathrm{tol}}$ jumped between schedules (`5` vs `3` expansions at $\beta \approx 0.55$), producing non-differentiable cliffs for Adam.
5. **Why Incommensurate Adjoint Had `18.13%` Error:**
   - `IncommensurateAdaMemAdjointFunction` still used 1-stage ETD-Euler and omitted $d\lambda_i/d\beta_i$.
6. **Why Backward Replay Used $O(NBd\bar{K})$ Memory:**
   - Forward ETD decay $E = e^{-\lambda \Delta t}$ cannot be stably inverted backward in time; full step replay stored all $N$ memory vectors simultaneously instead of using binomial (Revolve) checkpointing.

---

## 3. Candidate Phase XII Architectures

### 3.1 Candidate A — Nested Log-Laplace Trapezoidal Hierarchy (McLean-Style)
Start from the exact identity (for $0 < \beta < 1$, $\gamma = 1 - \beta$):
$$k_\beta(\tau) = \frac{\tau^{\beta - 1}}{\Gamma(\beta)} = \frac{1}{\Gamma(\beta)\Gamma(\gamma)} \int_{-\infty}^{\infty} e^{-\tau e^u + \gamma u}\,du.$$
Discretizing with uniform step $h_\ell = h_0 / 2^\ell$ on $[u_{\min}, u_{\max}]$ yields **strictly nested poles** $\Lambda_0 \subseteq \Lambda_1 \subseteq \cdots \subseteq \Lambda_L$:
- Existing states $m_k$ remain valid at the exact same pole $\lambda_k$ across level refinement (only quadrature weight scaling $w_k^{(\ell)} = \frac{1}{2} w_k^{(\ell-1)}$ changes for old indices!).
- Coarsening $\ell \to \ell - 1$ simply drops odd-indexed modes and doubles even-indexed weights — **$O(dK)$ with zero Gram solve and zero LU factorization**!
- **Crucial subtlety (honesty check):** Newly inserted midpoint poles $\lambda_{k+1/2}$ during refinement $\ell - 1 \to \ell$ do *not* automatically carry their accumulated integral $\int_0^t e^{-\lambda_{k+1/2}(t-s)} f(s)\,ds$. They must either be (a) reconstructed via interpolation/finite-horizon projection from neighboring existing poles, or (b) reconstructed from a compact history archive (Candidate C).

### 3.2 Candidate B — Hybrid Local-History + Distant Nested SOE Decomposition (Baffet–Hesthaven / Jiang Inspired)
Split the Caputo/RL integral cleanly at $\delta = L \Delta t$ ($L \in \{4, 8, 16\}$):
$$I^\beta f(t_n) = \underbrace{\frac{1}{\Gamma(\beta)} \int_{t_n - \delta}^{t_n} (t_n - s)^{\beta - 1} f(s)\,ds}_{\text{Exact local ring buffer ($L$ steps)}} + \underbrace{\frac{1}{\Gamma(\beta)} \int_0^{t_n - \delta} (t_n - s)^{\beta - 1} f(s)\,ds}_{\text{Compressed smooth distant SOE on } [\delta, T]}.$$
- Removes the weak singularity $t^{\beta - 1}$ from the SOE entirely (exact product-trapezoidal weights on the $L$-step ring buffer!).
- Reduces $\lambda_{\max}$ by a factor of $L$, cutting required exponential mode count $K$ AND stiffness.
- Adds a single exact $\lambda_0 = 0$ IR remainder mode $w_0 = \frac{\lambda_{\min}^{1-\beta}}{\Gamma(2-\beta)}$ (eliminating the high-$\beta$ clamp floor!).
- **Progressive horizon activation:** Slow poles $e^{-\lambda_k \tau}$ with $\lambda_k T$ significant only when $t_n$ grows can stay dormant early on (zero work when $t_n < \delta$, since $I^\beta_{\mathrm{history}} \equiv 0$ until $n > L$!).

### 3.3 Candidate C — Recoverable History Archive (Dyadic Block Moments)
Partition past time $[0, t_n - \delta]$ into $B = O(\log(t_n / \delta))$ dyadic blocks $I_b = [a_b, c_b]$ whose lengths grow geometrically ($|I_b| \propto 2^b \delta$). On each block store a low-degree polynomial forcing summary (e.g., 0th and 1st moments $M_b^{(0)} = \int_{I_b} f(s)\,ds$, $M_b^{(1)} = \int_{I_b} (s - \bar{s}_b) f(s)\,ds$, cost $O(d \log N)$ total memory and **$O(d)$ amortized update per step** via block merging!).
- Whenever a dormant or newly added pole $\lambda_j$ is activated at time $t_n$, its exact historical state can be **approximately reconstructed directly from the archived block moments** using closed-form exponential-moment integrals $\int_{a_b}^{c_b} e^{-\lambda_j(t_n - s)} p_b(s)\,ds$!
- **Trade-off to test honestly:** Compare reconstruction error, update cost, and memory vs. maintaining a small static McLean/Baffet-Hesthaven SOE bank!

### 3.4 Additional Architectural Pillars (XII-D through XII-J)
- **XII-D (Low-Cost Error Certification):** Compare (i) nested even-vs-full trapezoidal difference (reuses already-active modes with **zero extra shadow updates**!), (ii) rigorous kernel-residual $L_1$/$L_\infty$ forcing-norm upper bound $\int_0^{t-\delta} |\Delta k_\beta(\tau)| \|f(s)\|\,ds$, and (iii) hybrid periodic certification.
- **XII-E (Cost-Aware Controller):** Explicit break-even rule $H_{\mathrm{exp}}(C_{\mathrm{old}} - C_{\mathrm{new}}) > C_{\mathrm{trans}} + C_{\mathrm{est}}$, with **explicit fixed-memory fallback** when predicted net savings are non-positive.
- **XII-F (Robust Kernel $\beta \in [0.05, 0.99]$):** Analytical $\lambda_0 = 0$ IR tail + local-history UV singularity split + transformed log-Laplace bounds tested against exact Mittag-Leffler solutions.
- **XII-G (Schedule-Stable Training):** Compare Frozen-Schedule, Two-Timescale, Smooth Mode Gating, and Schedule-Aware Acceptance on Adam/SGD/L-BFGS and joint $\beta$ recovery.
- **XII-H (Exact Incommensurate Discrete Adjoint):** Full 2-stage coupled ETD-RK2 reverse-mode adjoint with per-coordinate $(\beta_i, \lambda_{i,k}, w_{i,k})$ and block transitions, validated vs. direct autograd and central FD on 2D, 3D, and 5D stiff coupled systems.
- **XII-I (Scalable Checkpointing):** Implement Revolve-style binomial checkpointing and adaptation-aligned checkpointing with configurable memory budget; measure true peak total memory (not just pre-backward tensors) and recomputed steps.
- **XII-J (Native Rust Optimization):** Profile verified bottlenecks (contiguous SoA layout, zero-alloc workspace, precomputed ETD & local product weights, batched trajectories via Rayon/SIMD where helpful) keeping scalar reference parity.

---

## 4. Explicit Research Novelty Statement (Hypotheses, Not Claims)

Established techniques we build directly upon:
- Log-Laplace trapezoidal exponential sums (Beylkin–Monzón 2010; McLean 2018)
- Local-history + compressed-distant convolution splitting (Baffet–Hesthaven 2017; Jiang et al. 2017)
- Dyadic temporal block compression (Schädle–López-Fernández–Lubich 2006)
- Binomial adjoint checkpointing (Griewank–Walther 2000)
- Discrete Lagrangian / reverse-mode AD through linear operators

Candidate Phase XII contributions to be tested strictly by evidence against acceptance gates G1–G8:
1. Whether a nested hierarchical SOE + local-history split with exact $\lambda_0 = 0$ IR remainder uniformly fixes $\beta \in [0.05, 0.99]$ at tiny $K$.
2. Whether dyadic block-moment archives enable genuinely recoverable memory pruning at lower cost than fixed high-capacity SOE.
3. Whether nested even-vs-full error estimates + cost-aware fallback achieve zero-overhead reliability and win over fixed SOE in clearly bounded operating regimes.
4. Exact discrete reverse-mode adjoints for coupled multi-order incommensurate ETD-RK2 Neural FDEs with binomial checkpointing.
5. Schedule-stable optimization strategies for joint neural-weight and fractional-order learning without threshold stalling.

---

## 5. Acceptance Gates Summary (G1–G8)

All subsequent milestones report explicit PASS / FAIL / MIXED status against G1 (math), G2 (numerical accuracy), G3 (gradient exactness), G4 (error-control reliability), G5 (accuracy-matched computational advantage or justified fixed fallback), G6 (true peak memory efficiency), G7 (training robustness), and G8 (reproducibility from raw JSON logs).
