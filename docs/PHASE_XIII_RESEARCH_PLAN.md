# Phase XIII Research Plan: Globally Error-Controlled Multirate Adaptive Fractional Computing

**Baseline:** `phase12-baseline` (`dec0669`) | **Branch:** `phase13-multirate` | **Precision:** `float64` (CPU, PyTorch 2.14, Rust `rustc 1.101.0`, Windows 11).

---

## 1. Baseline Reproduction Summary

- **Rust core tests:** `14/14` passing (`0.02 s`).
- **Python test suite:** `77/77` passing (reproduced at Phase XII commit `dec0669`).
- **Key Phase XII metrics (reference):**
  - Mittag-Leffler (`β=0.99`, `N=250`, Rust `Hybrid+IR K=17`): `1.215e-05` (`35,092×` vs GL-4 `K=32`, `20,659×` vs McLean Pure).
  - Duffing (`N=10⁶`, Rust `Hybrid+IR K=17`): `384.47 ms` (`2.60M steps/s`), `1,160 B` solver working memory (`15.26 MB` trajectory).
  - `DyadicMomentArchive` (`N=10⁴, d=2`): `5` blocks (`400 B`, `400.0×` compression), exact adjoint duality `1.533e-15`.
  - Incommensurate discrete ETD-RK2 adjoint: `≤ 1.116e-13` vs autograd (2D/3D/5D).
  - `Revolve` checkpointing (`N=500, C=4`): `42.5 KB` peak buffer (`50.0×` smaller than `2,125.0 KB` full replay).
  - `smooth_gated` learnable `β`: `0` flips, `β_abs_err = 0.0192`, `4.79 s`.
- **Remaining manuscript/code discrepancies identified:**
  1. `Hybrid+IR` uses uniform grids on `β=0.05` (`err = 6.55`), requiring singularity-aware startup / graded integration.
  2. Error certificate `eps_abs_ker * S_n` bounds only local memory approximation error, not global trajectory error via fractional Grönwall stability.
  3. All `K` active modes are updated on every time step regardless of characteristic timescale `tau_k = 1 / lambda_k`.
  4. Native Rust `solve_batch_hybrid` copies trajectories via `PyArray2::from_vec2`, saturating memory bandwidth and PyO3 overhead (`1.15×` max at 2 threads).
  5. Online dynamic basis resizing (`PhaseXI_Adapt_Ind_S16`) remains slower than fixed `Hybrid+IR`.

---

## 2. Prior-Art Comparison Matrix (Literature Verified)

| Method / Paper | Problem Class | Representation | Complexity (Time / Working Mem) | Error Guarantee | Dynamic / Multirate | Adjoint / Grad | Gap Relative to Phase XIII |
|---|---|---|---|---|---|---|---|
| **Diethelm et al. (2002)** ABM | Caputo FDE | Full history predictor-corrector | $O(N^2)$ / $O(Nd)$ | $O(h^{\min(2,1+\beta)})$ | No | Direct only | Prohibitive for $N \ge 10^4$ |
| **Schädle–López-Fernández–Lubich (2006)** Fast Oblivious CQ | Volterra / parabolic conv. | Complex contour quadrature | $O(N \log N)$ / $O(d \log N)$ | Rigorous contour bound | Hierarchical blocks | Not neural-ready | Complex arithmetic; fixed kernel |
| **Banjai–López-Fernández (2019)** Fractional Fast Oblivious CQ | Fractional integrals & FDEs | RK-CQ + contour nodes | $O(N \log N)$ / $O(d \log N)$ | High-order rigorous | Oblivious blocks | No | Non-trivial PyTorch differentiation |
| **Jiang–Zhang–Zhang–Zhang (2017)** Fast L1 (FL1) | Caputo diffusion PDEs | Local step + SOE on $[\Delta t, T]$ | $O(N K)$ / $O(d K)$ | Uniform kernel $\varepsilon$ | Fixed $K$ | No | Single-rate; no IR mode for $\beta\to 1$ |
| **McLean (2018)** Log-Laplace Trap. | Weakly singular integral | Uniform log-Laplace SOE | $O(N K)$ / $O(d K)$ | Spectral in $h$ | Fixed $K$ | No | No local split; slow modes updated every step |
| **Baffet–Hesthaven (2017)** Kernel Compression | Caputo FDEs | Compressed history + local quadrature | $O(N K)$ / $O(d K)$ | Kernel bound $\varepsilon$ | Static split | No | No global Grönwall certificate or multirate |
| **Stynes–O'Riordan–Gracia (2017)** Graded L1 | Subdiffusion PDEs | Power-graded mesh $t_n = T(n/N)^r$ | $O(N^2)$ / $O(Nd)$ | $O(N^{-\min(2-\beta, r\beta)})$ | Graded mesh | No | Quadratic without fast memory |
| **Liao–Li–Zhang (2018/2019)** Nonuniform Grönwall | Variable-step L1 | Discrete fractional Grönwall | Analysis framework | Sharp $L^2/L^\infty$ bound | Nonuniform $h_n$ | No | Not coupled to SOE/multirate budget |
| **Luan–Chinomona–Reynolds (2022)** MERB | Stiff multi-scale ODEs | Multirate exponential Rosenbrock | $O(N_{\mathrm{slow}} + N_{\mathrm{fast}})$ | High-order local | Multirate subcycling | No | Integer-order ODEs only; no memory kernel |
| **Estep–Ginting–Tavener** A Posteriori Multirate | Multi-scale PDEs/ODEs | Dual-weighted residual | Adaptive | A posteriori global | Multirate | Adjoint used | Integer-order; not fractional SOE |
| **Phase XII AdaMem-FDE** (`dec0669`) | Neural & classical FDEs | Hybrid local ring + nested SOE + IR + Archive | $O(N(K+L))$ / $O(d(K+L))$ | Local $L_1$ certificate only | Cost-aware fallback | Exact discrete + Revolve | Single-rate modes; uniform $\beta=0.05$ fails |

**Novelty boundary:** We do **not** claim novelty for fractional Grönwall inequalities (Liao–Li–Zhang), Fast L1 (Jiang et al.), log-Laplace SOE (McLean), or multirate exponential integrators (Luan et al.). Phase XIII investigates whether combining **(1) fractional Grönwall global residual budgeting**, **(2) timescale-grouped aggregated-forcing multirate SOE updates with exact reverse-mode adjoint**, **(3) singularity-graded startup transitioning into adaptive stepping**, and **(4) zero-copy native batched Rust execution** yields a provably sound and empirically faster solver in characterized operating regimes.

---

## 3. Multirate Memory Feasibility Analysis

Each distant mode satisfies $\dot{m}_k(t) = -\lambda_k m_k(t) + f(t)$ with timescale $\tau_k = \lambda_k^{-1}$. Naive mode-skipping fails because **slow decay does not remove forcing accumulation**: omitting $f(s)$ over $[t_n, t_{n+M}]$ creates $O(M h \|f\|)$ bias.

However, by exact variation of constants over macro-step $H = M h$:
$$m_k(t_{n+M}) = e^{-\lambda_k H} m_k(t_n) + \int_0^H e^{-\lambda_k(H-s)} f(t_n + s)\,ds.$$
If we accumulate two $O(d)$ forcing moments on every microstep (independent of $K$!):
$$F_0 = \sum_{r=0}^{M-1} \frac{h}{2}(f_{n+r} + f_{n+r+1}), \qquad F_1 = \sum_{r=0}^{M-1} \frac{h}{2}\bigl((s_r - \bar{s}) f_{n+r} + (s_{r+1} - \bar{s}) f_{n+r+1}\bigr),$$
then for any slow mode with $\lambda_k H \ll 1$, **we update $m_k$ only once every $M$ microsteps** while reconstructing the intermediate slow-tier contribution in $O(d)$ time using the running scalar accumulator $S_{\mathrm{slow}}(t) = w_{\mathrm{slow}}^T m_{\mathrm{slow}}(t_n) + c_{\mathrm{slow}} F_0(t)$ (where $c_{\mathrm{slow}} = \Gamma(\beta)^{-1} \sum_{k \in \mathrm{slow}} w_k$!).
- **Single-rate work per step:** $O(d \cdot (K_{\mathrm{fast}} + K_{\mathrm{slow}}))$.
- **Aggregated-forcing multirate work per step (amortized):** $O\bigl(d \cdot (K_{\mathrm{fast}} + K_{\mathrm{slow}}/M + c_{\mathrm{overhead}})\bigr)$.
- **Critical honesty test:** Because modern Rust executes a fused mode update in ~3 FMAs, multirate yields genuine wall-clock speedup only when $K_{\mathrm{slow}}$ is large (tight tolerance $\varepsilon \le 10^{-6}$, long horizon $T \ge 10^2$, or high dimension $d$) and reconstruction overhead stays strictly below $K_{\mathrm{slow}}(1 - 1/M)$ FMAs. We will measure actual wall-clock runtime — never merely FLOP/update counts!

---

## 4. Execution Roadmap & Pre-Registered Acceptance Gates (G1–G10)

| Milestone | Scope | Key Deliverable |
|---|---|---|
| **XIII-A** | Baseline tag, branch, prior-art matrix | `docs/PHASE_XIII_RESEARCH_PLAN.md` |
| **XIII-B** | Fractional Grönwall global error certificate + budget allocator | `docs/GLOBAL_ERROR_CERTIFICATION.md`, `core/controllers/global_cert.py` |
| **XIII-C** | 3 multirate candidates (A: grouped, B: aggregated-forcing, C: hierarchical) + exact multirate discrete adjoint | `docs/MULTIRATE_MEMORY_DERIVATION.md`, `docs/MULTIRATE_DISCRETE_ADJOINT.md`, Rust impl |
| **XIII-D** | Joint temporal + memory adaptation with transactional step rollback + mandatory 6-way ablation | `docs/JOINT_TEMPORAL_MEMORY_ADAPTATION.md` |
| **XIII-E** | Extreme-order startup/graded-to-adaptive solver across $\beta \in [0.01, 0.999]$ | `docs/EXTREME_ORDER_NUMERICS.md` |
| **XIII-F** | High-dimensional ($d=2\text{--}256$) & heterogeneous $\vec{\beta}$ scaling + shared-pole error audit | `docs/HIGH_DIMENSIONAL_FRACTIONAL_SYSTEMS.md` |
| **XIII-G** | Native Rust profiling, GIL release, zero-copy pre-allocated batch API, SoA/SIMD check, neural separation | `docs/NATIVE_PERFORMANCE_ANALYSIS.md` |
| **XIII-H** | Independent references + strong external baselines (Jiang FL1, McLean, Diethelm ABM) + real-world relaxation dataset (public battery/viscoelastic check) | `docs/EXTERNAL_BASELINE_AND_REALWORLD_VALIDATION.md` |
| **XIII-I/J** | Held-out comprehensive benchmark suite + honest G1–G10 gate verdicts | `docs/PHASE_XIII_BENCHMARK_REPORT.md` |
| **XIII-K/L** | Unified API / automatic solver selector + manuscript rewrite + verified PDF + test suites + push | `docs/PHASE_XIII_FINAL_REPORT.md`, `paper/main.pdf` |

**Pre-registered hard gates (never weakened):** `G1` math, `G2` extreme-order $\beta \le 0.10$, `G3` grad `< 1e-8` vs `float64` autograd, `G4` global Grönwall certificate, `G5` `≥ 1.25×` median speedup of an adaptive method vs strongest accuracy-matched Phase XII fixed `Hybrid+IR` on held-out configs (all overhead included), `G6` actual peak/working memory, `G7` high-dim scaling, `G8` external competitiveness, `G9` reproducibility from raw JSONs, `G10` non-clairvoyant fallback.
