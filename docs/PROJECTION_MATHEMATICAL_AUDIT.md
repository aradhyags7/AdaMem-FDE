# Phase XI-A — Rigorous Mathematical Audit of the Memory Projection Operator

## 1. Executive Summary & Core Audit Findings

A first-principles derivation and independent high-precision quadrature benchmark ([run_phase11a_projection_audit.py](file:///c:/Users/ASUS/OneDrive/Desktop/AdaMem-FDE/experiments/run_phase11a_projection_audit.py)) uncovered **three critical mathematical and numerical defects** in the original manuscript (`paper/main.tex` Theorem 3.1) and the legacy implementation (`core/soe/projection.py`, `rust/adamem-core/src/projection.rs`):

1. **Wrong Operator Direction in `paper/main.tex` (Theorem 3.1 & Appendix A)**:
   * The manuscript minimizes $\sum_{k=1}^{K^-} \| \phi_k^- - \sum_{j=1}^{K^+} R_{j,k} \phi_j^+ \|_{L_2}^2$ and derives $R_{\mathrm{paper}} = (G^+)^{-1} C \in \mathbb{R}^{K^+ \times K^-}$ using the **target** Gram matrix $G^+ \in \mathbb{R}^{K^+ \times K^+}$.
   * Expanding $\phi_k^- \approx \sum_j R_{j,k} \phi_j^+$ actually yields $m^- \approx R^T m^+$, **not** $m^+ = R m^-$. Applying $m^+ = (G^+)^{-1} C m^-$ directly produces catastrophic relative state errors of **$111\%$ to $1{,}087\%$** and fractional convolution errors up to **$3{,}824\%$**.
2. **Wrong Hilbert Space Support ($L_2([0, \infty))$ vs. $L_2([0, t_j])$) in Both Paper and Legacy Code**:
   * The legacy implementation correctly flips the projection direction to $R = H (G^- + \sigma I)^{-1}$ (projecting target functions $\phi_j^+$ onto the source span $\Phi^-$), **but** evaluates inner products on the unbounded half-line $L_2([0, \infty))$.
   * Because dyadic SOE quadrature produces ultra-slow poles down to $\lambda_{\min} \sim 1.4 \times 10^{-15}$, the unbounded Gram norm $\|\phi_1\|_{L_2([0,\infty))}^2 = (2\lambda_1)^{-1} \sim 4 \times 10^{14}$ dominates $\|\phi_K\|_{L_2([0,\infty))}^2 \sim 10^{-3}$, creating condition numbers $\kappa(G^-) \in [10^{15}, 2.3 \times 10^{18}]$ and matching tails on $\tau \in (t_j, \infty)$ where the historical forcing $h_{t_j}(\tau) = \mathbf{1}_{[0,t_j]}(\tau) f(t_j - \tau) \equiv 0$.
   * Furthermore, fixed Tikhonov shift $\sigma = 10^{-8} I$ is negligible relative to $\lambda_{\max}(G^-) \sim 10^{14}$ and inconsistent across modes. As a result, legacy $L_2([0,\infty))$ projection incurs **$24.7\%$ to $551.6\%$** state error on independent forcings ($126\%\text{--}128\%$ on repeated multiscale cycles).
3. **Correction Implemented ($L_2([0, t_j])$ Finite-Horizon Projection with Scale-Invariant Regularization)**:
   * Restricting the inner product to the exact physical support $[0, t_j]$ of the historical forcing yields $G^{(t_j)}_{k,l} = \frac{1 - e^{-(\lambda_k^- + \lambda_l^-) t_j}}{\lambda_k^- + \lambda_l^-}$ and $H^{(t_j)}_{j,k} = \frac{1 - e^{-(\lambda_j^+ + \lambda_k^-) t_j}}{\lambda_j^+ + \lambda_k^-}$ with scale-invariant Tikhonov shift $\sigma = \sigma_{\mathrm{rel}} \max_k G^{(t_j)}_{k,k}$ ($\sigma_{\mathrm{rel}} = 10^{-10}$).
   * This reduces mean state transfer error by **$27\times$ to $332\times$** across expansion, pruning, and shifted-pole transitions (`0.015%–2.98%`), keeps $\kappa(G_{\mathrm{reg}}) \le 6.5 \times 10^{11}$, and bounds spectral amplification $\|R\|_2$.

---

## 2. First-Principles Mathematical Derivation

### 2.1 Distinguishing Measurements, Coefficients, Forcing, and Convolution
At transition time $t > 0$, define the truncated historical forcing function supported on $[0, t]$:
$$h_t(\tau) \coloneqq \begin{cases} f_\theta(z(t - \tau), t - \tau), & \tau \in [0, t], \\ 0, & \tau > t. \end{cases}$$
Clearly $h_t \in \mathcal{H}_t \coloneqq L_2([0, t])$ whenever $f_\theta$ is bounded/square-integrable on $[0, t]$. Given exponential basis functions $\phi_k^-(\tau) = e^{-\lambda_k^- \tau}$ ($\lambda_k^- > 0$) restricted to $\mathcal{H}_t$, the five mathematical objects are strictly distinct:

1. **Inner-product measurements (stored auxiliary memory states)**:
   $$m_k^-(t) = \int_0^t e^{-\lambda_k^- \tau} f_\theta(z(t - \tau), t - \tau)\,d\tau = \langle \phi_k^-, h_t \rangle_{\mathcal{H}_t}, \quad k = 1, \dots, K^-.$$
   Vector $\bm{m}^-(t) \in \mathbb{R}^{K^-}$ is **not** a vector of basis coefficients; it is the vector of dual moment measurements.
2. **Exponential basis coefficients $\bm{c}^- \in \mathbb{R}^{K^-}$**:
   Let $\hat{h}_t^- = \sum_{l=1}^{K^-} c_l^- \phi_l^- \in V^- = \operatorname{span}(\Phi^-)$ be the orthogonal $L_2([0,t])$-projection $P_{V^-} h_t$. Normal equations $\langle \phi_k^-, \hat{h}_t^- \rangle_{\mathcal{H}_t} = m_k^-(t)$ give:
   $$G^{-(t)} \bm{c}^- = \bm{m}^-(t) \implies \bm{c}^- = \left(G^{-(t)}\right)^{-1} \bm{m}^-(t), \quad G^{-(t)}_{k, l} = \langle \phi_k^-, \phi_l^- \rangle_{\mathcal{H}_t} = \frac{1 - e^{-(\lambda_k^- + \lambda_l^-)t}}{\lambda_k^- + \lambda_l^-}.$$
3. **Minimum-norm historical forcing reconstruction**:
   $$\hat{h}_t^-(\tau) = \sum_{l=1}^{K^-} c_l^- \phi_l^-(\tau) = \Phi^-(\tau)^T \left(G^{-(t)}\right)^{-1} \bm{m}^-(t), \quad \tau \in [0, t].$$
   By Pythagorean orthogonality in $\mathcal{H}_t$, $\|h_t - \hat{h}_t^-\|_{\mathcal{H}_t} = \| (I - P_{V^-}) h_t \|_{\mathcal{H}_t}$.
4. **Target auxiliary memory state estimation ($\hat{\bm{m}}^+$)**:
   Evaluating target measurements against the reconstructed forcing $\hat{h}_t^-$ yields:
   $$\hat{m}_j^+(t) \coloneqq \langle \phi_j^+, \hat{h}_t^- \rangle_{\mathcal{H}_t} = \sum_{l=1}^{K^-} \underbrace{\langle \phi_j^+, \phi_l^- \rangle_{\mathcal{H}_t}}_{H^{(t)}_{j, l}} c_l^- = \left( H^{(t)} \left(G^{-(t)}\right)^{-1} \bm{m}^-(t) \right)_j.$$
   *Equivalent dual formulation*: Choosing row $\bm{r}_j \in \mathbb{R}^{K^-}$ to minimize $\left\| \phi_j^+ - \sum_{k=1}^{K^-} R_{j, k} \phi_k^- \right\|_{\mathcal{H}_t}^2$ yields the identical normal equation $\bm{r}_j = \left(G^{-(t)}\right)^{-1} \bm{h}_j$, i.e., $R_{\mathrm{exact}}^{(t)} = H^{(t)} \left(G^{-(t)}\right)^{-1}$.
5. **Fractional convolution reconstruction**:
   $$M^+(t) = \frac{1}{\Gamma(\beta)} \sum_{j=1}^{K^+} w_j^+ \hat{m}_j^+(t) = \frac{1}{\Gamma(\beta)} \langle K_{\mathrm{SOE}}^+, \hat{h}_t^- \rangle_{\mathcal{H}_t},$$
   where $K_{\mathrm{SOE}}^+(\tau) = \sum_{j=1}^{K^+} w_j^+ e^{-\lambda_j^+ \tau}$.

---

## 3. Existence, Uniqueness, Conditioning, Error Bounds & Irreversibility

### 3.1 Existence, Uniqueness & Conditioning
* **Exact Invertibility**: Because distinct exponentials $\{e^{-\lambda_k^- \tau}\}_{k=1}^{K^-}$ ($\lambda_k^- > 0$) are linearly independent on any non-degenerate interval $[0, t]$ with $t > 0$, $\bm{v}^T G^{-(t)} \bm{v} = \int_0^t \left(\sum_k v_k e^{-\lambda_k^- \tau}\right)^2 d\tau > 0$ for all $\bm{v} \neq \mathbf{0}$. Thus $G^{-(t)}$ is strictly symmetric positive-definite (SPD) and uniquely invertible.
* **Severe Conditioning Near $t \to 0^+$ and Large $K$**: On $[0, t]$, $e^{-\lambda_k \tau}$ behaves like a truncated Müntz/Vandermonde exponential system. Thus $\kappa(G^{-(t)})$ grows rapidly with $K^-$ ($\kappa \approx 2 \times 10^{16}$–$5 \times 10^{19}$ at $K=16, 32$). Without regularization, $\|R_{\mathrm{exact}}^{(t)}\|_2$ reaches $10^5\text{--}10^8$, dangerously amplifying solver discretization errors.

### 3.2 Regularized Formulation (Explicitly Distinguishing Its Exact Objective)
To control spectral amplification $\|R\|_2$, both implementations solve the Tikhonov-regularized normal system:
$$R_\sigma^{(t)} = H^{(t)} \left( G^{-(t)} + \sigma I \right)^{-1}, \qquad \sigma = \sigma_{\mathrm{rel}} \max_{1 \le k \le K^-} G^{-(t)}_{k, k}.$$
**Crucial Honesty Note**: $R_\sigma^{(t)}$ does **not** minimize the unregularized projection residual $\sum_j \|\phi_j^+ - \sum_k R_{j,k} \phi_k^-\|_{\mathcal{H}_t}^2$. Instead, it is the unique minimizer of the **Tikhonov-regularized variational problem**:
$$\min_{R \in \mathbb{R}^{K^+ \times K^-}} \sum_{j=1}^{K^+} \left( \left\| \phi_j^+ - \sum_{k=1}^{K^-} R_{j, k} \phi_k^- \right\|_{\mathcal{H}_t}^2 + \sigma \|\bm{r}_j\|_2^2 \right),$$
or equivalently, in the primal history space, it evaluates $\langle \phi_j^+, \hat{h}_{t, \sigma}^- \rangle$ where $\hat{h}_{t, \sigma}^- = \sum_l c_{l, \sigma}^- \phi_l^-$ solves the penalized least-squares fit $\min_{\bm{c}} \|\Phi^-{}^T \bm{c}\|_{\mathcal{H}_t}^2$ subject to smoothed moment matching $\sigma \|\bm{c}\|_2^2$. At $\sigma_{\mathrm{rel}} = 10^{-10}$, $\|R\|_2$ drops by $10^2\times$–$10^5\times$ (e.g. $1.03 \times 10^8 \to 1.02 \times 10^3$ on $16 \to 32$, and $1.65 \times 10^6 \to 2.45$ on $32 \to 16$).

### 3.3 Exact Error Bounds
1. **Per-mode state residual bound**: Letting $e_j^+(\tau) \coloneqq \phi_j^+(\tau) - \sum_{k=1}^{K^-} R_{j, k} \phi_k^-(\tau)$:
   $$|m_j^+(t) - \hat{m}_j^+(t)| = |\langle e_j^+, h_t \rangle_{\mathcal{H}_t}| \le \|e_j^+\|_{\mathcal{H}_t} \, \|h_t\|_{\mathcal{H}_t}.$$
   For the unregularized projection $R_{\mathrm{exact}}^{(t)}$, $e_j^+ \perp V^-$, tightening the bound to:
   $$|m_j^+(t) - \hat{m}_j^+(t)| \le \|e_j^+\|_{\mathcal{H}_t} \, \| (I - P_{V^-}) h_t \|_{L_2([0, t])}.$$
2. **Fractional convolution residual bound**:
   $$|M^+(t) - \widehat{M}^+(t)| = \frac{1}{\Gamma(\beta)} \left| \left\langle K_{\mathrm{SOE}}^+ - R^T \bm{w}^+ \cdot \Phi^-, \; h_t \right\rangle_{\mathcal{H}_t} \right| \le \frac{1}{\Gamma(\beta)} \| K_{\mathrm{SOE}}^+ - \widehat{K}^+ \|_{\mathcal{H}_t} \, \|h_t\|_{\mathcal{H}_t}.$$
3. **Jump Continuity Is NOT Preserved (And Should Not Be Forced)**:
   At transition $t_j$, $\widehat{M}^+(t_j) - M^-(t_j) = \frac{1}{\Gamma(\beta)} (R^T \bm{w}^+ - \bm{w}^-)^T \bm{m}^-(t_j) \neq 0$. Thus $z(t_j)$ undergoes a small jump discontinuity reflecting the change in SOE quadrature accuracy ($K^- \to K^+$). Crucially, on expansion ($8 \to 16$ for `multiscale_osc`), $M^-(t_j) = -0.38831$ was severely biased compared to $M_{16}^{\mathrm{exact}} = -0.01323$; projecting via $R^{(t)}$ jumped to $\widehat{M}^+ = -0.02389$, eliminating $97\%$ of the $K=8$ quadrature bias rather than preserving an inaccurate trajectory!
4. **Irreversibility of Expansion After Pruning**:
   Because $\operatorname{rank}(R_{K_{\mathrm{low}} \to K_{\mathrm{high}}}) \le K_{\mathrm{low}}$, any component of $h_t$ orthogonal to $V^{(K_{\mathrm{low}})}$ discarded during pruning ($32 \to 8$) **cannot** be reconstructed by subsequent expansion ($8 \to 32$). Measured on a localized Gaussian pulse at $t=4.0$, $32 \to 8 \to 32$ incurs an irreversible relative state loss of **$8.79 \times 10^{-3}$** ($0.88\%$, and up to $37.3\%$ under unbounded SVD pseudoinverse).

---

## 4. Independent Quadrature Benchmark Results (`t = 4.0`, `beta = 0.75`, 8 Forcings)

From [phase11a_projection_audit.json](file:///c:/Users/ASUS/OneDrive/Desktop/AdaMem-FDE/results/phase11a_projection_audit.json) and [phase11a_projection_audit.png](file:///c:/Users/ASUS/OneDrive/Desktop/AdaMem-FDE/paper/figures/phase11a_projection_audit.png):

| Transition | `paper_unreg` $(G^+)^{-1}C$ Mean State Err | Legacy $L_2[0,\infty)$ $H(G^-+10^{-8}I)^{-1}$ Mean State Err | Derived $L_2[0,t_j]$ ($\sigma_{\mathrm{rel}}=10^{-10}$) Mean State Err | Derived $L_2[0,t_j]$ Mean Conv Err | $\kappa(G^-_{L_2[0,\infty)})$ $\to$ $\kappa_{\mathrm{reg}, L_2[0,t_j]}$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `4 -> 8` | $111.3\%$ | $79.98\%$ | **$2.98\%$** | $8.69\%$ | $2.30 \times 10^{15} \to 3.00 \times 10^{10}$ |
| `8 -> 16` | $122.6\%$ | $137.3\%$ | **$0.41\%$** | $11.43\%$ | $4.06 \times 10^{16} \to 7.28 \times 10^{10}$ |
| `16 -> 32` | $153.8\%$ | $55.54\%$ | **$1.07\%$** | $2.22\%$ | $2.29 \times 10^{17} \to 2.33 \times 10^{11}$ |
| `32 -> 16` | $370.9\%$ | $2.94\%$ | **$0.015\%$** | $0.015\%$ | $2.33 \times 10^{18} \to 6.54 \times 10^{11}$ |
| `16 -> 8` | $266.6\%$ | $24.72\%$ | **$0.081\%$** | $0.316\%$ | $2.29 \times 10^{17} \to 2.33 \times 10^{11}$ |
| `8 -> 4` | $1{,}087\%$ | $551.6\%$ | **$2.43\%$** | $7.59\%$ | $4.06 \times 10^{16} \to 7.28 \times 10^{10}$ |
| `12 -> 12` (shift) | $150.5\%$ | $137.1\%$ | **$0.166\%$** | $0.720\%$ | $1.82 \times 10^{13} \to 1.00 \times 10^{11}$ |

**Repeated Cycle (`8 -> 16 -> 32 -> 16 -> 8 -> 16 -> 32`, `multiscale_osc`)**:
* Legacy $L_2[0,\infty)$ errors: `[1.26, 1.28, 1.26, 0.095, 1.25, 1.27]` ($>125\%$ on every expansion).
* Corrected $L_2[0,t_j]$ ($\sigma_{\mathrm{rel}}=10^{-10}$) errors: **`[2.93e-3, 1.84e-2, 2.93e-3, 5.60e-5, 2.99e-3, 1.84e-2]`** ($0.0056\%$–$1.84\%$).

---

## 5. Codebase Updates & Validation

Both Python and Rust implementations were updated to support finite-horizon $L_2([0, t_j])$ projection (`horizon` parameter + relative Tikhonov shift $\sigma_{\mathrm{rel}} \max_k G_{k,k}$) while keeping optional `horizon=None` backward compatibility:
* Rust core: [projection.rs](file:///c:/Users/ASUS/OneDrive/Desktop/AdaMem-FDE/rust/adamem-core/src/projection.rs), [controller.rs](file:///c:/Users/ASUS/OneDrive/Desktop/AdaMem-FDE/rust/adamem-core/src/controller.rs), [lib.rs](file:///c:/Users/ASUS/OneDrive/Desktop/AdaMem-FDE/rust/adamem-py/src/lib.rs).
* Python core: [projection.py](file:///c:/Users/ASUS/OneDrive/Desktop/AdaMem-FDE/core/soe/projection.py), [embedded_controller.py](file:///c:/Users/ASUS/OneDrive/Desktop/AdaMem-FDE/core/controllers/embedded_controller.py).
* New regression tests in `tests/test_projection.py` and `rust/adamem-core/src/projection.rs` verify constant/exponential forcing exactness, finite-horizon adjoint duality, Python–Rust parity, and prune-then-expand irreversibility.
