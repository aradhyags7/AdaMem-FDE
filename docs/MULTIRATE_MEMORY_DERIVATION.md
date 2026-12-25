# Phase XIII-C: Asynchronous Multirate Fractional Memory Derivation

## 1. Motivation & Causality Requirement

Every distant auxiliary mode satisfies $\dot{m}_k(t) = -\lambda_k m_k(t) + f_\theta(z(t), t)$ with timescale $\tau_k = \lambda_k^{-1}$. Naive mode skipping (Candidate A: holding $m_k$ constant over a macro-step $H = M h$) fails because slow decay does not eliminate forcing accumulation $\int_0^H f(s)\,ds$.

## 2. Candidate B: Aggregated-Forcing Exponential Propagation

Partition poles into:
- **Fast bank** $\mathcal{F}$: $\lambda_k H > \theta_{\mathrm{split}}$, updated every microstep $h$ via ETD-RK2.
- **Slow bank** $\mathcal{S}$: $\lambda_k H \le \theta_{\mathrm{split}}$, updated **once per macro-step** $H = M h$.

By exact variation of constants and 2nd-order Taylor expansion of $e^{-\lambda_k (H - s)}$ around $0$:
$$m_k(t_n + H) = e^{-\lambda_k H} m_k(t_n) + F_0(H) - \lambda_k F_1(H) + \tfrac{1}{2}\lambda_k^2 F_2(H) + \mathcal{O}\bigl((\lambda_k H)^3\bigr),$$
where the three $\mathcal{O}(d)$ scalar forcing moments (independent of $K_s$!) obey exact piecewise-linear recurrences over each microstep $[0, h]$:
$$\begin{aligned}
F_0(\tau+h) &= F_0(\tau) + \tfrac{h}{2}(f_a + f_b), \\
F_1(\tau+h) &= F_1(\tau) + h F_0(\tau) + \tfrac{h^2}{6}(2 f_a + f_b), \\
F_2(\tau+h) &= F_2(\tau) + 2h F_1(\tau) + h^2 F_0(\tau) + \tfrac{h^3}{12}(3 f_a + f_b).
\end{aligned}$$

### Causal $\mathcal{O}(d)$ Intermediate Reconstruction

At every intermediate microstep $\tau = r h < H$, we reconstruct the **entire** slow-mode sum (plus the exact $\lambda_0 = 0$ IR remainder mode $m_0$) in **$\mathcal{O}(d)$ flops — zero $K_s$ loop**:
$$\sum_{k \in \mathcal{S}} w_k m_k(t_n + \tau) \approx \Bigl(A_0 - \tau A_1 + \tfrac{\tau^2}{2} A_2 - \tfrac{\tau^3}{6} A_3\Bigr) + w_0^{\mathrm{IR}} m_0 + \Bigl(W_0 F_0(\tau) - W_1 F_1(\tau) + \tfrac{1}{2} W_2 F_2(\tau)\Bigr),$$
where $A_r = \sum_{k \in \mathcal{S}} w_k \lambda_k^r m_k(t_n)$ (computed once per macro-step) and $W_r = \sum_{k \in \mathcal{S}} w_k \lambda_k^r$ (precomputed once).

## 3. Verified Python Results (`results/phase13c_multirate.json`)

Mittag-Leffler ($\beta = 0.75, T = 20.0, N = 2{,}000, \mathrm{tol} = 10^{-8}, K = 33$): Single-rate error `3.237e-05` (`65,736` mode updates).

| Macro-Step $M$ | $K_{\mathrm{fast}} / K_{\mathrm{slow}}$ | Mode Updates vs Single-Rate | Cand-A (`grouped_hold`) Err | Cand-B (`aggregated_forcing`) Err | Err Ratio vs Single-Rate |
|---:|---:|---:|---:|---:|---:|
| 2 | 5 / 28 | `57.6%` | `7.10e-03` | `3.25e-05` | `1.005×` |
| 4 | 6 / 27 | `38.6%` | `1.97e-02` | `3.24e-05` | `1.002×` |
| 8 | 6 / 27 | `28.4%` | `4.92e-02` | `3.28e-05` | `1.014×` |
| 16 | 7 / 26 | **`26.1%`** | `9.23e-02` | **`3.25e-05`** | **`1.004×`** |
| 32 | 8 / 25 | **`26.6%`** | `1.30e-01` | **`3.24e-05`** | **`1.000×`** |

Candidate B eliminates **73.4%–73.9%** of all exponential mode updates with **zero accuracy degradation (`1.000×–1.014×`)**.
