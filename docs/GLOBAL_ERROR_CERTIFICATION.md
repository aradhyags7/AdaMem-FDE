# Phase XIII-B: Global Trajectory Error Certification

## 1. Error Decomposition & Fractional Grönwall Analysis

From the Caputo Volterra equation
$$z(t) = z_0 + \frac{1}{\Gamma(\beta)} \int_0^t (t-s)^{\beta-1} f_\theta(z(s), s)\,ds,$$
under Lipschitz continuity $\|f_\theta(z, t) - f_\theta(\tilde{z}, t)\| \le L\|z - \tilde{z}\|$, the trajectory error satisfies
$$\|e(t)\| \le r(t) + \frac{L}{\Gamma(\beta)} \int_0^t (t-s)^{\beta-1} \|e(s)\|\,ds,$$
where the accumulated residual $r(t)$ is upper-bounded (via triangle inequality, without assuming independence) by six channels:
$$r(t) = r_{\mathrm{kernel}}(t) + r_{\mathrm{temporal}}(t) + r_{\mathrm{archive}}(t) + r_{\mathrm{transition}}(t) + r_{\mathrm{multirate}}(t) + r_{\mathrm{roundoff}}(t).$$

Two envelopes are implemented in [core/controllers/global_cert.py](file:///c:/Users/ASUS/OneDrive/Desktop/AdaMem-FDE/core/controllers/global_cert.py):
1. **Continuous Henry–Ye–Gao–Ding bound:** $\|e(t)\| \le r_{\mathrm{env}}(t) E_\beta(L t^\beta)$ (with log-space overflow guard).
2. **Discrete nonuniform Volterra Grönwall recursion** (inspired by Liao–Li–Zhang 2018/2019): exact interval integrals $w_{n,j} = (t_n - t_j)^\beta - (t_n - t_{j+1})^\beta$ with implicit last-step diagonal contraction $(1 - \frac{L}{\Gamma(\beta+1)} h_n^\beta)^{-1}$.

## 2. Verified Numerical Results (`results/phase13b_global_cert.json`)

| System ($\beta, T, L$) | True Max Err | Local $L_1$ Ker Only | Discrete Grönwall (Cov / $\eta$) | Continuous ML Grönwall (Cov / $\eta$) | Tightness Gain |
|---|---:|---:|---:|---:|---:|
| Mittag-Leffler (`0.50, 3.0, 1.0`) | `3.15e-04` | `5.39e-03` (`100%`) | `8.77e-02` (`100%`, `278.2×`) | `2.15e-01` (`100%`, `683.6×`) | **`2.46×`** |
| Mittag-Leffler (`0.75, 3.0, 1.0`) | `1.50e-04` | `1.31e-03` (`100%`) | `1.63e-02` (`100%`, `108.6×`) | `3.51e-02` (`100%`, `233.5×`) | **`2.15×`** |
| Mittag-Leffler (`0.95, 3.0, 1.0`) | `8.18e-05` | `3.00e-04` (`100%`) | `3.34e-03` (`100%`, `40.9×`) | `6.37e-03` (`100%`, `77.9×`) | **`1.91×`** |
| Duffing (`0.80, 4.0, 2.94`) | `2.06e-04` | — | `3.86e+02` (`99.8%`) | `2.15e+03` | **`5.57×`** |
| Lorenz (`0.99, 50.0, 35.0`) | chaotic | — | `stable=False` (`E_β=∞`) | Certified window (`amp ≤ 10⁴`): **`T_cert = 0.2483 s`** | Honest limit |

- **Budget Allocator test** (`tol = 1e-3`, ML `T = 3.0`, $\beta = 0.75$): `res_tot = 3.75e-05`, accurately diagnoses `'temporal'` (`38.1×` over share) when kernel/archive/multirate are tight.

## 3. Scientific Assessment & Limitations

- Positive-$L$ fractional Grönwall guarantees are **rigorous only under known Lipschitz bounds** and **neglect physical dissipation**, producing large effectivity factors on non-contractive nonlinear oscillators (`Duffing`: `E_β(LT^β) = 6.29e+06`) and breaking down rapidly on chaotic attractors (`Lorenz`: `T_cert = 0.2483 s`).
- The discrete Volterra recursion is consistently `1.9×–5.6×` tighter than the continuous Mittag-Leffler envelope and handles arbitrary graded/adaptive grids.
- For the `0.2%` uncovered Duffing startup point, the residual relied on a Richardson temporal proxy rather than a rigorous a posteriori local truncation bound; we distinguish rigorous kernel bounds from estimated temporal proxies explicitly.
