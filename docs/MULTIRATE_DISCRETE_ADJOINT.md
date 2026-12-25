# Phase XIII-C: Exact Multirate Discrete Adjoint Derivation

## 1. Reverse-Mode Differentiation of Candidate B

For a fixed macro-step schedule $M$ and partition $(\mathcal{F}, \mathcal{S})$, the forward step maps $(z_n, m_n^{\mathcal{F}}, m_n^{\mathcal{S}}, F_{0,n}, F_{1,n}, F_{2,n}, A_{0..2,n})$ to step $n+1$ via:
1. Predictor state $z_p = z_0 + \Gamma(\beta)^{-1}(w_{\mathcal{F}}^T m_p^{\mathcal{F}} + s_p)$ using one-step forward Euler moments $(F_{0,p}, F_{1,p}, F_{2,p})$.
2. Exact piecewise-linear moment shift $F_{n+1} = T_h F_n + D_h (f_c, f_p)$ where $T_h$ is the upper-triangular shift matrix
   $$T_h = \begin{pmatrix} 1 & 0 & 0 \\ h & 1 & 0 \\ h^2 & 2h & 1 \end{pmatrix}.$$
3. On macro-step flush steps ($\mathrm{sub} = M$):
   - $\bar{A}_{0..2}$ flows into $\bar{m}^{\mathcal{S}} \mathrel{+}= \sum_{r=0}^2 \bar{A}_r \otimes (w_{\mathcal{S}} \odot \lambda_{\mathcal{S}}^r)$, then $\bar{A}_{0..2}$ resets to $0$.
   - $\bar{F}_0^{\mathrm{n}} = \sum_{k \in \mathcal{S}} \bar{m}_k^{\mathcal{S}}$, $\bar{F}_1^{\mathrm{n}} = -\sum_{k \in \mathcal{S}} \lambda_k \bar{m}_k^{\mathcal{S}}$, $\bar{F}_2^{\mathrm{n}} = \frac{1}{2}\sum_{k \in \mathcal{S}} \lambda_k^2 \bar{m}_k^{\mathcal{S}}$, and $\bar{m}^{\mathcal{S}} \leftarrow e^{-\lambda_{\mathcal{S}} H} \odot \bar{m}^{\mathcal{S}}$.
4. On non-flush steps:
   - $\bar{A}_r \mathrel{+}= \frac{(-\tau_n)^r}{r!} \bar{s}_n$ and $\bar{F}_r^{\mathrm{n}} = \bar{F}_r + \frac{(-1)^r}{r!} W_r \bar{s}_n$.
5. Backpropagate through $T_h^T$ and $D_h^T$ into $(\bar{f}_c, \bar{f}_p)$ and combine with the fast-bank ETD-RK2 VJP.

## 2. Independent Verification (`results/phase13c_multirate.json`)

Implemented in [core/soe/multirate_soe.py](file:///c:/Users/ASUS/OneDrive/Desktop/AdaMem-FDE/core/soe/multirate_soe.py) and tested against `float64` PyTorch autograd (`N=48, d=3, B=4, M=4, K_f=4, K_s=6`):
- **Relative gradient error (neural network parameters `θ`):** **`1.007e-16`**
- **Relative gradient error (initial condition `z₀`):** **`3.068e-17`**

Both are **six to eight orders of magnitude better** than Gate G3's `1e-8` target.
