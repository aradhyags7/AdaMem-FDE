"""
Phase XII-B / XII-C / XII-F: Hierarchical Multiresolution SOE Representations.

Implements three competing next-generation fractional memory architectures:
- Candidate A: NestedTrapezoidalSOE (McLean-style uniform log-Laplace trapezoidal
  hierarchy with strictly nested poles Lambda_0 subset Lambda_1 subset ... subset Lambda_L
  and exact lambda_0 = 0 infrared remainder mode).
- Candidate B: HybridLocalDistantSOE (Baffet-Hesthaven / Jiang-style split separating
  exact L-step local product-trapezoidal quadrature from smooth distant nested SOE
  with damped weights w_k * exp(-lambda_k * delta) and lambda_0 = 0 IR remainder).
- Candidate C: DyadicMomentArchive (multiresolution degree-p Legendre moment archive
  over geometrically growing temporal blocks for recoverable exponential-state reconstruction).
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple
import math
import numpy as np

from core.soe.projection import compute_projection_matrix


@dataclass
class NestedSOELevel:
    """Single level of a strictly nested log-Laplace trapezoidal SOE hierarchy."""
    level: int
    beta: float
    h: float
    u_min: float
    u_max: float
    lambdas: np.ndarray     # shape (K,) strictly positive poles
    weights: np.ndarray     # shape (K,) weights multiplying m_k inside (1/Gamma(beta)) sum
    w0_ir: float            # exact analytical weight for lambda_0 = 0 IR tail [0, exp(u_min)]
    lam_min: float          # exp(u_min)
    lam_max: float          # exp(u_max)


class NestedTrapezoidalSOE:
    """
    Candidate A: Strictly nested log-Laplace trapezoidal hierarchy for the
    fractional integral kernel:

        tau^{beta - 1} / Gamma(beta)
            = (1 / (Gamma(beta) * Gamma(1 - beta))) * int_{-inf}^{inf} exp(-tau * e^u + (1 - beta) * u) du

    Halving the grid spacing h_l = h_0 / 2^l preserves EVERY existing pole
    (Lambda_l subset Lambda_{l+1}), so:
    - Coarsening (l -> l-1): keep even indices only, double weights -> O(d*K), zero Gram solve.
    - Refinement (l -> l+1): keep even indices with halved weights; initialize newly
      inserted odd midpoint poles via either:
        * 'interp' (log-u linear/cubic interpolation from neighboring active states)
        * 'archive' (exact reconstruction from DyadicMomentArchive)
        * 'gram' (finite-horizon Tikhonov Cauchy-Gram projection)
    - Exact IR tail mode (lambda_0 = 0): eliminates the high-beta lambda_min clamp floor.
    """

    def __init__(
        self,
        beta: float,
        delta: float,
        T: float,
        tol: float = 1e-6,
        base_intervals: int = 8,
        include_ir_mode: bool = True,
        min_lam_floor: float = 1e-30,
    ):
        assert 0.0 < beta < 1.0, f"Expected 0 < beta < 1, got {beta}"
        assert 0.0 < delta <= T, f"Invalid [delta, T] = [{delta}, {T}]"
        self.beta = float(beta)
        self.gamma_ord = 1.0 - self.beta
        self.delta = float(delta)
        self.T = float(T)
        self.tol = float(tol)
        self.base_intervals = int(base_intervals)
        self.include_ir_mode = bool(include_ir_mode)
        self.min_lam_floor = float(min_lam_floor)

        # Compute tight analytical log-Laplace bounds on [delta, T]
        # IR tail: (1/Gamma(gamma)) int_0^{lam_min} lam^{gamma-1} dlam = lam_min^gamma / Gamma(1+gamma)
        # Setting relative IR error <= tol * 0.1 at tau = T gives lam_min <= ((gamma * tol * 0.1)^(1/gamma)) / T
        # When include_ir_mode=True, we can safely clamp lam_min at a modest value (e.g. 1e-12 / T)
        # because the lambda_0=0 mode captures [0, lam_min] analytically with error O(lam_min * T)!
        if include_ir_mode:
            lam_min_ir = min(1e-2, max(self.min_lam_floor, (tol * 0.1) / max(T, 1e-12)))
            u_min = math.log(lam_min_ir)
        else:
            raw_log = (math.log(max(1e-300, self.gamma_ord * tol * 0.1)) / self.gamma_ord) - math.log(max(T, 1e-12))
            u_min = max(math.log(self.min_lam_floor), raw_log)

        # UV tail: at tau = delta, exp(-lam_max * delta) <= tol * 0.05 (with small safety margin for factor gamma)
        uv_target = math.log(1.0 / max(tol * 0.01, 1e-15))
        lam_max = max(1.0 / max(delta, 1e-12), uv_target / max(delta, 1e-12))
        u_max = math.log(lam_max)

        self.u_min = u_min
        self.u_max = u_max
        self.lam_min = math.exp(u_min)
        self.lam_max = math.exp(u_max)
        self.w0_ir = (self.lam_min ** self.gamma_ord) / math.gamma(1.0 + self.gamma_ord) if include_ir_mode else 0.0
        self.gamma_factor = 1.0 / math.gamma(self.beta)
        self.inv_gamma_ord = 1.0 / math.gamma(self.gamma_ord)

    def build_level(self, level: int, damp_delta: float = 0.0) -> NestedSOELevel:
        """Builds trapezoidal quadrature nodes & weights at refinement level >= 0."""
        assert level >= 0
        n_int = self.base_intervals * (2 ** level)
        u = np.linspace(self.u_min, self.u_max, n_int + 1, dtype=np.float64)
        h = (self.u_max - self.u_min) / n_int
        trap = np.ones_like(u)
        trap[0] = 0.5
        trap[-1] = 0.5
        lambdas = np.exp(u)
        weights = self.inv_gamma_ord * h * trap * np.exp(self.gamma_ord * u)
        if damp_delta > 0.0:
            weights = weights * np.exp(-lambdas * damp_delta)
        return NestedSOELevel(
            level=level,
            beta=self.beta,
            h=h,
            u_min=self.u_min,
            u_max=self.u_max,
            lambdas=lambdas,
            weights=weights,
            w0_ir=self.w0_ir,
            lam_min=self.lam_min,
            lam_max=self.lam_max,
        )

    def evaluate_kernel(self, tau: np.ndarray, level: int, damp_delta: float = 0.0) -> np.ndarray:
        """Evaluates approximated kernel k_beta(tau) for tau >= damp_delta."""
        lv = self.build_level(level, damp_delta=0.0)
        # Note: if damp_delta is passed, tau must be shifted by damp_delta externally or evaluated directly
        ex = np.exp(-lv.lambdas[:, None] * tau[None, :])
        val = self.gamma_factor * (lv.weights @ ex + lv.w0_ir)
        return val

    @staticmethod
    def coarsen_state(m_fine: np.ndarray) -> np.ndarray:
        """
        Coarsens memory state from level l to level l-1 (exact retention of even poles!).
        Shape: (..., 2*M + 1) -> (..., M + 1). Zero arithmetic, O(d*K)!
        """
        return m_fine[..., ::2].copy()

    def refine_state(
        self,
        m_coarse: np.ndarray,
        level_coarse: int,
        t_horizon: float,
        method: str = "cubic_interp",
        archive: Optional["DyadicMomentArchive"] = None,
        t_state: Optional[float] = None,
    ) -> np.ndarray:
        """
        Refines memory state from level_coarse -> level_coarse + 1.
        Even indices copy m_coarse verbatim (exact nested retention!).
        Odd midpoint indices are populated via:
        - 'interp': linear interpolation in log-pole u
        - 'cubic_interp': natural cubic / Catmull-Rom interpolation in u
        - 'archive': exact exponential-moment reconstruction from DyadicMomentArchive
        - 'gram': finite-horizon Cauchy-Gram projection (Phase XI method)
        """
        lv_c = self.build_level(level_coarse)
        lv_f = self.build_level(level_coarse + 1)
        m_fine = np.zeros(m_coarse.shape[:-1] + (len(lv_f.lambdas),), dtype=np.float64)
        # Retain all existing coarse poles identically!
        m_fine[..., ::2] = m_coarse

        odd_idx = np.arange(1, len(lv_f.lambdas), 2)
        if method == "archive":
            assert archive is not None and t_state is not None
            lam_odd = lv_f.lambdas[odd_idx]
            m_fine[..., odd_idx] = archive.reconstruct_modes(lam_odd, t_state)
        elif method == "linear_interp":
            # Midpoint u_{2j+1} sits exactly halfway between u_{2j} and u_{2j+2}
            m_fine[..., odd_idx] = 0.5 * (m_coarse[..., :-1] + m_coarse[..., 1:])
        elif method == "cubic_interp":
            n_c = m_coarse.shape[-1]
            for j in range(n_c - 1):
                if 1 <= j <= n_c - 3:
                    # 4-point uniform Lagrange midpoint interpolation: (-1, 9, 9, -1)/16
                    m_fine[..., 2 * j + 1] = (
                        -m_coarse[..., j - 1]
                        + 9.0 * m_coarse[..., j]
                        + 9.0 * m_coarse[..., j + 1]
                        - m_coarse[..., j + 2]
                    ) / 16.0
                elif j == 0 and n_c >= 3:
                    # 3-point quadratic: (3, 6, -1)/8
                    m_fine[..., 1] = (3.0 * m_coarse[..., 0] + 6.0 * m_coarse[..., 1] - m_coarse[..., 2]) / 8.0
                elif j == n_c - 2 and n_c >= 3:
                    m_fine[..., 2 * j + 1] = (-m_coarse[..., j - 1] + 6.0 * m_coarse[..., j] + 3.0 * m_coarse[..., j + 1]) / 8.0
                else:
                    m_fine[..., 2 * j + 1] = 0.5 * (m_coarse[..., j] + m_coarse[..., j + 1])
        elif method == "gram":
            R = compute_projection_matrix(
                lv_c.lambdas, lv_f.lambdas[odd_idx], regularization=1e-10, horizon=max(t_horizon, self.delta)
            )
            R_np = np.asarray(R.detach().cpu().numpy(), dtype=np.float64) if hasattr(R, "detach") else np.asarray(R, dtype=np.float64)
            m_fine[..., odd_idx] = m_coarse @ R_np.T
        else:
            raise ValueError(f"Unknown refine method: {method}")
        return m_fine

    def embedded_error_estimate(self, m_fine: np.ndarray, level_fine: int, z_norm: float = 0.0) -> float:
        """
        Zero-overhead hierarchical embedded error estimate!
        Reuses the EVEN-indexed poles of m_fine (level_fine - 1) against full m_fine:
        ZERO extra mode updates, ZERO extra shadow state, ZERO matrix multiplies!
        """
        assert level_fine >= 1
        lv_f = self.build_level(level_fine)
        lv_c = self.build_level(level_fine - 1)
        I_f = self.gamma_factor * (m_fine @ lv_f.weights)
        I_c = self.gamma_factor * (m_fine[..., ::2] @ lv_c.weights)
        return float(np.linalg.norm(I_f - I_c) / (z_norm + 1.0))


@dataclass
class MomentBlock:
    """
    Compressed temporal block [a, b] storing scaled Legendre-like polynomial moments of f(s):
      m0 = int_a^b f(s) ds
      m1 = int_a^b xi(s) f(s) ds,      xi(s) = 2*(s - mid)/(b - a) in [-1, 1]
      m2 = int_a^b xi(s)^2 f(s) ds
    Exact for quadratic forcing on [a, b], O(d) storage per block.
    """
    a: float
    b: float
    level: int
    m0: np.ndarray   # shape (d,)
    m1: np.ndarray   # shape (d,)
    m2: np.ndarray   # shape (d,)


class DyadicMomentArchive:
    """
    Candidate C: Hierarchical compressed history archive over O(log(t/dt)) dyadic blocks.

    Every completed interval [t_n, t_{n+1}] pushes a level-0 block (exact for linear/quadratic f).
    Whenever two adjacent blocks share the same level, they merge algebraically into a
    single block of level+1 via exact polynomial change of variables (xi_sub -> xi_parent):
    - Total memory: O(d * log2(N)) — exponentially smaller than O(N*d)!
    - Amortized update cost: O(d) per step!
    - Reactivation / reconstruction of ANY arbitrary pole lambda_j at time t_now:
      evaluates closed-form int_a^b exp(-lambda_j * (t_now - s)) * p_2(s) ds across O(log N) blocks!
    """

    def __init__(self, d: int, max_blocks: Optional[int] = None):
        self.d = int(d)
        self.blocks: List[MomentBlock] = []
        self.max_blocks = max_blocks
        self.total_merges = 0

    def push_linear_interval(self, a: float, b: float, fa: np.ndarray, fb: np.ndarray):
        """Pushes a single step [a, b] with linear forcing f(a)=fa, f(b)=fb exactly."""
        h = b - a
        # On xi in [-1, 1]: f(xi) = 0.5*(fa+fb) + 0.5*(fb-fa)*xi
        # int_{-1}^1 1 = 2, xi^2 = 2/3, xi^4 = 2/5; ds = (h/2) dxi
        f_sum = fa + fb
        f_dif = fb - fa
        m0 = 0.5 * h * f_sum
        m1 = (h / 6.0) * f_dif
        m2 = (h / 6.0) * f_sum
        self.blocks.append(MomentBlock(a=a, b=b, level=0, m0=m0.copy(), m1=m1.copy(), m2=m2.copy()))
        self._collapse()

    def _collapse(self):
        """Binary-counter merge of equal-level blocks -> guarantees <= ceil(log2(N)) + 1 blocks."""
        while len(self.blocks) >= 2 and self.blocks[-1].level == self.blocks[-2].level:
            b_r = self.blocks.pop()
            b_l = self.blocks.pop()
            # Parent [a, c] with mid = (a+c)/2; map left xi_l in [-1,1] -> xi = 0.5*xi_l - 0.5 (for equal widths)
            # General exact affine map: xi = alpha_k * xi_k + beta_k
            a, c = b_l.a, b_r.b
            half_p = 0.5 * (c - a)
            mid_p = 0.5 * (a + c)

            def shift(blk: MomentBlock):
                half_c = 0.5 * (blk.b - blk.a)
                mid_c = 0.5 * (blk.a + blk.b)
                al = half_c / half_p
                bt = (mid_c - mid_p) / half_p
                m0 = blk.m0
                m1 = al * blk.m1 + bt * blk.m0
                m2 = (al * al) * blk.m2 + (2.0 * al * bt) * blk.m1 + (bt * bt) * blk.m0
                return m0, m1, m2

            l0, l1, l2 = shift(b_l)
            r0, r1, r2 = shift(b_r)
            self.blocks.append(
                MomentBlock(
                    a=a,
                    b=c,
                    level=b_l.level + 1,
                    m0=l0 + r0,
                    m1=l1 + r1,
                    m2=l2 + r2,
                )
            )
            self.total_merges += 1

    @staticmethod
    def _exp_moments_legendre(alpha_arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Computes I_p(a) = int_{-1}^{1} e^{a * xi} * P_p(xi) dxi for p = 0, 1, 2
        with Taylor stabilization when |a| < 1e-3 (avoids catastrophic cancellation).
        """
        a = np.asarray(alpha_arr, dtype=np.float64)
        small = np.abs(a) < 1e-2
        safe = np.where(small, 1.0, a)
        ep = np.exp(np.clip(safe, -700.0, 50.0))
        em = np.exp(np.clip(-safe, -700.0, 50.0))

        # Exact closed-form:
        # I0 = (e^a - e^-a) / a = 2 sinh(a) / a
        # I1 = ((a - 1) e^a + (a + 1) e^-a) / a^2
        # I2 = 0.5 * (3 * int xi^2 e^{a xi} - I0), int xi^2 e^{a xi} = ((a^2-2a+2)e^a - (a^2+2a+2)e^-a) / a^3
        i0_ex = (ep - em) / safe
        i1_ex = ((safe - 1.0) * ep + (safe + 1.0) * em) / (safe * safe)
        j2_ex = ((safe * safe - 2.0 * safe + 2.0) * ep - (safe * safe + 2.0 * safe + 2.0) * em) / (safe ** 3)
        i2_ex = 0.5 * (3.0 * j2_ex - i0_ex)

        # Stable Taylor series for small |a|:
        a2 = a * a
        a4 = a2 * a2
        i0_ty = 2.0 * (1.0 + a2 / 6.0 + a4 / 120.0 + (a2 * a4) / 5040.0)
        i1_ty = (2.0 / 3.0) * a * (1.0 + a2 / 10.0 + a4 / 280.0 + (a2 * a4) / 15120.0)
        i2_ty = (2.0 / 15.0) * a2 * (1.0 + a2 / 14.0 + a4 / 504.0)

        return (
            np.where(small, i0_ty, i0_ex),
            np.where(small, i1_ty, i1_ex),
            np.where(small, i2_ty, i2_ex),
        )

    def reconstruct_modes(self, lambdas: np.ndarray, t_now: float) -> np.ndarray:
        """
        Reconstructs m_k(t_now) = int_0^{t_end} exp(-lambda_k * (t_now - s)) f(s) ds
        for all poles in `lambdas`, returning shape (d, K).
        """
        lam = np.asarray(lambdas, dtype=np.float64)
        out = np.zeros((self.d, len(lam)), dtype=np.float64)
        for blk in self.blocks:
            h = blk.b - blk.a
            half = 0.5 * h
            mid = 0.5 * (blk.a + blk.b)
            # Recover Legendre coefficients c_p of f on [a,b] from raw monomial moments (m0, m1, m2):
            # P0 = 1 -> c0 = m0 / h
            # P1 = xi -> c1 = 3 * m1 / h
            # P2 = 0.5*(3*xi^2 - 1) -> c2 = (5/2) * (3*m2 - m0) / h
            c0 = blk.m0 / h
            c1 = (3.0 * blk.m1) / h
            c2 = (2.5 * (3.0 * blk.m2 - blk.m0)) / h

            # Shift integral: exp(-lam * (t_now - s)) = exp(-lam * (t_now - blk.b)) * exp(lam * (s - blk.b))
            # Even better: factor exp(-lam * (t_now - blk.b)) and center xi at mid:
            # lam*(s - mid) = a * xi, with max value = a = lam * half!
            # Avoid overflow of exp(+a) by pulling exp(-lam*(t_now - blk.b)) inside scaled I_p:
            # exp(-lam*(t_now - mid)) * exp(a * xi) = exp(-lam*(t_now - blk.b)) * exp(a * (xi - 1))
            a = lam * half
            decay_end = np.exp(-np.clip(lam * (t_now - blk.b), -50.0, 700.0))
            # Compute scaled int_{-1}^{1} exp(a*(xi - 1)) P_p(xi) dxi stably for ALL a >= 0!
            small = a < 1e-2
            safe = np.where(small, 1.0, a)
            e2 = np.exp(-np.clip(2.0 * safe, 0.0, 700.0))
            # Let u = 1 - xi in [0, 2]; exp(-a u)
            j0_ex = (1.0 - e2) / safe
            j1_ex = ((safe - 1.0) + (safe + 1.0) * e2) / (safe * safe)
            j2_ex_raw = ((safe * safe - 2.0 * safe + 2.0) - (safe * safe + 2.0 * safe + 2.0) * e2) / (safe ** 3)
            j2_ex = 0.5 * (3.0 * j2_ex_raw - j0_ex)

            # For small a, exp(-a) * I_p(a)
            em_a = np.exp(-a)
            t0, t1, t2 = self._exp_moments_legendre(a)
            j0 = np.where(small, em_a * t0, j0_ex)
            j1 = np.where(small, em_a * t1, j1_ex)
            j2 = np.where(small, em_a * t2, j2_ex)

            factor0 = half * decay_end * j0
            factor1 = half * decay_end * j1
            factor2 = half * decay_end * j2

            out += (
                c0[:, None] * factor0[None, :]
                + c1[:, None] * factor1[None, :]
                + c2[:, None] * factor2[None, :]
            )
        return out

    def memory_bytes(self) -> int:
        return len(self.blocks) * (3 * self.d * 8 + 32)


def exact_local_ring_weights(beta: float, dt: float, L: int) -> np.ndarray:
    """
    Exact product-trapezoidal quadrature weights for the local singular integral:
        (1 / Gamma(beta)) int_{t_n - L*dt}^{t_n} (t_n - s)^{beta - 1} f(s) ds
    given piecewise-linear f sampled at f[n - L], f[n - L + 1], ..., f[n].
    Returns weight array `w_loc` of length L + 1 such that sum_k w_loc[k] * f[n - L + k] is exact!
    """
    if L <= 0:
        return np.zeros(1, dtype=np.float64)
    inv_g = 1.0 / math.gamma(beta + 2.0)
    h_b = dt ** beta
    w = np.zeros(L + 1, dtype=np.float64)
    # Using exact local product integration on subintervals [0, dt], ..., [(L-1)dt, Ldt] of tau = t_n - s
    # On subinterval k in [k*dt, (k+1)*dt], linear f between f_{n-k} (at k) and f_{n-k-1} (at k+1):
    # int_k^{k+1} u^{beta-1} * [(k+1 - u) f_{n-k} + (u - k) f_{n-k-1}] du
    for k in range(L):
        a = float(k)
        b = float(k + 1)
        i0 = (b ** beta - a ** beta) / beta
        i1 = (b ** (beta + 1.0) - a ** (beta + 1.0)) / (beta + 1.0)
        w_near = b * i0 - i1   # multiplies f[n - k]
        w_far = i1 - a * i0    # multiplies f[n - k - 1]
        w[L - k] += w_near
        w[L - k - 1] += w_far
    return (h_b / math.gamma(beta)) * w


class HybridLocalDistantSolver:
    """
    Candidate B (+ optional Candidate C archive):
    Splits I^beta f(t_n) = I^beta_recent[t_n - L*dt, t_n] + I^beta_history[0, t_n - L*dt].
    The distant history uses NestedTrapezoidalSOE on [delta, T] with damped weights
    w_k * exp(-lambda_k * delta) and exact lambda_0 = 0 IR remainder mode!
    """

    def __init__(
        self,
        beta: float,
        dt: float,
        T: float,
        local_steps: int = 8,
        tol: float = 1e-6,
        level: int = 1,
        base_intervals: int = 8,
        include_ir_mode: bool = True,
    ):
        self.beta = float(beta)
        self.dt = float(dt)
        self.T = float(T)
        self.local_steps = int(max(1, local_steps))
        self.delta = self.local_steps * self.dt
        self.tol = float(tol)
        self.level = int(level)

        self.soe = NestedTrapezoidalSOE(
            beta=self.beta,
            delta=self.delta,
            T=max(self.T, self.delta),
            tol=self.tol,
            base_intervals=base_intervals,
            include_ir_mode=include_ir_mode,
        )
        lv = self.soe.build_level(level, damp_delta=self.delta)
        # Drop poles whose damped weight vanishes below machine noise (< 1e-16 relative)
        max_w = float(np.max(np.abs(lv.weights))) if len(lv.weights) else 1.0
        keep = np.abs(lv.weights) > 1e-15 * max_w
        self.lambdas = lv.lambdas[keep]
        self.weights = lv.weights[keep]
        self.w0_ir = lv.w0_ir
        self.gamma_factor = self.soe.gamma_factor

        # Precompute ETD operators for distant SOE (dt uniform)
        lam_dt = self.lambdas * self.dt
        self.E = np.exp(-lam_dt)
        small = lam_dt < 1e-4
        safe = np.where(small, 1.0, lam_dt)
        self.p1 = np.where(small, 1.0 - 0.5 * lam_dt + (lam_dt ** 2) / 6.0, (1.0 - self.E) / safe)
        self.p2 = np.where(small, 0.5 - lam_dt / 6.0 + (lam_dt ** 2) / 24.0, (self.E - 1.0 + lam_dt) / (safe ** 2))

        self.w_loc_full = exact_local_ring_weights(self.beta, self.dt, self.local_steps)
        self.w_loc_prefix = [exact_local_ring_weights(self.beta, self.dt, k) for k in range(self.local_steps + 1)]

    def solve(self, rhs_fn, z0: np.ndarray, N: int) -> np.ndarray:
        """
        Solves {}^C D_t^beta z = f(z, t) over N uniform steps of size dt using
        exact local product-trapezoidal quadrature + distant nested SOE (predictor-corrector).
        """
        z0 = np.asarray(z0, dtype=np.float64)
        d = z0.shape[0]
        L = self.local_steps
        K = len(self.lambdas)

        z = np.zeros((N + 1, d), dtype=np.float64)
        z[0] = z0
        f_ring = np.zeros((L + 1, d), dtype=np.float64)
        f_ring[0] = rhs_fn(z0, 0.0)

        m = np.zeros((d, K), dtype=np.float64)
        m0 = np.zeros(d, dtype=np.float64)
        gf = self.gamma_factor
        dt = self.dt

        for n in range(N):
            t_next = (n + 1) * dt
            # Distant history contribution up to t_n - L*dt (shifted to t_{n+1} by advance of 1 step if n+1 > L)
            if n + 1 <= L:
                n_loc = n + 1
                w_loc = self.w_loc_prefix[n_loc]
                # Predictor using last forcing extrapolated
                f_hist_part = np.dot(w_loc[:-1], f_ring[:n_loc])
                z_pred = z0 + f_hist_part + w_loc[-1] * f_ring[n_loc - 1]
                f_pred = rhs_fn(z_pred, t_next)
                z_next = z0 + f_hist_part + w_loc[-1] * f_pred
                f_corr = rhs_fn(z_next, t_next)
                z[n + 1] = z_next
                if n_loc < L + 1:
                    f_ring[n_loc] = f_corr
                else:
                    # shift buffer
                    f_ring[:-1] = f_ring[1:]
                    f_ring[-1] = f_corr
            else:
                # Pop oldest interval [f_ring[0], f_ring[1]] into distant SOE state m & m0!
                fa = f_ring[0]
                fb = f_ring[1]
                df = fb - fa
                m = m * self.E[None, :] + dt * (fa[:, None] * self.p1[None, :] + df[:, None] * self.p2[None, :])
                m0 = m0 + 0.5 * dt * (fa + fb)
                hist_val = gf * (m @ self.weights + self.w0_ir * m0)

                # Shift ring buffer by 1
                f_ring[:-1] = f_ring[1:]
                # Local exact part over [t_{n+1} - L*dt, t_{n+1}] using f_ring[0..L-1] + predicted f[n+1]
                f_loc_known = np.dot(self.w_loc_full[:-1], f_ring[:L])
                w_last = self.w_loc_full[-1]
                z_pred = z0 + hist_val + f_loc_known + w_last * f_ring[L - 1]
                f_pred = rhs_fn(z_pred, t_next)
                z_next = z0 + hist_val + f_loc_known + w_last * f_pred
                f_corr = rhs_fn(z_next, t_next)
                z[n + 1] = z_next
                f_ring[L] = f_corr

        return z
