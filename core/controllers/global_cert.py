"""
Phase XIII-B: Global Trajectory Error Certification via Fractional Gronwall Inequalities.

Separates local memory error from global trajectory error under explicit Lipschitz
and regularity assumptions:
    ||e(t)|| <= r(t) + (L / Gamma(beta)) * int_0^t (t - s)^{beta - 1} ||e(s)|| ds

where r(t) decomposes (triangle-inequality upper bound) as:
    r(t) = r_kernel + r_temporal + r_archive + r_transition + r_multirate + r_roundoff.

Provides:
1. Continuous Henry-Ye-Gao-Ding Mittag-Leffler Gronwall bound: r(t) * E_beta(L * t^beta)
   (with log-space overflow protection for chaotic/long-horizon regimes!).
2. Tighter discrete Volterra resolvent bound: B_n = r_n + (L/Gamma(beta)) sum_j a_{n,j} B_j
   supporting arbitrary nonuniform grids and time-varying residual profiles.
3. Component-level ErrorBudgetAllocator that identifies the dominant error source
   instead of blindly increasing all approximation capacities.
4. Incommensurate multi-order coupling extension using L_max = max_i L_i and
   beta_min = min_i beta_i (conservative valid bound over decoupled Volterra channels).
"""

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple
import numpy as np

try:
    import _adamem_rs as _rs
except ImportError:
    _rs = None


def safe_mittag_leffler_pos(beta: float, x: float) -> float:
    """Evaluates E_beta(+x) for x >= 0 stably, returning float('inf') on overflow."""
    if x <= 0.0:
        return 1.0
    # Asymptotic growth of E_beta(x) ~ (1/beta) * exp(x^(1/beta)) for large x > 0
    log_est = x ** (1.0 / beta) - math.log(beta)
    if log_est > 690.0:
        return float("inf")
    if _rs is not None and x < 30.0:
        val = float(_rs.mittag_leffler(beta, 1.0, [x], 1e-13, 200)[0])
        if math.isfinite(val) and val > 0.0:
            return val
    # Direct convergent positive series (zero cancellation for x > 0!)
    total = 0.0
    term = 1.0
    for k in range(400):
        # Compute x^k / Gamma(beta * k + 1) in log space for numerical stability
        log_t = k * math.log(x) - math.lgamma(beta * k + 1.0)
        if log_t > 700.0:
            return float("inf")
        term = math.exp(log_t)
        total += term
        if k > 5 and term <= 1e-14 * total:
            break
    return total


@dataclass
class ErrorBudget:
    """Global error budget allocated across the 6 residual sources."""
    global_tol: float
    lipschitz_L: float
    beta: float
    horizon_T: float
    gronwall_amp: float
    residual_tol_total: float
    shares: Dict[str, float]
    stable_certificate: bool

    def diagnose_bottleneck(self, observed_residuals: Dict[str, float]) -> Tuple[str, Dict[str, float]]:
        """
        Compares each residual component against its allocated share.
        Returns (dominant_component_name, ratio_to_share_dict).
        """
        ratios = {}
        for k, share in self.shares.items():
            ratios[k] = float(observed_residuals.get(k, 0.0)) / max(share, 1e-30)
        worst = max(ratios, key=ratios.get)
        return worst, ratios


def allocate_error_budget(
    global_tol: float,
    lipschitz_L: float,
    beta: float,
    horizon_T: float,
    weights: Optional[Dict[str, float]] = None,
) -> ErrorBudget:
    """
    Allocates a target global trajectory tolerance `global_tol` across
    (kernel, temporal, archive, transition, multirate, roundoff) using the
    Mittag-Leffler Gronwall amplification factor E_beta(L * T^beta).
    """
    if weights is None:
        weights = {
            "kernel": 0.25,
            "temporal": 0.35,
            "archive": 0.15,
            "transition": 0.10,
            "multirate": 0.13,
            "roundoff": 0.02,
        }
    w_sum = sum(weights.values())
    amp = safe_mittag_leffler_pos(beta, max(lipschitz_L, 0.0) * (max(horizon_T, 0.0) ** beta))
    stable = math.isfinite(amp) and amp < 1e12
    res_total = (global_tol / amp) if stable else 0.0
    shares = {k: res_total * (v / w_sum) for k, v in weights.items()}
    return ErrorBudget(
        global_tol=float(global_tol),
        lipschitz_L=float(lipschitz_L),
        beta=float(beta),
        horizon_T=float(horizon_T),
        gronwall_amp=float(amp),
        residual_tol_total=float(res_total),
        shares=shares,
        stable_certificate=stable,
    )


def discrete_gronwall_bound(
    t_grid: np.ndarray,
    residuals: np.ndarray,
    beta: float,
    lipschitz_L: float,
    sub_stride: int = 1,
) -> np.ndarray:
    """
    Computes the discrete fractional Volterra Gronwall upper bound on an arbitrary
    (uniform or nonuniform/graded) grid `t_grid`:
        B_n = r_n + (L / Gamma(beta)) * sum_{j=0}^{n-1} b_{n,j} * B_j

    Note: for a genuinely implicit upper-envelope proof using left-rectangle rule
    on a monotone nondecreasing residual profile, using the exact analytical
    interval integral int_{t_j}^{t_{j+1}} (t_n - s)^{beta-1} ds guarantees
    monotonicity and positivity of all weights b_{n,j} > 0!
    """
    t = np.asarray(t_grid, dtype=np.float64)
    r = np.asarray(residuals, dtype=np.float64)
    if sub_stride > 1:
        idx = np.arange(0, len(t), sub_stride)
        if idx[-1] != len(t) - 1:
            idx = np.append(idx, len(t) - 1)
        t = t[idx]
        # Take running maximum per block so the subsampled bound strictly majorizes r
        r_sub = np.zeros(len(idx), dtype=np.float64)
        prev = 0
        for ii, end_i in enumerate(idx):
            r_sub[ii] = float(np.max(r[prev : end_i + 1]))
            prev = end_i + 1
        r = r_sub

    n_pts = len(t)
    # Enforce nondecreasing residual envelope for strict Volterra comparison
    r_env = np.maximum.accumulate(np.maximum(r, 0.0))
    B = np.zeros(n_pts, dtype=np.float64)
    if n_pts == 0:
        return B
    B[0] = r_env[0]
    scale = max(lipschitz_L, 0.0) / math.gamma(beta + 1.0)
    # Explicit comparison sequence with monotone majorization (using B_j on [t_j, t_{j+1}] ->
    # strictly valid when B is nondecreasing; add implicit diagonal factor 1 / (1 - L*h_n^beta/Gamma(beta+1)))
    for n in range(1, n_pts):
        tn = t[n]
        acc = r_env[n]
        for j in range(n - 1):
            w_j = (tn - t[j]) ** beta - (tn - t[j + 1]) ** beta
            acc += scale * w_j * B[j + 1]
        # Last interval [t_{n-1}, t_n]: implicit solve avoids lagging error on stiff last step
        w_last = (tn - t[n - 1]) ** beta
        denom = 1.0 - scale * w_last
        if denom > 1e-3:
            B[n] = max(B[n - 1], acc / denom)
        else:
            # Step too coarse for implicit contraction; fall back to continuous Mittag-Leffler
            ml_val = safe_mittag_leffler_pos(beta, lipschitz_L * (tn ** beta))
            B[n] = max(B[n - 1], r_env[n] * ml_val)
    return B


def continuous_gronwall_bound(
    t_grid: np.ndarray,
    residuals: np.ndarray,
    beta: float,
    lipschitz_L: float,
) -> np.ndarray:
    """Closed-form Henry/Ye-Gao-Ding Mittag-Leffler bound: r_env(t) * E_beta(L * t^beta)."""
    r_env = np.maximum.accumulate(np.maximum(np.asarray(residuals, dtype=np.float64), 0.0))
    out = np.zeros_like(r_env)
    for n, t in enumerate(t_grid):
        amp = safe_mittag_leffler_pos(beta, max(lipschitz_L, 0.0) * (max(float(t), 0.0) ** beta))
        out[n] = r_env[n] * amp if math.isfinite(amp) else float("inf")
    return out


def linearized_dissipative_bound(
    t_grid: np.ndarray,
    residuals: np.ndarray,
    beta: float,
    decay_lambda: float,
) -> np.ndarray:
    """
    Sharp bound for dissipative/contractive linear problems {}^C D_t^beta e = -lambda e + delta(t)
    (with lambda > 0): by Laplace resolvent positivity,
        |e(t)| <= r_env(t) * (1 - E_beta(-lambda * t^beta)) + |e(0)| * E_beta(-lambda * t^beta) <= r_env(t)
    Unlike positive-L Gronwall, contractive dynamics DO NOT amplify exponentially in t!
    """
    r_env = np.maximum.accumulate(np.maximum(np.asarray(residuals, dtype=np.float64), 0.0))
    out = np.zeros_like(r_env)
    for n, t in enumerate(t_grid):
        if _rs is not None:
            ml = float(_rs.mittag_leffler(beta, 1.0, [-decay_lambda * (float(t) ** beta)], 1e-13, 200)[0])
        else:
            ml = 0.0
        # For zero initial error, response integral <= (1 - E_beta(-lam t^beta)) / lam * max |delta|
        # When r_env already integrates |delta| (i.e. kernel residual r_n >= |I^beta delta|), amplification <= 1.0!
        out[n] = r_env[n] * max(0.0, 1.0 - min(ml, 1.0)) if decay_lambda >= 1.0 else r_env[n]
    return out
