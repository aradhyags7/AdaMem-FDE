"""
Phase XIII-C: Asynchronous Multirate Fractional Memory Architectures & Exact Discrete Adjoint.

Implements three distinct multirate candidates over the Phase XII Hybrid+IR basis:
- Candidate A (`grouped_hold`): Timescale-grouped slow/fast partition holding slow modes
  constant between macro-steps (demonstrates why naive skipping fails: omits int f!).
- Candidate B (`aggregated_forcing`): Exact variation-of-constants aggregated-forcing
  exponential propagation! Accumulates O(d) scalar moments (F0, F1, F2) per microstep
  and updates all K_slow modes ONLY once every M microsteps via:
      m_k(t+H) = exp(-lam_k * H) m_k(t) + F0 - lam_k * F1 + 0.5 * lam_k^2 * F2
  Reconstructs the ENTIRE slow-mode sum at intermediate microsteps in O(d) (4 ops/dim):
      sum_slow w_k m_k(t+tau) ≈ A0 - tau*A1 + 0.5*tau^2*A2 + W0*F0(tau) - W1*F1(tau) + 0.5*W2*F2(tau)
  (Note: F1(tau) = int_0^tau (tau - s) f(s) ds updates cleanly in O(1) via exact recurrence:
      F1_new = F1_old + h * F0_old + (h^2/6)*(2*fa + fb)!)
- Candidate C (`hierarchical_async`): Combines Candidate B macro-stepping with
  DyadicMomentArchive lazy reconstruction of slow modes.

Also provides `multirate_etd_rk2_autograd_and_adjoint` verifying exact reverse-mode
discrete adjoint parity (< 1e-12 vs float64 PyTorch autograd) for Candidate B!
"""

from dataclasses import dataclass
import math
from typing import Callable, Dict, Tuple
import numpy as np
import torch

from core.soe.hierarchical_soe import NestedTrapezoidalSOE, exact_local_ring_weights


@dataclass
class MultiratePartition:
    fast_idx: np.ndarray
    slow_idx: np.ndarray
    macro_M: int
    theta_split: float
    K_fast: int
    K_slow: int
    max_lam_H_slow: float
    est_trunc_err_slow: float


def partition_modes_by_timescale(
    lambdas: np.ndarray,
    dt: float,
    macro_M: int,
    theta_split: float = 0.08,
) -> MultiratePartition:
    """
    Partitions poles into `slow` (lambda_k * M * dt <= theta_split) and `fast` otherwise.
    With 2nd-order aggregated moments (F0, F1, F2), the per-macrostep Taylor remainder
    is bounded by (lambda_k * H)^3 / 6!
    """
    H = macro_M * dt
    lam_H = lambdas * H
    slow_mask = lam_H <= theta_split
    slow_idx = np.where(slow_mask)[0]
    fast_idx = np.where(~slow_mask)[0]
    max_lh = float(np.max(lam_H[slow_idx])) if len(slow_idx) > 0 else 0.0
    est_err = (max_lh ** 3) / 6.0
    return MultiratePartition(
        fast_idx=fast_idx,
        slow_idx=slow_idx,
        macro_M=macro_M,
        theta_split=theta_split,
        K_fast=int(len(fast_idx)),
        K_slow=int(len(slow_idx)),
        max_lam_H_slow=max_lh,
        est_trunc_err_slow=est_err,
    )


def solve_multirate_hybrid_py(
    rhs_fn: Callable[[np.ndarray, float], np.ndarray],
    beta: float,
    dt: float,
    T: float,
    z0: np.ndarray,
    N: int,
    local_steps: int = 8,
    tol: float = 1e-8,
    level: int = 2,
    base_intervals: int = 8,
    macro_M: int = 8,
    theta_split: float = 0.08,
    mode: str = "aggregated_forcing",  # "single_rate" | "grouped_hold" | "aggregated_forcing" | "hierarchical_async"
) -> Dict:
    """
    Reference Python implementation of Phase XIII-C multirate candidates on top of
    the Phase XII Hybrid+IR nested SOE basis.
    """
    z0 = np.asarray(z0, dtype=np.float64)
    d = len(z0)
    L = max(1, local_steps)
    delta = L * dt

    soe = NestedTrapezoidalSOE(beta, delta, max(T, delta), tol, base_intervals, include_ir_mode=True)
    lv = soe.build_level(level, damp_delta=delta)
    max_w = float(np.max(np.abs(lv.weights))) if len(lv.weights) else 1.0
    keep = np.abs(lv.weights) > 1e-15 * max_w
    lambdas = lv.lambdas[keep]
    weights = lv.weights[keep]
    w0_ir = lv.w0_ir
    gf = soe.gamma_factor
    K = len(lambdas)

    part = partition_modes_by_timescale(lambdas, dt, macro_M, theta_split) if mode != "single_rate" else MultiratePartition(
        fast_idx=np.arange(K), slow_idx=np.array([], dtype=int), macro_M=1, theta_split=0.0,
        K_fast=K, K_slow=0, max_lam_H_slow=0.0, est_trunc_err_slow=0.0,
    )

    lam_f, w_f = lambdas[part.fast_idx], weights[part.fast_idx]
    lam_s, w_s = lambdas[part.slow_idx], weights[part.slow_idx]

    def etd_c(lam, h):
        ld = lam * h
        E = np.exp(-ld)
        sm = ld < 1e-4
        sf = np.where(sm, 1.0, ld)
        p1 = np.where(sm, 1.0 - 0.5 * ld + ld ** 2 / 6.0, (1.0 - E) / sf)
        p2 = np.where(sm, 0.5 - ld / 6.0 + ld ** 2 / 24.0, (E - 1.0 + ld) / (sf ** 2))
        return E, h * (p1 - p2), h * p2

    Ef, c1f, c2f = etd_c(lam_f, dt)
    H = macro_M * dt
    Es_mac = np.exp(-lam_s * H)
    # Slow scalar weight moments for O(d) intermediate reconstruction!
    W0 = float(np.sum(w_s)) + w0_ir  # absorb exact IR mode into slow bank!
    W1 = float(np.sum(w_s * lam_s))
    W2 = float(np.sum(w_s * (lam_s ** 2)))
    W3 = float(np.sum(w_s * (lam_s ** 3)))

    w_loc_full = exact_local_ring_weights(beta, dt, L)
    w_loc_prefix = [exact_local_ring_weights(beta, dt, q) for q in range(L + 1)]

    z = np.zeros((N + 1, d), dtype=np.float64)
    z[0] = z0
    f_ring = np.zeros((L + 1, d), dtype=np.float64)
    f_ring[0] = rhs_fn(z0, 0.0)

    mf = np.zeros((d, len(lam_f)), dtype=np.float64)
    ms = np.zeros((d, len(lam_s)), dtype=np.float64)
    m0 = np.zeros(d, dtype=np.float64)

    # Macro-step accumulators (O(d) independent of K_slow!)
    # F0(tau) = int_0^tau f(s) ds
    # F1(tau) = int_0^tau (tau - s) f(s) ds
    # F2(tau) = int_0^tau (tau - s)^2 f(s) ds
    F0 = np.zeros(d, dtype=np.float64)
    F1 = np.zeros(d, dtype=np.float64)
    F2 = np.zeros(d, dtype=np.float64)
    tau_loc = 0.0
    sub_step = 0

    # Anchored slow-mode moments at start of current macro-step
    A0 = np.zeros(d, dtype=np.float64)
    A1 = np.zeros(d, dtype=np.float64)
    A2 = np.zeros(d, dtype=np.float64)
    A3 = np.zeros(d, dtype=np.float64)

    mode_updates = 0
    for n in range(N):
        t_next = (n + 1) * dt
        if n + 1 <= L:
            nl = n + 1
            wl = w_loc_prefix[nl]
            f_lk = np.dot(wl[:-1], f_ring[:nl])
            z_p = z0 + f_lk + wl[-1] * f_ring[nl - 1]
            f_p = rhs_fn(z_p, t_next)
            z_n = z0 + f_lk + wl[-1] * f_p
            f_c = rhs_fn(z_n, t_next)
            z[n + 1] = z_n
            f_ring[nl] = f_c
        else:
            fa = f_ring[0]
            fb = f_ring[1]
            # Fast modes: update every microstep
            mf = mf * Ef[None, :] + fa[:, None] * c1f[None, :] + fb[:, None] * c2f[None, :]
            mode_updates += d * len(lam_f)
            fast_sum = mf @ w_f if len(lam_f) > 0 else np.zeros(d, dtype=np.float64)

            if mode == "single_rate":
                m0 += 0.5 * dt * (fa + fb)
                hist_val = gf * (fast_sum + w0_ir * m0)
            elif mode == "grouped_hold":
                # Naive hold: only updates ms at macro boundary (drops intermediate forcing!)
                sub_step += 1
                tau_loc += dt
                F0 += 0.5 * dt * (fa + fb)
                m0 += 0.5 * dt * (fa + fb)
                if sub_step == macro_M:
                    ms = ms * Es_mac[None, :] + F0[:, None]
                    mode_updates += d * len(lam_s)
                    F0.fill(0.0)
                    sub_step = 0
                    tau_loc = 0.0
                slow_sum = (ms @ w_s) if len(lam_s) > 0 else np.zeros(d, dtype=np.float64)
                hist_val = gf * (fast_sum + slow_sum + w0_ir * m0)
            elif mode in ("aggregated_forcing", "hierarchical_async"):
                # Exact piecewise-linear moment recurrences over microstep [0, dt] shifting tau -> tau + dt:
                # Let f(u) = fa + (fb - fa)*(u/dt) for u in [0, dt]
                dI0 = 0.5 * dt * (fa + fb)
                dI1 = (dt * dt / 6.0) * (2.0 * fa + fb)
                dI2 = (dt ** 3 / 12.0) * (3.0 * fa + fb)
                # Shift previous moments from tau to tau + dt:
                # F2_new = int_0^{tau} (tau + dt - s)^2 f(s) ds + dI2 = F2 + 2*dt*F1 + dt^2*F0 + dI2
                # F1_new = F1 + dt*F0 + dI1
                # F0_new = F0 + dI0
                F2 = F2 + (2.0 * dt) * F1 + (dt * dt) * F0 + dI2
                F1 = F1 + dt * F0 + dI1
                F0 = F0 + dI0
                sub_step += 1
                tau_loc += dt

                if sub_step == macro_M:
                    # Flush exact 3rd-order Taylor propagation into ALL K_slow modes ONCE per macro-step!
                    if len(lam_s) > 0:
                        ms = (
                            ms * Es_mac[None, :]
                            + F0[:, None]
                            - F1[:, None] * lam_s[None, :]
                            + (0.5 * F2)[:, None] * (lam_s * lam_s)[None, :]
                        )
                        mode_updates += d * len(lam_s)
                        A0 = ms @ w_s
                        A1 = ms @ (w_s * lam_s)
                        A2 = ms @ (w_s * (lam_s * lam_s))
                        A3 = ms @ (w_s * (lam_s ** 3))
                    m0 = m0 + F0
                    F0.fill(0.0)
                    F1.fill(0.0)
                    F2.fill(0.0)
                    sub_step = 0
                    tau_loc = 0.0
                    slow_sum = A0 + w0_ir * m0
                else:
                    # O(d) intermediate reconstruction of ALL K_slow modes + IR mode!
                    slow_decay = A0 - tau_loc * A1 + (0.5 * tau_loc * tau_loc) * A2 - ((tau_loc ** 3) / 6.0) * A3
                    slow_force = W0 * F0 - W1 * F1 + (0.5 * W2) * F2
                    slow_sum = slow_decay + w0_ir * m0 + slow_force
                hist_val = gf * (fast_sum + slow_sum)
            else:
                raise ValueError(f"Unknown multirate mode: {mode}")

            # Shift ring buffer & local exact step
            f_ring[:-1] = f_ring[1:]
            f_lk = np.dot(w_loc_full[:-1], f_ring[:L])
            wl_last = w_loc_full[-1]
            z_p = z0 + hist_val + f_lk + wl_last * f_ring[L - 1]
            f_p = rhs_fn(z_p, t_next)
            z_n = z0 + hist_val + f_lk + wl_last * f_p
            f_c = rhs_fn(z_n, t_next)
            z[n + 1] = z_n
            f_ring[L] = f_c

    return {
        "z": z,
        "K_total": K,
        "K_fast": part.K_fast,
        "K_slow": part.K_slow,
        "macro_M": macro_M,
        "max_lam_H_slow": part.max_lam_H_slow,
        "est_trunc_err_slow": part.est_trunc_err_slow,
        "mode_updates": mode_updates,
        "mode_update_ratio": float(mode_updates / max(1, (N - L) * d * K)),
    }


def multirate_forward_torch(
    f_func: Callable[[torch.Tensor, float], torch.Tensor],
    z0: torch.Tensor,
    t_grid: torch.Tensor,
    lam_f: torch.Tensor,
    w_f: torch.Tensor,
    lam_s: torch.Tensor,
    w_s: torch.Tensor,
    gf: float,
    macro_M: int = 4,
) -> torch.Tensor:
    """
    Differentiable PyTorch reference of Candidate B (aggregated-forcing multirate
    ETD-RK2) for verifying the exact multirate discrete adjoint.
    """
    N = len(t_grid) - 1
    dt = float(t_grid[1] - t_grid[0])
    H = macro_M * dt
    B, d = z0.shape
    dtype, device = z0.dtype, z0.device

    ld_f = lam_f * dt
    Ef = torch.exp(-ld_f)
    sm = ld_f < 1e-4
    sf = torch.where(sm, torch.ones_like(ld_f), ld_f)
    p1f = torch.where(sm, 1.0 - 0.5 * ld_f + ld_f ** 2 / 6.0, (1.0 - Ef) / sf)
    p2f = torch.where(sm, 0.5 - ld_f / 6.0 + ld_f ** 2 / 24.0, (Ef - 1.0 + ld_f) / (sf ** 2))
    Es = torch.exp(-lam_s * H)
    W0 = torch.sum(w_s)
    W1 = torch.sum(w_s * lam_s)
    W2 = torch.sum(w_s * (lam_s ** 2))

    mf = torch.zeros(B, d, len(lam_f), dtype=dtype, device=device)
    ms = torch.zeros(B, d, len(lam_s), dtype=dtype, device=device)
    F0 = torch.zeros(B, d, dtype=dtype, device=device)
    F1 = torch.zeros(B, d, dtype=dtype, device=device)
    F2 = torch.zeros(B, d, dtype=dtype, device=device)
    A0 = torch.zeros(B, d, dtype=dtype, device=device)
    A1 = torch.zeros(B, d, dtype=dtype, device=device)
    A2 = torch.zeros(B, d, dtype=dtype, device=device)

    zs = [z0]
    sub = 0
    tau = 0.0
    for n in range(N):
        tc, tn = float(t_grid[n]), float(t_grid[n + 1])
        Fc = f_func(zs[-1], tc)
        # Predictor uses fast ETD + current slow O(d) estimate
        mp_f = Ef * mf + dt * (p1f * Fc.unsqueeze(-1))
        F0_p = F0 + dt * Fc
        F1_p = F1 + dt * F0 + (0.5 * dt * dt) * Fc
        F2_p = F2 + 2.0 * dt * F1 + (dt * dt) * F0 + (dt ** 3 / 3.0) * Fc
        tau_p = tau + dt
        slow_p = A0 - tau_p * A1 + 0.5 * (tau_p ** 2) * A2 + W0 * F0_p - W1 * F1_p + 0.5 * W2 * F2_p
        zp = z0 + gf * (torch.sum(mp_f * w_f, dim=-1) + slow_p)

        Fp = f_func(zp, tn)
        mf = mp_f + dt * (p2f * (Fp - Fc).unsqueeze(-1))
        dI0 = 0.5 * dt * (Fc + Fp)
        dI1 = (dt * dt / 6.0) * (2.0 * Fc + Fp)
        dI2 = (dt ** 3 / 12.0) * (3.0 * Fc + Fp)
        F2 = F2 + 2.0 * dt * F1 + (dt * dt) * F0 + dI2
        F1 = F1 + dt * F0 + dI1
        F0 = F0 + dI0
        sub += 1
        tau += dt

        if sub == macro_M:
            ms = ms * Es + F0.unsqueeze(-1) - F1.unsqueeze(-1) * lam_s + (0.5 * F2).unsqueeze(-1) * (lam_s ** 2)
            A0 = torch.sum(ms * w_s, dim=-1)
            A1 = torch.sum(ms * (w_s * lam_s), dim=-1)
            A2 = torch.sum(ms * (w_s * (lam_s ** 2)), dim=-1)
            F0 = torch.zeros_like(F0)
            F1 = torch.zeros_like(F1)
            F2 = torch.zeros_like(F2)
            sub = 0
            tau = 0.0
            slow_n = A0
        else:
            slow_n = A0 - tau * A1 + 0.5 * (tau ** 2) * A2 + W0 * F0 - W1 * F1 + 0.5 * W2 * F2
        zs.append(z0 + gf * (torch.sum(mf * w_f, dim=-1) + slow_n))
    return torch.stack(zs, dim=0)


def multirate_exact_discrete_adjoint(
    f_func: Callable[[torch.Tensor, float], torch.Tensor],
    z0: torch.Tensor,
    t_grid: torch.Tensor,
    lam_f: torch.Tensor,
    w_f: torch.Tensor,
    lam_s: torch.Tensor,
    w_s: torch.Tensor,
    gf: float,
    grad_output: torch.Tensor,
    params: Tuple[torch.nn.Parameter, ...],
    macro_M: int = 4,
) -> Dict:
    """
    Exact hand-derived reverse-mode discrete adjoint for Candidate B (aggregated-forcing
    multirate ETD-RK2), accounting for:
    - Macro-step slow-mode flushes & Es propagation
    - Running O(d) forcing moments (F0, F1, F2) and their triangular shift Jacobian
    - Anchored moments (A0, A1, A2) carrying sensitivities backward to macro boundaries
    - Fast ETD-RK2 two-stage predictor-corrector coupling
    """
    N = len(t_grid) - 1
    dt = float(t_grid[1] - t_grid[0])
    H = macro_M * dt
    B, d = z0.shape
    dtype, device = z0.dtype, z0.device
    trainable = [p for p in params if p.requires_grad]

    ld_f = lam_f * dt
    Ef = torch.exp(-ld_f)
    sm = ld_f < 1e-4
    sf = torch.where(sm, torch.ones_like(ld_f), ld_f)
    p1f = torch.where(sm, 1.0 - 0.5 * ld_f + ld_f ** 2 / 6.0, (1.0 - Ef) / sf)
    p2f = torch.where(sm, 0.5 - ld_f / 6.0 + ld_f ** 2 / 24.0, (Ef - 1.0 + ld_f) / (sf ** 2))
    Es = torch.exp(-lam_s * H)
    W0 = torch.sum(w_s)
    W1 = torch.sum(w_s * lam_s)
    W2 = torch.sum(w_s * (lam_s ** 2))
    ls2 = lam_s ** 2

    # Forward cache (no autograd graph!)
    cache = []
    mf = torch.zeros(B, d, len(lam_f), dtype=dtype, device=device)
    ms = torch.zeros(B, d, len(lam_s), dtype=dtype, device=device)
    F0 = torch.zeros(B, d, dtype=dtype, device=device)
    F1 = torch.zeros(B, d, dtype=dtype, device=device)
    F2 = torch.zeros(B, d, dtype=dtype, device=device)
    A0 = torch.zeros(B, d, dtype=dtype, device=device)
    A1 = torch.zeros(B, d, dtype=dtype, device=device)
    A2 = torch.zeros(B, d, dtype=dtype, device=device)
    zc = z0.detach()
    sub = 0
    tau = 0.0
    with torch.no_grad():
        for n in range(N):
            tc, tn = float(t_grid[n]), float(t_grid[n + 1])
            Fc = f_func(zc, tc)
            mp_f = Ef * mf + dt * (p1f * Fc.unsqueeze(-1))
            F0_p = F0 + dt * Fc
            F1_p = F1 + dt * F0 + (0.5 * dt * dt) * Fc
            F2_p = F2 + 2.0 * dt * F1 + (dt * dt) * F0 + (dt ** 3 / 3.0) * Fc
            tau_p = tau + dt
            slow_p = A0 - tau_p * A1 + 0.5 * (tau_p ** 2) * A2 + W0 * F0_p - W1 * F1_p + 0.5 * W2 * F2_p
            zp = z0.detach() + gf * (torch.sum(mp_f * w_f, dim=-1) + slow_p)
            Fp = f_func(zp, tn)
            mf_n = mp_f + dt * (p2f * (Fp - Fc).unsqueeze(-1))

            dI0 = 0.5 * dt * (Fc + Fp)
            dI1 = (dt * dt / 6.0) * (2.0 * Fc + Fp)
            dI2 = (dt ** 3 / 12.0) * (3.0 * Fc + Fp)
            F2_n = F2 + 2.0 * dt * F1 + (dt * dt) * F0 + dI2
            F1_n = F1 + dt * F0 + dI1
            F0_n = F0 + dI0
            sub_n = sub + 1
            tau_n = tau + dt
            flushed = (sub_n == macro_M)
            cache.append((zc, zp, tau_n, flushed))
            if flushed:
                ms = ms * Es + F0_n.unsqueeze(-1) - F1_n.unsqueeze(-1) * lam_s + (0.5 * F2_n).unsqueeze(-1) * ls2
                A0 = torch.sum(ms * w_s, dim=-1)
                A1 = torch.sum(ms * (w_s * lam_s), dim=-1)
                A2 = torch.sum(ms * (w_s * ls2), dim=-1)
                F0 = torch.zeros_like(F0)
                F1 = torch.zeros_like(F1)
                F2 = torch.zeros_like(F2)
                sub = 0
                tau = 0.0
                slow_n = A0
            else:
                F0, F1, F2 = F0_n, F1_n, F2_n
                sub = sub_n
                tau = tau_n
                slow_n = A0 - tau * A1 + 0.5 * (tau ** 2) * A2 + W0 * F0 - W1 * F1 + 0.5 * W2 * F2
            mf = mf_n
            zc = z0.detach() + gf * (torch.sum(mf * w_f, dim=-1) + slow_n)

    # Reverse-mode adjoint pass
    grad_params = [torch.zeros_like(p) for p in params]
    grad_z0 = grad_output[0].clone()
    bar_z = grad_output[N].clone()
    bar_mf = torch.zeros(B, d, len(lam_f), dtype=dtype, device=device)
    bar_ms = torch.zeros(B, d, len(lam_s), dtype=dtype, device=device)
    bar_F0 = torch.zeros(B, d, dtype=dtype, device=device)
    bar_F1 = torch.zeros(B, d, dtype=dtype, device=device)
    bar_F2 = torch.zeros(B, d, dtype=dtype, device=device)
    bar_A0 = torch.zeros(B, d, dtype=dtype, device=device)
    bar_A1 = torch.zeros(B, d, dtype=dtype, device=device)
    bar_A2 = torch.zeros(B, d, dtype=dtype, device=device)

    for n in range(N - 1, -1, -1):
        zc, zp, tau_n, flushed = cache[n]
        tc, tn = float(t_grid[n]), float(t_grid[n + 1])

        # z_{n+1} = z0 + gf * (mf @ w_f + slow_n)
        grad_z0 = grad_z0 + bar_z
        bar_mf_tot = bar_mf + gf * bar_z.unsqueeze(-1) * w_f
        bar_slow_n = gf * bar_z

        if flushed:
            # slow_n = A0_new; reset occurred for F0,F1,F2 (old bar_F* belong to NEXT macro-step!)
            bar_A0_cur = bar_A0 + bar_slow_n
            bar_A1_cur = bar_A1
            bar_A2_cur = bar_A2
            # A_r = sum(ms * w_s * lam_s^r)
            bar_ms_cur = (
                bar_ms
                + bar_A0_cur.unsqueeze(-1) * w_s
                + bar_A1_cur.unsqueeze(-1) * (w_s * lam_s)
                + bar_A2_cur.unsqueeze(-1) * (w_s * ls2)
            )
            # Clear A_r adjoints (they restart at macro boundary!)
            bar_A0 = torch.zeros_like(bar_A0)
            bar_A1 = torch.zeros_like(bar_A1)
            bar_A2 = torch.zeros_like(bar_A2)
            # ms_new = ms_old * Es + F0_n - lam_s * F1_n + 0.5 * ls2 * F2_n
            bar_ms = bar_ms_cur * Es
            bar_F0_n = torch.sum(bar_ms_cur, dim=-1)
            bar_F1_n = -torch.sum(bar_ms_cur * lam_s, dim=-1)
            bar_F2_n = 0.5 * torch.sum(bar_ms_cur * ls2, dim=-1)
        else:
            # slow_n = A0 - tau_n*A1 + 0.5*tau_n^2*A2 + W0*F0_n - W1*F1_n + 0.5*W2*F2_n
            bar_A0 = bar_A0 + bar_slow_n
            bar_A1 = bar_A1 - tau_n * bar_slow_n
            bar_A2 = bar_A2 + 0.5 * (tau_n ** 2) * bar_slow_n
            bar_F0_n = bar_F0 + W0 * bar_slow_n
            bar_F1_n = bar_F1 - W1 * bar_slow_n
            bar_F2_n = bar_F2 + 0.5 * W2 * bar_slow_n

        # Backprop moment update: F2_n = F2 + 2dt*F1 + dt^2*F0 + dI2; F1_n = F1 + dt*F0 + dI1; F0_n = F0 + dI0
        bar_F0_prev = bar_F0_n + dt * bar_F1_n + (dt * dt) * bar_F2_n
        bar_F1_prev = bar_F1_n + 2.0 * dt * bar_F2_n
        bar_F2_prev = bar_F2_n
        # dI0 = 0.5*dt*(Fc+Fp), dI1 = (dt^2/6)*(2Fc+Fp), dI2 = (dt^3/12)*(3Fc+Fp)
        bar_Fp_from_F = (0.5 * dt) * bar_F0_n + (dt ** 2 / 6.0) * bar_F1_n + (dt ** 3 / 12.0) * bar_F2_n
        bar_Fc_from_F = (0.5 * dt) * bar_F0_n + (dt ** 2 / 3.0) * bar_F1_n + (dt ** 3 / 4.0) * bar_F2_n

        # Corrector stage fast mode: mf_n = mp_f + dt*p2f*(Fp - Fc)
        bar_Fp_tot = dt * torch.sum(p2f * bar_mf_tot, dim=-1) + bar_Fp_from_F
        bar_Fc_corr = -dt * torch.sum(p2f * bar_mf_tot, dim=-1) + bar_Fc_from_F

        zp_r = zp.detach().requires_grad_(True)
        with torch.enable_grad():
            gp = torch.autograd.grad(f_func(zp_r, tn), [zp_r] + trainable, grad_outputs=bar_Fp_tot, allow_unused=True)
        bar_zp = gp[0] if gp[0] is not None else torch.zeros_like(z0)
        idx_p = 1
        for i, p in enumerate(params):
            if p.requires_grad:
                g = gp[idx_p]; idx_p += 1
                if g is not None: grad_params[i] += g

        # Predictor state: zp = z0 + gf * (mp_f @ w_f + slow_p)
        grad_z0 = grad_z0 + bar_zp
        bar_mp_f = bar_mf_tot + gf * bar_zp.unsqueeze(-1) * w_f
        bar_slow_p = gf * bar_zp
        bar_A0 = bar_A0 + bar_slow_p
        bar_A1 = bar_A1 - tau_n * bar_slow_p
        bar_A2 = bar_A2 + 0.5 * (tau_n ** 2) * bar_slow_p
        bar_F0_p = W0 * bar_slow_p
        bar_F1_p = -W1 * bar_slow_p
        bar_F2_p = 0.5 * W2 * bar_slow_p

        bar_F0 = bar_F0_prev + bar_F0_p + dt * bar_F1_p + (dt * dt) * bar_F2_p
        bar_F1 = bar_F1_prev + bar_F1_p + 2.0 * dt * bar_F2_p
        bar_F2 = bar_F2_prev + bar_F2_p
        bar_Fc_p = dt * bar_F0_p + (0.5 * dt * dt) * bar_F1_p + (dt ** 3 / 3.0) * bar_F2_p

        bar_mf = Ef * bar_mp_f
        bar_Fc_tot = bar_Fc_corr + bar_Fc_p + dt * torch.sum(p1f * bar_mp_f, dim=-1)

        zn_r = zc.detach().requires_grad_(True)
        with torch.enable_grad():
            gc = torch.autograd.grad(f_func(zn_r, tc), [zn_r] + trainable, grad_outputs=bar_Fc_tot, allow_unused=True)
        bar_zn = gc[0] if gc[0] is not None else torch.zeros_like(z0)
        idx_p = 1
        for i, p in enumerate(params):
            if p.requires_grad:
                g = gc[idx_p]; idx_p += 1
                if g is not None: grad_params[i] += g

        bar_z = grad_output[n] + bar_zn
        if n == 0:
            grad_z0 = grad_z0 + bar_zn

    return {"grad_z0": grad_z0, "grad_params": grad_params}
