"""
Phase XI-A: Independent Memory Projection Mathematical Audit.

Evaluates state-transfer operators R: R^{K^-} -> R^{K^+} on exact, independently
integrated historical forcing functions:
    m_k(t) = int_0^t exp(-lambda_k * (t - s)) * f(s) ds

Compares:
1. paper_unreg:   (G^+)^{-1} C           (Theorem 3.1 in paper/main.tex)
2. paper_reg:     (G^+ + sigma I)^{-1} C
3. derived_unreg: H (G^-)^{-1}           (First-principles primal/dual L2 projection)
4. impl_sigma1e8: H (G^- + 1e-8 I)^{-1}  (Current implementation in projection.py / .rs)
5. impl_sigma1e10:H (G^- + 1e-10 I)^{-1}
6. impl_sigma1e12:H (G^- + 1e-12 I)^{-1}
7. pinv_svd:      H pinv(G^-, rcond=1e-12)
8. naive_pad_trunc: identity/zero-pad/slice

Measures:
- Condition numbers kappa(G^-) and kappa(G^+)
- Absolute and relative memory state error ||m^+_hat - m^+_exact|| / ||m^+_exact||
- Fractional convolution reconstruction error |M^+_hat - M^+_exact| / |M^+_exact|
- Instantaneous jump discontinuity |M^+_hat - M^-_exact| / |M^-_exact|
- Loss of discarded history under prune-then-expand (32 -> 8 -> 32)
"""

import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import matplotlib.pyplot as plt
import numpy as np
import scipy.integrate as integrate
import scipy.special as sp

from core.soe.dyadic_quadrature import DyadicSOEGenerator


def make_forcings(seed: int = 2026):
    rng = np.random.default_rng(seed)
    coeffs = rng.normal(0.0, 1.0, size=6)
    freqs = np.array([1.0, 2.3, 4.1, 7.5, 11.2, 16.0])

    return {
        "constant": lambda s: 1.0,
        "polynomial": lambda s: 1.0 + 0.5 * s - 0.3 * (s ** 2) + 0.05 * (s ** 3),
        "exponential": lambda s: np.exp(-0.8 * s),
        "sinusoidal": lambda s: np.sin(3.0 * s),
        "multiscale_osc": lambda s: np.sin(1.2 * s) + 0.5 * np.cos(15.0 * s),
        "localized_pulse": lambda s: np.exp(-(((s - 1.2) / 0.08) ** 2)) + 0.8 * np.exp(-(((s - 3.5) / 0.08) ** 2)),
        "rapid_step": lambda s: np.tanh(25.0 * (s - 2.0)),
        "random_smooth": lambda s: float(np.sum(coeffs * np.sin(freqs * s + 0.3))),
    }


def integrate_exact_memory(lambdas: np.ndarray, f_fn, t: float) -> np.ndarray:
    """Independently computes m_k(t) = int_0^t exp(-lambda_k * (t - s)) f(s) ds using adaptive quadrature."""
    m = np.zeros(len(lambdas), dtype=np.float64)
    for k, lam in enumerate(lambdas):
        # For very large lambda * t, integral concentrates near s = t
        a = max(0.0, t - 40.0 / lam) if lam * t > 40.0 else 0.0
        val, _ = integrate.quad(
            lambda s: np.exp(-lam * (t - s)) * f_fn(s),
            a,
            t,
            epsabs=1e-13,
            epsrel=1e-12,
            limit=200,
        )
        m[k] = val
    return m


def integrate_exact_fractional_conv(beta: float, f_fn, t: float) -> float:
    """Independently computes M_exact(t) = 1/Gamma(beta) * int_0^t (t - s)^{beta - 1} f(s) ds."""
    # Substitution u = (t - s)^beta => du = -beta (t-s)^{beta-1} ds
    # Reduces singular integral to smooth integral over u in [0, t^beta]
    u_max = t ** beta
    val, _ = integrate.quad(
        lambda u: f_fn(t - (u ** (1.0 / beta))),
        0.0,
        u_max,
        epsabs=1e-13,
        epsrel=1e-12,
        limit=200,
    )
    return val / (beta * sp.gamma(beta))


def build_operators(lam_old: np.ndarray, lam_new: np.ndarray, t_eval: float, t_horizon: float):
    k_old = len(lam_old)
    k_new = len(lam_new)

    def fin_gram(l1: np.ndarray, l2: np.ndarray, t: float) -> np.ndarray:
        s = l1[:, None] + l2[None, :]
        st = s * t
        return np.where(
            st < 1e-6,
            t * (1.0 - 0.5 * st + (st ** 2) / 6.0 - (st ** 3) / 24.0),
            (1.0 - np.exp(-st)) / s,
        )

    g_minus = 1.0 / (lam_old[:, None] + lam_old[None, :])
    g_plus = 1.0 / (lam_new[:, None] + lam_new[None, :])
    h_mat = 1.0 / (lam_new[:, None] + lam_old[None, :])  # C_{j,k} = H_{j,k}

    g_minus_t = fin_gram(lam_old, lam_old, t_eval)
    h_mat_t = fin_gram(lam_new, lam_old, t_eval)
    dmax_t = float(np.max(np.diag(g_minus_t)))

    g_minus_big_t = fin_gram(lam_old, lam_old, t_horizon)
    h_mat_big_t = fin_gram(lam_new, lam_old, t_horizon)
    dmax_big_t = float(np.max(np.diag(g_minus_big_t)))

    ops = {}

    # 1. Paper unregularized: R = (G^+)^{-1} H (shape K^+ x K^-)
    try:
        ops["paper_unreg"] = np.linalg.solve(g_plus, h_mat)
    except np.linalg.LinAlgError:
        ops["paper_unreg"] = np.linalg.pinv(g_plus) @ h_mat

    # 2. Paper regularized: (G^+ + 1e-8 I)^{-1} H
    ops["paper_reg_1e8"] = np.linalg.solve(g_plus + 1e-8 * np.eye(k_new), h_mat)

    # 3. Derived unregularized on L2[0, inf): R = H (G^-)^{-1}
    try:
        ops["derived_inf_unreg"] = np.linalg.solve(g_minus, h_mat.T).T
    except np.linalg.LinAlgError:
        ops["derived_inf_unreg"] = h_mat @ np.linalg.pinv(g_minus)

    # 4-5. Legacy codebase H (G^- + sigma I)^{-1} on L2[0, inf)
    for sig, name in [(1e-8, "impl_inf_sigma_1e8"), (1e-12, "impl_inf_sigma_1e12")]:
        ops[name] = np.linalg.solve(g_minus + sig * np.eye(k_old), h_mat.T).T

    # 6. Derived finite-horizon L2[0, t_eval] operators
    ops["fin_t_unreg"] = np.linalg.solve(g_minus_t, h_mat_t.T).T
    ops["fin_t_rel_1e10"] = np.linalg.solve(g_minus_t + 1e-10 * dmax_t * np.eye(k_old), h_mat_t.T).T
    ops["fin_t_rel_1e8"] = np.linalg.solve(g_minus_t + 1e-8 * dmax_t * np.eye(k_old), h_mat_t.T).T
    ops["fin_t_pinv_1e10"] = h_mat_t @ np.linalg.pinv(g_minus_t, rcond=1e-10)

    # 7. Fixed horizon L2[0, T]
    ops["fin_T_rel_1e10"] = np.linalg.solve(g_minus_big_t + 1e-10 * dmax_big_t * np.eye(k_old), h_mat_big_t.T).T

    # 8. Naive zero-padding / truncation
    r_naive = np.zeros((k_new, k_old), dtype=np.float64)
    k_min = min(k_new, k_old)
    r_naive[:k_min, :k_min] = np.eye(k_min)
    ops["naive_pad_trunc"] = r_naive

    cond_info = {
        "cond_g_minus_inf": float(np.linalg.cond(g_minus)),
        "cond_g_plus_inf": float(np.linalg.cond(g_plus)),
        "cond_g_minus_fin_t": float(np.linalg.cond(g_minus_t)),
        "cond_g_minus_fin_t_reg10": float(np.linalg.cond(g_minus_t + 1e-10 * dmax_t * np.eye(k_old))),
        "min_eig_g_minus_inf": float(np.min(np.linalg.eigvalsh(g_minus))),
        "max_eig_g_minus_inf": float(np.max(np.linalg.eigvalsh(g_minus))),
    }
    return ops, cond_info


def run_phase11a_audit():
    os.makedirs("results", exist_ok=True)
    os.makedirs("paper/figures", exist_ok=True)

    beta = 0.75
    delta_t = 0.01
    T = 5.0
    t_eval = 4.0
    gen = DyadicSOEGenerator(gl_order=4)
    forcings = make_forcings()

    transitions = [
        ("4->8", 4, 8, 1e-3, 1e-3),
        ("8->16", 8, 16, 1e-3, 1e-3),
        ("16->32", 16, 32, 1e-3, 1e-3),
        ("32->16", 32, 16, 1e-3, 1e-3),
        ("16->8", 16, 8, 1e-3, 1e-3),
        ("8->4", 8, 4, 1e-3, 1e-3),
        ("12->12_shift", 12, 12, 1e-2, 1e-5),
    ]

    # Precompute exact states and SOE representations
    soe_cache = {}
    exact_m_cache = {}
    exact_conv_cache = {}
    gamma_beta = float(sp.gamma(beta))

    for f_name, f_fn in forcings.items():
        exact_conv_cache[f_name] = integrate_exact_fractional_conv(beta, f_fn, t_eval)

    for label, k_old, k_new, tol_old, tol_new in transitions:
        for k_val, tol_val in [(k_old, tol_old), (k_new, tol_new)]:
            key = (k_val, tol_val)
            if key not in soe_cache:
                soe = gen.generate(beta=beta, delta_t=delta_t, T=T, tol=tol_val, num_modes=k_val)
                soe_cache[key] = soe
                exact_m_cache[key] = {
                    f_name: integrate_exact_memory(soe.lambdas, f_fn, t_eval)
                    for f_name, f_fn in forcings.items()
                }

    print("\n" + "=" * 92)
    print("  PHASE XI-A: RIGOROUS MEMORY PROJECTION MATHEMATICAL AUDIT")
    print("=" * 92)

    transition_summaries = []

    for label, k_old, k_new, tol_old, tol_new in transitions:
        soe_old = soe_cache[(k_old, tol_old)]
        soe_new = soe_cache[(k_new, tol_new)]

        ops, cond_info = build_operators(soe_old.lambdas, soe_new.lambdas, t_eval, T)

        op_metrics = {}
        for op_name, R in ops.items():
            state_rel_errs = []
            conv_rel_errs = []
            jump_disconts = []
            conv_vs_true_frac_errs = []

            t0 = time.perf_counter()
            for _ in range(50):
                _ = R @ exact_m_cache[(k_old, tol_old)]["constant"]
            apply_us = (time.perf_counter() - t0) / 50.0 * 1e6

            for f_name in forcings:
                m_old = exact_m_cache[(k_old, tol_old)][f_name]
                m_new_exact = exact_m_cache[(k_new, tol_new)][f_name]
                m_new_hat = R @ m_old

                rel_state_err = float(np.linalg.norm(m_new_hat - m_new_exact) / max(np.linalg.norm(m_new_exact), 1e-15))
                state_rel_errs.append(rel_state_err)

                conv_old = float(np.dot(soe_old.weights, m_old) / gamma_beta)
                conv_new_exact = float(np.dot(soe_new.weights, m_new_exact) / gamma_beta)
                conv_new_hat = float(np.dot(soe_new.weights, m_new_hat) / gamma_beta)
                frac_exact = exact_conv_cache[f_name]

                conv_err = abs(conv_new_hat - conv_new_exact) / max(abs(conv_new_exact), 1e-15)
                jump_disc = abs(conv_new_hat - conv_old) / max(abs(conv_old), 1e-15)
                vs_true_err = abs(conv_new_hat - frac_exact) / max(abs(frac_exact), 1e-15)

                conv_rel_errs.append(conv_err)
                jump_disconts.append(jump_disc)
                conv_vs_true_frac_errs.append(vs_true_err)

            op_metrics[op_name] = {
                "mean_state_rel_err": float(np.mean(state_rel_errs)),
                "max_state_rel_err": float(np.max(state_rel_errs)),
                "mean_conv_rel_err": float(np.mean(conv_rel_errs)),
                "max_conv_rel_err": float(np.max(conv_rel_errs)),
                "mean_jump_discont": float(np.mean(jump_disconts)),
                "mean_vs_true_frac_err": float(np.mean(conv_vs_true_frac_errs)),
                "r_spectral_norm": float(np.linalg.norm(R, 2)),
                "r_frobenius_norm": float(np.linalg.norm(R)),
                "apply_time_us": float(apply_us),
            }

        transition_summaries.append({
            "transition": label,
            "k_old": k_old,
            "k_new": k_new,
            "cond_info": cond_info,
            "operators": op_metrics,
        })

        print(f"\nTransition {label} | cond_inf={cond_info['cond_g_minus_inf']:.2e}, cond_fin_reg10={cond_info['cond_g_minus_fin_t_reg10']:.2e}")
        print(f"  {'Operator':<20} | {'State Err Mean':<14} | {'State Err Max':<14} | {'Conv Err Mean':<14} | {'Jump Disc':<12} | {'||R||_2':<10}")
        print("  " + "-" * 90)
        for op_name in ["paper_unreg", "impl_inf_sigma_1e8", "fin_t_unreg", "fin_t_rel_1e10", "fin_t_rel_1e8", "fin_T_rel_1e10", "naive_pad_trunc"]:
            m = op_metrics[op_name]
            print(f"  {op_name:<20} | {m['mean_state_rel_err']:<14.3e} | {m['max_state_rel_err']:<14.3e} | {m['mean_conv_rel_err']:<14.3e} | {m['mean_jump_discont']:<12.3e} | {m['r_spectral_norm']:<10.2e}")

    # Repeated cycle test: 8 -> 16 -> 32 -> 16 -> 8 -> 16 -> 32 (irreversibility of pruning)
    cycle_k = [8, 16, 32, 16, 8, 16, 32]
    cycle_results = {}
    for op_name in ["paper_unreg", "impl_inf_sigma_1e8", "fin_t_rel_1e10", "fin_T_rel_1e10"]:
        per_forcing = {}
        for f_name in ["constant", "multiscale_osc", "localized_pulse"]:
            m_curr = exact_m_cache[(8, 1e-3)][f_name].copy()
            errs = []
            for idx in range(len(cycle_k) - 1):
                k_a, k_b = cycle_k[idx], cycle_k[idx + 1]
                soe_a = soe_cache[(k_a, 1e-3)]
                soe_b = soe_cache[(k_b, 1e-3)]
                ops_step, _ = build_operators(soe_a.lambdas, soe_b.lambdas, t_eval, T)
                R_step = ops_step[op_name]
                m_curr = R_step @ m_curr
                m_ref = exact_m_cache[(k_b, 1e-3)][f_name]
                errs.append(float(np.linalg.norm(m_curr - m_ref) / max(np.linalg.norm(m_ref), 1e-15)))
            per_forcing[f_name] = errs
        cycle_results[op_name] = per_forcing

    print("\n--- Repeated Cycle 8 -> 16 -> 32 -> 16 -> 8 -> 16 -> 32 (Multiscale Osc State Rel Error) ---")
    for op_name, pf in cycle_results.items():
        errs_str = ", ".join(f"{e:.2e}" for e in pf["multiscale_osc"])
        print(f"  {op_name:<20}: [{errs_str}]")

    # Prune-then-expand irreversibility test: 32 -> 8 -> 32 vs direct 32
    m32_pulse = exact_m_cache[(32, 1e-3)]["localized_pulse"]
    soe32 = soe_cache[(32, 1e-3)]
    soe8 = soe_cache[(8, 1e-3)]
    ops_32_8, _ = build_operators(soe32.lambdas, soe8.lambdas, t_eval, T)
    ops_8_32, _ = build_operators(soe8.lambdas, soe32.lambdas, t_eval, T)
    m8_from_32 = ops_32_8["fin_t_rel_1e10"] @ m32_pulse
    m32_recovered = ops_8_32["fin_t_rel_1e10"] @ m8_from_32
    irrec_err = float(np.linalg.norm(m32_recovered - m32_pulse) / np.linalg.norm(m32_pulse))
    print(f"\nIrreversibility (32 -> 8 -> 32 on localized_pulse, L2[0,t]): {irrec_err:.4e}")

    # Generate light-mode summary plot
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 4.9))
    fig.patch.set_facecolor("white")

    labels = [t["transition"] for t in transition_summaries]
    x = np.arange(len(labels))
    op_keys = [
        ("paper_unreg", r"Paper Eq. $(G^+)^{-1}C$ ($L_2[0,\infty)$)", "#dc2626", "--o"),
        ("impl_inf_sigma_1e8", r"Legacy Impl. $H(G^-+10^{-8}I)^{-1}$ ($L_2[0,\infty)$)", "#ea580c", "-s"),
        ("fin_T_rel_1e10", r"Fixed Horizon $L_2[0,T]$ ($\sigma_{\mathrm{rel}}=10^{-10}$)", "#2563eb", "-^"),
        ("fin_t_rel_1e10", r"Exact Support $L_2[0,t_j]$ ($\sigma_{\mathrm{rel}}=10^{-10}$)", "#059669", "-D"),
        ("naive_pad_trunc", "Naive Zero-Pad/Trunc", "#64748b", ":x"),
    ]

    ax1.set_facecolor("white")
    for k, lbl, col, fmt in op_keys:
        vals = [t["operators"][k]["mean_state_rel_err"] for t in transition_summaries]
        ax1.semilogy(x, vals, fmt, color=col, lw=1.9, ms=5.5, label=lbl)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=25, fontsize=8.5, color="#1e293b")
    ax1.set_ylabel("Mean Relative State Error", fontsize=10.5, color="#0f172a")
    ax1.set_title("(a) Memory State Transfer Error", fontsize=11, fontweight="bold", color="#0f172a")
    ax1.grid(True, which="both", ls=":", color="#cbd5e1", alpha=0.6)
    ax1.tick_params(colors="#1e293b")
    ax1.legend(facecolor="white", edgecolor="#cbd5e1", fontsize=7.5, loc="best")

    ax2.set_facecolor("white")
    for k, lbl, col, fmt in op_keys:
        vals = [t["operators"][k]["mean_conv_rel_err"] for t in transition_summaries]
        ax2.semilogy(x, vals, fmt, color=col, lw=1.9, ms=5.5, label=lbl)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=25, fontsize=8.5, color="#1e293b")
    ax2.set_ylabel("Mean Relative Convolution Error", fontsize=10.5, color="#0f172a")
    ax2.set_title("(b) Fractional Convolution Error", fontsize=11, fontweight="bold", color="#0f172a")
    ax2.grid(True, which="both", ls=":", color="#cbd5e1", alpha=0.6)
    ax2.tick_params(colors="#1e293b")

    ax3.set_facecolor("white")
    cond_inf = [t["cond_info"]["cond_g_minus_inf"] for t in transition_summaries]
    cond_fin_reg = [t["cond_info"]["cond_g_minus_fin_t_reg10"] for t in transition_summaries]
    ax3.semilogy(x, cond_inf, "-o", color="#dc2626", lw=2.0, label=r"$\kappa(G^-_{L_2[0,\infty)})$ (Unbounded)")
    ax3.semilogy(x, cond_fin_reg, "-D", color="#059669", lw=2.0, label=r"$\kappa(G^-_{L_2[0,t]} + 10^{-10} d_{\max} I)$")
    ax3.set_xticks(x)
    ax3.set_xticklabels(labels, rotation=25, fontsize=8.5, color="#1e293b")
    ax3.set_ylabel("Condition Number", fontsize=10.5, color="#0f172a")
    ax3.set_title("(c) Gram Conditioning: Unbounded vs Finite", fontsize=11, fontweight="bold", color="#0f172a")
    ax3.grid(True, which="both", ls=":", color="#cbd5e1", alpha=0.6)
    ax3.tick_params(colors="#1e293b")
    ax3.legend(facecolor="white", edgecolor="#cbd5e1", fontsize=8.5)

    plt.tight_layout()
    plot_path = os.path.join("results", "phase11a_projection_audit.png")
    fig_path = os.path.join("paper", "figures", "phase11a_projection_audit.png")
    plt.savefig(plot_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.savefig(fig_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()

    out_json = {
        "beta": beta,
        "delta_t": delta_t,
        "T": T,
        "t_eval": t_eval,
        "forcings": list(forcings.keys()),
        "transitions": transition_summaries,
        "cycle_8_16_32_16_8_16_32": cycle_results,
        "irreversibility_32_8_32_pulse": irrec_err,
    }
    json_path = os.path.join("results", "phase11a_projection_audit.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(out_json, f, indent=2)

    print(f"\n[Saved] {plot_path}")
    print(f"[Saved] {fig_path}")
    print(f"[Saved] {json_path}")


if __name__ == "__main__":
    run_phase11a_audit()
