"""
Phase XII-F: Robust Fractional Kernel Approximation Across beta in [0.05, 0.99].

Evaluates:
  beta in {0.05, 0.10, 0.20, 0.30, 0.50, 0.70, 0.85, 0.90, 0.95, 0.99}

Compares Phase XI GL-4 Dyadic SOE (1e-15 clamp floor) against Phase XII
Hybrid Local-History (L=8) + Nested Log-Laplace Trapezoidal SOE with Exact
lambda_0 = 0 Infrared Remainder Mode.

Independently validates against exact analytical Mittag-Leffler solutions.
"""

import json
import math
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import matplotlib.pyplot as plt
import numpy as np

from core.fractional.mittag_leffler import mittag_leffler
from core.rust_backend import _adamem_rs
from core.soe.dyadic_quadrature import DyadicSOEGenerator
from core.soe.hierarchical_soe import HybridLocalDistantSolver, NestedTrapezoidalSOE


def main():
    print("=" * 95)
    print("PHASE XII-F: ROBUST FRACTIONAL KERNEL ACROSS beta in [0.05, 0.99]")
    print("=" * 95)

    betas = [0.05, 0.10, 0.20, 0.30, 0.50, 0.70, 0.85, 0.90, 0.95, 0.99]
    T = 5.0
    N = 250
    dt = T / N
    L = 8
    delta = L * dt
    t_grid = np.linspace(0.0, T, N + 1, dtype=np.float64)
    taus_full = np.geomspace(dt, T, 500)
    taus_dist = np.geomspace(delta, T, 500)
    gen_gl = DyadicSOEGenerator()

    rows = []
    for beta in betas:
        gf = 1.0 / math.gamma(beta)
        k_ex_full = (taus_full ** (beta - 1.0)) * gf
        k_ex_dist = (taus_dist ** (beta - 1.0)) * gf

        # Phase XI GL-4 (K=32, tol=1e-4)
        soe_gl = gen_gl.generate(beta=beta, delta_t=dt, T=T, tol=1e-4, num_modes=32)
        k_gl = gf * np.sum(soe_gl.weights[:, None] * np.exp(-soe_gl.lambdas[:, None] * taus_full[None, :]), axis=0)
        ker_err_gl = float(np.max(np.abs(k_gl - k_ex_full) / k_ex_full))

        # Phase XII Hybrid Local+Distant Nested SOE + IR mode (K~25)
        hier = NestedTrapezoidalSOE(beta=beta, delta=delta, T=T, tol=1e-6, base_intervals=24, include_ir_mode=True)
        lv = hier.build_level(0, damp_delta=0.0)
        k_p12 = gf * (lv.weights @ np.exp(-lv.lambdas[:, None] * taus_dist[None, :]) + lv.w0_ir)
        ker_err_p12 = float(np.max(np.abs(k_p12 - k_ex_dist) / k_ex_dist))
        # Also integrated kernel error over [delta, T]
        int_err_p12 = float(np.trapezoid(np.abs(k_p12 - k_ex_dist), taus_dist)) if hasattr(np, "trapezoid") else float(np.trapz(np.abs(k_p12 - k_ex_dist), taus_dist))

        # Analytical Mittag-Leffler trajectory error (for beta >= 0.20 where power series converges cleanly)
        arg = -1.0 * (t_grid ** beta)
        z_exact = mittag_leffler(alpha=beta, beta=1.0, z=arg)[:, None]
        z_gl = _adamem_rs.solve_system_fixed("mittag_leffler", {"decay_rate": 1.0}, beta, 32, np.array([1.0]), t_grid, 1e-4)
        hyb = HybridLocalDistantSolver(beta=beta, dt=dt, T=T, local_steps=L, tol=1e-6, level=0, base_intervals=24, include_ir_mode=True)
        z_p12 = hyb.solve(lambda zv, t: -zv, np.array([1.0]), N)

        traj_err_gl = float(np.max(np.abs(z_gl - z_exact)))
        traj_err_p12 = float(np.max(np.abs(z_p12 - z_exact)))
        # Exclude t=0 exact singularity jump error on interior t >= delta
        int_traj_gl = float(np.max(np.abs(z_gl[L:] - z_exact[L:])))
        int_traj_p12 = float(np.max(np.abs(z_p12[L:] - z_exact[L:])))

        rows.append({
            "beta": beta,
            "k_gl4": 32,
            "k_p12_active": len(hyb.lambdas),
            "ker_rel_err_gl4": ker_err_gl,
            "ker_rel_err_p12": ker_err_p12,
            "ker_int_err_p12": int_err_p12,
            "traj_max_err_gl4": traj_err_gl,
            "traj_max_err_p12": traj_err_p12,
            "interior_max_err_gl4": int_traj_gl,
            "interior_max_err_p12": int_traj_p12,
            "w0_ir": float(lv.w0_ir),
            "lam_min_p12": float(lv.lam_min),
            "lam_max_p12": float(lv.lam_max),
        })
        print(
            f"  beta={beta:.2f} | ker_GL4={ker_err_gl:.2e} -> ker_P12={ker_err_p12:.2e} "
            f"| K_p12={len(hyb.lambdas):2d} | int_traj GL4={int_traj_gl:.2e} -> P12={int_traj_p12:.2e} "
            f"({int_traj_gl/max(int_traj_p12,1e-15):6.1f}x)"
        )

    # Also test discretization convergence for beta=0.50, 0.75, 0.95 across N in [100, 200, 400, 800]
    conv = {}
    for beta_c in [0.50, 0.75, 0.95]:
        c_list = []
        for N_c in [100, 200, 400, 800]:
            dt_c = T / N_c
            tg_c = np.linspace(0.0, T, N_c + 1)
            zx = mittag_leffler(alpha=beta_c, beta=1.0, z=-(tg_c ** beta_c))[:, None]
            hyb_c = HybridLocalDistantSolver(beta=beta_c, dt=dt_c, T=T, local_steps=8, tol=1e-7, level=0, base_intervals=32, include_ir_mode=True)
            zp = hyb_c.solve(lambda zv, t: -zv, np.array([1.0]), N_c)
            c_list.append({"N": N_c, "max_err": float(np.max(np.abs(zp - zx))), "interior_err": float(np.max(np.abs(zp[8:] - zx[8:])))})
        slope_all = float(np.polyfit(np.log([x["N"] for x in c_list]), np.log([x["max_err"] for x in c_list]), 1)[0])
        slope_int = float(np.polyfit(np.log([x["N"] for x in c_list]), np.log([x["interior_err"] for x in c_list]), 1)[0])
        conv[str(beta_c)] = {"points": c_list, "slope_global": slope_all, "slope_interior": slope_int}
        print(f"  Conv beta={beta_c:.2f}: global_slope={slope_all:.2f}, interior_slope={slope_int:.2f}")

    payload = {"beta_sweep": rows, "convergence": conv}
    os.makedirs("results", exist_ok=True)
    os.makedirs("paper/figures", exist_ok=True)
    with open("results/phase12f_robust_kernel.json", "w") as fp:
        json.dump(payload, fp, indent=2)

    # White-background 2-panel Publication Figure
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    fig.patch.set_facecolor("white")
    for ax in axes:
        ax.set_facecolor("white")
        ax.grid(True, which="both", ls=":", color="#cbd5e1", alpha=0.6)
        ax.tick_params(colors="#1e293b", which="both")
        for sp_l in ax.spines.values():
            sp_l.set_color("#94a3b8")

    ax = axes[0]
    bs = [r["beta"] for r in rows]
    ax.semilogy(bs, [r["ker_rel_err_gl4"] for r in rows], "o--", color="#dc2626", lw=1.8, label="Phase XI GL-4 (K=32, 1e-15 clamp)")
    ax.semilogy(bs, [r["ker_rel_err_p12"] for r in rows], "s-", color="#059669", lw=1.9, label="Phase XII Hybrid L=8 + IR Mode (K~25)")
    ax.set_title("A. Kernel Rel Error Across beta in [0.05, 0.99]", color="#0f172a", fontweight="bold", fontsize=11)
    ax.set_xlabel("Fractional Order beta", color="#1e293b")
    ax.set_ylabel("Max Relative Kernel Error", color="#1e293b")
    ax.legend(facecolor="white", edgecolor="#cbd5e1", fontsize=8.5)

    ax = axes[1]
    ax.semilogy(bs, [r["interior_max_err_gl4"] for r in rows], "o--", color="#dc2626", lw=1.8, label="Phase XI GL-4 (K=32)")
    ax.semilogy(bs, [r["interior_max_err_p12"] for r in rows], "s-", color="#2563eb", lw=1.9, label="Phase XII Hybrid L=8 + IR Mode")
    ax.set_title("B. Exact Mittag-Leffler Error (Interior t >= 8dt)", color="#0f172a", fontweight="bold", fontsize=11)
    ax.set_xlabel("Fractional Order beta", color="#1e293b")
    ax.set_ylabel("Max Abs Error vs Exact E_beta(-t^beta)", color="#1e293b")
    ax.legend(facecolor="white", edgecolor="#cbd5e1", fontsize=8.5)

    plt.tight_layout()
    plt.savefig("results/phase12f_robust_kernel.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.savefig("paper/figures/phase12f_robust_kernel.png", dpi=300, bbox_inches="tight", facecolor="white")
    print("\nSaved results/phase12f_robust_kernel.json and light-mode figures.")


if __name__ == "__main__":
    main()
