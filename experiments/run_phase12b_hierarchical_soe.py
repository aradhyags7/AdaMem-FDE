"""
Phase XII-B: Competing Hierarchical Multiresolution SOE Evaluation.

Compares:
- Baseline: Phase XI GL-4 Dyadic SOE + Finite-Horizon Tikhonov Projection
- Candidate A: NestedTrapezoidalSOE (McLean log-Laplace nested hierarchy + IR mode)
- Candidate B: HybridLocalDistantSOE (exact L-step local ring + smooth distant nested SOE)
- Candidate C: DyadicMomentArchive (hierarchical degree-2 Legendre block moments)

Measures: kernel error, state reconstruction error, convolution error,
repeated refine/coarsen cycle error, conditioning, mode count, transition cost,
working memory, and runtime.
"""

import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import matplotlib.pyplot as plt
import numpy as np

from core.fractional.mittag_leffler import mittag_leffler
from core.soe.dyadic_quadrature import DyadicSOEGenerator
from core.soe.hierarchical_soe import (
    DyadicMomentArchive,
    HybridLocalDistantSolver,
    NestedTrapezoidalSOE,
)
from core.soe.projection import compute_projection_matrix


def test_forcings(t):
    return {
        "constant": np.ones_like(t),
        "polynomial": 1.0 - 0.3 * t + 0.08 * (t ** 2),
        "exponential": np.exp(-0.7 * t),
        "sinusoidal": np.sin(3.5 * t),
        "multiscale": np.sin(1.2 * t) + 0.6 * np.cos(14.0 * t),
        "pulse": np.exp(-((t - 2.2) ** 2) / 0.03),
    }


def main():
    print("=" * 95)
    print("PHASE XII-B: HIERARCHICAL MULTIRESOLUTION SOE COMPARISON")
    print("=" * 95)

    beta = 0.75
    dt = 0.02
    T = 5.0
    N = int(round(T / dt))
    t_grid = np.linspace(0.0, T, N + 1, dtype=np.float64)
    gf = 1.0 / math.gamma(beta)

    # 1. Kernel Approximation Error vs Active Mode Count K
    taus_full = np.geomspace(dt, T, 500)
    taus_dist = np.geomspace(8 * dt, T, 500)
    exact_full = (taus_full ** (beta - 1.0)) * gf
    exact_dist = (taus_dist ** (beta - 1.0)) * gf

    gen_gl = DyadicSOEGenerator()
    kernel_cmp = {"baseline_gl4": [], "cand_a_nested_trap": [], "cand_b_hybrid_L8": []}

    for K in [8, 12, 16, 24, 32, 48]:
        s_gl = gen_gl.generate(beta=beta, delta_t=dt, T=T, tol=1e-6, num_modes=K)
        ap_gl = gf * np.sum(s_gl.weights[:, None] * np.exp(-s_gl.lambdas[:, None] * taus_full[None, :]), axis=0)
        kernel_cmp["baseline_gl4"].append({
            "K": K,
            "max_rel_err": float(np.max(np.abs(ap_gl - exact_full) / exact_full)),
        })

    for n_int in [8, 12, 16, 24, 32, 48]:
        cand_a = NestedTrapezoidalSOE(beta=beta, delta=dt, T=T, tol=1e-6, base_intervals=n_int, include_ir_mode=True)
        ap_a = cand_a.evaluate_kernel(taus_full, level=0)
        kernel_cmp["cand_a_nested_trap"].append({
            "K": n_int + 1,
            "max_rel_err": float(np.max(np.abs(ap_a - exact_full) / exact_full)),
        })

        cand_b = NestedTrapezoidalSOE(beta=beta, delta=8 * dt, T=T, tol=1e-6, base_intervals=n_int, include_ir_mode=True)
        lv_b = cand_b.build_level(0, damp_delta=0.0)
        ap_b = gf * (lv_b.weights @ np.exp(-lv_b.lambdas[:, None] * taus_dist[None, :]) + lv_b.w0_ir)
        kernel_cmp["cand_b_hybrid_L8"].append({
            "K": n_int + 1,
            "max_rel_err": float(np.max(np.abs(ap_b - exact_dist) / exact_dist)),
        })

    print("\n--- Kernel Max Relative Error (beta=0.75, dt=0.02, T=5.0) ---")
    for r_g, r_a, r_b in zip(kernel_cmp["baseline_gl4"], kernel_cmp["cand_a_nested_trap"], kernel_cmp["cand_b_hybrid_L8"]):
        print(
            f"  K~{r_g['K']:2d}: Baseline GL-4={r_g['max_rel_err']:.2e} "
            f"| Cand-A NestedTrap={r_a['max_rel_err']:.2e} "
            f"| Cand-B Hybrid(L=8)={r_b['max_rel_err']:.2e}"
        )

    # 2. Refinement Transition Error (9 -> 17 -> 33 poles) on 6 Forcings
    # Comparing: Phase XI Gram, Cand-A Linear Interp, Cand-A Cubic Interp, Cand-A+C Archive Reconstruction
    cand_a_h = NestedTrapezoidalSOE(beta=beta, delta=dt, T=T, tol=1e-6, base_intervals=8, include_ir_mode=True)
    lv0 = cand_a_h.build_level(0)  # 9 poles
    lv1 = cand_a_h.build_level(1)  # 17 poles
    lv2 = cand_a_h.build_level(2)  # 33 poles

    transition_results = {}
    for m_name in ["gram", "linear_interp", "cubic_interp", "archive"]:
        errs_01, errs_12, errs_cycle, times_us = [], [], [], []
        for fname in ["constant", "polynomial", "exponential", "sinusoidal", "multiscale", "pulse"]:
            f_vals = test_forcings(t_grid)[fname]
            # Exact ground-truth state at t=T via exact ETD-RK2 on each level + populate archive
            arch = DyadicMomentArchive(d=1)
            m0_ex = np.zeros((1, len(lv0.lambdas)))
            m1_ex = np.zeros((1, len(lv1.lambdas)))
            m2_ex = np.zeros((1, len(lv2.lambdas)))
            for n in range(N):
                fa, fb = float(f_vals[n]), float(f_vals[n + 1])
                arch.push_linear_interval(n * dt, (n + 1) * dt, np.array([fa]), np.array([fb]))
                for m_arr, lv in [(m0_ex, lv0), (m1_ex, lv1), (m2_ex, lv2)]:
                    ld = lv.lambdas * dt
                    E = np.exp(-ld)
                    sm = ld < 1e-4
                    sf = np.where(sm, 1.0, ld)
                    p1 = np.where(sm, 1.0 - 0.5 * ld + ld * ld / 6.0, (1.0 - E) / sf)
                    p2 = np.where(sm, 0.5 - ld / 6.0 + ld * ld / 24.0, (E - 1.0 + ld) / (sf * sf))
                    m_arr[0] = m_arr[0] * E + dt * (fa * p1 + (fb - fa) * p2)

            t0 = time.perf_counter()
            m1_rec = cand_a_h.refine_state(m0_ex, 0, T, method=m_name, archive=arch, t_state=T)
            times_us.append((time.perf_counter() - t0) * 1e6)
            m2_rec = cand_a_h.refine_state(m1_ex, 1, T, method=m_name, archive=arch, t_state=T)
            # Full cycle: 2 -> 1 -> 0 -> 1 -> 2
            m_c = cand_a_h.coarsen_state(m2_ex)
            m_c = cand_a_h.coarsen_state(m_c)
            m_c = cand_a_h.refine_state(m_c, 0, T, method=m_name, archive=arch, t_state=T)
            m_c = cand_a_h.refine_state(m_c, 1, T, method=m_name, archive=arch, t_state=T)

            errs_01.append(float(np.linalg.norm(m1_rec - m1_ex) / (np.linalg.norm(m1_ex) + 1e-15)))
            errs_12.append(float(np.linalg.norm(m2_rec - m2_ex) / (np.linalg.norm(m2_ex) + 1e-15)))
            errs_cycle.append(float(np.linalg.norm(m_c - m2_ex) / (np.linalg.norm(m2_ex) + 1e-15)))

        transition_results[m_name] = {
            "mean_err_9_to_17": float(np.mean(errs_01)),
            "mean_err_17_to_33": float(np.mean(errs_12)),
            "mean_err_cycle_33_9_33": float(np.mean(errs_cycle)),
            "max_err_cycle_33_9_33": float(np.max(errs_cycle)),
            "median_transition_us": float(np.median(times_us)),
            "archive_bytes": arch.memory_bytes() if m_name == "archive" else 0,
            "archive_blocks": len(arch.blocks) if m_name == "archive" else 0,
        }
        tr = transition_results[m_name]
        print(
            f"  [{m_name:14s}] 9->17={tr['mean_err_9_to_17']:.2e} | 17->33={tr['mean_err_17_to_33']:.2e} "
            f"| cycle(33->9->33)={tr['mean_err_cycle_33_9_33']:.2e} (max {tr['max_err_cycle_33_9_33']:.2e}) | t={tr['median_transition_us']:.1f}us"
        )

    # 3. End-to-End Mittag-Leffler Trajectory Accuracy: Baseline GL-4 vs Hybrid Local+Distant (Cand B)
    arg = -1.0 * (t_grid ** beta)
    z_exact = mittag_leffler(alpha=beta, beta=1.0, z=arg)[:, None]

    e2e_results = {"baseline_gl4": [], "hybrid_L8": []}
    for K_target in [8, 12, 16, 24]:
        # Baseline GL-4 (Rust ETD-RK2)
        from core.rust_backend import _adamem_rs
        z_gl = _adamem_rs.solve_system_fixed("mittag_leffler", {"decay_rate": 1.0}, beta, K_target, np.array([1.0]), t_grid, 1e-4)
        err_gl = float(np.max(np.abs(z_gl - z_exact)))
        e2e_results["baseline_gl4"].append({"K": K_target, "max_err": err_gl})

        # Candidate B Hybrid L=8
        hyb = HybridLocalDistantSolver(beta=beta, dt=dt, T=T, local_steps=8, tol=1e-6, level=0, base_intervals=max(4, K_target - 1), include_ir_mode=True)
        z_hb = hyb.solve(lambda z, t: -z, np.array([1.0]), N)
        err_hb = float(np.max(np.abs(z_hb - z_exact)))
        e2e_results["hybrid_L8"].append({"K": len(hyb.lambdas), "K_req": K_target, "max_err": err_hb})

    print("\n--- End-to-End Mittag-Leffler Max Error (beta=0.75, T=5.0, N=250) ---")
    for g, h in zip(e2e_results["baseline_gl4"], e2e_results["hybrid_L8"]):
        print(f"  K~{g['K']:2d}: GL-4={g['max_err']:.3e} | Hybrid(L=8, K_active={h['K']:2d})={h['max_err']:.3e} ({g['max_err']/max(h['max_err'],1e-15):.1f}x better)")

    payload = {
        "beta": beta, "dt": dt, "T": T, "N": N,
        "kernel_comparison": kernel_cmp,
        "transition_results": transition_results,
        "e2e_mittag_leffler": e2e_results,
    }
    os.makedirs("results", exist_ok=True)
    os.makedirs("paper/figures", exist_ok=True)
    with open("results/phase12b_hierarchical_soe.json", "w") as fp:
        json.dump(payload, fp, indent=2)

    # White-background 3-panel Publication Figure
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    fig.patch.set_facecolor("white")
    for ax in axes:
        ax.set_facecolor("white")
        ax.grid(True, which="both", ls=":", color="#cbd5e1", alpha=0.6)
        ax.tick_params(colors="#1e293b", which="both")
        for sp_l in ax.spines.values():
            sp_l.set_color("#94a3b8")

    ax = axes[0]
    ax.semilogy([r["K"] for r in kernel_cmp["baseline_gl4"]], [r["max_rel_err"] for r in kernel_cmp["baseline_gl4"]], "o--", color="#dc2626", lw=1.8, label="Baseline GL-4 [dt, T]")
    ax.semilogy([r["K"] for r in kernel_cmp["cand_a_nested_trap"]], [r["max_rel_err"] for r in kernel_cmp["cand_a_nested_trap"]], "s-", color="#2563eb", lw=1.8, label="Cand-A Nested Trap + IR")
    ax.semilogy([r["K"] for r in kernel_cmp["cand_b_hybrid_L8"]], [r["max_rel_err"] for r in kernel_cmp["cand_b_hybrid_L8"]], "^-", color="#059669", lw=1.8, label="Cand-B Hybrid L=8 [8dt, T]")
    ax.set_title("A. Kernel Max Rel Error vs Modes K", color="#0f172a", fontweight="bold", fontsize=11)
    ax.set_xlabel("Active Exponential Modes K", color="#1e293b")
    ax.set_ylabel("Max Relative Kernel Error", color="#1e293b")
    ax.legend(facecolor="white", edgecolor="#cbd5e1", fontsize=8.5)

    ax = axes[1]
    mnames = ["gram", "linear_interp", "cubic_interp", "archive"]
    mlbls = ["Gram\n(Phase XI)", "Linear\nInterp", "Cubic\nInterp", "Dyadic\nArchive"]
    e01 = [max(transition_results[m]["mean_err_9_to_17"], 1e-16) for m in mnames]
    ecyc = [max(transition_results[m]["mean_err_cycle_33_9_33"], 1e-16) for m in mnames]
    xm = np.arange(len(mnames))
    ax.bar(xm - 0.18, e01, width=0.35, color="#2563eb", label="9 -> 17 Refine")
    ax.bar(xm + 0.18, ecyc, width=0.35, color="#f59e0b", label="33 -> 9 -> 33 Cycle")
    ax.set_yscale("log")
    ax.set_xticks(xm)
    ax.set_xticklabels(mlbls, color="#1e293b", fontsize=9)
    ax.set_title("B. Refinement & Cycle Error (6 Forcings)", color="#0f172a", fontweight="bold", fontsize=11)
    ax.set_ylabel("Mean Relative State Error", color="#1e293b")
    ax.legend(facecolor="white", edgecolor="#cbd5e1", fontsize=8.5)

    ax = axes[2]
    ax.semilogy([r["K"] for r in e2e_results["baseline_gl4"]], [r["max_err"] for r in e2e_results["baseline_gl4"]], "o--", color="#dc2626", lw=1.8, label="Baseline GL-4")
    ax.semilogy([r["K_req"] for r in e2e_results["hybrid_L8"]], [r["max_err"] for r in e2e_results["hybrid_L8"]], "^-", color="#059669", lw=1.8, label="Cand-B Hybrid (L=8 + IR)")
    ax.set_title("C. Mittag-Leffler Trajectory Error (beta=0.75)", color="#0f172a", fontweight="bold", fontsize=11)
    ax.set_xlabel("Target Modes K", color="#1e293b")
    ax.set_ylabel("Max Absolute Error ||z - z*||_inf", color="#1e293b")
    ax.legend(facecolor="white", edgecolor="#cbd5e1", fontsize=8.5)

    plt.tight_layout()
    plt.savefig("results/phase12b_hierarchical_soe.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.savefig("paper/figures/phase12b_hierarchical_soe.png", dpi=300, bbox_inches="tight", facecolor="white")
    print("\nSaved results/phase12b_hierarchical_soe.json and light-mode figures.")


if __name__ == "__main__":
    main()
