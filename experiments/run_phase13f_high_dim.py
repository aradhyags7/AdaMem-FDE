"""
Phase XIII-F: High-Dimensional & Heterogeneous Fractional Systems Scaling.

Benchmarks:
1. Coupled Nonlinear Oscillator Ring scaling across d in {2, 8, 16, 32, 64, 128, 256}
   (N=1,000, dt=0.01, beta=0.75) comparing:
   - Phase XI Fixed GL-4 (K=32)
   - Phase XII Hybrid+IR (K=17)
   - Phase XIII Multirate Hybrid+IR (M=16, tol=1e-8)
   Reports wall-clock time, working memory, output trajectory memory, and scaling exponent!
2. Heterogeneous multi-order error audit (sharing poles across beta_i in [0.55, 0.90]):
   quantifies when shared poles are valid vs when independent per-coordinate SOE is required.
"""

import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import matplotlib.pyplot as plt
import numpy as np

import _adamem_rs as rs
from core.soe.hierarchical_soe import NestedTrapezoidalSOE


def time_med(fn, warmup=1, reps=5):
    for _ in range(warmup):
        out = fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        out = fn()
        ts.append((time.perf_counter() - t0) * 1e3)
    return out, float(np.median(ts)), float(np.std(ts))


def main():
    print("=" * 94)
    print("PHASE XIII-F: HIGH-DIMENSIONAL (d=2..256) & HETEROGENEOUS FRACTIONAL SYSTEMS")
    print("=" * 94)

    ring_params = {"damping": 0.6, "coupling": 0.25, "nonlin": 0.8}
    N = 1000
    dt = 0.01
    beta = 0.75
    t_grid = np.linspace(0.0, N * dt, N + 1, dtype=np.float64)

    dims = [2, 8, 16, 32, 64, 128, 256]
    dim_records = []
    for d in dims:
        z0 = np.sin(np.linspace(0.0, math.pi, d, dtype=np.float64))
        reps = 5 if d <= 64 else 3

        _, t_gl, s_gl = time_med(lambda: rs.solve_system_fixed("coupled_ring", ring_params, beta, 32, z0, t_grid, 1e-6), reps=reps)
        hy_out, t_hy, s_hy = time_med(lambda: rs.solve_system_hybrid("coupled_ring", ring_params, beta, dt, z0, N, 8, 1e-8, 2, 8, True, False), reps=reps)
        mr_out, t_mr, s_mr = time_med(lambda: rs.solve_system_multirate("coupled_ring", ring_params, beta, dt, z0, N, 8, 1e-8, 2, 8, 16, 0.10), reps=reps)
        # Verify accuracy parity between single-rate Hybrid L2 and Multirate L2
        diff_mr = float(np.max(np.abs(np.asarray(hy_out["z"]) - np.asarray(mr_out["z"]))))

        rec = {
            "d": d, "N": N,
            "gl4_k32_ms": t_gl,
            "hybrid_l2_k": int(hy_out["k_active"]),
            "hybrid_l2_ms": t_hy,
            "multirate_l2_ms": t_mr,
            "multirate_k_fast": int(mr_out["k_fast"]),
            "multirate_k_slow": int(mr_out["k_slow"]),
            "multirate_speedup_vs_hybrid_l2": float(t_hy / max(t_mr, 1e-6)),
            "multirate_max_diff": diff_mr,
            "working_mem_kb": float(mr_out["working_mem_bytes"] / 1024.0),
            "traj_mem_kb": float(((N + 1) * d * 8) / 1024.0),
        }
        dim_records.append(rec)
        print(
            f"  d={d:3d} | GL4(32): {t_gl:6.2f}ms | HybL2(K={rec['hybrid_l2_k']:2d}): {t_hy:6.2f}ms "
            f"| MR-L2({rec['multirate_k_fast']:2d}/{rec['multirate_k_slow']:2d}): {t_mr:6.2f}ms "
            f"({rec['multirate_speedup_vs_hybrid_l2']:.2f}x) | diff={diff_mr:.2e} | work={rec['working_mem_kb']:5.1f}KB"
        )

    # Fit log-log scaling exponent in d for Hybrid L2 & Multirate L2
    log_d = np.log(dims)
    exp_hy = float(np.polyfit(log_d, np.log([r["hybrid_l2_ms"] for r in dim_records]), 1)[0])
    exp_mr = float(np.polyfit(log_d, np.log([r["multirate_l2_ms"] for r in dim_records]), 1)[0])
    print(f"\nScaling exponents in d: Hybrid+IR L2 = O(d^{exp_hy:.2f}), Multirate L2 = O(d^{exp_mr:.2f})")

    # 2. Shared-pole vs independent-pole audit for heterogeneous beta_i in [0.55, 0.90]
    beta_ref = 0.725
    T_h = 5.0
    delta_h = 0.08
    soe_shared = NestedTrapezoidalSOE(beta_ref, delta_h, T_h, 1e-6, base_intervals=8, include_ir_mode=True)
    lv_sh = soe_shared.build_level(1, damp_delta=0.0)
    lam_shared = lv_sh.lambdas
    tau = np.geomspace(delta_h, T_h, 200)

    het_records = []
    for bi in [0.55, 0.65, 0.725, 0.80, 0.90]:
        # Independent exact kernel
        k_exact = (tau ** (bi - 1.0)) / math.gamma(bi)
        # Re-weighted shared poles: least-squares fit of weights on common poles `lam_shared` (no IR)
        Phi = np.exp(-tau[:, None] * lam_shared[None, :]) / math.gamma(bi)
        # Solve ridge-regularized non-negative-free LSQ for weights w_i sharing poles lam_shared
        w_fit, *_ = np.linalg.lstsq(Phi, k_exact, rcond=1e-12)
        k_sh = Phi @ w_fit
        rel_err_shared = float(np.max(np.abs(k_sh - k_exact) / k_exact))

        soe_ind = NestedTrapezoidalSOE(bi, delta_h, T_h, 1e-6, base_intervals=8, include_ir_mode=True)
        k_ind = soe_ind.evaluate_kernel(tau, level=1)
        rel_err_ind = float(np.max(np.abs(k_ind - k_exact) / k_exact))
        het_records.append({
            "beta_i": bi,
            "shared_pole_k": int(len(lam_shared)),
            "shared_pole_max_rel_err": rel_err_shared,
            "independent_max_rel_err": rel_err_ind,
        })
        print(f"  Het beta_i={bi:.3f} | Shared-pole LSQ maxRelErr={rel_err_shared:.2e} | Independent maxRelErr={rel_err_ind:.2e}")

    payload = {
        "dim_scaling": dim_records,
        "scaling_exp_hybrid_l2": exp_hy,
        "scaling_exp_multirate_l2": exp_mr,
        "heterogeneous_shared_pole_audit": het_records,
    }
    os.makedirs("results", exist_ok=True)
    os.makedirs("paper/figures", exist_ok=True)
    with open("results/phase13f_high_dim.json", "w") as fp:
        json.dump(payload, fp, indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    fig.patch.set_facecolor("white")
    for ax in axes:
        ax.set_facecolor("white")
        ax.grid(True, which="both", ls=":", color="#cbd5e1", alpha=0.6)
        ax.tick_params(colors="#1e293b", which="both")
        for sp in ax.spines.values():
            sp.set_color("#94a3b8")

    axes[0].loglog(dims, [r["gl4_k32_ms"] for r in dim_records], "s--", color="#dc2626", lw=2, label="Phase XI GL-4 (K=32)")
    axes[0].loglog(dims, [r["hybrid_l2_ms"] for r in dim_records], "^-", color="#2563eb", lw=2, label=f"Phase XII Hybrid+IR L2 (d^{exp_hy:.2f})")
    axes[0].loglog(dims, [r["multirate_l2_ms"] for r in dim_records], "o-", color="#059669", lw=2.3, label=f"Phase XIII Multirate L2 (d^{exp_mr:.2f})")
    axes[0].set_title("A. High-Dimensional Scaling (Coupled Ring, d=2..256)", color="#0f172a", fontweight="bold", fontsize=10.5)
    axes[0].set_xlabel("State Dimension d (log)", color="#1e293b")
    axes[0].set_ylabel("Median Runtime ms (log)", color="#1e293b")
    axes[0].legend(fontsize=8)

    hb = [r["beta_i"] for r in het_records]
    axes[1].semilogy(hb, [max(r["shared_pole_max_rel_err"], 1e-12) for r in het_records], "s--", color="#f59e0b", lw=2, label="Shared Poles (β_ref=0.725)")
    axes[1].semilogy(hb, [max(r["independent_max_rel_err"], 1e-12) for r in het_records], "o-", color="#059669", lw=2.2, label="Independent Per-Dim SOE")
    axes[1].set_title("B. Shared-Pole vs Independent Kernel Error", color="#0f172a", fontweight="bold", fontsize=10.5)
    axes[1].set_xlabel("Coordinate Fractional Order β_i", color="#1e293b")
    axes[1].set_ylabel("Max Relative Kernel Error (log)", color="#1e293b")
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig("results/phase13f_high_dim.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.savefig("paper/figures/phase13f_high_dim.png", dpi=300, bbox_inches="tight", facecolor="white")
    print("\nSaved results/phase13f_high_dim.json and light-mode figures.")


if __name__ == "__main__":
    main()
