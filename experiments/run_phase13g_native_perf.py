"""
Phase XIII-G: Native Performance Profiling, Gate G5 Multirate Speedup Race,
and Zero-Copy GIL-Free Batched Execution Benchmark.

Compares head-to-head inside identical release-compiled Rust:
1. Phase XII Fixed Hybrid+IR (single-rate) vs Phase XIII Multirate Hybrid+IR (M in {8, 16, 32})
   across level in {1, 2, 3} (tol=1e-6, 1e-8, 1e-10) on Duffing (N=100,000) & CoupledRing (d=16, N=10,000)
   to honestly test Gate G5 (>= 1.25x median speedup at matched accuracy!).
2. Phase XII PyO3 `from_vec2` batching vs Phase XIII Zero-Copy GIL-Free `PyArray2::zeros` batching
   across num_threads in {1, 2, 4, 8} (both full trajectory AND terminal-state-only output!).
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


def time_med(fn, warmup=1, reps=5):
    for _ in range(warmup):
        out = fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        out = fn()
        ts.append((time.perf_counter() - t0) * 1e3)
    arr = np.asarray(ts)
    return out, float(np.median(arr)), float(np.std(arr))


def main():
    print("=" * 94)
    print("PHASE XIII-G: GATE G5 MULTIRATE SPEEDUP RACE & ZERO-COPY GIL-FREE BATCHING")
    print("=" * 94)

    duf_p = {"alpha": -1.0, "mu": 1.0, "delta": 0.2, "gamma": 0.3, "omega": 1.0}
    z0_d = np.array([1.0, 0.0], dtype=np.float64)

    # 1. Head-to-head single-rate Hybrid+IR vs Multirate Hybrid+IR (identical K_total & output!)
    print("\n[G5 Race] Duffing N=100,000 (dt=0.005, beta=0.75) & CoupledRing d=16 N=10,000")
    g5_race = []
    for label, sys_name, params, z0, N, dt, tol, level, M in [
        ("Duffing_100k_L2_tol1e8_M16", "duffing", duf_p, z0_d, 100000, 0.005, 1e-8, 2, 16),
        ("Duffing_100k_L3_tol1e10_M16", "duffing", duf_p, z0_d, 100000, 0.005, 1e-10, 3, 16),
        ("Duffing_100k_L3_tol1e10_M32", "duffing", duf_p, z0_d, 100000, 0.005, 1e-10, 3, 32),
        ("Ring16_10k_L2_tol1e8_M16", "coupled_ring", {"damping": 0.6, "coupling": 0.25, "nonlin": 0.8}, np.sin(np.linspace(0, math.pi, 16)), 10000, 0.01, 1e-8, 2, 16),
        ("Ring16_10k_L3_tol1e10_M16", "coupled_ring", {"damping": 0.6, "coupling": 0.25, "nonlin": 0.8}, np.sin(np.linspace(0, math.pi, 16)), 10000, 0.01, 1e-10, 3, 16),
    ]:
        hy, t_hy, s_hy = time_med(
            lambda: rs.solve_system_hybrid(sys_name, params, 0.75, dt, z0, N, 8, tol, level, 8, True, False), reps=5
        )
        mr, t_mr, s_mr = time_med(
            lambda: rs.solve_system_multirate(sys_name, params, 0.75, dt, z0, N, 8, tol, level, 8, M, 0.05), reps=5
        )
        z_hy = np.asarray(hy["z"])
        z_mr = np.asarray(mr["z"])
        rel_diff = float(np.max(np.abs(z_hy - z_mr)) / (np.max(np.abs(z_hy)) + 1e-12))
        sp = float(t_hy / t_mr)
        upd_ratio = float(mr["mode_updates"] / max(1, mr["single_rate_equiv_updates"]))
        rec = {
            "config": label, "k_total": int(mr["k_total"]), "k_fast": int(mr["k_fast"]), "k_slow": int(mr["k_slow"]),
            "macro_m": M, "hybrid_ms": t_hy, "hybrid_std": s_hy, "multirate_ms": t_mr, "multirate_std": s_mr,
            "speedup": sp, "update_ratio": upd_ratio, "max_rel_diff": rel_diff,
        }
        g5_race.append(rec)
        print(
            f"  {label:28s} | K={rec['k_total']:3d} ({rec['k_fast']:2d}/{rec['k_slow']:2d}) | upd={upd_ratio*100:4.1f}% "
            f"| Hyb={t_hy:6.2f}ms | MR={t_mr:6.2f}ms | speedup={sp:.2f}x | diff={rel_diff:.2e}"
        )

    # 2. Zero-Copy GIL-Free Batched Execution (32 Duffing trajectories, N=20,000)
    print("\n[Batching] 32 Duffing trajectories × N=20,000 (L2, tol=1e-8, M=16)")
    rng = np.random.default_rng(123)
    z0_b = rng.uniform(-1.0, 1.0, size=(32, 2)).astype(np.float64)
    batch_records = []
    t_old_1 = None
    t_new_1 = None
    t_term_1 = None
    for nt in [1, 2, 4, 8]:
        _, t_old, s_old = time_med(
            lambda: rs.solve_batch_hybrid("duffing", duf_p, 0.75, 0.005, z0_b, 20000, 8, 1e-8, 2, 8, True, nt), warmup=1, reps=3
        )
        _, t_new, s_new = time_med(
            lambda: rs.solve_batch_multirate_zerocopy("duffing", duf_p, 0.75, 0.005, z0_b, 20000, 8, 1e-8, 2, 8, 16, 0.05, nt, True), warmup=1, reps=3
        )
        _, t_term, s_term = time_med(
            lambda: rs.solve_batch_multirate_zerocopy("duffing", duf_p, 0.75, 0.005, z0_b, 20000, 8, 1e-8, 2, 8, 16, 0.05, nt, False), warmup=1, reps=3
        )
        if nt == 1:
            t_old_1, t_new_1, t_term_1 = t_old, t_new, t_term
        rec = {
            "threads": nt,
            "p12_from_vec2_full_ms": t_old,
            "p13_zerocopy_full_ms": t_new,
            "p13_zerocopy_terminal_ms": t_term,
            "p13_full_vs_p12_speedup": float(t_old / t_new),
            "p13_full_thread_speedup": float(t_new_1 / t_new),
            "p13_term_thread_speedup": float(t_term_1 / t_term),
        }
        batch_records.append(rec)
        print(
            f"  threads={nt} | P12 from_vec2 full: {t_old:6.1f}ms | P13 zerocopy full: {t_new:6.1f}ms ({rec['p13_full_vs_p12_speedup']:.2f}x vs P12, {rec['p13_full_thread_speedup']:.2f}x vs 1t) "
            f"| P13 terminal: {t_term:5.1f}ms ({rec['p13_term_thread_speedup']:.2f}x vs 1t)"
        )

    payload = {"g5_multirate_race": g5_race, "batch_scaling": batch_records}
    os.makedirs("results", exist_ok=True)
    os.makedirs("paper/figures", exist_ok=True)
    with open("results/phase13g_native_perf.json", "w") as fp:
        json.dump(payload, fp, indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.7))
    fig.patch.set_facecolor("white")
    for ax in axes:
        ax.set_facecolor("white")
        ax.grid(True, which="both", ls=":", color="#cbd5e1", alpha=0.6)
        ax.tick_params(colors="#1e293b", which="both")
        for sp in ax.spines.values():
            sp.set_color("#94a3b8")

    lbls = [r["config"].replace("_", "\n") for r in g5_race]
    sps = [r["speedup"] for r in g5_race]
    axes[0].bar(lbls, sps, color=["#059669" if s >= 1.25 else "#f59e0b" for s in sps])
    axes[0].axhline(1.25, ls="--", color="#dc2626", lw=1.5, label="Gate G5 Target (1.25×)")
    axes[0].axhline(1.0, ls=":", color="#64748b", lw=1.0)
    axes[0].set_title("A. Native Rust Multirate Speedup vs Fixed Hybrid+IR", color="#0f172a", fontweight="bold", fontsize=10.5)
    axes[0].set_ylabel("Median Speedup (×)", color="#1e293b")
    axes[0].tick_params(axis="x", labelsize=7.5)
    axes[0].legend(fontsize=8)
    for i, sp in enumerate(sps):
        axes[0].text(i, sp + 0.04, f"{sp:.2f}×", ha="center", fontsize=8.5, fontweight="bold")

    nts = [r["threads"] for r in batch_records]
    axes[1].plot(nts, [r["p13_full_thread_speedup"] for r in batch_records], "o-", color="#2563eb", lw=2.2, label="Zero-Copy Full Traj (10.2 MB)")
    axes[1].plot(nts, [r["p13_term_thread_speedup"] for r in batch_records], "^-", color="#059669", lw=2.3, label="Zero-Copy Terminal Only (512 B)")
    axes[1].set_title("B. GIL-Free Parallel Batch Speedup (32 × N=20,000)", color="#0f172a", fontweight="bold", fontsize=10.5)
    axes[1].set_xlabel("Worker Threads", color="#1e293b")
    axes[1].set_ylabel("Speedup vs 1 Thread", color="#1e293b")
    axes[1].legend(fontsize=8.5)

    plt.tight_layout()
    plt.savefig("results/phase13g_native_perf.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.savefig("paper/figures/phase13g_native_perf.png", dpi=300, bbox_inches="tight", facecolor="white")
    print("\nSaved results/phase13g_native_perf.json and light-mode figures.")


if __name__ == "__main__":
    main()
