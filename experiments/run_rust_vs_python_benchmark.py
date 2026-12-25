"""
Rust Engine Acceleration Benchmark: Pure-Python/PyTorch vs Compiled Rust (`_adamem_rs`).

Measures wall-clock speedup and numerical parity on the Chaotic Fractional Lorenz
adaptive horizon sweep (N = 500 to 100,000 steps) without modifying existing
paper benchmark JSON artifacts.
"""

import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import matplotlib.pyplot as plt
import numpy as np
import torch

from benchmarks.systems import FractionalLorenz
from core.rust_backend import RUST_AVAILABLE
from core.solvers.adaptive_soe import AdaptiveSOEFDESolver


def run_benchmark(
    beta: float = 0.99,
    step_counts: list = [500, 1000, 2500, 5000, 10000, 25000, 50000, 100000],
    save_dir: str = "results",
):
    assert RUST_AVAILABLE, "Rust extension _adamem_rs must be built before running this benchmark."
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs("paper/figures", exist_ok=True)

    system = FractionalLorenz(beta=beta)
    z0 = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float64)
    solver = AdaptiveSOEFDESolver(beta=beta, tol=1e-3, K_init=8, K_min=4, K_max=32)

    # Warm-up run
    t_warm = torch.linspace(0.0, 1.0, 101, dtype=torch.float64)
    _ = solver.solve(system.rhs, z0, t_warm)
    _ = solver.solve(lambda z, t: system.rhs(z, t), z0, t_warm)

    records = []
    print("\n" + "=" * 86)
    print(f"  RUST ENGINE ACCELERATION BENCHMARK: FRACTIONAL LORENZ (beta={beta})")
    print("=" * 86)
    print(f"{'N Steps':<10} | {'Python Time (s)':<16} | {'Rust Time (s)':<16} | {'Speedup':<10} | {'Max Diff':<12}")
    print("-" * 86)

    for N in step_counts:
        T = N * 0.01
        t_grid = torch.linspace(0.0, T, N + 1, dtype=torch.float64)

        t0 = time.perf_counter()
        sol_rs = solver.solve(system.rhs, z0, t_grid)
        t_rust = time.perf_counter() - t0

        # Force Python loop via lambda wrapper (direct measurement up to N=25000, or run all N)
        t0 = time.perf_counter()
        sol_py = solver.solve(lambda z, t: system.rhs(z, t), z0, t_grid)
        t_python = time.perf_counter() - t0

        max_diff = float(torch.max(torch.abs(sol_rs.z - sol_py.z)).item())
        speedup = t_python / max(t_rust, 1e-9)

        records.append({
            "N": N,
            "T": T,
            "python_time_s": t_python,
            "rust_time_s": t_rust,
            "speedup": speedup,
            "max_abs_diff": max_diff,
            "avg_modes": sol_rs.avg_modes,
        })

        print(f"{N:<10} | {t_python:<16.4f} | {t_rust:<16.4f} | {speedup:<10.1f}x | {max_diff:<12.2e}")

    print("=" * 86)

    # Light-mode publication figure
    ns = [r["N"] for r in records]
    t_pys = [r["python_time_s"] for r in records]
    t_rss = [r["rust_time_s"] for r in records]
    speedups = [r["speedup"] for r in records]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.8))
    fig.patch.set_facecolor("white")

    ax1.set_facecolor("white")
    ax1.loglog(ns, t_pys, "r--s", lw=2.0, ms=6, label="Pure Python + PyTorch Loop")
    ax1.loglog(ns, t_rss, "b-o", lw=2.4, ms=6, label=r"Rust Engine ($\mathrm{\_adamem\_rs}$)")
    ax1.set_xlabel("Time Steps $N$", fontsize=11, color="#0f172a")
    ax1.set_ylabel("Wall-Clock Runtime (s)", fontsize=11, color="#0f172a")
    ax1.set_title("(a) Adaptive Solver Runtime: Python vs. Rust", fontsize=11.5, fontweight="bold", color="#0f172a")
    ax1.grid(True, which="both", ls=":", color="#cbd5e1", alpha=0.6)
    ax1.tick_params(colors="#1e293b", which="both")
    ax1.legend(facecolor="white", edgecolor="#cbd5e1", fontsize=9.5, loc="upper left")

    ax2.set_facecolor("white")
    ax2.semilogx(ns, speedups, "-^", lw=2.2, ms=7, color="#059669", label="Wall-Clock Speedup")
    for n_val, sp_val in zip(ns, speedups):
        ax2.annotate(f"{sp_val:.1f}x", (n_val, sp_val), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5, color="#0f172a")
    ax2.set_xlabel("Time Steps $N$", fontsize=11, color="#0f172a")
    ax2.set_ylabel(r"Speedup Factor ($\times$)", fontsize=11, color="#0f172a")
    ax2.set_title("(b) End-to-End Rust Speedup vs. Horizon $N$", fontsize=11.5, fontweight="bold", color="#0f172a")
    ax2.set_ylim(0, max(speedups) * 1.2)
    ax2.grid(True, which="both", ls=":", color="#cbd5e1", alpha=0.6)
    ax2.tick_params(colors="#1e293b", which="both")
    ax2.legend(facecolor="white", edgecolor="#cbd5e1", fontsize=9.5, loc="lower right")

    plt.tight_layout()
    plot_path = os.path.join(save_dir, "rust_engine_benchmark.png")
    fig_path = os.path.join("paper", "figures", "rust_engine_benchmark.png")
    plt.savefig(plot_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.savefig(fig_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()

    json_path = os.path.join(save_dir, "rust_engine_benchmark.json")
    with open(json_path, "w") as f:
        json.dump({"beta": beta, "records": records}, f, indent=2)

    print(f"[Saved] {plot_path}")
    print(f"[Saved] {fig_path}")
    print(f"[Saved] {json_path}\n")


if __name__ == "__main__":
    run_benchmark()
