"""
Phase XI-E: Rigorous Asymptotic Complexity and Memory Accounting Audit.

Empirically measures and decomposes:
1. Horizon scaling N in [100 .. 100,000] (runtime power laws for FullHistory, Fixed, Adaptive).
2. Memory breakdown:
   - Solver working state: O(d * K_max + K_max^2)
   - Adaptation event logs: O(N_adapt * K_max^2)
   - Trajectory output storage: O(N * d)
   - Training checkpoints (m_history / step_records vs autograd activation graph): O(N * B * (Kbar * d + H))
3. Python tracemalloc peak memory during forward inference vs neural training
   (AdaMem discrete adjoint vs Direct Autograd) across N and MLP hidden width / state dim d.
4. OS RSS measurements on large-N native Rust runs.
"""

import ctypes
import ctypes.wintypes
import json
import os
import statistics
import sys
import time
import tracemalloc

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from core.adjoint.adamem_adjoint import adamem_integrate
from core.rust_backend import _adamem_rs
from models.neural_fde import VectorFieldNetwork


def measure_live_torch_bytes() -> int:
    import gc
    seen_ptrs = set()
    total = 0
    for obj in gc.get_objects():
        try:
            if torch.is_tensor(obj):
                st = obj.untyped_storage()
                ptr = st.data_ptr()
                if ptr != 0 and ptr not in seen_ptrs:
                    seen_ptrs.add(ptr)
                    total += st.nbytes()
        except Exception:
            pass
    return int(total)


def get_process_rss_bytes() -> int:
    if os.name == "nt":
        class PMC(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.wintypes.DWORD),
                ("PageFaultCount", ctypes.wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]
        p = PMC()
        p.cb = ctypes.sizeof(PMC)
        h = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(h, ctypes.byref(p), p.cb):
            return int(p.WorkingSetSize)
    return 0


def fit_power_law(xs, ys):
    lx = np.log(np.asarray(xs, dtype=float))
    ly = np.log(np.asarray(ys, dtype=float))
    slope, intercept = np.polyfit(lx, ly, 1)
    return float(slope), float(np.exp(intercept))


def time_fn(fn, warmup=1, repeats=5):
    for _ in range(warmup):
        res = fn()
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        res = fn()
        ts.append(time.perf_counter() - t0)
    return res, float(statistics.median(ts))


def main():
    print("=" * 95)
    print("PHASE XI-E: ASYMPTOTIC COMPLEXITY & MEMORY ACCOUNTING AUDIT")
    print("=" * 95)

    # 1. Native Rust Horizon Scaling Audit (Duffing beta=0.80, d=2)
    N_list_fast = [100, 250, 500, 1000, 2500, 5000, 10000, 25000, 50000, 100000]
    N_list_full = [100, 250, 500, 1000, 2500, 5000]
    params = {"alpha": -1.0, "mu": 1.0, "delta": 0.2, "gamma": 0.3, "omega": 1.2}
    z0 = np.array([1.0, 0.0], dtype=np.float64)
    beta = 0.80
    d = 2

    horizon_records = []
    for N in N_list_fast:
        t_grid = np.linspace(0.0, 10.0, N + 1, dtype=np.float64)
        repeats = 7 if N <= 5000 else 5

        _, t_fix = time_fn(lambda: _adamem_rs.solve_system_fixed("duffing", params, beta, 24, z0, t_grid, 1e-4), 2, repeats)
        res_ap, t_ap = time_fn(
            lambda: _adamem_rs.solve_system_adaptive("duffing", params, beta, z0, t_grid, 1e-3, 8, 4, 48, 4, 0.05, 3, False, "projected", 3, 6, 8, "projection", False, 1),
            2, repeats
        )
        res_af, t_af = time_fn(
            lambda: _adamem_rs.solve_system_adaptive("duffing", params, beta, z0, t_grid, 1e-3, 8, 4, 48, 4, 0.05, 3, False, "projected", 3, 1, 2, "projection", False, 16),
            2, repeats
        )
        res_ai, t_ai = time_fn(
            lambda: _adamem_rs.solve_system_adaptive("duffing", params, beta, z0, t_grid, 1e-3, 8, 4, 48, 4, 0.05, 3, False, "independent", 1, 2, 6, "projection", False, 1),
            2, repeats
        )
        t_fh = None
        if N in N_list_full:
            _, t_fh = time_fn(lambda: _adamem_rs.solve_system_full_history("duffing", params, beta, z0, t_grid), 1, 3)

        kmax = int(res_ap["max_modes"])
        n_ev = int(res_ap["num_adaptations"])
        # Exact structural bytes breakdown for Adaptive Projected
        working_bytes = 8 * (2 * d * kmax + 6 * kmax + kmax * (kmax + 4))
        event_log_bytes = sum(8 * (ev["k_old"] * ev["k_new"] + 4) for ev in res_ap["events"])
        traj_bytes = 8 * (N + 1) * d
        indep_working_bytes = 8 * (2 * d * int(res_ai["max_modes"]) + d * (int(res_ai["max_modes"]) + 8) + 8 * (int(res_ai["max_modes"]) + 8))

        rec = {
            "N": N,
            "full_history_sec": t_fh,
            "fixed_k24_sec": t_fix,
            "adaptive_proj_sec": t_ap,
            "adaptive_stride16_sec": t_af,
            "adaptive_indep_sec": t_ai,
            "avg_modes_proj": float(res_ap["avg_modes"]),
            "max_modes_proj": kmax,
            "num_events_proj": n_ev,
            "working_bytes_proj": int(working_bytes),
            "working_bytes_indep": int(indep_working_bytes),
            "event_log_bytes": int(event_log_bytes),
            "trajectory_output_bytes": int(traj_bytes),
            "full_history_working_bytes": int(8 * 2 * (N + 1) * d),
        }
        horizon_records.append(rec)
        print(
            f"N={N:6d} | fix24={t_fix*1e3:6.2f}ms ad_p={t_ap*1e3:6.2f}ms ad_s16={t_af*1e3:6.2f}ms "
            f"| workB={working_bytes:5d} evB={event_log_bytes:5d} trajB={traj_bytes:7d} (traj/work={traj_bytes/working_bytes:5.1f}x)"
        )

    # Power-law fits for N >= 1000
    large_n = [r for r in horizon_records if r["N"] >= 1000]
    fh_large = [r for r in horizon_records if r["full_history_sec"] is not None and r["N"] >= 500]
    slope_fh, _ = fit_power_law([r["N"] for r in fh_large], [r["full_history_sec"] for r in fh_large])
    slope_fix, _ = fit_power_law([r["N"] for r in large_n], [r["fixed_k24_sec"] for r in large_n])
    slope_ap, _ = fit_power_law([r["N"] for r in large_n], [r["adaptive_proj_sec"] for r in large_n])
    slope_af, _ = fit_power_law([r["N"] for r in large_n], [r["adaptive_stride16_sec"] for r in large_n])
    slope_ai, _ = fit_power_law([r["N"] for r in large_n], [r["adaptive_indep_sec"] for r in large_n])
    print(f"\nEmpirical Time Exponents: Full={slope_fh:.2f}, Fixed={slope_fix:.2f}, AdaptProj={slope_ap:.2f}, AdaptStride16={slope_af:.2f}, AdaptIndep={slope_ai:.2f}")

    # 2. Training Peak Memory Audit (Python tracemalloc): AdaMem Discrete Adjoint vs Direct Autograd
    # Across N in [40, 100, 200, 400] and hidden_dim in [32, 128]
    print("\n--- Neural FDE Training Peak Memory (tracemalloc CPU float32, batch=16, d=4) ---")
    training_mem_records = []
    batch = 16
    d_nn = 4

    for hidden_dim in [32, 128]:
        for N_tr in [40, 100, 200, 400]:
            t_grid_t = torch.linspace(0.0, 2.0, N_tr + 1, dtype=torch.float32)
            z0_t = torch.randn(batch, d_nn, dtype=torch.float32)

            # Direct Autograd forward+backward through explicit ETD-RK2 loop (K=16 fixed graph)
            torch.manual_seed(0)
            vf_auto = VectorFieldNetwork(state_dim=d_nn, hidden_dim=hidden_dim, num_layers=3)
            tracemalloc.start()
            # Explicit unrolled SOE ETD-RK2 graph matching NeuralFDE
            from core.soe.dyadic_quadrature import DyadicSOEGenerator
            soe = DyadicSOEGenerator().generate(0.8, float(t_grid_t[1] - t_grid_t[0]), 2.0, 1e-3, num_modes=16)
            lam_t, w_t = soe.to_torch(dtype=torch.float32)
            dt_v = float(t_grid_t[1] - t_grid_t[0])
            E = torch.exp(-lam_t * dt_v)
            p1 = (1.0 - E) / (lam_t * dt_v)
            p2 = (E - 1.0 + lam_t * dt_v) / ((lam_t * dt_v) ** 2)
            gf = float(1.0 / np.math.gamma(0.8)) if hasattr(np, "math") else float(1.0 / __import__("math").gamma(0.8))
            m = torch.zeros(batch, d_nn, 16, dtype=torch.float32)
            zs = [z0_t]
            for s in range(N_tr):
                tc = float(t_grid_t[s]); tn = float(t_grid_t[s + 1])
                Fc = vf_auto(zs[-1], tc).unsqueeze(-1)
                mp = E * m + dt_v * (p1 * Fc)
                zp = z0_t + gf * torch.sum(mp * w_t, dim=-1)
                Fp = vf_auto(zp, tn).unsqueeze(-1)
                m = mp + dt_v * (p2 * (Fp - Fc))
                zs.append(z0_t + gf * torch.sum(m * w_t, dim=-1))
            loss_auto = torch.mean(torch.stack(zs) ** 2)
            live_auto_before_bwd = measure_live_torch_bytes()
            loss_auto.backward()
            _, peak_auto = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            # AdaMem Custom Discrete Adjoint (learns params, fixed beta)
            torch.manual_seed(0)
            vf_adj = VectorFieldNetwork(state_dim=d_nn, hidden_dim=hidden_dim, num_layers=3)
            tracemalloc.start()
            traj_adj = adamem_integrate(
                vf_adj, z0_t, t_grid_t, beta=0.8, tol=1e-3, K_init=12, K_min=4, K_max=32,
                parameters=tuple(vf_adj.parameters()), adjoint_mode="discrete"
            )
            loss_adj = torch.mean(traj_adj ** 2)
            live_adj_before_bwd = measure_live_torch_bytes()
            loss_adj.backward()
            _, peak_adj = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            # Exact theoretical prediction for AdaMem Python checkpoints:
            # ctx.m_history (~N * B * d * Kbar * 4B) + step_records (~2 * N * B * d * Kbar * 4B)
            theoretical_m_hist_mb = (N_tr + 1) * batch * d_nn * 16 * 4 / (1024 ** 2)
            training_mem_records.append({
                "hidden_dim": hidden_dim,
                "N": N_tr,
                "batch": batch,
                "d": d_nn,
                "live_torch_bytes_direct_autograd": int(live_auto_before_bwd),
                "live_torch_bytes_adamem_discrete": int(live_adj_before_bwd),
                "tracemalloc_peak_direct_autograd_bytes": int(peak_auto),
                "tracemalloc_peak_adamem_discrete_bytes": int(peak_adj),
                "theoretical_m_history_mb_at_K16": float(theoretical_m_hist_mb),
            })
            print(
                f"H={hidden_dim:3d} N={N_tr:3d} | auto_torch={live_auto_before_bwd/1024:7.1f}KB py={peak_auto/1024:6.1f}KB "
                f"| adj_torch={live_adj_before_bwd/1024:7.1f}KB py={peak_adj/1024:6.1f}KB"
            )

    # 3. Projection Reconfiguration Overhead Scaling (O(K^3) LU + Gram construction)
    from core.soe.projection import compute_projection_matrix
    from core.soe.dyadic_quadrature import DyadicSOEGenerator
    gen = DyadicSOEGenerator()
    proj_scaling = []
    for K in [8, 16, 24, 32, 48, 64, 96]:
        s1 = gen.generate(0.75, 0.01, 5.0, 1e-4, num_modes=K)
        s2 = gen.generate(0.75, 0.01, 5.0, 1e-4, num_modes=K + 4)
        _, t_pr = time_fn(lambda: _adamem_rs.compute_projection_matrix(s1.lambdas, s2.lambdas, 1e-10, 2.5), 5, 50)
        proj_scaling.append({"K": K, "rust_proj_us": t_pr * 1e6})

    slope_proj, _ = fit_power_law([r["K"] for r in proj_scaling if r["K"] >= 16], [r["rust_proj_us"] for r in proj_scaling if r["K"] >= 16])
    print(f"\nProjection matrix construction empirical exponent wrt K (K>=16): {slope_proj:.2f}")

    # Derived symbolic complexity summary (exact expressions)
    complexity_summary = {
        "empirical_time_exponents_N": {
            "full_history": slope_fh,
            "fixed_soe_k24": slope_fix,
            "adaptive_projected": slope_ap,
            "adaptive_stride16": slope_af,
            "adaptive_independent": slope_ai,
        },
        "projection_exponent_K": slope_proj,
        "exact_formulas": {
            "forward_time": "O(N * (C_f + Kbar * d)) + O(N_check * E_est) + O(N_adapt * (K_max^3 + d * K_max^2))",
            "solver_working_memory_inference": "O(d * K_max + K_max^2)  [Independent mode: O(d * (K_max + delta_sh)) + O(K_max^2) for R]",
            "output_trajectory_storage": "O(N * d)  [Dominates solver working memory whenever N > K_max]",
            "adaptation_event_log_storage": "O(N_adapt * K_max^2)",
            "training_backward_checkpoint_storage": "O(N * B * d * Kbar)  [Current Python AdaMem stores m_history & step_records; O(N * B * d) if m replayed on-the-fly without step_records]",
            "process_rss_bytes_end": get_process_rss_bytes(),
        },
    }

    payload = {
        "complexity_summary": complexity_summary,
        "horizon_scaling": horizon_records,
        "training_memory_tracemalloc": training_mem_records,
        "projection_k_scaling": proj_scaling,
    }

    os.makedirs("results", exist_ok=True)
    os.makedirs("paper/figures", exist_ok=True)
    with open("results/phase11e_complexity.json", "w") as fp:
        json.dump(payload, fp, indent=2)

    # Light-mode 4-panel Complexity & Memory Figure
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))
    fig.patch.set_facecolor("white")
    for ax in axes.flat:
        ax.set_facecolor("white")
        ax.grid(True, which="both", ls=":", color="#cbd5e1", alpha=0.6)
        ax.tick_params(colors="#1e293b", which="both")
        for sp_line in ax.spines.values():
            sp_line.set_color("#94a3b8")

    # Panel A: Runtime scaling vs N (log-log)
    ax = axes[0, 0]
    ns_all = [r["N"] for r in horizon_records]
    ns_fh = [r["N"] for r in horizon_records if r["full_history_sec"] is not None]
    ax.loglog(ns_fh, [r["full_history_sec"] * 1e3 for r in horizon_records if r["full_history_sec"] is not None], "o-", color="#059669", lw=2.0, label=f"Full History (slope {slope_fh:.2f})")
    ax.loglog(ns_all, [r["fixed_k24_sec"] * 1e3 for r in horizon_records], "s-", color="#0f172a", lw=2.0, label=f"Fixed K=24 (slope {slope_fix:.2f})")
    ax.loglog(ns_all, [r["adaptive_proj_sec"] * 1e3 for r in horizon_records], "^--", color="#dc2626", lw=1.7, label=f"Adapt Proj (slope {slope_ap:.2f})")
    ax.loglog(ns_all, [r["adaptive_stride16_sec"] * 1e3 for r in horizon_records], "d-", color="#2563eb", lw=1.7, label=f"Adapt Stride16 (slope {slope_af:.2f})")
    ax.set_title("A. Native Rust Horizon Runtime Scaling (N=100..100,000)", color="#0f172a", fontweight="bold", fontsize=11)
    ax.set_xlabel("Integration Steps N", color="#1e293b")
    ax.set_ylabel("Median Wall-Clock Runtime (ms)", color="#1e293b")
    ax.legend(facecolor="white", edgecolor="#cbd5e1", fontsize=8.5)

    # Panel B: Explicit Memory Component Accounting vs N
    ax = axes[0, 1]
    ax.loglog(ns_all, [r["working_bytes_proj"] / 1024.0 for r in horizon_records], "s-", color="#2563eb", lw=2.0, label="Solver Working State O(d*K_max + K_max^2)")
    ax.loglog(ns_all, [r["event_log_bytes"] / 1024.0 for r in horizon_records], "^--", color="#d97706", lw=1.8, label="Event R Logs O(N_adapt * K_max^2)")
    ax.loglog(ns_all, [r["trajectory_output_bytes"] / 1024.0 for r in horizon_records], "o-", color="#0f172a", lw=2.0, label="Trajectory Output O(N * d)")
    ax.loglog(ns_all, [r["full_history_working_bytes"] / 1024.0 for r in horizon_records], ":", color="#059669", lw=2.0, label="Full-History Buffer O(N * d)")
    ax.set_title("B. Explicit Storage Component Scaling (KB)", color="#0f172a", fontweight="bold", fontsize=11)
    ax.set_xlabel("Integration Steps N", color="#1e293b")
    ax.set_ylabel("Memory Footprint (KB)", color="#1e293b")
    ax.legend(facecolor="white", edgecolor="#cbd5e1", fontsize=8.2)

    # Panel C: Projection Matrix Construction Cost vs K (log-log)
    ax = axes[1, 0]
    ks_p = [r["K"] for r in proj_scaling]
    ts_p = [r["rust_proj_us"] for r in proj_scaling]
    ax.loglog(ks_p, ts_p, "o-", color="#dc2626", lw=2.0, label=f"Measured Rust R_sigma (slope {slope_proj:.2f})")
    ref_k3 = [ts_p[2] * ((k / ks_p[2]) ** 3) for k in ks_p]
    ax.loglog(ks_p, ref_k3, "k--", lw=1.2, label="O(K^3) Reference")
    ax.set_title("C. Projection Construction Scaling wrt K (LU Solve)", color="#0f172a", fontweight="bold", fontsize=11)
    ax.set_xlabel("Active Mode Count K", color="#1e293b")
    ax.set_ylabel("Projection Build Time (microsec)", color="#1e293b")
    ax.legend(facecolor="white", edgecolor="#cbd5e1", fontsize=8.5)

    # Panel D: Training Retained PyTorch Memory (Live Torch Storage Bytes before backward)
    ax = axes[1, 1]
    tr32 = [r for r in training_mem_records if r["hidden_dim"] == 32]
    tr128 = [r for r in training_mem_records if r["hidden_dim"] == 128]
    ns_tr = [r["N"] for r in tr32]
    ax.plot(ns_tr, [r["live_torch_bytes_direct_autograd"] / 1024.0 for r in tr128], "o--", color="#dc2626", lw=1.8, label="Direct Autograd Saved Tensors (H=128)")
    ax.plot(ns_tr, [r["live_torch_bytes_adamem_discrete"] / 1024.0 for r in tr128], "s-", color="#2563eb", lw=1.8, label="AdaMem Discrete Saved State (H=128)")
    ax.plot(ns_tr, [r["live_torch_bytes_direct_autograd"] / 1024.0 for r in tr32], "o:", color="#f97316", lw=1.5, label="Direct Autograd Saved Tensors (H=32)")
    ax.plot(ns_tr, [r["live_torch_bytes_adamem_discrete"] / 1024.0 for r in tr32], "s:", color="#0ea5e9", lw=1.5, label="AdaMem Discrete Saved State (H=32)")
    ax.set_title("D. Live PyTorch Tensor Storage Before Backward", color="#0f172a", fontweight="bold", fontsize=11)
    ax.set_xlabel("Trajectory Steps N (batch=16, d=4)", color="#1e293b")
    ax.set_ylabel("Live Torch Tensor Storage (KB)", color="#1e293b")
    ax.legend(facecolor="white", edgecolor="#cbd5e1", fontsize=8.2)

    plt.tight_layout()
    plt.savefig("results/phase11e_complexity.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.savefig("paper/figures/phase11e_complexity.png", dpi=300, bbox_inches="tight", facecolor="white")
    print("\nSaved results/phase11e_complexity.json and light-mode figures.")


if __name__ == "__main__":
    main()
