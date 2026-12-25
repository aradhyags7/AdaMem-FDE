"""
Phase XI-D: Accuracy-Matched Native Rust Adaptive vs Fixed SOE Benchmark.

Conducts a strictly fair benchmark inside the identical compiled Rust backend (_adamem_rs):
- Solvers: FullHistory, Fixed SOE (K in {4,8,12,16,24,32,48,64,96}), Adaptive Projected,
  Adaptive No-Prune, Adaptive Independent (revised estimator), Adaptive Unbounded-Gram,
  and Adaptive Truncation.
- Systems: Mittag-Leffler, Duffing, Van der Pol, FitzHugh-Nagumo, Multiscale Transient,
  and Chaotic Lorenz (short-horizon trajectory + long-horizon statistical invariants).
- Horizons: Short/Medium (N=1500-2000) and Long (N=100,000 steps).
"""

import ctypes
import ctypes.wintypes
import json
import os
import platform
import statistics
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import matplotlib.pyplot as plt
import numpy as np
import torch

from core.fractional.mittag_leffler import mittag_leffler
from core.rust_backend import _adamem_rs


def get_process_rss_bytes() -> int:
    """Queries current OS process working-set RSS in bytes on Windows or POSIX."""
    if os.name == "nt":
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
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
        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
            return int(pmc.WorkingSetSize)
        return 0
    else:
        import resource
        return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)


def compute_errors(z: np.ndarray, z_ref: np.ndarray):
    diff = z - z_ref
    l2_norm_ref = float(np.linalg.norm(z_ref)) + 1e-15
    rel_l2 = float(np.linalg.norm(diff) / l2_norm_ref)
    max_abs = float(np.max(np.abs(diff)))
    final_abs = float(np.linalg.norm(diff[-1]))
    return rel_l2, max_abs, final_abs


def estimate_working_bytes(d: int, n_pts: int, k_max: int, estimator_mode: str, events: list) -> dict:
    # Active working arrays: m (d*k), m_pred (d*k), E/p1/p2/lam/w (5*k)
    state_bytes = 8 * (2 * d * k_max + 5 * k_max)
    shadow_bytes = 8 * (d * (k_max + 8) + 2 * (k_max + 8)) if estimator_mode == "independent" else 8 * (k_max * (k_max + 4))
    event_bytes = sum(8 * (ev["k_old"] * ev["k_new"] + 4) for ev in events)
    traj_bytes = 8 * n_pts * d
    return {
        "solver_working_bytes": int(state_bytes + shadow_bytes + event_bytes),
        "trajectory_output_bytes": int(traj_bytes),
        "total_structural_bytes": int(state_bytes + shadow_bytes + event_bytes + traj_bytes),
    }


def benchmark_callable(fn, warmup: int = 2, repeats: int = 9):
    for _ in range(warmup):
        out = fn()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t0)
    return (
        out,
        float(statistics.median(times)),
        float(np.percentile(times, 75) - np.percentile(times, 25)),
        float(min(times)),
    )


def run_suite_system(sys_cfg, fixed_ks, adaptive_specs, benchmark_full_history: bool = True, repeats: int = 9):
    name = sys_cfg["name"]
    sys_name = sys_cfg["rust_name"]
    params = sys_cfg["params"]
    beta = sys_cfg["beta"]
    z0 = np.asarray(sys_cfg["z0"], dtype=np.float64)
    d = len(z0)
    T = sys_cfg["T"]
    N = sys_cfg["N"]
    t_grid = np.linspace(0.0, T, N + 1, dtype=np.float64)

    # Reference solution
    if sys_name == "mittag_leffler" and N <= 5000:
        arg = -params["decay_rate"] * (t_grid ** beta)
        z_ref = (z0[0] * mittag_leffler(alpha=beta, beta=1.0, z=arg)).reshape(-1, 1)
        fh_time = None
        if benchmark_full_history:
            z_fh, fh_med, fh_iqr, fh_min = benchmark_callable(
                lambda: _adamem_rs.solve_system_full_history(sys_name, params, beta, z0, t_grid),
                warmup=1, repeats=3
            )
            fh_rel, fh_max, fh_fin = compute_errors(z_fh, z_ref)
            fh_rec = {
                "method": "FullHistory",
                "K_label": "O(N^2)",
                "avg_modes": float(N / 2.0),
                "max_modes": int(N),
                "total_mode_updates": int(d * N * (N + 1) // 2),
                "median_sec": fh_med,
                "iqr_sec": fh_iqr,
                "rel_l2_err": fh_rel,
                "max_abs_err": fh_max,
                "final_abs_err": fh_fin,
                "working_bytes": int(8 * 2 * (N + 1) * d),
                "total_bytes": int(8 * 3 * (N + 1) * d),
            }
        else:
            fh_rec = None
    elif benchmark_full_history and N <= 3000:
        z_ref, fh_med, fh_iqr, _ = benchmark_callable(
            lambda: _adamem_rs.solve_system_full_history(sys_name, params, beta, z0, t_grid),
            warmup=1, repeats=3
        )
        fh_rec = {
            "method": "FullHistory",
            "K_label": "O(N^2)",
            "avg_modes": float(N / 2.0),
            "max_modes": int(N),
            "total_mode_updates": int(d * N * (N + 1) // 2),
            "median_sec": fh_med,
            "iqr_sec": fh_iqr,
            "rel_l2_err": 0.0,
            "max_abs_err": 0.0,
            "final_abs_err": 0.0,
            "working_bytes": int(8 * 2 * (N + 1) * d),
            "total_bytes": int(8 * 3 * (N + 1) * d),
        }
    else:
        # High-resolution K=96 SOE reference for N=100,000 (where O(N^2) is ~200s)
        z_ref = _adamem_rs.solve_system_fixed(sys_name, params, beta, 96, z0, t_grid, 1e-5)
        fh_rec = None

    records = []
    if fh_rec is not None:
        records.append(fh_rec)

    # Fixed SOE sweep
    fixed_records = []
    for K in fixed_ks:
        z_fix, med_s, iqr_s, _ = benchmark_callable(
            lambda k_val=K: _adamem_rs.solve_system_fixed(sys_name, params, beta, k_val, z0, t_grid, 1e-4),
            warmup=2, repeats=repeats
        )
        rel_l2, max_abs, fin_abs = compute_errors(z_fix, z_ref)
        mem = estimate_working_bytes(d, N + 1, K, "fixed", [])
        rec = {
            "method": "FixedSOE",
            "K_label": f"K={K}",
            "K": K,
            "avg_modes": float(K),
            "max_modes": int(K),
            "total_mode_updates": int(N * K * d),
            "num_adaptations": 0,
            "num_expansions": 0,
            "num_prunes": 0,
            "median_sec": med_s,
            "iqr_sec": iqr_s,
            "estimator_overhead_pct": 0.0,
            "projection_overhead_pct": 0.0,
            "rel_l2_err": rel_l2,
            "max_abs_err": max_abs,
            "final_abs_err": fin_abs,
            "working_bytes": mem["solver_working_bytes"],
            "total_bytes": mem["total_structural_bytes"],
        }
        records.append(rec)
        fixed_records.append(rec)

    # Adaptive SOE configurations
    for spec in adaptive_specs:
        tol = spec["tol"]
        est_mode = spec["estimator_mode"]
        trans_mode = spec["transition_mode"]
        prune_ratio = spec["prune_ratio"]
        grace = spec["grace_steps"]
        cd_exp = spec["expand_cooldown"]
        cd_prn = spec["prune_cooldown"]
        check_stride = spec.get("check_stride", 1)
        k_init = spec.get("k_init", 8)
        k_min = spec.get("k_min", 4)
        k_max = spec.get("k_max", 64)

        def run_fn(pm=False):
            return _adamem_rs.solve_system_adaptive(
                sys_name, params, beta, z0, t_grid,
                tol, k_init, k_min, k_max, 4, prune_ratio, 3, False,
                est_mode, grace, cd_exp, cd_prn, trans_mode, pm, check_stride
            )

        res, med_s, iqr_s, _ = benchmark_callable(lambda: run_fn(False), warmup=2, repeats=repeats)
        # Separate overhead profiling pass
        t_p0 = time.perf_counter()
        res_prof = run_fn(True)
        prof_total_ns = max(1, int((time.perf_counter() - t_p0) * 1e9))

        z_ad = res["z"]
        rel_l2, max_abs, fin_abs = compute_errors(z_ad, z_ref)
        mem = estimate_working_bytes(d, N + 1, int(res["max_modes"]), est_mode, res["events"])

        # Accuracy-matched Fixed SOE check: find fastest Fixed SOE with rel_l2_err <= adapt rel_l2_err * 1.05
        eligible_fixed = [f for f in fixed_records if f["rel_l2_err"] <= rel_l2 * 1.05]
        if eligible_fixed:
            best_matched_fixed = min(eligible_fixed, key=lambda x: x["median_sec"])
            matched_k = best_matched_fixed["K"]
            speedup_vs_matched = best_matched_fixed["median_sec"] / med_s
        else:
            matched_k = None
            speedup_vs_matched = None

        rec = {
            "method": spec["label"],
            "K_label": f"tol={tol:.0e}",
            "tol": tol,
            "avg_modes": float(res["avg_modes"]),
            "max_modes": int(res["max_modes"]),
            "total_mode_updates": int(res["total_mode_updates"]),
            "num_adaptations": int(res["num_adaptations"]),
            "num_expansions": int(res["num_expansions"]),
            "num_prunes": int(res["num_prunes"]),
            "median_sec": med_s,
            "iqr_sec": iqr_s,
            "estimator_overhead_pct": float(100.0 * res_prof["estimator_time_ns"] / prof_total_ns),
            "projection_overhead_pct": float(100.0 * res_prof["projection_time_ns"] / prof_total_ns),
            "rel_l2_err": rel_l2,
            "max_abs_err": max_abs,
            "final_abs_err": fin_abs,
            "working_bytes": mem["solver_working_bytes"],
            "total_bytes": mem["total_structural_bytes"],
            "matched_fixed_K": matched_k,
            "speedup_vs_matched_fixed": speedup_vs_matched,
        }
        records.append(rec)

    return {
        "benchmark": name,
        "rust_system": sys_name,
        "beta": beta,
        "T": T,
        "N": N,
        "d": d,
        "records": records,
    }


def run_lorenz_chaotic_audit(repeats: int = 5):
    """Distinguishes short-horizon trajectory accuracy from long-horizon statistical invariants on Lorenz."""
    params = {"sigma": 10.0, "rho": 28.0, "beta_l": 8.0 / 3.0}
    z0 = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    beta = 0.90

    # Short horizon (T=2.5, N=1250) against FullHistory
    t_short = np.linspace(0.0, 2.5, 1251, dtype=np.float64)
    z_fh = _adamem_rs.solve_system_full_history("lorenz", params, beta, z0, t_short)
    short_res = []
    for K in [8, 12, 16, 24, 32, 48]:
        zf, med_s, _, _ = benchmark_callable(
            lambda k=K: _adamem_rs.solve_system_fixed("lorenz", params, beta, k, z0, t_short, 1e-4),
            warmup=2, repeats=repeats
        )
        r_l2, _, _ = compute_errors(zf, z_fh)
        short_res.append({"method": f"Fixed K={K}", "rel_l2_err": r_l2, "median_sec": med_s})
    for lbl, est_m, pr in [("Adaptive_Projected", "projected", 0.05), ("Adaptive_Independent", "independent", 0.05)]:
        ra, med_s, _, _ = benchmark_callable(
            lambda em=est_m, p=pr: _adamem_rs.solve_system_adaptive(
                "lorenz", params, beta, z0, t_short, 1e-3, 8, 4, 48, 4, p, 3, False, em, 1, 2, 6, "projection", False
            ),
            warmup=2, repeats=repeats
        )
        r_l2, _, _ = compute_errors(ra["z"], z_fh)
        short_res.append({"method": lbl, "avg_modes": ra["avg_modes"], "rel_l2_err": r_l2, "median_sec": med_s})

    # Long chaotic horizon (T=40.0, N=20,000) statistical attractor invariants vs Fixed K=96
    t_long = np.linspace(0.0, 40.0, 20001, dtype=np.float64)
    z_lref = _adamem_rs.solve_system_fixed("lorenz", params, beta, 96, z0, t_long, 1e-4)
    tail = slice(5000, None)
    ref_mean = np.mean(z_lref[tail], axis=0)
    ref_std = np.std(z_lref[tail], axis=0)
    ref_rad = float(np.mean(np.linalg.norm(z_lref[tail], axis=1)))

    long_res = []
    for K in [12, 16, 24, 32, 48]:
        zf, med_s, _, _ = benchmark_callable(
            lambda k=K: _adamem_rs.solve_system_fixed("lorenz", params, beta, k, z0, t_long, 1e-4),
            warmup=1, repeats=repeats
        )
        m_diff = float(np.linalg.norm(np.mean(zf[tail], axis=0) - ref_mean))
        s_diff = float(np.linalg.norm(np.std(zf[tail], axis=0) - ref_std))
        rad_err = float(abs(np.mean(np.linalg.norm(zf[tail], axis=1)) - ref_rad) / ref_rad)
        traj_diff, _, _ = compute_errors(zf, z_lref)
        long_res.append({
            "method": f"Fixed K={K}",
            "median_sec": med_s,
            "traj_l2_diverged": traj_diff,
            "mean_vec_err": m_diff,
            "std_vec_err": s_diff,
            "rel_radius_err": rad_err,
        })
    for lbl, est_m in [("Adaptive_Projected", "projected"), ("Adaptive_Independent", "independent")]:
        ra, med_s, _, _ = benchmark_callable(
            lambda em=est_m: _adamem_rs.solve_system_adaptive(
                "lorenz", params, beta, z0, t_long, 1e-3, 8, 4, 48, 4, 0.05, 3, False, em, 1, 2, 6, "projection", False
            ),
            warmup=1, repeats=repeats
        )
        za = ra["z"]
        m_diff = float(np.linalg.norm(np.mean(za[tail], axis=0) - ref_mean))
        s_diff = float(np.linalg.norm(np.std(za[tail], axis=0) - ref_std))
        rad_err = float(abs(np.mean(np.linalg.norm(za[tail], axis=1)) - ref_rad) / ref_rad)
        traj_diff, _, _ = compute_errors(za, z_lref)
        long_res.append({
            "method": lbl,
            "avg_modes": ra["avg_modes"],
            "median_sec": med_s,
            "traj_l2_diverged": traj_diff,
            "mean_vec_err": m_diff,
            "std_vec_err": s_diff,
            "rel_radius_err": rad_err,
        })

    return {"short_horizon": short_res, "long_horizon_statistical": long_res}


def main():
    fixed_ks = [4, 8, 12, 16, 24, 32, 48, 64]
    adaptive_specs = [
        {"label": "Adaptive_Projected", "tol": 1e-2, "estimator_mode": "projected", "transition_mode": "projection", "prune_ratio": 0.05, "grace_steps": 3, "expand_cooldown": 6, "prune_cooldown": 8},
        {"label": "Adaptive_Projected", "tol": 1e-3, "estimator_mode": "projected", "transition_mode": "projection", "prune_ratio": 0.05, "grace_steps": 3, "expand_cooldown": 6, "prune_cooldown": 8},
        {"label": "Adaptive_Projected", "tol": 1e-4, "estimator_mode": "projected", "transition_mode": "projection", "prune_ratio": 0.05, "grace_steps": 3, "expand_cooldown": 6, "prune_cooldown": 8},
        {"label": "Adaptive_NoPrune", "tol": 1e-3, "estimator_mode": "projected", "transition_mode": "projection", "prune_ratio": 0.0, "grace_steps": 3, "expand_cooldown": 6, "prune_cooldown": 8},
        {"label": "Adaptive_Independent", "tol": 1e-2, "estimator_mode": "independent", "transition_mode": "projection", "prune_ratio": 0.05, "grace_steps": 1, "expand_cooldown": 2, "prune_cooldown": 6},
        {"label": "Adaptive_Independent", "tol": 1e-3, "estimator_mode": "independent", "transition_mode": "projection", "prune_ratio": 0.05, "grace_steps": 1, "expand_cooldown": 2, "prune_cooldown": 6},
        {"label": "Adaptive_Independent", "tol": 1e-4, "estimator_mode": "independent", "transition_mode": "projection", "prune_ratio": 0.05, "grace_steps": 1, "expand_cooldown": 2, "prune_cooldown": 6},
        {"label": "Adaptive_UnboundedGram", "tol": 1e-3, "estimator_mode": "projected", "transition_mode": "unbounded_gram", "prune_ratio": 0.05, "grace_steps": 3, "expand_cooldown": 6, "prune_cooldown": 8},
        {"label": "Adaptive_Truncation", "tol": 1e-3, "estimator_mode": "projected", "transition_mode": "truncation", "prune_ratio": 0.05, "grace_steps": 3, "expand_cooldown": 6, "prune_cooldown": 8},
        {"label": "Adaptive_FastStride16", "tol": 1e-3, "estimator_mode": "projected", "transition_mode": "projection", "prune_ratio": 0.05, "grace_steps": 3, "expand_cooldown": 1, "prune_cooldown": 2, "check_stride": 16},
        {"label": "Adaptive_FastStride16", "tol": 1e-4, "estimator_mode": "projected", "transition_mode": "projection", "prune_ratio": 0.05, "grace_steps": 3, "expand_cooldown": 1, "prune_cooldown": 2, "check_stride": 16},
    ]

    systems_n2k = [
        {"name": "MittagLeffler_b0.65_N2000", "rust_name": "mittag_leffler", "params": {"decay_rate": 1.0}, "beta": 0.65, "z0": [1.0], "T": 10.0, "N": 2000},
        {"name": "MittagLeffler_b0.80_N2000", "rust_name": "mittag_leffler", "params": {"decay_rate": 1.0}, "beta": 0.80, "z0": [1.0], "T": 10.0, "N": 2000},
        {"name": "Duffing_b0.80_N2000", "rust_name": "duffing", "params": {"alpha": -1.0, "mu": 1.0, "delta": 0.2, "gamma": 0.3, "omega": 1.2}, "beta": 0.80, "z0": [1.0, 0.0], "T": 10.0, "N": 2000},
        {"name": "VanDerPol_b0.85_N2000", "rust_name": "van_der_pol", "params": {"mu": 1.2}, "beta": 0.85, "z0": [1.5, 0.0], "T": 10.0, "N": 2000},
        {"name": "FitzHughNagumo_b0.80_N2000", "rust_name": "fitzhugh_nagumo", "params": {"a": 0.7, "b": 0.8, "tau": 12.5, "i_ext": 0.5}, "beta": 0.80, "z0": [-1.0, -0.5], "T": 20.0, "N": 2000},
        {"name": "MultiscaleTransient_b0.75_N2000", "rust_name": "multiscale_transient", "params": {"decay_rate": 0.5, "burst_amp": 4.0, "burst_center": 2.5, "burst_width": 0.35, "burst_freq": 18.0}, "beta": 0.75, "z0": [1.0], "T": 10.0, "N": 2000},
    ]

    systems_n100k = [
        {"name": "Duffing_b0.80_N100000", "rust_name": "duffing", "params": {"alpha": -1.0, "mu": 1.0, "delta": 0.2, "gamma": 0.3, "omega": 1.2}, "beta": 0.80, "z0": [1.0, 0.0], "T": 20.0, "N": 100000},
        {"name": "MultiscaleTransient_b0.75_N100000", "rust_name": "multiscale_transient", "params": {"decay_rate": 0.5, "burst_amp": 4.0, "burst_center": 2.5, "burst_width": 0.35, "burst_freq": 18.0}, "beta": 0.75, "z0": [1.0], "T": 10.0, "N": 100000},
    ]

    print("=" * 100)
    print("PHASE XI-D: ACCURACY-MATCHED NATIVE RUST BENCHMARK")
    print("=" * 100)

    suite_results = []
    for cfg in systems_n2k:
        res = run_suite_system(cfg, fixed_ks, adaptive_specs, benchmark_full_history=True, repeats=9)
        suite_results.append(res)
        print(f"\n--- {cfg['name']} ---")
        for r in res["records"]:
            if r["method"] in ("FullHistory", "FixedSOE") and r.get("K") not in (None, 8, 16, 24, 32, 48):
                if r["method"] != "FullHistory":
                    continue
            ms = r["median_sec"] * 1e3
            spd = r.get("speedup_vs_matched_fixed")
            spd_s = f" | vs_matched_K{r['matched_fixed_K']}={spd:.2f}x" if spd is not None else ""
            print(
                f"  {r['method']:22s} ({r['K_label']:8s}): t={ms:7.3f}ms "
                f"| Kbar={r['avg_modes']:5.1f} relL2={r['rel_l2_err']:.2e} "
                f"| upd={r['total_mode_updates']:7d} est={r.get('estimator_overhead_pct',0.0):4.1f}%{spd_s}"
            )

    long_results = []
    long_specs = [s for s in adaptive_specs if s["label"] in ("Adaptive_Projected", "Adaptive_Independent", "Adaptive_NoPrune", "Adaptive_FastStride16")]
    for cfg in systems_n100k:
        res = run_suite_system(cfg, [8, 16, 24, 32, 48, 64], long_specs, benchmark_full_history=False, repeats=5)
        long_results.append(res)
        print(f"\n--- {cfg['name']} (Long Horizon N=100,000) ---")
        for r in res["records"]:
            if r["method"] == "FixedSOE" and r["K"] not in (16, 24, 32, 48, 64):
                continue
            ms = r["median_sec"] * 1e3
            spd = r.get("speedup_vs_matched_fixed")
            spd_s = f" | vs_matched_K{r['matched_fixed_K']}={spd:.2f}x" if spd is not None else ""
            print(
                f"  {r['method']:22s} ({r['K_label']:8s}): t={ms:7.2f}ms "
                f"| Kbar={r['avg_modes']:5.1f} relL2={r['rel_l2_err']:.2e} "
                f"| est={r.get('estimator_overhead_pct',0.0):4.1f}%{spd_s}"
            )

    lorenz_audit = run_lorenz_chaotic_audit(repeats=5)
    print("\n--- Lorenz Chaotic Short vs Long Statistical Audit ---")
    for r in lorenz_audit["long_horizon_statistical"]:
        print(
            f"  {r['method']:22s}: t={r['median_sec']*1e3:6.2f}ms traj_diff={r['traj_l2_diverged']:.2e} "
            f"mean_err={r['mean_vec_err']:.3f} rad_err={r['rel_radius_err']:.4f}"
        )

    payload = {
        "metadata": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "backend": "_adamem_rs (Rust release profile)",
            "rss_bytes_after_run": get_process_rss_bytes(),
        },
        "benchmarks_n2000": suite_results,
        "benchmarks_n100000": long_results,
        "lorenz_chaotic_audit": lorenz_audit,
    }

    os.makedirs("results", exist_ok=True)
    os.makedirs("paper/figures", exist_ok=True)
    with open("results/phase11d_rust_pareto.json", "w") as fp:
        json.dump(payload, fp, indent=2)

    # Light-mode 4-panel Pareto & Overhead Figure
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.8))
    fig.patch.set_facecolor("white")
    for ax in axes.flat:
        ax.set_facecolor("white")
        ax.grid(True, which="both", ls=":", color="#cbd5e1", alpha=0.6)
        ax.tick_params(colors="#1e293b", which="both")
        for sp_line in ax.spines.values():
            sp_line.set_color("#94a3b8")

    def plot_pareto(ax, bench_dict, title):
        recs = bench_dict["records"]
        fix = [r for r in recs if r["method"] == "FixedSOE"]
        ap = [r for r in recs if r["method"] == "Adaptive_Projected"]
        ai = [r for r in recs if r["method"] == "Adaptive_Independent"]
        anp = [r for r in recs if r["method"] == "Adaptive_NoPrune"]
        fh = [r for r in recs if r["method"] == "FullHistory"]

        ax.loglog([r["median_sec"] * 1e3 for r in fix], [max(r["rel_l2_err"], 1e-12) for r in fix], "o-", color="#0f172a", lw=2.0, label="Fixed SOE (K=4..64)")
        for r in fix:
            if r["K"] in (8, 16, 32, 64):
                ax.annotate(f"K={r['K']}", (r["median_sec"] * 1e3, max(r["rel_l2_err"], 1e-12)), textcoords="offset points", xytext=(4, 4), fontsize=7.5, color="#334155")
        ax.loglog([r["median_sec"] * 1e3 for r in ap], [max(r["rel_l2_err"], 1e-12) for r in ap], "s--", color="#dc2626", lw=1.7, markersize=6, label="Adaptive Projected")
        ax.loglog([r["median_sec"] * 1e3 for r in ai], [max(r["rel_l2_err"], 1e-12) for r in ai], "^-", color="#2563eb", lw=1.7, markersize=7, label="Adaptive Independent")
        if anp:
            ax.scatter([r["median_sec"] * 1e3 for r in anp], [max(r["rel_l2_err"], 1e-12) for r in anp], marker="D", s=48, color="#d97706", label="Adaptive No-Prune")
        if fh and fh[0]["rel_l2_err"] > 0:
            ax.scatter([fh[0]["median_sec"] * 1e3], [fh[0]["rel_l2_err"]], marker="*", s=110, color="#059669", label="Full History ABM")
        ax.set_title(title, color="#0f172a", fontweight="bold", fontsize=11)
        ax.set_xlabel("Median Rust Wall-Clock Time (ms)", color="#1e293b")
        ax.set_ylabel("Relative L2 Trajectory Error", color="#1e293b")
        ax.legend(facecolor="white", edgecolor="#cbd5e1", fontsize=8.2)

    plot_pareto(axes[0, 0], suite_results[2], "A. Duffing (beta=0.80, N=2000): Accuracy vs Runtime")
    plot_pareto(axes[0, 1], long_results[1], "B. Multiscale Transient (N=100,000): Accuracy vs Runtime")

    # Panel C: Runtime Ratio vs Accuracy-Matched Fixed SOE across N=2000 systems (Adaptive / Matched Fixed)
    ax = axes[1, 0]
    sys_labels = []
    ratios_proj = []
    ratios_ind = []
    for res in suite_results:
        sys_labels.append(res["benchmark"].split("_")[0])
        rp = [r for r in res["records"] if r["method"] == "Adaptive_Projected" and r.get("tol") == 1e-3][0]
        ri = [r for r in res["records"] if r["method"] == "Adaptive_Independent" and r.get("tol") == 1e-3][0]
        ratios_proj.append(1.0 / rp["speedup_vs_matched_fixed"] if rp.get("speedup_vs_matched_fixed") else 1.0)
        ratios_ind.append(1.0 / ri["speedup_vs_matched_fixed"] if ri.get("speedup_vs_matched_fixed") else 1.0)
    x = np.arange(len(sys_labels))
    ax.bar(x - 0.18, ratios_proj, width=0.35, color="#dc2626", edgecolor="#7f1d1d", label="Adaptive Projected / Matched Fixed")
    ax.bar(x + 0.18, ratios_ind, width=0.35, color="#2563eb", edgecolor="#1e3a8a", label="Adaptive Independent / Matched Fixed")
    ax.axhline(1.0, color="#0f172a", ls="--", lw=1.3, label="Parity = 1.0x (<1 means Adaptive faster)")
    ax.set_xticks(x)
    ax.set_xticklabels(sys_labels, rotation=20, ha="right", color="#1e293b", fontsize=9)
    ax.set_title("C. Runtime Relative to Accuracy-Matched Fixed SOE (tol=1e-3)", color="#0f172a", fontweight="bold", fontsize=11)
    ax.set_ylabel("Runtime Ratio (Adapt / Matched Fixed)", color="#1e293b")
    ax.legend(facecolor="white", edgecolor="#cbd5e1", fontsize=8.5)

    # Panel D: Overhead Breakdown on N=100,000 Duffing & Multiscale (Estimator vs Projection vs Integration)
    ax = axes[1, 1]
    prof_labels = []
    est_pcts, proj_pcts, core_pcts = [], [], []
    for res in long_results:
        bshort = res["benchmark"].split("_")[0]
        for mname in ["Adaptive_Projected", "Adaptive_Independent"]:
            r = [x for x in res["records"] if x["method"] == mname and x.get("tol") == 1e-3][0]
            prof_labels.append(f"{bshort}\n({'Proj' if 'Proj' in mname else 'Indep'})")
            ep = r["estimator_overhead_pct"]
            pp = r["projection_overhead_pct"]
            est_pcts.append(ep)
            proj_pcts.append(pp)
            core_pcts.append(max(0.0, 100.0 - ep - pp))
    xp = np.arange(len(prof_labels))
    ax.bar(xp, core_pcts, color="#cbd5e1", edgecolor="#475569", label="Core ETD-RK2 + RHS (%)")
    ax.bar(xp, est_pcts, bottom=core_pcts, color="#f59e0b", edgecolor="#92400e", label="Error Estimator Overhead (%)")
    ax.bar(xp, proj_pcts, bottom=np.array(core_pcts) + np.array(est_pcts), color="#dc2626", edgecolor="#7f1d1d", label="Projection Reconfig (%)")
    ax.set_xticks(xp)
    ax.set_xticklabels(prof_labels, color="#1e293b", fontsize=9)
    ax.set_ylim(0, 108)
    ax.set_title("D. Native Rust Wall-Clock Breakdown (N=100,000, tol=1e-3)", color="#0f172a", fontweight="bold", fontsize=11)
    ax.set_ylabel("Share of Runtime (%)", color="#1e293b")
    ax.legend(facecolor="white", edgecolor="#cbd5e1", fontsize=8.5)

    plt.tight_layout()
    plt.savefig("results/phase11d_rust_pareto.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.savefig("paper/figures/phase11d_rust_pareto.png", dpi=300, bbox_inches="tight", facecolor="white")
    print("\nSaved results/phase11d_rust_pareto.json and light-mode figures.")


if __name__ == "__main__":
    main()
