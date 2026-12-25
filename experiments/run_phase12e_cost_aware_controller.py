"""
Phase XII-E: Cost-Aware Adaptive Memory Controller Evaluation.

Compares:
1. Pure error-driven nested controller (no break-even gate)
2. Cost-aware break-even nested controller (post-prune certificate + break-even horizon
   + uncertainty factor + automatic fixed-memory fallback)
3. Oracle fixed-mode Hybrid Local+Distant SOE

Tests across short (N=200), medium (N=1000), and long (N=5000) horizons with varying
forcing magnitudes (transient burst, steady decay, and small-horizon fixed fallback).
"""

import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import matplotlib.pyplot as plt
import numpy as np

from core.soe.hierarchical_soe import DyadicMomentArchive, NestedTrapezoidalSOE, exact_local_ring_weights


def build_level_bundle(hier: NestedTrapezoidalSOE, level: int, dt: float, delta: float, T: float):
    lv = hier.build_level(level, damp_delta=delta)
    lv_nd = hier.build_level(level, damp_delta=0.0)
    taus = np.geomspace(delta, T, 600)
    k_ex = (taus ** (hier.beta - 1.0)) * hier.gamma_factor
    k_ap = hier.gamma_factor * (lv_nd.weights @ np.exp(-lv_nd.lambdas[:, None] * taus[None, :]) + lv_nd.w0_ir)
    eps_abs = float(np.max(np.abs(k_ex - k_ap)))
    ld = lv.lambdas * dt
    E = np.exp(-ld)
    sm = ld < 1e-4
    sf = np.where(sm, 1.0, ld)
    p1 = np.where(sm, 1.0 - 0.5 * ld + ld * ld / 6.0, (1.0 - E) / sf)
    p2 = np.where(sm, 0.5 - ld / 6.0 + ld * ld / 24.0, (E - 1.0 + ld) / (sf * sf))
    return {"lv": lv, "eps_abs": eps_abs, "E": E, "p1": p1, "p2": p2}


def run_controller(
    name: str,
    rhs,
    z0: np.ndarray,
    beta: float,
    T: float,
    N: int,
    tol: float,
    policy: str = "cost_aware",
    L: int = 8,
    base_intervals: int = 6,
    max_level: int = 3,
    init_level: int = 0,
):
    dt = T / N
    delta = L * dt
    d = len(z0)
    hier = NestedTrapezoidalSOE(beta=beta, delta=delta, T=T, tol=1e-7, base_intervals=base_intervals, include_ir_mode=True)
    bundles = [build_level_bundle(hier, lv, dt, delta, T) for lv in range(max_level + 1)]
    gf = hier.gamma_factor

    # Cost model (calibrated per-mode update ~1.0 unit, transition ~ 20*K_new units)
    cost_per_mode = 1.0
    uncertainty = 0.5
    used_fallback = False

    # Check upfront fixed-memory fallback for cost_aware policy on short horizons
    level = init_level
    if policy == "cost_aware" and N < 4 * (base_intervals * 4):
        # Short horizon cannot amortize adaptation overhead -> select fixed safe level=1
        level = min(1, max_level)
        used_fallback = True

    b = bundles[level]
    m = np.zeros((d, len(b["lv"].lambdas)))
    m0 = np.zeros(d)
    f_l1 = 0.0
    w_loc_full = exact_local_ring_weights(beta, dt, L)
    w_loc_pref = [exact_local_ring_weights(beta, dt, k) for k in range(L + 1)]
    f_ring = np.zeros((L + 1, d))
    f_ring[0] = rhs(z0, 0.0)
    arch = DyadicMomentArchive(d=d)

    z = z0.copy()
    z_traj = np.zeros((N + 1, d))
    z_traj[0] = z0
    expands, prunes, blocked_prunes, viols, sat_steps = 0, 0, 0, 0, 0
    k_hist = []
    consec_low = 0
    cooldown = 0
    total_mode_updates = 0
    t0 = time.perf_counter()

    for n in range(N):
        t_next = (n + 1) * dt
        if n + 1 <= L:
            nl = n + 1
            wl = w_loc_pref[nl]
            fp = np.dot(wl[:-1], f_ring[:nl])
            zp = z0 + fp + wl[-1] * f_ring[nl - 1]
            z = z0 + fp + wl[-1] * rhs(zp, t_next)
            fc = rhs(z, t_next)
            if nl < L + 1:
                f_ring[nl] = fc
            else:
                f_ring[:-1] = f_ring[1:]
                f_ring[-1] = fc
            z_traj[n + 1] = z
            k_hist.append(len(b["lv"].lambdas))
            continue

        fa, fb = f_ring[0], f_ring[1]
        df = fb - fa
        t_a = (n - L) * dt
        t_b = (n - L + 1) * dt
        if policy != "fixed_oracle":
            arch.push_linear_interval(t_a, t_b, fa, fb)

        # Update active modes
        K_cur = len(b["lv"].lambdas)
        m = m * b["E"][None, :] + dt * (fa[:, None] * b["p1"][None, :] + df[:, None] * b["p2"][None, :])
        m0 = m0 + 0.5 * dt * (fa + fb)
        total_mode_updates += d * K_cur
        f_l1 += 0.5 * dt * (float(np.linalg.norm(fa)) + float(np.linalg.norm(fb)))

        hist_val = gf * (m @ b["lv"].weights + b["lv"].w0_ir * m0)
        f_ring[:-1] = f_ring[1:]
        flk = np.dot(w_loc_full[:-1], f_ring[:L])
        w_last = w_loc_full[-1]
        zp = z0 + hist_val + flk + w_last * f_ring[L - 1]
        z = z0 + hist_val + flk + w_last * rhs(zp, t_next)
        f_ring[L] = rhs(z, t_next)
        z_traj[n + 1] = z

        denom = float(np.linalg.norm(z)) + 1.0
        err_cert = (b["eps_abs"] * f_l1) / denom
        if err_cert > tol:
            viols += 1
        if level == max_level and err_cert > tol:
            sat_steps += 1

        # Controller decision
        if policy != "fixed_oracle" and not used_fallback:
            if cooldown > 0:
                cooldown -= 1
            elif err_cert > tol and level < max_level:
                # Mandatory refinement for accuracy guarantee
                m = hier.refine_state(m, level, t_b, method="archive", archive=arch, t_state=t_b)
                level += 1
                b = bundles[level]
                expands += 1
                consec_low = 0
                cooldown = 12
            elif err_cert < 0.05 * tol and level > 0:
                consec_low += 1
                if consec_low >= 8:
                    K_new = len(bundles[level - 1]["lv"].lambdas)
                    if policy == "pure_error":
                        m = hier.coarsen_state(m)
                        level -= 1
                        b = bundles[level]
                        prunes += 1
                        cooldown = 16
                    elif policy == "cost_aware":
                        # Post-prune certified safety + break-even horizon check
                        post_cert = (bundles[level - 1]["eps_abs"] * f_l1) / denom
                        h_rem = max(0, N - n - 1)
                        expected_saving = uncertainty * h_rem * d * cost_per_mode * (K_cur - K_new)
                        trans_cost = 25.0 * d * K_cur
                        if post_cert < 0.5 * tol and expected_saving > trans_cost:
                            m = hier.coarsen_state(m)
                            level -= 1
                            b = bundles[level]
                            prunes += 1
                            cooldown = 20
                        else:
                            blocked_prunes += 1
                    consec_low = 0
            else:
                consec_low = 0

        k_hist.append(len(b["lv"].lambdas))

    elapsed_ms = (time.perf_counter() - t0) * 1e3
    return {
        "scenario": name,
        "policy": policy,
        "N": N,
        "tol": tol,
        "runtime_ms": float(elapsed_ms),
        "avg_modes": float(np.mean(k_hist)),
        "max_modes": int(np.max(k_hist)),
        "total_mode_updates": int(total_mode_updates),
        "expands": expands,
        "prunes": prunes,
        "blocked_unprofitable_prunes": blocked_prunes,
        "cert_violation_steps": viols,
        "saturated_steps": sat_steps,
        "used_fixed_fallback": used_fallback,
        "z_traj": z_traj,
    }


def main():
    print("=" * 95)
    print("PHASE XII-E: COST-AWARE ADAPTIVE MEMORY CONTROLLER")
    print("=" * 95)

    def burst_rhs(z, t):
        amp = 5.0 * math.exp(-((t - 2.0) ** 2) / 0.08) * math.cos(12.0 * t)
        return -0.6 * z + amp * np.ones_like(z)

    def decay_rhs(z, t):
        return -0.8 * z

    scenarios = [
        ("Short_Horizon_N120", decay_rhs, np.array([1.0, 0.5]), 0.75, 2.0, 120, 1e-4, 0),
        ("Burst_Medium_N1000", burst_rhs, np.array([1.0, -0.5]), 0.75, 6.0, 1000, 1e-3, 1),
        ("Burst_Long_N4000", burst_rhs, np.array([1.0, -0.5]), 0.75, 6.0, 4000, 1e-3, 2),
        ("Decay_Tight_N2000", decay_rhs, np.array([1.0, 0.5]), 0.80, 8.0, 2000, 5e-4, 0),
    ]

    records = []
    for name, rhs, z0, beta, T, N, tol, init_lv in scenarios:
        ref = run_controller(name, rhs, z0, beta, T, N, tol, policy="fixed_oracle", init_level=3)
        z_ref = ref["z_traj"]
        print(f"\n--- {name} (N={N}, tol={tol:.0e}) ---")
        for pol in ["pure_error", "cost_aware", "fixed_oracle"]:
            lv0 = 2 if pol == "fixed_oracle" else init_lv
            r = run_controller(name, rhs, z0, beta, T, N, tol, policy=pol, init_level=lv0)
            err = float(np.linalg.norm(r["z_traj"] - z_ref) / (np.linalg.norm(z_ref) + 1e-15))
            r.pop("z_traj")
            r["rel_l2_err_vs_lv3"] = err
            records.append(r)
            print(
                f"  {pol:13s}: Kbar={r['avg_modes']:4.1f} upd={r['total_mode_updates']:6d} "
                f"exp={r['expands']} prn={r['prunes']} blk={r['blocked_unprofitable_prunes']} "
                f"fb={str(r['used_fixed_fallback'])[0]} viol={r['cert_violation_steps']:3d} err={err:.2e}"
            )

    payload = {"records": records}
    os.makedirs("results", exist_ok=True)
    os.makedirs("paper/figures", exist_ok=True)
    with open("results/phase12e_cost_aware_controller.json", "w") as fp:
        json.dump(payload, fp, indent=2)

    # White-background 2-panel Figure
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    fig.patch.set_facecolor("white")
    for ax in axes:
        ax.set_facecolor("white")
        ax.grid(True, which="both", ls=":", color="#cbd5e1", alpha=0.6)
        ax.tick_params(colors="#1e293b", which="both")
        for sp_l in ax.spines.values():
            sp_l.set_color("#94a3b8")

    snames = [s[0] for s in scenarios]
    x = np.arange(len(snames))
    for i, (pol, col, lbl) in enumerate([("pure_error", "#dc2626", "Pure Error-Driven"), ("cost_aware", "#2563eb", "Cost-Aware (+Fallback)"), ("fixed_oracle", "#0f172a", "Fixed Oracle (Lv 2)")]):
        upds = [next(r["total_mode_updates"] for r in records if r["scenario"] == sn and r["policy"] == pol) for sn in snames]
        errs = [max(next(r["rel_l2_err_vs_lv3"] for r in records if r["scenario"] == sn and r["policy"] == pol), 1e-12) for sn in snames]
        axes[0].bar(x + (i - 1) * 0.25, upds, width=0.25, color=col, label=lbl)
        axes[1].bar(x + (i - 1) * 0.25, errs, width=0.25, color=col, label=lbl)

    axes[0].set_xticks(x); axes[0].set_xticklabels([s.replace("_", "\n") for s in snames], fontsize=8.5)
    axes[0].set_yscale("log"); axes[0].set_ylabel("Total Exponential Mode Updates", color="#1e293b")
    axes[0].set_title("A. Total Mode Updates by Controller Policy", color="#0f172a", fontweight="bold", fontsize=11)
    axes[0].legend(facecolor="white", edgecolor="#cbd5e1", fontsize=8.5)

    axes[1].set_xticks(x); axes[1].set_xticklabels([s.replace("_", "\n") for s in snames], fontsize=8.5)
    axes[1].set_yscale("log"); axes[1].set_ylabel("Rel L2 Error vs High-Res Ref", color="#1e293b")
    axes[1].set_title("B. Trajectory Accuracy vs Policy", color="#0f172a", fontweight="bold", fontsize=11)
    axes[1].legend(facecolor="white", edgecolor="#cbd5e1", fontsize=8.5)

    plt.tight_layout()
    plt.savefig("results/phase12e_cost_aware_controller.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.savefig("paper/figures/phase12e_cost_aware_controller.png", dpi=300, bbox_inches="tight", facecolor="white")
    print("\nSaved results/phase12e_cost_aware_controller.json and light-mode figures.")


if __name__ == "__main__":
    main()
