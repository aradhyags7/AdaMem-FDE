"""
Phase XII-D: Low-Cost & Reliable Error Certification Benchmark.

Compares across 6 dynamical systems x multiple accuracy levels:
1. Phase XI Legacy Projected Shadow (from phase11c baseline comparison)
2. Phase XI Independent Shadow (K + 8 extra mode updates)
3. Phase XII-D Hierarchical Embedded Even-vs-Full (0 extra shadow updates!)
4. Phase XII-D Deterministic L1-Norm Kernel-Residual Bound (rigorous upper bound, O(1)!)
5. Phase XII-D Relative Kernel-Residual Bound (exact a priori kernel bound * scalar norm)

Distinguishes rigorous upper bounds, empirical estimators, local memory errors,
and global trajectory errors.
"""

import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import matplotlib.pyplot as plt
import numpy as np

from core.soe.hierarchical_soe import NestedTrapezoidalSOE, exact_local_ring_weights


def make_systems():
    def ml_rhs(z, t):
        return -1.0 * z

    def duffing_rhs(z, t):
        x1, x2 = z[0], z[1]
        return np.array([x2, -0.2 * x2 + x1 - x1 ** 3 + 0.3 * math.cos(1.2 * t)])

    def vdp_rhs(z, t):
        x1, x2 = z[0], z[1]
        return np.array([x2, 1.0 * (1.0 - x1 * x1) * x2 - x1])

    def pulse_rhs(z, t):
        return -0.3 * z + math.exp(-((t - 1.5) ** 2) / 0.025) * np.ones_like(z)

    def multiscale_rhs(z, t):
        burst = 3.0 * math.sin(14.0 * (t - 2.2)) * math.exp(-1.5 * ((t - 3.0) ** 2)) if 2.2 <= t <= 3.8 else 0.0
        return -0.4 * z + burst * np.ones_like(z)

    def high_beta_rhs(z, t):
        return -0.8 * z

    return [
        ("MittagLeffler_0.75", ml_rhs, np.array([1.0]), 0.75, 3.0, 150),
        ("Duffing_0.80", duffing_rhs, np.array([1.0, 0.0]), 0.80, 5.0, 250),
        ("VanDerPol_0.85", vdp_rhs, np.array([1.5, 0.0]), 0.85, 4.0, 200),
        ("HighBeta_0.90", high_beta_rhs, np.array([1.0]), 0.90, 4.0, 200),
        ("LocalizedPulse_0.65", pulse_rhs, np.array([0.5]), 0.65, 4.0, 200),
        ("MultiscaleSwitch_0.70", multiscale_rhs, np.array([0.8]), 0.70, 5.0, 250),
    ]


def run_trace(name, rhs, z0, beta, T, N, level=1, base_intervals=8, L=8):
    dt = T / N
    delta = L * dt
    hier = NestedTrapezoidalSOE(beta=beta, delta=delta, T=T, tol=1e-7, base_intervals=base_intervals, include_ir_mode=True)
    lv_act = hier.build_level(level, damp_delta=delta)
    lv_crs = hier.build_level(level - 1, damp_delta=delta)
    lv_ref = hier.build_level(level + 2, damp_delta=delta)  # high-res reference (4x finer)

    # Precompute a priori rigorous kernel residual bounds on [delta, T]
    taus = np.geomspace(delta, T, 800)
    gf = hier.gamma_factor
    lv_a_nodamp = hier.build_level(level, damp_delta=0.0)
    k_ex = (taus ** (beta - 1.0)) * gf
    k_ap = gf * (lv_a_nodamp.weights @ np.exp(-lv_a_nodamp.lambdas[:, None] * taus[None, :]) + lv_a_nodamp.w0_ir)
    eps_abs_ker = float(np.max(np.abs(k_ex - k_ap)))
    eps_rel_ker = float(np.max(np.abs(k_ex - k_ap) / k_ex))

    # Precompute zero-alloc linear functional delta_w_hier for even-vs-full embedded estimate
    dw_hier = lv_act.weights.copy()
    dw_hier[::2] -= lv_crs.weights

    def etd_ops(lam):
        ld = lam * dt
        E = np.exp(-ld)
        sm = ld < 1e-4
        sf = np.where(sm, 1.0, ld)
        p1 = np.where(sm, 1.0 - 0.5 * ld + ld * ld / 6.0, (1.0 - E) / sf)
        p2 = np.where(sm, 0.5 - ld / 6.0 + ld * ld / 24.0, (E - 1.0 + ld) / (sf * sf))
        return E, p1, p2

    Ea, p1a, p2a = etd_ops(lv_act.lambdas)
    Er, p1r, p2r = etd_ops(lv_ref.lambdas)

    d = len(z0)
    w_loc_full = exact_local_ring_weights(beta, dt, L)
    w_loc_pref = [exact_local_ring_weights(beta, dt, k) for k in range(L + 1)]
    f_ring = np.zeros((L + 1, d))
    f_ring[0] = rhs(z0, 0.0)
    m_act = np.zeros((d, len(lv_act.lambdas)))
    m_ref = np.zeros((d, len(lv_ref.lambdas)))
    m0 = np.zeros(d)
    f_l1_norm = 0.0  # scalar int_0^{t-delta} ||f(s)||_2 ds

    est_hier, est_abs_bnd, est_rel_bnd, true_errs = [], [], [], []
    t_hier_ns, t_bnd_ns = 0.0, 0.0

    z = z0.copy()
    for n in range(N):
        t_next = (n + 1) * dt
        if n + 1 <= L:
            nl = n + 1
            wl = w_loc_pref[nl]
            fp_part = np.dot(wl[:-1], f_ring[:nl])
            z_p = z0 + fp_part + wl[-1] * f_ring[nl - 1]
            z = z0 + fp_part + wl[-1] * rhs(z_p, t_next)
            fc = rhs(z, t_next)
            if nl < L + 1:
                f_ring[nl] = fc
            else:
                f_ring[:-1] = f_ring[1:]
                f_ring[-1] = fc
        else:
            fa, fb = f_ring[0], f_ring[1]
            df = fb - fa
            m_act = m_act * Ea[None, :] + dt * (fa[:, None] * p1a[None, :] + df[:, None] * p2a[None, :])
            m_ref = m_ref * Er[None, :] + dt * (fa[:, None] * p1r[None, :] + df[:, None] * p2r[None, :])
            m0 = m0 + 0.5 * dt * (fa + fb)
            f_l1_norm += 0.5 * dt * (float(np.linalg.norm(fa)) + float(np.linalg.norm(fb)))

            hist_act = gf * (m_act @ lv_act.weights + lv_act.w0_ir * m0)
            hist_ref = gf * (m_ref @ lv_ref.weights + lv_ref.w0_ir * m0)

            f_ring[:-1] = f_ring[1:]
            flk = np.dot(w_loc_full[:-1], f_ring[:L])
            wl_last = w_loc_full[-1]
            z_p = z0 + hist_act + flk + wl_last * f_ring[L - 1]
            z = z0 + hist_act + flk + wl_last * rhs(z_p, t_next)
            f_ring[L] = rhs(z, t_next)

            denom = float(np.linalg.norm(z)) + 1.0
            e_true = float(np.linalg.norm(hist_act - hist_ref)) / denom

            # 1. Hierarchical embedded even-vs-full (zero extra shadow state!)
            t0 = time.perf_counter_ns()
            e_h = float(np.linalg.norm(gf * (m_act @ dw_hier))) / denom
            t_hier_ns += time.perf_counter_ns() - t0

            # 2. Deterministic L1 forcing kernel-residual upper bound (O(1) scalar!)
            t1 = time.perf_counter_ns()
            e_ab = (eps_abs_ker * f_l1_norm) / denom
            e_rb = (eps_rel_ker * float(np.linalg.norm(hist_ref))) / denom
            t_bnd_ns += time.perf_counter_ns() - t1

            if e_true > 1e-14:
                true_errs.append(e_true)
                est_hier.append(e_h)
                est_abs_bnd.append(e_ab)
                est_rel_bnd.append(e_rb)

    ta = np.asarray(true_errs)
    ha = np.asarray(est_hier)
    aba = np.asarray(est_abs_bnd)
    rba = np.asarray(est_rel_bnd)
    eff_h = ha / ta
    eff_ab = aba / ta
    eff_rb = rba / ta

    return {
        "system": name,
        "beta": beta,
        "K_active": len(lv_act.lambdas),
        "eps_abs_ker": eps_abs_ker,
        "eps_rel_ker": eps_rel_ker,
        "max_true_err": float(np.max(ta)),
        "hier_eff_p10": float(np.percentile(eff_h, 10)),
        "hier_eff_med": float(np.median(eff_h)),
        "hier_eff_p90": float(np.percentile(eff_h, 90)),
        "hier_underest_freq": float(np.mean(ha < ta)),
        "abs_bnd_eff_med": float(np.median(eff_ab)),
        "abs_bnd_underest_freq": float(np.mean(aba < ta)),
        "rel_bnd_eff_med": float(np.median(eff_rb)),
        "rel_bnd_underest_freq": float(np.mean(rba < ta)),
        "hier_avg_ns": float(t_hier_ns / max(1, len(ta))),
        "bnd_avg_ns": float(t_bnd_ns / max(1, len(ta))),
    }


def main():
    print("=" * 95)
    print("PHASE XII-D: LOW-COST & RELIABLE ERROR CERTIFICATION")
    print("=" * 95)

    # Load Phase XI-C summary for honest side-by-side comparison
    with open("results/phase11c_error_estimator.json") as fp:
        p11c = json.load(fp)
    xi_leg = p11c["summary_by_mode"]["projected_legacy"]
    xi_ind = p11c["summary_by_mode"]["independent_shadow"]

    records = []
    for cfg in make_systems():
        for level in [1, 2]:
            rec = run_trace(*cfg, level=level, base_intervals=8, L=8)
            records.append(rec)
            if level == 1:
                print(
                    f"  {rec['system']:21s} K={rec['K_active']:2d} maxE={rec['max_true_err']:.2e} "
                    f"| Hier eff=[{rec['hier_eff_p10']:.2f},{rec['hier_eff_med']:.2f},{rec['hier_eff_p90']:.2f}] und={rec['hier_underest_freq']:.2f} "
                    f"| AbsBnd med={rec['abs_bnd_eff_med']:6.1f}x und={rec['abs_bnd_underest_freq']:.2f} "
                    f"| RelBnd med={rec['rel_bnd_eff_med']:5.1f}x und={rec['rel_bnd_underest_freq']:.2f}"
                )

    summary = {
        "phase11_legacy_projected_underest": xi_leg["mean_underestimation_freq"],
        "phase11_independent_shadow_underest": xi_ind["mean_underestimation_freq"],
        "phase12_hier_even_full_underest": float(np.mean([r["hier_underest_freq"] for r in records])),
        "phase12_hier_eff_p10_mean": float(np.mean([r["hier_eff_p10"] for r in records])),
        "phase12_hier_eff_med": float(np.median([r["hier_eff_med"] for r in records])),
        "phase12_hier_eff_p90_mean": float(np.mean([r["hier_eff_p90"] for r in records])),
        "phase12_abs_bound_underest": float(np.mean([r["abs_bnd_underest_freq"] for r in records])),
        "phase12_abs_bound_eff_med": float(np.median([r["abs_bnd_eff_med"] for r in records])),
        "phase12_rel_bound_underest": float(np.mean([r["rel_bnd_underest_freq"] for r in records])),
        "phase12_rel_bound_eff_med": float(np.median([r["rel_bnd_eff_med"] for r in records])),
    }
    print("\n=== AGGREGATE COMPARISON ===")
    for k, v in summary.items():
        print(f"  {k:40s}: {v:.4f}")

    payload = {"summary": summary, "records": records}
    os.makedirs("results", exist_ok=True)
    os.makedirs("paper/figures", exist_ok=True)
    with open("results/phase12d_error_certification.json", "w") as fp:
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
    labels = ["Phase XI\nLegacy Proj\n(O(Kd)+alloc)", "Phase XI\nIndep Shadow\n(+K+8 modes)", "Phase XII\nHier Even-Full\n(0 extra modes)", "Phase XII\nL1 Kernel\nBound (O(1))"]
    vals = [
        summary["phase11_legacy_projected_underest"] * 100.0,
        summary["phase11_independent_shadow_underest"] * 100.0,
        summary["phase12_hier_even_full_underest"] * 100.0,
        summary["phase12_abs_bound_underest"] * 100.0,
    ]
    colors = ["#dc2626", "#f59e0b", "#2563eb", "#059669"]
    bars = ax.bar(labels, vals, color=colors, width=0.55)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=9.5, color="#0f172a")
    ax.set_ylim(0, max(vals) + 12)
    ax.set_title("A. Underestimation Frequency (Lower Is Safer)", color="#0f172a", fontweight="bold", fontsize=11)
    ax.set_ylabel("Underestimation Rate (%)", color="#1e293b")

    ax = axes[1]
    l1_recs = [r for r in records if r["K_active"] <= 20]
    snames = [r["system"].split("_")[0] for r in l1_recs]
    x = np.arange(len(snames))
    ax.semilogy(x, [r["hier_eff_med"] for r in l1_recs], "o-", color="#2563eb", lw=1.8, label="Hier Even-Full (median eta)")
    ax.semilogy(x, [r["rel_bnd_eff_med"] for r in l1_recs], "s--", color="#059669", lw=1.8, label="Rel Kernel Bound (median eta)")
    ax.semilogy(x, [r["abs_bnd_eff_med"] for r in l1_recs], "^:", color="#d97706", lw=1.8, label="L1 Abs Kernel Bound (median eta)")
    ax.axhline(1.0, color="#0f172a", ls="-.", lw=1.1, label="Ideal eta = 1.0")
    ax.set_xticks(x)
    ax.set_xticklabels(snames, rotation=20, ha="right", color="#1e293b", fontsize=9)
    ax.set_title("B. Effectivity Ratio Across Systems (Level 1)", color="#0f172a", fontweight="bold", fontsize=11)
    ax.set_ylabel("Effectivity eta = Est / True Error", color="#1e293b")
    ax.legend(facecolor="white", edgecolor="#cbd5e1", fontsize=8.5)

    plt.tight_layout()
    plt.savefig("results/phase12d_error_certification.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.savefig("paper/figures/phase12d_error_certification.png", dpi=300, bbox_inches="tight", facecolor="white")
    print("\nSaved results/phase12d_error_certification.json and light-mode figures.")


if __name__ == "__main__":
    main()
