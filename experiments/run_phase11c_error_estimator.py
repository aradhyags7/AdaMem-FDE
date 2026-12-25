"""
Phase XI-C: Adaptive Error Estimator Validation & Sensitivity Audit.

Audits the embedded shadow-mode error estimator against independent high-resolution
references (128-mode SOE quadrature and exact piecewise-linear Caputo product
integration) across diverse fractional dynamical systems and forcing regimes.

Evaluates:
1. Estimator effectivity index (eta = E_est / E_true) distribution.
2. Underestimation & overestimation frequencies.
3. False expansion events, false pruning events, tolerance violation frequency.
4. Mode saturation & controller chattering (expand/prune reversals).
5. Startup grace period, cooldown, and patience sensitivities.
6. Local memory error vs global trajectory error divergence.
7. Comparison of Legacy Projected Shadow vs Independent Embedded Shadow Estimator
   (and high-beta IR clamp analysis at beta=0.90).
"""

import json
import math
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import matplotlib.pyplot as plt
import numpy as np
import torch

from benchmarks.systems import FractionalDuffing, FractionalVanDerPol
from core.controllers.embedded_controller import MemoryErrorController
from core.soe.dyadic_quadrature import DyadicSOEGenerator
from core.soe.projection import apply_state_transition, compute_projection_matrix
from core.solvers.adaptive_soe import AdaptiveSOEFDESolver
from core.solvers.full_history import FullHistoryFDESolver


def exact_caputo_product_integral(f_hist: torch.Tensor, dt: float, beta: float) -> torch.Tensor:
    """
    Exact product-trapezoidal quadrature of (1/Gamma(beta)) int_0^{t_n} (t_n - s)^{beta-1} f(s) ds
    for piecewise-linear f(s) sampled at uniform step dt.
    """
    n = len(f_hist) - 1
    if n <= 0:
        return torch.zeros_like(f_hist[0])
    inv_g = 1.0 / math.gamma(beta + 2.0)
    h_b = dt ** beta
    a = torch.zeros(n + 1, dtype=f_hist.dtype, device=f_hist.device)
    a[0] = (n - 1) ** (beta + 1) - (n - 1 - beta) * (n ** beta)
    if n > 1:
        j = torch.arange(1, n, dtype=f_hist.dtype, device=f_hist.device)
        a[1:n] = (n - j + 1) ** (beta + 1) + (n - j - 1) ** (beta + 1) - 2.0 * ((n - j) ** (beta + 1))
    a[n] = 1.0
    return h_b * inv_g * torch.sum(a.unsqueeze(-1) * f_hist, dim=0)


def get_benchmark_systems():
    def ml_rhs(z, t):
        return -1.0 * z

    duff = FractionalDuffing(beta=0.80, alpha=-1.0, mu=1.0, delta=0.2, gamma=0.3, omega=1.2)
    vdp = FractionalVanDerPol(beta=0.85, mu=1.0)

    def ml_090_rhs(z, t):
        return -0.8 * z

    def pulse_rhs(z, t):
        amp = math.exp(-((t - 1.5) ** 2) / 0.025)
        return (-0.3 * z) + amp * torch.ones_like(z)

    def multiscale_switch_rhs(z, t):
        if t < 2.2:
            burst = 0.0
        elif t < 3.8:
            burst = 3.0 * math.sin(14.0 * (t - 2.2)) * math.exp(-1.5 * ((t - 3.0) ** 2))
        else:
            burst = 0.0
        return -0.4 * z + burst * torch.ones_like(z)

    return [
        {
            "name": "MittagLeffler_0.75",
            "f": ml_rhs,
            "z0": torch.tensor([1.0], dtype=torch.float64),
            "beta": 0.75,
            "T": 3.0,
            "N": 60,
        },
        {
            "name": "Duffing_0.80",
            "f": duff.rhs,
            "z0": torch.tensor([1.0, 0.0], dtype=torch.float64),
            "beta": 0.80,
            "T": 6.0,
            "N": 120,
        },
        {
            "name": "VanDerPol_0.85",
            "f": vdp.rhs,
            "z0": torch.tensor([1.5, 0.0], dtype=torch.float64),
            "beta": 0.85,
            "T": 5.0,
            "N": 100,
        },
        {
            "name": "HighBeta_0.90",
            "f": ml_090_rhs,
            "z0": torch.tensor([1.0], dtype=torch.float64),
            "beta": 0.90,
            "T": 4.0,
            "N": 80,
        },
        {
            "name": "LocalizedPulse_0.65",
            "f": pulse_rhs,
            "z0": torch.tensor([0.5], dtype=torch.float64),
            "beta": 0.65,
            "T": 4.0,
            "N": 80,
        },
        {
            "name": "MultiscaleSwitch_0.70",
            "f": multiscale_switch_rhs,
            "z0": torch.tensor([0.8], dtype=torch.float64),
            "beta": 0.70,
            "T": 6.0,
            "N": 120,
        },
    ]


def run_estimator_trace(
    sys_cfg,
    tol: float,
    estimator_mode: str = "projected_legacy",
    K_init: int = 8,
    K_min: int = 4,
    K_max: int = 48,
    delta_K: int = 4,
    grace_steps: int = 3,
    expand_cooldown: int = 6,
    prune_cooldown: int = 8,
    patience: int = 3,
    shadow_delta: int = 8,
    z_full_ref: torch.Tensor = None,
):
    f = sys_cfg["f"]
    z0 = sys_cfg["z0"]
    beta = sys_cfg["beta"]
    T = sys_cfg["T"]
    N = sys_cfg["N"]
    t_grid = torch.linspace(0.0, T, N + 1, dtype=torch.float64)
    dt = float((t_grid[1] - t_grid[0]).item())

    gen = DyadicSOEGenerator()
    gf = 1.0 / math.gamma(beta)

    # High-resolution 128-mode SOE on same tol domain (isolates quadrature truncation error)
    ref_soe = gen.generate(beta=beta, delta_t=dt, T=T, tol=tol, num_modes=128)
    l_ref, w_ref = ref_soe.to_torch(dtype=torch.float64)
    m_ref = torch.zeros(z0.shape + (128,), dtype=torch.float64)

    ctrl = MemoryErrorController(
        beta=beta,
        delta_t=dt,
        T=T,
        tol=tol,
        K_init=K_init,
        K_min=K_min,
        K_max=K_max,
        delta_K=delta_K,
        prune_ratio=0.05,
        patience=patience,
    )
    m = torch.zeros(z0.shape + (ctrl.current_K,), dtype=torch.float64)

    # Independent shadow state on matched [u_min(tol), u_max(tol)] with +shadow_delta modes
    k_sh = ctrl.current_K + shadow_delta
    sh_soe = gen.generate(beta=beta, delta_t=dt, T=T, tol=tol, num_modes=k_sh)
    l_sh, w_sh = sh_soe.to_torch(dtype=torch.float64)
    m_sh = torch.zeros(z0.shape + (k_sh,), dtype=torch.float64)

    z = z0.clone()
    f_evals = []

    cooldown = 0
    consec_low = 0
    prev_ev_type = None
    chatter_flips = 0
    false_expands = 0
    false_prunes = 0
    expands = 0
    prunes = 0

    est_trace = []
    true_soe_trace = []
    true_caputo_trace = []
    traj_err_trace = []
    k_trace = []
    eff_trace = []

    for n in range(N):
        tc = float(t_grid[n].item())
        tn = float(t_grid[n + 1].item())
        denom = float(torch.norm(z).item()) + 1.0

        I_c = ctrl.compute_memory_contribution(m)
        I_ref = gf * torch.sum(m_ref * w_ref, dim=-1)
        true_soe = float(torch.norm(I_c - I_ref).item() / denom)

        if estimator_mode == "projected_legacy":
            est = ctrl.estimate_error(m, z)
        elif estimator_mode == "independent_shadow":
            I_s = gf * torch.sum(m_sh * w_sh, dim=-1)
            est = float(torch.norm(I_c - I_s).item() / denom)
        else:
            raise ValueError(estimator_mode)

        # Evaluate Caputo product integral on collected f_evals (up to step n)
        if n > 0:
            f_arr = torch.stack(f_evals, dim=0)
            I_cap = exact_caputo_product_integral(f_arr, dt, beta)
            true_cap = float(torch.norm(I_c - I_cap).item() / denom)
        else:
            true_cap = 0.0

        # Adaptation decision
        if cooldown > 0:
            cooldown -= 1
        elif n >= grace_steps:
            if est > tol and ctrl.current_K < K_max:
                if true_soe <= tol:
                    false_expands += 1
                new_k = min(K_max, ctrl.current_K + delta_K)
                ev = ctrl._reconfigure(n, tc, new_k, est, "expand")
                m = apply_state_transition(m, ev.R)
                expands += 1
                if prev_ev_type == "prune":
                    chatter_flips += 1
                prev_ev_type = "expand"
                consec_low = 0
                cooldown = expand_cooldown

                if estimator_mode == "independent_shadow":
                    new_k_sh = new_k + shadow_delta
                    new_sh_soe = gen.generate(beta=beta, delta_t=dt, T=T, tol=tol, num_modes=new_k_sh)
                    R_sh = torch.tensor(
                        compute_projection_matrix(sh_soe.lambdas, new_sh_soe.lambdas, horizon=max(tc, dt)),
                        dtype=torch.float64,
                    )
                    m_sh = torch.matmul(m_sh, R_sh.T)
                    sh_soe = new_sh_soe
                    l_sh, w_sh = sh_soe.to_torch(dtype=torch.float64)

            elif est < ctrl.prune_tol and ctrl.current_K > K_min:
                consec_low += 1
                if consec_low >= patience:
                    if true_soe > ctrl.prune_tol:
                        false_prunes += 1
                    new_k = max(K_min, ctrl.current_K - delta_K)
                    ev = ctrl._reconfigure(n, tc, new_k, est, "prune")
                    m = apply_state_transition(m, ev.R)
                    prunes += 1
                    if prev_ev_type == "expand":
                        chatter_flips += 1
                    prev_ev_type = "prune"
                    consec_low = 0
                    cooldown = prune_cooldown

                    if estimator_mode == "independent_shadow":
                        new_k_sh = new_k + shadow_delta
                        new_sh_soe = gen.generate(beta=beta, delta_t=dt, T=T, tol=tol, num_modes=new_k_sh)
                        R_sh = torch.tensor(
                            compute_projection_matrix(sh_soe.lambdas, new_sh_soe.lambdas, horizon=max(tc, dt)),
                            dtype=torch.float64,
                        )
                        m_sh = torch.matmul(m_sh, R_sh.T)
                        sh_soe = new_sh_soe
                        l_sh, w_sh = sh_soe.to_torch(dtype=torch.float64)
            else:
                consec_low = 0

        k_trace.append(ctrl.current_K)
        if n >= grace_steps:
            est_trace.append(est)
            true_soe_trace.append(true_soe)
            true_caputo_trace.append(true_cap)
            if true_soe > 1e-13:
                eff_trace.append(est / true_soe)

        # Advance ETD-RK2 step
        l_t, w_t = ctrl.current_soe.to_torch(dtype=torch.float64)
        Ec, p1c, p2c = AdaptiveSOEFDESolver._compute_etd_operators(l_t, dt)
        Fc = f(z, tc)
        f_evals.append(Fc.clone())

        m_p = Ec * m + dt * (p1c * Fc.unsqueeze(-1))
        z_p = z0 + gf * torch.sum(m_p * w_t, dim=-1)
        Fp = f(z_p, tn)
        m = m_p + dt * (p2c * (Fp - Fc).unsqueeze(-1))
        z = z0 + gf * torch.sum(m * w_t, dim=-1)

        if z_full_ref is not None:
            t_err = float(torch.norm(z - z_full_ref[n + 1]).item() / (torch.norm(z_full_ref[n + 1]).item() + 1.0))
            traj_err_trace.append(t_err)

        Es, p1s, p2s = AdaptiveSOEFDESolver._compute_etd_operators(l_sh, dt)
        m_sh = Es * m_sh + dt * (p1s * Fc.unsqueeze(-1)) + dt * (p2s * (Fp - Fc).unsqueeze(-1))

        Er, p1r, p2r = AdaptiveSOEFDESolver._compute_etd_operators(l_ref, dt)
        m_ref = Er * m_ref + dt * (p1r * Fc.unsqueeze(-1)) + dt * (p2r * (Fp - Fc).unsqueeze(-1))

    eff_arr = np.asarray(eff_trace, dtype=float)
    t_arr = np.asarray(true_soe_trace, dtype=float)
    e_arr = np.asarray(est_trace, dtype=float)

    n_pts = max(1, len(t_arr))
    under_freq = float(np.mean(e_arr < t_arr))
    over_2x_freq = float(np.mean(e_arr > 2.0 * np.maximum(t_arr, 1e-15)))
    viol_freq = float(np.mean(t_arr > tol))
    sat_frac = float(np.mean(np.asarray(k_trace) == K_max))

    return {
        "system": sys_cfg["name"],
        "beta": beta,
        "tol": tol,
        "mode": estimator_mode,
        "eff_p10": float(np.percentile(eff_arr, 10)) if len(eff_arr) else float("nan"),
        "eff_median": float(np.median(eff_arr)) if len(eff_arr) else float("nan"),
        "eff_p90": float(np.percentile(eff_arr, 90)) if len(eff_arr) else float("nan"),
        "underestimation_freq": under_freq,
        "overestimation_2x_freq": over_2x_freq,
        "tolerance_violation_freq": viol_freq,
        "expands": expands,
        "prunes": prunes,
        "false_expands": false_expands,
        "false_prunes": false_prunes,
        "chatter_flips": chatter_flips,
        "saturation_frac": sat_frac,
        "k_min_obs": int(min(k_trace)),
        "k_max_obs": int(max(k_trace)),
        "k_avg": float(np.mean(k_trace)),
        "max_true_soe_err": float(np.max(t_arr)),
        "max_true_caputo_err": float(np.max(true_caputo_trace)) if len(true_caputo_trace) else 0.0,
        "max_global_traj_err": float(np.max(traj_err_trace)) if len(traj_err_trace) else 0.0,
        "traces": {
            "est": est_trace,
            "true_soe": true_soe_trace,
            "true_caputo": true_caputo_trace,
            "traj_err": traj_err_trace,
            "k": k_trace,
        },
    }


def main():
    systems = get_benchmark_systems()
    tols = [1e-2, 1e-3, 1e-4]
    records = []

    print("=" * 95)
    print("PHASE XI-C: ADAPTIVE ERROR ESTIMATOR AUDIT")
    print("=" * 95)

    full_refs = {}
    for s in systems:
        t_grid = torch.linspace(0.0, s["T"], s["N"] + 1, dtype=torch.float64)
        fh = FullHistoryFDESolver(beta=s["beta"])
        with torch.no_grad():
            full_refs[s["name"]] = fh.solve(s["f"], s["z0"], t_grid)

    for s in systems:
        z_ref = full_refs[s["name"]]
        for tol in tols:
            r_leg = run_estimator_trace(
                s, tol, estimator_mode="projected_legacy",
                grace_steps=3, expand_cooldown=6, prune_cooldown=8, patience=3, z_full_ref=z_ref
            )
            r_ind = run_estimator_trace(
                s, tol, estimator_mode="independent_shadow",
                grace_steps=3, expand_cooldown=6, prune_cooldown=8, patience=3, z_full_ref=z_ref
            )
            r_resp = run_estimator_trace(
                s, tol, estimator_mode="independent_shadow",
                grace_steps=1, expand_cooldown=2, prune_cooldown=6, patience=3, z_full_ref=z_ref
            )
            r_resp["mode"] = "independent_responsive"

            for rec in (r_leg, r_ind, r_resp):
                rec_no_tr = {k: v for k, v in rec.items() if k != "traces"}
                records.append(rec_no_tr)
                if tol == 1e-3:
                    print(
                        f"{rec['system']:21s} | {rec['mode']:22s} | eff=[{rec['eff_p10']:.2f}, {rec['eff_median']:.2f}, {rec['eff_p90']:.2f}] "
                        f"| under={rec['underestimation_freq']:.2f} viol={rec['tolerance_violation_freq']:.2f} "
                        f"| K=[{rec['k_min_obs']}..{rec['k_max_obs']}] fExp={rec['false_expands']} fPrn={rec['false_prunes']} "
                        f"| mem={rec['max_true_soe_err']:.2e} cap={rec['max_true_caputo_err']:.2e} traj={rec['max_global_traj_err']:.2e}"
                    )

    # Sensitivity Sweep on Duffing (beta=0.80) and MultiscaleSwitch (beta=0.70) at tol=1e-3
    sensitivity = []
    for target_name in ["Duffing_0.80", "MultiscaleSwitch_0.70"]:
        s = next(x for x in systems if x["name"] == target_name)
        z_ref = full_refs[target_name]
        for grace in [0, 1, 3, 6]:
            for cd_exp in [0, 2, 6, 12]:
                for pat in [1, 3, 6]:
                    for mode in ["projected_legacy", "independent_shadow"]:
                        res = run_estimator_trace(
                            s, 1e-3, estimator_mode=mode,
                            grace_steps=grace, expand_cooldown=cd_exp, prune_cooldown=max(2, cd_exp + 2),
                            patience=pat, z_full_ref=z_ref
                        )
                        res_clean = {k: v for k, v in res.items() if k != "traces"}
                        res_clean.update({"grace_steps": grace, "expand_cooldown": cd_exp, "patience": pat})
                        sensitivity.append(res_clean)

    # IR Clamp Tail Floor Analysis across beta in [0.50, 0.70, 0.80, 0.85, 0.90, 0.95]
    ir_analysis = []
    gen = DyadicSOEGenerator()
    dt, T, tol_ir = 0.05, 5.0, 1e-3
    taus = np.geomspace(dt, T, 400)
    for b_val in [0.50, 0.70, 0.80, 0.85, 0.90, 0.95]:
        gamma_ord = 1.0 - b_val
        u_min = math.log(max(1e-15, (gamma_ord * tol_ir) ** (1.0 / gamma_ord) / T))
        lam_min = math.exp(u_min)
        gf = 1.0 / math.gamma(b_val)
        exact_k = taus ** (b_val - 1.0) * gf
        ir_tail = (lam_min ** gamma_ord) / math.gamma(1.0 + gamma_ord)

        soe48 = gen.generate(beta=b_val, delta_t=dt, T=T, tol=tol_ir, num_modes=48)
        approx_raw = gf * np.sum(soe48.weights[:, None] * np.exp(-soe48.lambdas[:, None] * taus[None, :]), axis=0)
        approx_ir = approx_raw + gf * ir_tail
        ir_analysis.append({
            "beta": b_val,
            "lam_min": lam_min,
            "theoretical_ir_floor": float(ir_tail),
            "k48_max_rel_err_raw": float(np.max(np.abs(approx_raw - exact_k) / exact_k)),
            "k48_max_rel_err_with_ir_mode": float(np.max(np.abs(approx_ir - exact_k) / exact_k)),
        })

    # Detailed trajectory traces for figure (MultiscaleSwitch_0.70 & LocalizedPulse_0.65 at tol=1e-3)
    s_ms = next(x for x in systems if x["name"] == "MultiscaleSwitch_0.70")
    s_pl = next(x for x in systems if x["name"] == "LocalizedPulse_0.65")
    tr_ms_leg = run_estimator_trace(s_ms, 1e-3, "projected_legacy", z_full_ref=full_refs["MultiscaleSwitch_0.70"])
    tr_ms_ind = run_estimator_trace(s_ms, 1e-3, "independent_shadow", grace_steps=1, expand_cooldown=2, z_full_ref=full_refs["MultiscaleSwitch_0.70"])
    tr_pl_leg = run_estimator_trace(s_pl, 1e-3, "projected_legacy", z_full_ref=full_refs["LocalizedPulse_0.65"])
    tr_pl_ind = run_estimator_trace(s_pl, 1e-3, "independent_shadow", grace_steps=1, expand_cooldown=2, z_full_ref=full_refs["LocalizedPulse_0.65"])

    # Aggregate summary metrics across all 18 (system x tol) configurations
    def summarize_mode(mode_name):
        sub = [r for r in records if r["mode"] == mode_name]
        return {
            "median_effectivity": float(np.median([r["eff_median"] for r in sub])),
            "mean_p10_effectivity": float(np.mean([r["eff_p10"] for r in sub])),
            "mean_p90_effectivity": float(np.mean([r["eff_p90"] for r in sub])),
            "mean_underestimation_freq": float(np.mean([r["underestimation_freq"] for r in sub])),
            "mean_tolerance_violation_freq": float(np.mean([r["tolerance_violation_freq"] for r in sub])),
            "total_false_expands": int(sum(r["false_expands"] for r in sub)),
            "total_false_prunes": int(sum(r["false_prunes"] for r in sub)),
            "total_chatter_flips": int(sum(r["chatter_flips"] for r in sub)),
            "mean_saturation_frac": float(np.mean([r["saturation_frac"] for r in sub])),
        }

    payload = {
        "summary_by_mode": {
            "projected_legacy": summarize_mode("projected_legacy"),
            "independent_shadow": summarize_mode("independent_shadow"),
            "independent_responsive": summarize_mode("independent_responsive"),
        },
        "benchmarks": records,
        "sensitivity_sweep": sensitivity,
        "ir_clamp_analysis": ir_analysis,
        "traces_summary": {
            "multiscale_legacy": tr_ms_leg["traces"],
            "multiscale_independent": tr_ms_ind["traces"],
            "pulse_legacy": tr_pl_leg["traces"],
            "pulse_independent": tr_pl_ind["traces"],
        },
    }

    os.makedirs("results", exist_ok=True)
    os.makedirs("paper/figures", exist_ok=True)
    with open("results/phase11c_error_estimator.json", "w") as fp:
        json.dump(payload, fp, indent=2)

    # Generate Light-Mode 4-panel Publication Figure
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))
    fig.patch.set_facecolor("white")
    for ax in axes.flat:
        ax.set_facecolor("white")
        ax.grid(True, which="both", ls=":", color="#cbd5e1", alpha=0.6)
        ax.tick_params(colors="#1e293b", which="both")
        for spine in ax.spines.values():
            spine.set_color("#94a3b8")

    # Panel A: MultiscaleSwitch time series of Est vs True Memory Error vs Global Traj Error
    ax = axes[0, 0]
    t_ms = np.linspace(0.0, s_ms["T"], s_ms["N"] + 1)[3:-1]
    t_ms_ind = np.linspace(0.0, s_ms["T"], s_ms["N"] + 1)[1:-1]
    ax.semilogy(t_ms, tr_ms_leg["traces"]["true_soe"], color="#0f172a", lw=2.0, label="True SOE Memory Error")
    ax.semilogy(t_ms, tr_ms_leg["traces"]["est"], color="#dc2626", lw=1.6, ls="--", label="Legacy Projected Estimator")
    ax.semilogy(t_ms_ind, tr_ms_ind["traces"]["est"][:len(t_ms_ind)], color="#2563eb", lw=1.6, label="Independent Shadow Estimator")
    ax.semilogy(np.linspace(0.0, s_ms["T"], s_ms["N"] + 1)[1:], tr_ms_leg["traces"]["traj_err"], color="#059669", lw=1.3, ls=":", label="Global Trajectory Error")
    ax.axhline(1e-3, color="#64748b", ls="-.", lw=1.1, label="Tolerance 1e-3")
    ax.set_title("A. Multiscale Switch (beta=0.70): Estimator vs True Error", color="#0f172a", fontweight="bold", fontsize=11)
    ax.set_xlabel("Time t", color="#1e293b")
    ax.set_ylabel("Normalized Error", color="#1e293b")
    ax.legend(facecolor="white", edgecolor="#cbd5e1", fontsize=8.5)

    # Panel B: Effectivity Index (p10 - median - p90) across Systems at tol=1e-3
    ax = axes[0, 1]
    sub13_leg = [r for r in records if r["tol"] == 1e-3 and r["mode"] == "projected_legacy"]
    sub13_ind = [r for r in records if r["tol"] == 1e-3 and r["mode"] == "independent_shadow"]
    names = [r["system"].split("_")[0] for r in sub13_leg]
    x = np.arange(len(names))
    w_bar = 0.34
    leg_med = [r["eff_median"] for r in sub13_leg]
    leg_lo = [max(0.0, r["eff_median"] - r["eff_p10"]) for r in sub13_leg]
    leg_hi = [max(0.0, r["eff_p90"] - r["eff_median"]) for r in sub13_leg]
    ind_med = [r["eff_median"] for r in sub13_ind]
    ind_lo = [max(0.0, r["eff_median"] - r["eff_p10"]) for r in sub13_ind]
    ind_hi = [max(0.0, r["eff_p90"] - r["eff_median"]) for r in sub13_ind]
    ax.errorbar(x - w_bar / 2, leg_med, yerr=[leg_lo, leg_hi], fmt="o", color="#dc2626", capsize=4, lw=1.6, label="Legacy Projected (p10/med/p90)")
    ax.errorbar(x + w_bar / 2, ind_med, yerr=[ind_lo, ind_hi], fmt="s", color="#2563eb", capsize=4, lw=1.6, label="Independent Shadow (p10/med/p90)")
    ax.axhline(1.0, color="#0f172a", ls="--", lw=1.2, label="Ideal Effectivity = 1.0")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right", color="#1e293b", fontsize=9)
    ax.set_title("B. Effectivity Index (E_est / E_true) at tol=1e-3", color="#0f172a", fontweight="bold", fontsize=11)
    ax.set_ylabel("Effectivity Index eta", color="#1e293b")
    ax.legend(facecolor="white", edgecolor="#cbd5e1", fontsize=8.5)

    # Panel C: Underestimation & Tolerance Violation Rates across modes & tolerances
    ax = axes[1, 0]
    modes_order = ["projected_legacy", "independent_shadow", "independent_responsive"]
    labels_m = ["Legacy\nProjected", "Independent\nShadow", "Independent\nResponsive"]
    under_vals = [payload["summary_by_mode"][m]["mean_underestimation_freq"] * 100.0 for m in modes_order]
    viol_vals = [payload["summary_by_mode"][m]["mean_tolerance_violation_freq"] * 100.0 for m in modes_order]
    xm = np.arange(len(modes_order))
    ax.bar(xm - 0.18, under_vals, width=0.35, color="#f59e0b", edgecolor="#92400e", label="Underestimation Freq (%)")
    ax.bar(xm + 0.18, viol_vals, width=0.35, color="#dc2626", edgecolor="#7f1d1d", label="Tolerance Violation Freq (%)")
    for xi, (uv, vv) in enumerate(zip(under_vals, viol_vals)):
        ax.text(xi - 0.18, uv + 1.5, f"{uv:.1f}%", ha="center", va="bottom", fontsize=8.5, color="#0f172a")
        ax.text(xi + 0.18, vv + 1.5, f"{vv:.1f}%", ha="center", va="bottom", fontsize=8.5, color="#0f172a")
    ax.set_xticks(xm)
    ax.set_xticklabels(labels_m, color="#1e293b", fontsize=9.5)
    ax.set_ylim(0, max(max(under_vals), max(viol_vals)) + 12)
    ax.set_title("C. Mean Underestimation & Violation Rates (18 Runs)", color="#0f172a", fontweight="bold", fontsize=11)
    ax.set_ylabel("Percentage of Active Steps (%)", color="#1e293b")
    ax.legend(facecolor="white", edgecolor="#cbd5e1", fontsize=8.5)

    # Panel D: High-beta lambda_min=1e-15 IR Clamp Floor vs Single Zero-Pole Remainder
    ax = axes[1, 1]
    betas_ir = [d["beta"] for d in ir_analysis]
    raw_ir = [d["k48_max_rel_err_raw"] for d in ir_analysis]
    fix_ir = [d["k48_max_rel_err_with_ir_mode"] for d in ir_analysis]
    theo_ir = [d["theoretical_ir_floor"] for d in ir_analysis]
    ax.semilogy(betas_ir, raw_ir, "o-", color="#dc2626", lw=1.8, label="Current K=48 SOE (1e-15 clamp)")
    ax.semilogy(betas_ir, theo_ir, "k--", lw=1.3, label="Analytical IR Tail lam_min^(1-b)/G(2-b)")
    ax.semilogy(betas_ir, fix_ir, "s-", color="#059669", lw=1.8, label="K=48 + Analytical lambda=0 Mode")
    ax.set_title("D. High-Order (beta -> 1) IR Truncation Floor (K=48)", color="#0f172a", fontweight="bold", fontsize=11)
    ax.set_xlabel("Fractional Order beta", color="#1e293b")
    ax.set_ylabel("Max Relative Kernel Error", color="#1e293b")
    ax.legend(facecolor="white", edgecolor="#cbd5e1", fontsize=8.5)

    plt.tight_layout()
    plt.savefig("results/phase11c_error_estimator.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.savefig("paper/figures/phase11c_error_estimator.png", dpi=300, bbox_inches="tight", facecolor="white")
    print("\nSaved results/phase11c_error_estimator.json and light-mode figures.")


if __name__ == "__main__":
    main()
