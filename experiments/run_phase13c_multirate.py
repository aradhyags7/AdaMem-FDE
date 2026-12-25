"""
Phase XIII-C: Multirate Memory Prototype Validation & Exact Discrete Adjoint Audit.

Tests:
1. Candidate A (`grouped_hold`) vs Candidate B (`aggregated_forcing`) vs Single-Rate
   across macro_M in {2, 4, 8, 16, 32} on long-horizon Mittag-Leffler & Duffing
   (tight tol=1e-8 so K_total is large and timescale separation is wide!).
2. Exact multirate discrete adjoint parity vs float64 PyTorch autograd (target < 1e-12!).
"""

import json
import math
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import matplotlib.pyplot as plt
import numpy as np
import torch

import _adamem_rs as rs
from core.soe.multirate_soe import (
    multirate_exact_discrete_adjoint,
    multirate_forward_torch,
    solve_multirate_hybrid_py,
)
from models.neural_fde import VectorFieldNetwork


def main():
    print("=" * 94)
    print("PHASE XIII-C: ASYNCHRONOUS MULTIRATE MEMORY & EXACT MULTIRATE DISCRETE ADJOINT")
    print("=" * 94)

    # 1. Mittag-Leffler long-horizon tight tolerance (beta=0.75, T=20.0, N=2000, dt=0.01)
    beta = 0.75
    dt = 0.01
    N = 2000
    T = N * dt
    t_grid = np.linspace(0.0, T, N + 1)
    exact = np.asarray(rs.mittag_leffler(beta, 1.0, (-(t_grid ** beta)).tolist(), 1e-14, 200), dtype=np.float64)
    z0 = np.array([1.0], dtype=np.float64)

    base = solve_multirate_hybrid_py(lambda z, t: -z, beta, dt, T, z0, N, local_steps=8, tol=1e-8, level=2, base_intervals=8, mode="single_rate")
    base_err = float(np.max(np.abs(base["z"][20:, 0] - exact[20:])))
    print(f"\nSingle-rate baseline: K={base['K_total']} | err={base_err:.3e} | mode_updates={base['mode_updates']}")

    sweep = []
    for M in [2, 4, 8, 16, 32]:
        res_a = solve_multirate_hybrid_py(lambda z, t: -z, beta, dt, T, z0, N, local_steps=8, tol=1e-8, level=2, base_intervals=8, macro_M=M, theta_split=0.10, mode="grouped_hold")
        res_b = solve_multirate_hybrid_py(lambda z, t: -z, beta, dt, T, z0, N, local_steps=8, tol=1e-8, level=2, base_intervals=8, macro_M=M, theta_split=0.10, mode="aggregated_forcing")
        err_a = float(np.max(np.abs(res_a["z"][20:, 0] - exact[20:])))
        err_b = float(np.max(np.abs(res_b["z"][20:, 0] - exact[20:])))
        rec = {
            "macro_M": M,
            "K_total": res_b["K_total"],
            "K_fast": res_b["K_fast"],
            "K_slow": res_b["K_slow"],
            "grouped_hold_err": err_a,
            "agg_forcing_err": err_b,
            "err_vs_single_rate_ratio": float(err_b / max(base_err, 1e-16)),
            "mode_update_ratio": res_b["mode_update_ratio"],
            "max_lam_H_slow": res_b["max_lam_H_slow"],
            "est_trunc_err_slow": res_b["est_trunc_err_slow"],
        }
        sweep.append(rec)
        print(
            f"  M={M:2d} | K_f={rec['K_fast']:2d}, K_s={rec['K_slow']:2d} | upd={rec['mode_update_ratio']*100:5.1f}% "
            f"| holdErr={err_a:.2e} | aggErr={err_b:.2e} (vs base: {rec['err_vs_single_rate_ratio']:.3f}x)"
        )

    # 2. Exact Multirate Discrete Adjoint verification (float64)
    torch.manual_seed(7)
    N_a, d_a, B_a, M_a = 48, 3, 4, 4
    t_a = torch.linspace(0.0, 1.2, N_a + 1, dtype=torch.float64)
    z0_a = (torch.randn(B_a, d_a, dtype=torch.float64) * 0.4).requires_grad_(True)
    vf = VectorFieldNetwork(state_dim=d_a, hidden_dim=16, num_layers=2).to(torch.float64)
    lam_f = torch.tensor([2.5, 6.0, 12.0, 25.0], dtype=torch.float64)
    w_f = torch.tensor([0.12, 0.18, 0.10, 0.05], dtype=torch.float64)
    lam_s = torch.tensor([1e-4, 5e-4, 2e-3, 1e-2, 4e-2, 1.2e-1], dtype=torch.float64)
    w_s = torch.tensor([0.08, 0.09, 0.11, 0.14, 0.16, 0.15], dtype=torch.float64)
    gf_a = 1.0 / math.gamma(0.75)

    traj = multirate_forward_torch(vf, z0_a, t_a, lam_f, w_f, lam_s, w_s, gf_a, macro_M=M_a)
    loss = torch.sum(traj ** 2) / traj.numel()
    loss.backward()
    g_p_ref = torch.cat([p.grad.detach().reshape(-1) for p in vf.parameters()])
    g_z0_ref = z0_a.grad.detach().clone()

    grad_out = (2.0 / traj.numel()) * traj.detach()
    adj = multirate_exact_discrete_adjoint(
        vf, z0_a.detach(), t_a, lam_f, w_f, lam_s, w_s, gf_a, grad_out, tuple(vf.parameters()), macro_M=M_a
    )
    g_p_adj = torch.cat([g.reshape(-1) for g in adj["grad_params"]])
    err_params = float(torch.norm(g_p_adj - g_p_ref).item() / torch.norm(g_p_ref).item())
    err_z0 = float(torch.norm(adj["grad_z0"] - g_z0_ref).item() / torch.norm(g_z0_ref).item())
    print(f"\nExact Multirate Discrete Adjoint (M={M_a}, N={N_a}, d={d_a}, K_f={len(lam_f)}, K_s={len(lam_s)}):")
    print(f"  rel err params = {err_params:.3e} | rel err z0 = {err_z0:.3e}")

    payload = {
        "baseline_single_rate": {"K": base["K_total"], "err": base_err, "mode_updates": base["mode_updates"]},
        "multirate_sweep": sweep,
        "adjoint_verification": {
            "N": N_a, "d": d_a, "B": B_a, "macro_M": M_a,
            "K_fast": int(len(lam_f)), "K_slow": int(len(lam_s)),
            "rel_err_params": err_params,
            "rel_err_z0": err_z0,
        },
    }
    os.makedirs("results", exist_ok=True)
    os.makedirs("paper/figures", exist_ok=True)
    with open("results/phase13c_multirate.json", "w") as fp:
        json.dump(payload, fp, indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    fig.patch.set_facecolor("white")
    for ax in axes:
        ax.set_facecolor("white")
        ax.grid(True, which="both", ls=":", color="#cbd5e1", alpha=0.6)
        ax.tick_params(colors="#1e293b", which="both")
        for sp in ax.spines.values():
            sp.set_color("#94a3b8")

    ms = [r["macro_M"] for r in sweep]
    axes[0].semilogy(ms, [r["grouped_hold_err"] for r in sweep], "s--", color="#dc2626", lw=2, label="Cand-A: Grouped Hold (naive)")
    axes[0].semilogy(ms, [r["agg_forcing_err"] for r in sweep], "o-", color="#059669", lw=2.3, label="Cand-B: Aggregated Forcing")
    axes[0].axhline(base_err, ls=":", color="#0f172a", lw=1.6, label=f"Single-Rate Base ({base_err:.2e})")
    axes[0].set_title("A. Trajectory Error vs Macro-Step M (β=0.75, T=20)", color="#0f172a", fontweight="bold", fontsize=10.5)
    axes[0].set_xlabel("Macro-Step Multiplier M", color="#1e293b")
    axes[0].set_ylabel("Max Interior Error (log)", color="#1e293b")
    axes[0].legend(fontsize=8)

    axes[1].bar([f"M={m}" for m in ms], [r["mode_update_ratio"] * 100 for r in sweep], color="#2563eb", alpha=0.88)
    axes[1].axhline(100.0, ls="--", color="#94a3b8", lw=1.2, label="Single-Rate (100%)")
    axes[1].set_title("B. Fraction of Mode Updates Executed", color="#0f172a", fontweight="bold", fontsize=10.5)
    axes[1].set_ylabel("Mode Updates vs Single-Rate (%)", color="#1e293b")
    for idx, r in enumerate(sweep):
        axes[1].text(idx, r["mode_update_ratio"] * 100 + 2, f"{r['mode_update_ratio']*100:.1f}%", ha="center", fontsize=8.5, fontweight="bold")

    plt.tight_layout()
    plt.savefig("results/phase13c_multirate.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.savefig("paper/figures/phase13c_multirate.png", dpi=300, bbox_inches="tight", facecolor="white")
    print("\nSaved results/phase13c_multirate.json and light-mode figures.")


if __name__ == "__main__":
    main()
