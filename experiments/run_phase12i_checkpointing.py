"""
Phase XII-I: Scalable Backward Checkpointing Benchmark.

Compares across N in {100, 250, 500} (batch=8, d=4, K=16, float64 for exact grad check):
1. Full Direct Autograd
2. Full Discrete Adjoint Replay (no intermediate checkpoints)
3. Uniform Checkpointing (C = sqrt(N))
4. Revolve Binomial Optimal Checkpointing (C in {4, 8, 16})
5. Adaptation-Event-Aligned Checkpointing (snapshots at mode transitions)

Measures ACTUAL total peak storage during backward (checkpoints + active segment buffer),
recomputed forward steps, runtime, and exact gradient parity vs Direct Autograd.
"""

import gc
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import matplotlib.pyplot as plt
import numpy as np
import torch

from core.adjoint.checkpointing import checkpointed_etd_rk2_backward
from core.soe.dyadic_quadrature import DyadicSOEGenerator
from models.neural_fde import VectorFieldNetwork


def main():
    print("=" * 95)
    print("PHASE XII-I: SCALABLE BACKWARD CHECKPOINTING (REVOLVE / UNIFORM / EVENT-ALIGNED)")
    print("=" * 95)

    torch.manual_seed(0)
    d = 4
    batch = 8
    K = 16
    beta = 0.78
    T = 2.0
    gf = 1.0 / math.gamma(beta)

    records = []
    for N in [100, 250, 500]:
        t_grid = torch.linspace(0.0, T, N + 1, dtype=torch.float64)
        dt = float(t_grid[1] - t_grid[0])
        soe = DyadicSOEGenerator().generate(beta, dt, T, 1e-4, num_modes=K)
        lam, w = soe.to_torch(dtype=torch.float64)
        z0 = torch.randn(batch, d, dtype=torch.float64) * 0.4
        vf = VectorFieldNetwork(state_dim=d, hidden_dim=32, num_layers=2).to(torch.float64)

        # Reference Direct Autograd
        def etd_ops(dt_v):
            ld = lam * dt_v
            E = torch.exp(-ld)
            sm = ld < 1e-4
            sf = torch.where(sm, torch.ones_like(ld), ld)
            p1 = torch.where(sm, 1.0 - 0.5 * ld + ld * ld / 6.0, (1.0 - E) / sf)
            p2 = torch.where(sm, 0.5 - ld / 6.0 + ld * ld / 24.0, (E - 1.0 + ld) / (sf * sf))
            return E, p1, p2

        t0 = time.perf_counter()
        m = torch.zeros(batch, d, K, dtype=torch.float64)
        zs = [z0]
        E, p1, p2 = etd_ops(dt)
        for n in range(N):
            Fc = vf(zs[-1], float(t_grid[n])).unsqueeze(-1)
            mp = E * m + dt * (p1 * Fc)
            zp = z0 + gf * torch.sum(mp * w, dim=-1)
            Fp = vf(zp, float(t_grid[n + 1])).unsqueeze(-1)
            m = mp + dt * (p2 * (Fp - Fc))
            zs.append(z0 + gf * torch.sum(m * w, dim=-1))
        traj = torch.stack(zs, dim=0)
        grad_out = torch.zeros_like(traj)
        grad_out[-1] = 2.0 * traj[-1]
        for p in vf.parameters(): p.grad = None
        loss = torch.sum(traj[-1] ** 2)
        loss.backward()
        t_auto_ms = (time.perf_counter() - t0) * 1e3
        g_ref = torch.cat([p.grad.detach().reshape(-1) for p in vf.parameters()])
        auto_slots = N  # stores every step's (z, m, MLP activations)
        auto_bytes_est = N * (batch * d * (K + 1) + 2 * batch * 32 * 2) * 8

        print(f"\n--- N={N} (batch={batch}, d={d}, K={K}) ---")
        print(f"  DirectAutograd    : t={t_auto_ms:6.1f}ms | est_graph_mem={auto_bytes_est/1024:7.1f}KB | recompute=  0")

        c_sqrt = max(2, int(math.ceil(math.sqrt(N))))
        event_steps = [int(0.1 * N), int(0.3 * N), int(0.55 * N), int(0.8 * N)]
        configs = [
            ("full_replay", N),
            ("uniform", c_sqrt),
            ("revolve", 4),
            ("revolve", 8),
            ("revolve", 16),
            ("event_aligned", len(event_steps)),
        ]
        for strat, budget in configs:
            t_s = time.perf_counter()
            out = checkpointed_etd_rk2_backward(
                vf, z0, t_grid, lam, w, gf, grad_out, tuple(vf.parameters()),
                strategy=strat, max_checkpoints=budget, event_steps=event_steps
            )
            t_ms = (time.perf_counter() - t_s) * 1e3
            g_cur = torch.cat([g.reshape(-1) for g in out["grad_params"]])
            g_err = float(torch.norm(g_cur - g_ref).item() / (torch.norm(g_ref).item() + 1e-15))
            rec = {
                "N": N,
                "strategy": strat,
                "budget_slots": budget,
                "runtime_ms": t_ms,
                "recomputed_steps": out["recomputed_steps"],
                "recompute_ratio": float(out["recomputed_steps"] / N),
                "peak_slots": out["peak_slots"],
                "stored_bytes_peak_kb": float(out["stored_bytes_peak"] / 1024.0),
                "direct_autograd_est_kb": float(auto_bytes_est / 1024.0),
                "direct_autograd_ms": t_auto_ms,
                "grad_rel_err": g_err,
            }
            records.append(rec)
            print(
                f"  {strat:14s} (C={budget:3d}): t={t_ms:6.1f}ms | peak={rec['stored_bytes_peak_kb']:6.1f}KB ({rec['peak_slots']:3d} slots) "
                f"| recomp={rec['recompute_ratio']:.2f}x | gErr={g_err:.2e}"
            )

    payload = {"records": records}
    os.makedirs("results", exist_ok=True)
    os.makedirs("paper/figures", exist_ok=True)
    with open("results/phase12i_checkpointing.json", "w") as fp:
        json.dump(payload, fp, indent=2)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    fig.patch.set_facecolor("white")
    for ax in axes:
        ax.set_facecolor("white")
        ax.grid(True, which="both", ls=":", color="#cbd5e1", alpha=0.6)
        ax.tick_params(colors="#1e293b", which="both")
        for sp_l in ax.spines.values():
            sp_l.set_color("#94a3b8")

    r500 = [r for r in records if r["N"] == 500]
    lbls = [f"{r['strategy']}\n(C={r['budget_slots']})" for r in r500]
    mem = [r["stored_bytes_peak_kb"] for r in r500]
    rec_x = [r["recompute_ratio"] for r in r500]

    axes[0].bar(lbls, mem, color=["#dc2626", "#2563eb", "#059669", "#10b981", "#34d399", "#f59e0b"])
    axes[0].set_title("A. Total Peak Replay Buffer Memory (N=500)", color="#0f172a", fontweight="bold", fontsize=11)
    axes[0].set_ylabel("Peak Checkpoint + Segment Buffer (KB)", color="#1e293b")
    axes[0].tick_params(axis="x", labelsize=8)

    axes[1].scatter(mem, rec_x, s=90, color="#2563eb", zorder=4)
    for r in r500:
        axes[1].annotate(f"{r['strategy']}(C={r['budget_slots']})", (r["stored_bytes_peak_kb"], r["recompute_ratio"]), textcoords="offset points", xytext=(5, 4), fontsize=7.5)
    axes[1].set_title("B. Memory vs Recomputation Frontier (N=500)", color="#0f172a", fontweight="bold", fontsize=11)
    axes[1].set_xlabel("Peak Buffer Memory (KB)", color="#1e293b")
    axes[1].set_ylabel("Forward Recomputation Ratio (steps / N)", color="#1e293b")

    plt.tight_layout()
    plt.savefig("results/phase12i_checkpointing.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.savefig("paper/figures/phase12i_checkpointing.png", dpi=300, bbox_inches="tight", facecolor="white")
    print("\nSaved results/phase12i_checkpointing.json and light-mode figures.")


if __name__ == "__main__":
    main()
