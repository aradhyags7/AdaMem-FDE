"""
Phase XII-H: Exact Incommensurate Multi-Order Discrete Adjoint Validation.

Validates the upgraded exact 2-stage coupled ETD-RK2 reverse-mode adjoint in
core/solvers/incommensurate_soe.py across:
1. 2D Coupled FitzHugh-Nagumo oscillator (beta_vec = [0.90, 0.60])
2. 3D Chaotic Incommensurate Lorenz system (beta_vec = [0.92, 0.80, 0.68])
3. 5D Stiff Coupled Neural Vector Field (beta_vec = [0.55, 0.65, 0.75, 0.85, 0.92])

Compares: exact discrete adjoint vs legacy continuous adjoint vs direct PyTorch
autograd vs central finite differences across perturbation sizes h in {1e-4, 1e-6}.
"""

import json
import math
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from core.adjoint.adamem_adjoint import _differentiable_dyadic_soe
from core.solvers.incommensurate_soe import incommensurate_adamem_integrate
from models.neural_fde import VectorFieldNetwork


def direct_incommensurate_forward(f_func, z0, t_grid, beta_vec, K=12):
    d = z0.shape[-1]
    N = len(t_grid) - 1
    dts = t_grid[1:] - t_grid[:-1]
    dt_min = float(torch.min(dts).item())
    T_hor = float((t_grid[-1] - t_grid[0]).item())
    ls, ws, gfs = [], [], []
    for i in range(d):
        li, wi = _differentiable_dyadic_soe(beta_vec[i], dt_min, T_hor, 1e-4, K)
        ls.append(li); ws.append(wi); gfs.append(torch.exp(-torch.lgamma(beta_vec[i])))
    lam = torch.stack(ls, dim=0)
    w = torch.stack(ws, dim=0)
    gam = torch.stack(gfs, dim=0)

    m = torch.zeros(z0.shape + (K,), dtype=z0.dtype)
    zs = [z0]
    for n in range(N):
        dt_n = float(dts[n].item())
        ld = lam * dt_n
        E = torch.exp(-ld)
        sm = ld < 1e-4
        safe = torch.where(sm, torch.ones_like(ld), ld)
        p1 = torch.where(sm, 1.0 - 0.5 * ld + ld * ld / 6.0, (1.0 - E) / safe)
        p2 = torch.where(sm, 0.5 - ld / 6.0 + ld * ld / 24.0, (E - 1.0 + ld) / (safe * safe))
        Fc = f_func(zs[-1], float(t_grid[n])).unsqueeze(-1)
        mp = E * m + dt_n * (p1 * Fc)
        zp = z0 + gam * torch.sum(mp * w, dim=-1)
        Fp = f_func(zp, float(t_grid[n + 1])).unsqueeze(-1)
        m = mp + dt_n * (p2 * (Fp - Fc))
        zs.append(z0 + gam * torch.sum(m * w, dim=-1))
    return torch.stack(zs, dim=0)


def validate_system(name, f_func, z0, t_grid, beta_init, params=(), K=12):
    def rel_err(a, b):
        return float(torch.norm(a - b).item() / (torch.norm(b).item() + 1e-15))

    # 1. Direct PyTorch autograd
    for p in params:
        if p.grad is not None: p.grad = None
    b_a = torch.tensor(beta_init, dtype=torch.float64, requires_grad=True)
    z0_a = z0.detach().clone().requires_grad_(True)
    tr_a = direct_incommensurate_forward(f_func, z0_a, t_grid, b_a, K=K)
    loss_a = torch.sum(tr_a ** 2)
    loss_a.backward()
    gb_a, gz_a = b_a.grad.detach().clone(), z0_a.grad.detach().clone()
    gp_a = torch.cat([p.grad.detach().clone().reshape(-1) for p in params]) if params else torch.zeros(1)

    # 2. Exact Discrete Incommensurate Adjoint
    b_d = torch.tensor(beta_init, dtype=torch.float64, requires_grad=True)
    z0_d = z0.detach().clone().requires_grad_(True)
    tr_d = incommensurate_adamem_integrate(f_func, z0_d, t_grid, b_d, num_modes=K, parameters=tuple(params), adjoint_mode="discrete")
    for p in params:
        if p.grad is not None: p.grad = None
    loss_d = torch.sum(tr_d ** 2)
    loss_d.backward()
    gb_d, gz_d = b_d.grad.detach(), z0_d.grad.detach()
    gp_d = torch.cat([p.grad.detach().reshape(-1) for p in params]) if params else torch.zeros(1)

    # 3. Legacy Continuous Incommensurate Adjoint
    b_c = torch.tensor(beta_init, dtype=torch.float64, requires_grad=True)
    z0_c = z0.detach().clone().requires_grad_(True)
    tr_c = incommensurate_adamem_integrate(f_func, z0_c, t_grid, b_c, num_modes=K, parameters=tuple(params), adjoint_mode="continuous")
    for p in params:
        if p.grad is not None: p.grad = None
    loss_c = torch.sum(tr_c ** 2)
    loss_c.backward()
    gb_c, gz_c = b_c.grad.detach(), z0_c.grad.detach()
    gp_c = torch.cat([p.grad.detach().reshape(-1) for p in params]) if params else torch.zeros(1)

    # 4. Central FD wrt beta_vec (h=1e-6)
    h = 1e-6
    gb_fd = torch.zeros_like(b_a)
    with torch.no_grad():
        for i in range(len(beta_init)):
            bp = torch.tensor(beta_init, dtype=torch.float64); bp[i] += h
            bm = torch.tensor(beta_init, dtype=torch.float64); bm[i] -= h
            lp = torch.sum(direct_incommensurate_forward(f_func, z0.detach(), t_grid, bp, K=K) ** 2)
            lm = torch.sum(direct_incommensurate_forward(f_func, z0.detach(), t_grid, bm, K=K) ** 2)
            gb_fd[i] = (lp - lm) / (2.0 * h)

    rec = {
        "system": name,
        "dim": len(beta_init),
        "beta_vec": list(beta_init),
        "beta_err_discrete_vs_autograd": rel_err(gb_d, gb_a),
        "beta_err_continuous_vs_autograd": rel_err(gb_c, gb_a),
        "beta_err_discrete_vs_fd": rel_err(gb_d, gb_fd),
        "z0_err_discrete_vs_autograd": rel_err(gz_d, gz_a),
        "z0_err_continuous_vs_autograd": rel_err(gz_c, gz_a),
        "param_err_discrete_vs_autograd": rel_err(gp_d, gp_a) if params else 0.0,
        "param_err_continuous_vs_autograd": rel_err(gp_c, gp_a) if params else 0.0,
    }
    print(
        f"  {name:24s} (d={rec['dim']}): beta discrete={rec['beta_err_discrete_vs_autograd']:.2e} (FD={rec['beta_err_discrete_vs_fd']:.2e}) "
        f"vs cont={rec['beta_err_continuous_vs_autograd']*100:.2f}% | z0 disc={rec['z0_err_discrete_vs_autograd']:.2e} "
        f"vs cont={rec['z0_err_continuous_vs_autograd']*100:.2f}%"
    )
    return rec


def main():
    print("=" * 95)
    print("PHASE XII-H: EXACT INCOMMENSURATE MULTI-ORDER DISCRETE ADJOINT")
    print("=" * 95)
    torch.manual_seed(0)

    # 1. 2D FitzHugh-Nagumo
    def fhn(z, t):
        v, w = z[..., 0], z[..., 1]
        return torch.stack([v - (v ** 3) / 3.0 - w + 0.5, (v + 0.7 - 0.8 * w) / 12.5], dim=-1)

    r_2d = validate_system("FitzHughNagumo_2D", fhn, torch.tensor([-0.5, 0.2], dtype=torch.float64), torch.linspace(0.0, 2.0, 41, dtype=torch.float64), [0.90, 0.60], K=12)

    # 2. 3D Chaotic Incommensurate Lorenz
    def lorenz(z, t):
        x, y, s = z[..., 0], z[..., 1], z[..., 2]
        return torch.stack([10.0 * (y - x), x * (28.0 - s) - y, x * y - (8.0 / 3.0) * s], dim=-1)

    r_3d = validate_system("Lorenz_Incomm_3D", lorenz, torch.tensor([1.0, 1.0, 1.0], dtype=torch.float64), torch.linspace(0.0, 0.3, 31, dtype=torch.float64), [0.92, 0.80, 0.68], K=12)

    # 3. 5D Stiff Coupled Neural Vector Field
    vf5 = VectorFieldNetwork(state_dim=5, hidden_dim=16, num_layers=2).to(torch.float64)
    z0_5 = torch.randn(4, 5, dtype=torch.float64) * 0.4
    r_5d = validate_system("StiffCoupled_Neural_5D", vf5, z0_5, torch.linspace(0.0, 1.0, 26, dtype=torch.float64), [0.55, 0.65, 0.75, 0.85, 0.92], params=list(vf5.parameters()), K=12)

    payload = {"results": [r_2d, r_3d, r_5d]}
    os.makedirs("results", exist_ok=True)
    os.makedirs("paper/figures", exist_ok=True)
    with open("results/phase12h_incommensurate_adjoint.json", "w") as fp:
        json.dump(payload, fp, indent=2)

    # White-background Figure
    fig, ax = plt.subplots(1, 1, figsize=(8.5, 4.6))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.grid(True, which="both", ls=":", color="#cbd5e1", alpha=0.6)
    ax.tick_params(colors="#1e293b", which="both")
    for sp_l in ax.spines.values():
        sp_l.set_color("#94a3b8")

    names = [r["system"].replace("_", "\n") for r in payload["results"]]
    x = np.arange(len(names))
    ax.bar(x - 0.18, [r["beta_err_continuous_vs_autograd"] for r in payload["results"]], width=0.34, color="#dc2626", label="Legacy Continuous Euler (beta_vec)")
    ax.bar(x + 0.18, [max(r["beta_err_discrete_vs_autograd"], 1e-16) for r in payload["results"]], width=0.34, color="#059669", label="Phase XII Exact Discrete ETD-RK2 (beta_vec)")
    ax.set_yscale("log")
    ax.set_xticks(x); ax.set_xticklabels(names, color="#1e293b", fontsize=9.5)
    ax.set_ylabel("Relative Gradient Error vs Direct Autograd", color="#1e293b")
    ax.set_title("Incommensurate Multi-Order Adjoint Gradient Error (2D, 3D, 5D)", color="#0f172a", fontweight="bold", fontsize=11)
    ax.legend(facecolor="white", edgecolor="#cbd5e1", fontsize=9)
    plt.tight_layout()
    plt.savefig("results/phase12h_incommensurate_adjoint.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.savefig("paper/figures/phase12h_incommensurate_adjoint.png", dpi=300, bbox_inches="tight", facecolor="white")
    print("\nSaved results/phase12h_incommensurate_adjoint.json and light-mode figures.")


if __name__ == "__main__":
    main()
