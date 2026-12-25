"""
Phase XII-I Unit Tests: Revolve, Uniform, and Event-Aligned Checkpointing Exactness.
"""

import math
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch

from core.adjoint.checkpointing import checkpointed_etd_rk2_backward
from core.soe.dyadic_quadrature import DyadicSOEGenerator
from models.neural_fde import VectorFieldNetwork


def test_checkpointing_strategies_match_autograd_exact():
    torch.manual_seed(0)
    N, d, batch, K, beta, T = 40, 2, 3, 8, 0.75, 1.0
    t_grid = torch.linspace(0.0, T, N + 1, dtype=torch.float64)
    dt = float(t_grid[1] - t_grid[0])
    lam, w = DyadicSOEGenerator().generate(beta, dt, T, 1e-4, num_modes=K).to_torch(dtype=torch.float64)
    gf = 1.0 / math.gamma(beta)
    z0 = torch.randn(batch, d, dtype=torch.float64) * 0.5
    vf = VectorFieldNetwork(state_dim=d, hidden_dim=12, num_layers=2).to(torch.float64)

    ld = lam * dt
    E = torch.exp(-ld)
    sm = ld < 1e-4
    sf = torch.where(sm, torch.ones_like(ld), ld)
    p1 = torch.where(sm, 1.0 - 0.5 * ld + ld * ld / 6.0, (1.0 - E) / sf)
    p2 = torch.where(sm, 0.5 - ld / 6.0 + ld * ld / 24.0, (E - 1.0 + ld) / (sf * sf))
    m = torch.zeros(batch, d, K, dtype=torch.float64)
    zs = [z0]
    for n in range(N):
        Fc = vf(zs[-1], float(t_grid[n])).unsqueeze(-1)
        mp = E * m + dt * (p1 * Fc)
        zp = z0 + gf * torch.sum(mp * w, dim=-1)
        Fp = vf(zp, float(t_grid[n + 1])).unsqueeze(-1)
        m = mp + dt * (p2 * (Fp - Fc))
        zs.append(z0 + gf * torch.sum(m * w, dim=-1))
    traj = torch.stack(zs, dim=0)
    grad_out = torch.zeros_like(traj); grad_out[-1] = 2.0 * traj[-1]
    torch.sum(traj[-1] ** 2).backward()
    g_ref = torch.cat([p.grad.detach().reshape(-1) for p in vf.parameters()])

    for strat, budget in [("full_replay", N), ("uniform", 6), ("revolve", 5), ("event_aligned", 3)]:
        out = checkpointed_etd_rk2_backward(
            vf, z0, t_grid, lam, w, gf, grad_out, tuple(vf.parameters()),
            strategy=strat, max_checkpoints=budget, event_steps=[10, 22, 31]
        )
        g_cur = torch.cat([g.reshape(-1) for g in out["grad_params"]])
        err = float(torch.norm(g_cur - g_ref).item() / torch.norm(g_ref).item())
        assert err < 1e-12, f"{strat} err={err}"
        if strat in ("uniform", "revolve"):
            assert out["peak_slots"] < N
