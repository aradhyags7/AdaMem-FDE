"""
Phase XII-H Unit Tests: Exact Incommensurate Discrete ETD-RK2 Adjoint Verification.
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch

from core.solvers.incommensurate_soe import incommensurate_adamem_integrate
from experiments.run_phase12h_incommensurate_adjoint import direct_incommensurate_forward
from models.neural_fde import VectorFieldNetwork


def test_incommensurate_exact_discrete_adjoint_matches_autograd_2d_and_5d():
    torch.manual_seed(0)

    def fhn(z, t):
        v, w = z[..., 0], z[..., 1]
        return torch.stack([v - (v ** 3) / 3.0 - w + 0.5, (v + 0.7 - 0.8 * w) / 12.5], dim=-1)

    t_grid = torch.linspace(0.0, 1.5, 31, dtype=torch.float64)
    z0 = torch.tensor([-0.5, 0.2], dtype=torch.float64)
    b_a = torch.tensor([0.90, 0.60], dtype=torch.float64, requires_grad=True)
    torch.sum(direct_incommensurate_forward(fhn, z0, t_grid, b_a, K=12) ** 2).backward()
    b_d = torch.tensor([0.90, 0.60], dtype=torch.float64, requires_grad=True)
    torch.sum(incommensurate_adamem_integrate(fhn, z0, t_grid, b_d, num_modes=12, adjoint_mode="discrete") ** 2).backward()
    err_2d = float(torch.norm(b_d.grad - b_a.grad).item() / torch.norm(b_a.grad).item())
    assert err_2d < 1e-8, f"2D incommensurate discrete err={err_2d}"

    # 5D coupled neural vector field with batched z0
    vf5 = VectorFieldNetwork(state_dim=5, hidden_dim=16, num_layers=2).to(torch.float64)
    z0_5 = torch.randn(3, 5, dtype=torch.float64) * 0.4
    t5 = torch.linspace(0.0, 0.8, 21, dtype=torch.float64)
    b5 = [0.55, 0.65, 0.75, 0.85, 0.92]
    b5_a = torch.tensor(b5, dtype=torch.float64, requires_grad=True)
    torch.sum(direct_incommensurate_forward(vf5, z0_5, t5, b5_a, K=12) ** 2).backward()
    b5_d = torch.tensor(b5, dtype=torch.float64, requires_grad=True)
    torch.sum(incommensurate_adamem_integrate(vf5, z0_5, t5, b5_d, num_modes=12, parameters=tuple(vf5.parameters()), adjoint_mode="discrete") ** 2).backward()
    err_5d = float(torch.norm(b5_d.grad - b5_a.grad).item() / torch.norm(b5_a.grad).item())
    assert err_5d < 1e-7, f"5D incommensurate discrete err={err_5d}"
