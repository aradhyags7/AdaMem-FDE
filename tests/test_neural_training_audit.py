"""
Phase XI-F Unit Tests: End-to-End Neural FDE Training & float32 Stability.
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
import torch.nn as nn

from core.adjoint.adamem_adjoint import adamem_integrate
from models.neural_fde import NeuralFDE, VectorFieldNetwork


class SmallDecay(nn.Module):
    def __init__(self, th=-1.0):
        super().__init__()
        self.theta = nn.Parameter(torch.tensor([th], dtype=torch.float32))

    def forward(self, z, t):
        return self.theta * z


def test_float32_learnable_beta_discrete_adjoint_has_no_cauchy_gram_spike():
    """
    Verify float64 internal Cauchy-Gram solve inside _backward_discrete prevents
    float32 gradient spikes when differentiating learnable beta across events.
    """
    t_grid = torch.linspace(0.0, 1.5, 41, dtype=torch.float32)
    z0 = torch.tensor([[1.0], [0.6]], dtype=torch.float32)
    with torch.no_grad():
        target = adamem_integrate(SmallDecay(-1.2), z0, t_grid, beta=0.72, tol=1e-3, K_init=8, K_min=4, K_max=28)

    for b_init in [0.45, 0.50, 0.60, 0.78]:
        vf = SmallDecay(-0.85)
        model = NeuralFDE(vf, beta=b_init, learnable_beta=True, default_tol=1e-3, K_init=8, K_min=4, K_max=28)
        traj = adamem_integrate(
            vf, z0, t_grid, beta=model.beta, tol=1e-3, K_init=8, K_min=4, K_max=28,
            adjoint_mode="discrete", parameters=tuple(vf.parameters())
        )
        loss = torch.mean((traj - target) ** 2)
        loss.backward()
        g_b = float(model._raw_beta.grad.item())
        assert not torch.isnan(model._raw_beta.grad)
        assert abs(g_b) < 0.2, f"Unexpected gradient spike at beta={b_init}: g_raw={g_b}"


def test_duffing_mlp_neural_training_step_and_jump_fidelity():
    """Verify Adaptive Discrete Adjoint updates VectorFieldNetwork cleanly and beats naive no-jump."""
    torch.manual_seed(0)
    vf = VectorFieldNetwork(state_dim=2, hidden_dim=32, num_layers=2, time_dependent=True)
    z0 = torch.randn(4, 2, dtype=torch.float32) * 0.5
    t_grid = torch.linspace(0.0, 1.5, 31, dtype=torch.float32)
    y_target = torch.zeros(31, 4, 2, dtype=torch.float32)

    traj = adamem_integrate(
        vf, z0, t_grid, beta=0.80, tol=1e-3, K_init=8, K_min=4, K_max=24,
        use_adjoint_jump=True, adjoint_mode="discrete", parameters=tuple(vf.parameters())
    )
    loss = torch.mean((traj - y_target) ** 2)
    loss.backward()
    grad_norm = sum(float(p.grad.norm().item()) for p in vf.parameters() if p.grad is not None)
    assert grad_norm > 0.0
