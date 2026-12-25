"""
Tests for exact discrete reverse-mode adjoint correctness (Phase XI-B).

Validates machine-precision / near-exact agreement against direct PyTorch
autograd through the discrete 2-stage ETD-RK2 forward graph (conditioned on
a fixed adaptation schedule) across:
- Neural network weights (multi-seed)
- Stiff Van der Pol parameter mu
- Initial condition z0
- Scalar fractional order beta (with parameter-dependent projection matrices)
- Unbatched 1D incommensurate multi-order gradients
"""

import numpy as np
import pytest
import torch
import torch.nn as nn

from benchmarks.systems import FractionalVanDerPol
from core.adjoint.adamem_adjoint import adamem_integrate
from core.solvers.adaptive_soe import AdaptiveSOEFDESolver
from core.solvers.fixed_soe import FixedSOEFDESolver
from core.solvers.incommensurate_soe import incommensurate_adamem_integrate
from experiments.run_phase11b_discrete_adjoint import (
    direct_discrete_forward_fixed_schedule,
    flat_grads,
    rel_err,
)
from experiments.run_phase4_training import StructuredDuffingField, generate_ground_truth_data


def test_discrete_adjoint_matches_direct_autograd_neural_weights():
    """Exact discrete adjoint matches direct PyTorch autograd to < 1e-9 across seeds."""
    t_grid, z0, z_true = generate_ground_truth_data(beta=0.85, T=2.0, num_steps=40)

    for seed in [42, 101]:
        torch.manual_seed(seed)
        vf = StructuredDuffingField(hidden_dim=16)
        sol = AdaptiveSOEFDESolver(beta=0.85, tol=1e-3, K_init=8, K_min=4, K_max=24).solve(
            vf, z0, t_grid
        )
        ev_spec = {ev.step_idx: (ev.K_new, ev.t) for ev in sol.events}

        vf.zero_grad()
        z_dir = direct_discrete_forward_fixed_schedule(
            vf, z0, t_grid, torch.tensor(0.85, dtype=torch.float64), sol.modes_history, ev_spec, tol=1e-3
        )
        (0.5 * torch.sum((z_dir - z_true) ** 2)).backward()
        g_dir = flat_grads(vf.parameters())

        vf.zero_grad()
        z_adj = adamem_integrate(
            vf, z0, t_grid, beta=0.85, tol=1e-3, K_init=8, K_min=4, K_max=24,
            adjoint_mode="discrete", parameters=tuple(vf.parameters())
        )
        (0.5 * torch.sum((z_adj - z_true) ** 2)).backward()
        g_adj = flat_grads(vf.parameters())

        err = rel_err(g_adj, g_dir)
        assert err < 1e-9, f"Discrete adjoint vs autograd rel err {err} on seed {seed}"


def test_discrete_adjoint_vdp_parameter_and_z0():
    """Exact discrete adjoint recovers both mu and z0 gradients to < 1e-7 on stiff Van der Pol."""
    class ParametricVDP(nn.Module):
        def __init__(self, mu_val):
            super().__init__()
            self.mu = nn.Parameter(torch.tensor(mu_val, dtype=torch.float64))

        def forward(self, z, t):
            x1, x2 = z[..., 0], z[..., 1]
            return torch.stack([x2, self.mu * (1.0 - x1 ** 2) * x2 - x1], dim=-1)

    beta, mu_val = 0.80, 1.5
    t_grid = torch.linspace(0.0, 3.0, 60, dtype=torch.float64)
    z0_base = torch.tensor([1.5, 0.0], dtype=torch.float64)
    z_true = FixedSOEFDESolver(beta=beta, num_modes=32).solve(
        FractionalVanDerPol(beta=beta, mu=mu_val).rhs, z0_base, t_grid
    ).detach()

    sol = AdaptiveSOEFDESolver(beta=beta, tol=1e-3, K_init=8, K_min=4, K_max=24).solve(
        ParametricVDP(mu_val), z0_base, t_grid
    )
    ev_spec = {ev.step_idx: (ev.K_new, ev.t) for ev in sol.events}

    vf1 = ParametricVDP(mu_val)
    z0_1 = z0_base.clone().requires_grad_(True)
    z1 = direct_discrete_forward_fixed_schedule(
        vf1, z0_1, t_grid, torch.tensor(beta, dtype=torch.float64), sol.modes_history, ev_spec, tol=1e-3
    )
    (0.5 * torch.sum((z1 - z_true) ** 2)).backward()

    vf2 = ParametricVDP(mu_val)
    z0_2 = z0_base.clone().requires_grad_(True)
    z2 = adamem_integrate(
        vf2, z0_2, t_grid, beta=beta, tol=1e-3, K_init=8, K_min=4, K_max=24,
        adjoint_mode="discrete", parameters=(vf2.mu,)
    )
    (0.5 * torch.sum((z2 - z_true) ** 2)).backward()

    assert rel_err(vf2.mu.grad.item(), vf1.mu.grad.item()) < 1e-7
    assert rel_err(z0_2.grad.detach().numpy(), z0_1.grad.detach().numpy()) < 1e-7


def test_discrete_adjoint_scalar_beta_with_transitions():
    """Exact discrete adjoint matches direct autograd on learnable scalar beta across adaptation jumps."""
    class FixedOsc(nn.Module):
        def forward(self, z, t):
            return torch.stack([z[..., 1], -1.5 * z[..., 0] - 0.5 * z[..., 1]], dim=-1)

    t_grid = torch.linspace(0.0, 3.0, 61, dtype=torch.float64)
    z0 = torch.tensor([1.0, 0.0], dtype=torch.float64)
    net = FixedOsc()
    with torch.no_grad():
        z_target = adamem_integrate(net, z0, t_grid, beta=0.75, tol=1e-4, K_init=12, K_min=4, K_max=32)

    beta_val = 0.65
    sol = AdaptiveSOEFDESolver(beta=beta_val, tol=1e-3, K_init=8, K_min=4, K_max=24).solve(net, z0, t_grid)
    assert len(sol.events) > 0
    ev_spec = {ev.step_idx: (ev.K_new, ev.t) for ev in sol.events}

    b1 = torch.tensor(beta_val, dtype=torch.float64, requires_grad=True)
    z1 = direct_discrete_forward_fixed_schedule(net, z0, t_grid, b1, sol.modes_history, ev_spec, tol=1e-3, differentiable_beta=True)
    (0.5 * torch.sum((z1 - z_target) ** 2)).backward()

    b2 = torch.tensor(beta_val, dtype=torch.float64, requires_grad=True)
    z2 = adamem_integrate(net, z0, t_grid, beta=b2, tol=1e-3, K_init=8, K_min=4, K_max=24, adjoint_mode="discrete")
    (0.5 * torch.sum((z2 - z_target) ** 2)).backward()

    assert rel_err(b2.grad.item(), b1.grad.item()) < 1e-6


def test_incommensurate_1d_unbatched_backward():
    """Regression test: 1D unbatched z0 works in incommensurate_adamem_integrate backward."""
    def f_fhn(z, t):
        v, w = z[..., 0:1], z[..., 1:2]
        return torch.cat([v - (v ** 3) / 3.0 - w + 0.5, 0.08 * (v + 0.7 - 0.8 * w)], dim=-1)

    t_grid = torch.linspace(0.0, 2.0, 21, dtype=torch.float64)
    z0 = torch.tensor([-1.0, 1.0], dtype=torch.float64)
    bvec = torch.tensor([0.70, 0.70], dtype=torch.float64, requires_grad=True)
    traj = incommensurate_adamem_integrate(f_fhn, z0, t_grid, bvec, num_modes=12)
    torch.sum(traj ** 2).backward()
    assert bvec.grad is not None
    assert bvec.grad.shape == (2,)
    assert torch.isfinite(bvec.grad).all()
