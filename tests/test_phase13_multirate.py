"""
Phase XIII Unit Tests: Global Gronwall Certificate, Multirate Memory & Exact Adjoint,
Zero-Copy GIL-Free Rust Batching, and Non-Clairvoyant Auto-Selector.
"""

import math
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import torch

import _adamem_rs as rs
from core.controllers.global_cert import (
    allocate_error_budget,
    continuous_gronwall_bound,
    discrete_gronwall_bound,
)
from core.soe.multirate_soe import (
    multirate_exact_discrete_adjoint,
    multirate_forward_torch,
)
from core.solvers.auto_selector import select_solver
from models.neural_fde import VectorFieldNetwork


def test_global_gronwall_bounds_and_budget_allocator():
    t = np.linspace(0.0, 2.0, 101)
    r_const = np.full(101, 1e-4)
    b_disc_c = discrete_gronwall_bound(t, r_const, beta=0.75, lipschitz_L=1.0)
    b_cont_c = continuous_gronwall_bound(t, r_const, beta=0.75, lipschitz_L=1.0)
    assert np.all(b_disc_c >= r_const - 1e-15)
    # Implicit right-endpoint discrete envelope is a sound upper bound for constant r
    assert b_disc_c[-1] >= b_cont_c[-1]
    assert b_disc_c[-1] < 1.1 * b_cont_c[-1]

    # For time-growing residual profiles, discrete Volterra recursion is strictly tighter!
    r_grow = np.linspace(0.0, 1e-4, 101)
    b_disc_g = discrete_gronwall_bound(t, r_grow, beta=0.75, lipschitz_L=1.0)
    b_cont_g = continuous_gronwall_bound(t, r_grow, beta=0.75, lipschitz_L=1.0)
    assert b_disc_g[-1] < b_cont_g[-1]

    bud = allocate_error_budget(1e-3, 1.0, 0.75, 2.0)
    assert bud.stable_certificate is True
    worst, _ = bud.diagnose_bottleneck({"kernel": 1e-7, "temporal": 1e-3})
    assert worst == "temporal"

    chaotic = allocate_error_budget(1e-2, 35.0, 0.99, 50.0)
    assert chaotic.stable_certificate is False


def test_multirate_exact_discrete_adjoint_matches_autograd():
    torch.manual_seed(11)
    N, d, B, M = 32, 2, 3, 4
    t_grid = torch.linspace(0.0, 0.8, N + 1, dtype=torch.float64)
    z0 = (torch.randn(B, d, dtype=torch.float64) * 0.3).requires_grad_(True)
    vf = VectorFieldNetwork(state_dim=d, hidden_dim=12, num_layers=2).to(torch.float64)
    lam_f = torch.tensor([3.0, 8.0, 20.0], dtype=torch.float64)
    w_f = torch.tensor([0.15, 0.12, 0.06], dtype=torch.float64)
    lam_s = torch.tensor([2e-4, 2e-3, 1e-2, 8e-2], dtype=torch.float64)
    w_s = torch.tensor([0.07, 0.10, 0.13, 0.16], dtype=torch.float64)
    gf = 1.0 / math.gamma(0.80)

    traj = multirate_forward_torch(vf, z0, t_grid, lam_f, w_f, lam_s, w_s, gf, macro_M=M)
    loss = torch.sum(traj ** 2) / traj.numel()
    loss.backward()
    g_p_ref = torch.cat([p.grad.detach().reshape(-1) for p in vf.parameters()])
    g_z_ref = z0.grad.detach().clone()

    adj = multirate_exact_discrete_adjoint(
        vf, z0.detach(), t_grid, lam_f, w_f, lam_s, w_s, gf,
        (2.0 / traj.numel()) * traj.detach(), tuple(vf.parameters()), macro_M=M
    )
    g_p_adj = torch.cat([g.reshape(-1) for g in adj["grad_params"]])
    assert float(torch.norm(g_p_adj - g_p_ref) / torch.norm(g_p_ref)) < 1e-12
    assert float(torch.norm(adj["grad_z0"] - g_z_ref) / torch.norm(g_z_ref)) < 1e-12


def test_rust_multirate_and_zerocopy_batch_parity():
    p = {"alpha": -1.0, "mu": 1.0, "delta": 0.2, "gamma": 0.3, "omega": 1.0}
    z0_b = np.array([[1.0, 0.0], [0.5, -0.5], [-0.8, 0.4], [0.2, 0.9]], dtype=np.float64)
    hy = rs.solve_system_hybrid("duffing", p, 0.75, 0.005, z0_b[0], 2000, 8, 1e-8, 2, 8, True, False)
    mr = rs.solve_system_multirate("duffing", p, 0.75, 0.005, z0_b[0], 2000, 8, 1e-8, 2, 8, 16, 0.05)
    assert np.max(np.abs(np.asarray(hy["z"]) - np.asarray(mr["z"]))) < 5e-6
    assert mr["mode_updates"] < mr["single_rate_equiv_updates"] // 2

    f1 = rs.solve_batch_multirate_zerocopy("duffing", p, 0.75, 0.005, z0_b, 500, 8, 1e-8, 2, 8, 16, 0.05, 1, True)
    f2 = rs.solve_batch_multirate_zerocopy("duffing", p, 0.75, 0.005, z0_b, 500, 8, 1e-8, 2, 8, 16, 0.05, 2, True)
    ft = rs.solve_batch_multirate_zerocopy("duffing", p, 0.75, 0.005, z0_b, 500, 8, 1e-8, 2, 8, 16, 0.05, 2, False)
    assert np.max(np.abs(f1 - f2)) < 1e-14
    assert np.max(np.abs(f1[:, -2:] - ft)) < 1e-14


def test_auto_selector_non_clairvoyant_rules():
    assert "0.025" in select_solver(0.01, 0.01, 250).warning
    assert select_solver(0.05, 0.01, 250).use_graded_startup is True
    assert select_solver(0.75, 0.02, 120).use_multirate is False
    assert select_solver(0.75, 0.005, 100000, tol=1e-8).use_multirate is True
    assert select_solver(0.75, 0.01, 500, require_autograd=True).solver == "discrete_etd_rk2_revolve"
