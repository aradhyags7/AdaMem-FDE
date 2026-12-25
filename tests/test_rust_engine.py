"""
Parity and acceleration tests verifying the Rust (`_adamem_rs`) numerical engine
against the pure-Python/PyTorch reference implementations.
"""

import numpy as np
import pytest
import torch

from benchmarks.systems import FractionalDuffing, FractionalLorenz, MittagLefflerDecay
from core.fractional.graded_mesh import generate_graded_mesh
from core.fractional.mittag_leffler import mittag_leffler
from core.rust_backend import RUST_AVAILABLE, _adamem_rs
from core.soe.dyadic_quadrature import DyadicSOEGenerator
from core.soe.projection import (
    apply_adjoint_transition,
    apply_state_transition,
    compute_projection_matrix,
)
from core.solvers.adaptive_soe import AdaptiveSOEFDESolver
from core.solvers.fixed_soe import FixedSOEFDESolver
from core.solvers.full_history import FullHistoryFDESolver


pytestmark = pytest.mark.skipif(not RUST_AVAILABLE, reason="_adamem_rs Rust extension not built")


def test_rust_dyadic_soe_parity():
    gen = DyadicSOEGenerator(gl_order=4)
    soe = gen.generate(beta=0.72, delta_t=0.01, T=8.0, tol=1e-4, num_modes=16)

    lams_rs, w_rs = _adamem_rs.dyadic_generate(0.72, 0.01, 8.0, 1e-4, 16, 4)
    assert np.allclose(soe.lambdas, lams_rs, rtol=1e-12, atol=1e-14)
    assert np.allclose(soe.weights, w_rs, rtol=1e-12, atol=1e-14)


def test_rust_projection_parity():
    gen = DyadicSOEGenerator()
    soe1 = gen.generate(beta=0.8, delta_t=0.01, T=5.0, num_modes=8)
    soe2 = gen.generate(beta=0.8, delta_t=0.01, T=5.0, num_modes=16)

    R_rs = compute_projection_matrix(soe1.lambdas, soe2.lambdas, regularization=1e-8)

    l_old = torch.tensor(soe1.lambdas, dtype=torch.float64)
    l_new = torch.tensor(soe2.lambdas, dtype=torch.float64)
    G = 1.0 / (l_old.unsqueeze(1) + l_old.unsqueeze(0)) + 1e-8 * torch.eye(8, dtype=torch.float64)
    H = 1.0 / (l_new.unsqueeze(1) + l_old.unsqueeze(0))
    R_ref = torch.linalg.solve(G, H.T).T

    assert torch.allclose(R_rs, R_ref, rtol=1e-11, atol=1e-12)

    torch.manual_seed(0)
    m_old = torch.randn(3, 8, dtype=torch.float64)
    lam_new = torch.randn(3, 16, dtype=torch.float64)
    assert torch.allclose(apply_state_transition(m_old, R_rs), m_old @ R_ref.T, atol=1e-12)
    assert torch.allclose(apply_adjoint_transition(lam_new, R_rs), lam_new @ R_ref, atol=1e-12)


def test_rust_adaptive_lorenz_parity():
    sys_lorenz = FractionalLorenz(beta=0.95)
    z0 = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float64)
    t_grid = torch.linspace(0.0, 5.0, 501, dtype=torch.float64)

    solver = AdaptiveSOEFDESolver(beta=0.95, tol=1e-3, K_init=8, K_min=4, K_max=32)
    sol_rs = solver.solve(sys_lorenz.rhs, z0, t_grid)

    # Wrap lambda to force Python fallback path
    sol_py = solver.solve(lambda z, t: sys_lorenz.rhs(z, t), z0, t_grid)

    max_diff = torch.max(torch.abs(sol_rs.z - sol_py.z)).item()
    assert max_diff < 1e-10, f"Rust vs Python adaptive discrepancy: {max_diff}"
    assert sol_rs.modes_history == sol_py.modes_history
    assert sol_rs.num_adaptations == sol_py.num_adaptations


def test_rust_fixed_and_full_history_parity():
    sys_duff = FractionalDuffing(beta=0.85)
    z0 = torch.tensor([1.0, 0.0], dtype=torch.float64)
    t_grid = torch.linspace(0.0, 2.0, 101, dtype=torch.float64)

    fixed = FixedSOEFDESolver(beta=0.85, num_modes=16)
    z_fix_rs = fixed.solve(sys_duff.rhs, z0, t_grid)
    fixed.soe_weights = None
    z_fix_py = fixed.solve(lambda z, t: sys_duff.rhs(z, t), z0, t_grid)
    assert torch.max(torch.abs(z_fix_rs - z_fix_py)).item() < 1e-11

    full = FullHistoryFDESolver(beta=0.85)
    z_full_rs = full.solve(sys_duff.rhs, z0, t_grid)
    z_full_py = full.solve(lambda z, t: sys_duff.rhs(z, t), z0, t_grid)
    assert torch.max(torch.abs(z_full_rs - z_full_py)).item() < 1e-11


def test_rust_mittag_leffler_and_graded_mesh():
    t = np.linspace(0.0, 4.0, 50)
    ml_rs = mittag_leffler(0.7, 1.0, -1.2 * (t ** 0.7))
    assert np.isfinite(ml_rs).all()
    assert abs(ml_rs[0] - 1.0) < 1e-14

    grid = generate_graded_mesh(T=2.0, N=100, beta=0.5)
    assert grid.shape == (101,)
    assert grid[0].item() == 0.0
    assert grid[-1].item() == 2.0
