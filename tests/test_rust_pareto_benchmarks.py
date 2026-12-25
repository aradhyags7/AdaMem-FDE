"""
Phase XI-D Unit Tests: New Rust-Dispatched Systems & Accuracy-Matched Solver Variants.
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import torch

from benchmarks.systems import FractionalFitzHughNagumo, MultiscaleTransient
from core.rust_backend import _adamem_rs
from core.solvers.adaptive_soe import AdaptiveSOEFDESolver
from core.solvers.fixed_soe import FixedSOEFDESolver


def test_fitzhugh_nagumo_python_rust_parity():
    fhn = FractionalFitzHughNagumo(beta=0.80, a=0.7, b=0.8, tau=12.5, i_ext=0.5)
    z0 = torch.tensor([-1.0, -0.5], dtype=torch.float64)
    t_grid = torch.linspace(0.0, 5.0, 101, dtype=torch.float64)

    sol_rs = AdaptiveSOEFDESolver(beta=0.80, tol=1e-3, K_init=8, K_min=4, K_max=32).solve(fhn.rhs, z0, t_grid)
    sol_py = AdaptiveSOEFDESolver(beta=0.80, tol=1e-3, K_init=8, K_min=4, K_max=32).solve(lambda z, t: fhn.rhs(z, t), z0, t_grid)

    assert sol_rs.modes_history == sol_py.modes_history
    max_diff = float(torch.max(torch.abs(sol_rs.z - sol_py.z)).item())
    assert max_diff < 1e-11, f"FHN Python/Rust adaptive mismatch: {max_diff}"

    z_fix_rs = FixedSOEFDESolver(beta=0.80, num_modes=16).solve(fhn.rhs, z0, t_grid)
    z_fix_py = FixedSOEFDESolver(beta=0.80, num_modes=16).solve(lambda z, t: fhn.rhs(z, t), z0, t_grid)
    assert float(torch.max(torch.abs(z_fix_rs - z_fix_py)).item()) < 1e-11


def test_multiscale_transient_python_rust_parity():
    ms = MultiscaleTransient(beta=0.75, decay_rate=0.5, burst_amp=4.0, burst_center=2.5, burst_width=0.35, burst_freq=18.0)
    z0 = torch.tensor([1.0], dtype=torch.float64)
    t_grid = torch.linspace(0.0, 6.0, 121, dtype=torch.float64)

    sol_rs = AdaptiveSOEFDESolver(
        beta=0.75, tol=1e-3, K_init=8, K_min=4, K_max=40, estimator_mode="independent", grace_steps=1, expand_cooldown=2
    ).solve(ms.rhs, z0, t_grid)
    sol_py = AdaptiveSOEFDESolver(
        beta=0.75, tol=1e-3, K_init=8, K_min=4, K_max=40, estimator_mode="independent", grace_steps=1, expand_cooldown=2
    ).solve(lambda z, t: ms.rhs(z, t), z0, t_grid)

    assert sol_rs.modes_history == sol_py.modes_history
    assert float(torch.max(torch.abs(sol_rs.z - sol_py.z)).item()) < 1e-11


def test_rust_stride_and_transition_modes():
    params = {"decay_rate": 1.0}
    z0 = np.array([1.0], dtype=np.float64)
    t_grid = np.linspace(0.0, 5.0, 501, dtype=np.float64)

    res_proj = _adamem_rs.solve_system_adaptive(
        "mittag_leffler", params, 0.75, z0, t_grid, 1e-3, 8, 4, 32, 4, 0.05, 3, False,
        "projected", 3, 1, 2, "projection", True, 16
    )
    res_trunc = _adamem_rs.solve_system_adaptive(
        "mittag_leffler", params, 0.75, z0, t_grid, 1e-3, 8, 4, 32, 4, 0.05, 3, False,
        "projected", 3, 1, 2, "truncation", False, 16
    )
    z_ref = _adamem_rs.solve_system_full_history("mittag_leffler", params, 0.75, z0, t_grid)

    err_proj = float(np.linalg.norm(res_proj["z"] - z_ref) / np.linalg.norm(z_ref))
    err_trunc = float(np.linalg.norm(res_trunc["z"] - z_ref) / np.linalg.norm(z_ref))
    assert err_proj < 0.015
    assert err_trunc > 5.0 * err_proj
    assert res_proj["total_mode_updates"] > 0
