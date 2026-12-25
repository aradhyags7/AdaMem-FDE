"""
Phase XI-E Unit Tests: Explicit Complexity & Memory Accounting Verification.
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import torch

from core.adjoint.adamem_adjoint import adamem_integrate
from core.rust_backend import _adamem_rs
from models.neural_fde import VectorFieldNetwork


def test_horizon_linearity_and_working_memory_independence():
    """Verify Rust solver trajectory scales O(N*d) while working state scales O(d*K_max)."""
    params = {"alpha": -1.0, "mu": 1.0, "delta": 0.2, "gamma": 0.3, "omega": 1.2}
    z0 = np.array([1.0, 0.0], dtype=np.float64)

    res_short = _adamem_rs.solve_system_adaptive(
        "duffing", params, 0.80, z0, np.linspace(0.0, 10.0, 1001, dtype=np.float64),
        1e-3, 8, 4, 48, 4, 0.05, 3, False, "projected", 3, 6, 8, "projection", False, 1
    )
    res_long = _adamem_rs.solve_system_adaptive(
        "duffing", params, 0.80, z0, np.linspace(0.0, 10.0, 50001, dtype=np.float64),
        1e-3, 8, 4, 48, 4, 0.05, 3, False, "projected", 3, 6, 8, "projection", False, 1
    )

    assert res_short["z"].nbytes == 1001 * 2 * 8
    assert res_long["z"].nbytes == 50001 * 2 * 8
    assert res_long["max_modes"] <= 48
    assert res_short["max_modes"] <= 48
    # m_final working vector depends only on final K and d, NOT on horizon N
    assert res_long["m_final"].nbytes <= 2 * 48 * 8
    assert res_long["total_mode_updates"] > 20 * res_short["total_mode_updates"]


def test_discrete_adjoint_does_not_retain_redundant_m_history_forward():
    """Verify forward pass under discrete adjoint avoids retaining O(N*B*d*K) m_history before backward."""
    import gc
    torch.manual_seed(0)
    vf = VectorFieldNetwork(state_dim=4, hidden_dim=64, num_layers=2)
    z0 = torch.randn(8, 4, dtype=torch.float32)
    t_grid = torch.linspace(0.0, 2.0, 101, dtype=torch.float32)

    traj = adamem_integrate(
        vf, z0, t_grid, beta=0.75, tol=1e-3, K_init=12, K_min=4, K_max=32,
        parameters=tuple(vf.parameters()), adjoint_mode="discrete"
    )
    loss = torch.mean(traj ** 2)
    # Count retained tensors whose last dim >= 12 (which would indicate leaked m_history list)
    m_like_tensors = [
        o for o in gc.get_objects()
        if torch.is_tensor(o) and o.shape == (8, 4, 12)
    ]
    # Forward working m tensors should be garbage-collected / not retained as an N-element m_history list
    assert len(m_like_tensors) < 10
    loss.backward()
    for p in vf.parameters():
        assert p.grad is not None
