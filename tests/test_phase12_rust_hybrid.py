"""
Phase XII-J Unit Tests: Pure-Rust Hybrid Local+Distant Nested SOE Python-Rust Parity.
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pytest

import _adamem_rs as rs
from core.soe.hierarchical_soe import HybridLocalDistantSolver


@pytest.mark.parametrize("beta", [0.3, 0.5, 0.75, 0.90, 0.95, 0.99])
def test_rust_python_hybrid_parity(beta: float):
    dt = 0.02
    n_steps = 250
    T = n_steps * dt
    z0 = np.array([1.0], dtype=np.float64)

    py_solver = HybridLocalDistantSolver(
        beta=beta, dt=dt, T=T, local_steps=8, tol=1e-6, level=1, base_intervals=8, include_ir_mode=True
    )
    z_py = py_solver.solve(lambda z, t: -z, z0, n_steps)

    rs_out = rs.solve_system_hybrid(
        "mittag_leffler",
        {"decay_rate": 1.0},
        beta,
        dt,
        z0,
        n_steps,
        local_steps=8,
        tol=1e-6,
        level=1,
        base_intervals=8,
        include_ir_mode=True,
        track_cert=True,
    )
    z_rs = np.asarray(rs_out["z"], dtype=np.float64)
    max_diff = float(np.max(np.abs(z_py - z_rs)))
    assert max_diff < 1e-13, f"beta={beta}: Rust-Python parity diff={max_diff:.3e}"
    assert rs_out["k_active"] == len(py_solver.lambdas)
    assert rs_out["cert_error_bound"] > 0.0


def test_rust_hybrid_batch_and_fallback():
    z0_batch = np.array([[1.0, 0.0], [0.5, -0.5], [-0.8, 0.3], [0.2, 0.9]], dtype=np.float64)
    seq = rs.solve_batch_hybrid(
        "duffing",
        {"alpha": -1.0, "mu": 1.0, "delta": 0.2, "gamma": 0.3, "omega": 1.0},
        0.75,
        0.02,
        z0_batch,
        200,
        local_steps=8,
        tol=1e-6,
        level=1,
        num_threads=1,
    )
    par = rs.solve_batch_hybrid(
        "duffing",
        {"alpha": -1.0, "mu": 1.0, "delta": 0.2, "gamma": 0.3, "omega": 1.0},
        0.75,
        0.02,
        z0_batch,
        200,
        local_steps=8,
        tol=1e-6,
        level=1,
        num_threads=2,
    )
    assert np.max(np.abs(seq - par)) < 1e-14

    short_res = rs.solve_system_cost_aware_hybrid(
        "duffing",
        {"alpha": -1.0, "mu": 1.0, "delta": 0.2, "gamma": 0.3, "omega": 1.0},
        0.75,
        0.02,
        np.array([1.0, 0.0]),
        100,
        fallback_n_threshold=256,
    )
    assert short_res["used_fallback"] is True

    long_res = rs.solve_system_cost_aware_hybrid(
        "duffing",
        {"alpha": -1.0, "mu": 1.0, "delta": 0.2, "gamma": 0.3, "omega": 1.0},
        0.75,
        0.02,
        np.array([1.0, 0.0]),
        500,
        fallback_n_threshold=256,
    )
    assert long_res["used_fallback"] is False
    assert np.all(np.isfinite(long_res["z"]))
