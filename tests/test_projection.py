"""
Tests for state transition map R and adjoint jump R^T.
"""

import numpy as np
import pytest
import torch
from core.soe.dyadic_quadrature import DyadicSOEGenerator
from core.soe.projection import (
    compute_projection_matrix,
    apply_state_transition,
    apply_adjoint_transition,
)


def test_projection_matrix_shape():
    """Projection matrix R must have shape (K_new, K_old)."""
    generator = DyadicSOEGenerator()
    soe_old = generator.generate(beta=0.7, delta_t=0.01, T=5.0, num_modes=8)
    soe_new = generator.generate(beta=0.7, delta_t=0.01, T=5.0, num_modes=16)

    R = compute_projection_matrix(soe_old.lambdas, soe_new.lambdas)
    assert R.shape == (16, 8)
    assert not torch.isnan(R).any()
    assert not torch.isinf(R).any()


def test_adjoint_inner_product_identity():
    """
    Validates fundamental adjoint property:
        < \lambda^+, m^+ > = < \lambda^+, R m^- > = < R^T \lambda^+, m^- > = < \lambda^-, m^- >
    Must hold to numerical machine precision.
    """
    torch.manual_seed(42)
    K_old = 10
    K_new = 18

    generator = DyadicSOEGenerator()
    soe_old = generator.generate(beta=0.75, delta_t=0.01, T=5.0, num_modes=K_old)
    soe_new = generator.generate(beta=0.75, delta_t=0.01, T=5.0, num_modes=K_new)

    K_old_actual = len(soe_old.lambdas)
    K_new_actual = len(soe_new.lambdas)

    R = compute_projection_matrix(soe_old.lambdas, soe_new.lambdas)

    # Random test vectors matching actual modes
    m_old = torch.randn(K_old_actual, dtype=torch.float64)
    lambda_new = torch.randn(K_new_actual, dtype=torch.float64)

    # Forward map: m^+ = R m^-
    m_new = apply_state_transition(m_old, R)

    # Adjoint map: \lambda^- = R^T \lambda^+
    lambda_old = apply_adjoint_transition(lambda_new, R)

    # Inner products
    ip_new = torch.dot(lambda_new, m_new)
    ip_old = torch.dot(lambda_old, m_old)

    diff = torch.abs(ip_new - ip_old)
    assert diff < 1e-12, f"Adjoint duality gap {diff.item()} exceeds machine precision"


def test_identity_projection():
    """Projecting onto identical modes should yield identity matrix."""
    generator = DyadicSOEGenerator()
    soe = generator.generate(beta=0.7, delta_t=0.01, T=5.0, num_modes=12)

    R = compute_projection_matrix(soe.lambdas, soe.lambdas, regularization=1e-10)
    eye = torch.eye(12, dtype=torch.float64)
    assert torch.allclose(R, eye, atol=1e-4)


def test_finite_horizon_projection_duality_and_forcing_accuracy():
    """
    Validates L2([0, t]) projection on exact analytical constant & exponential forcings
    and confirms finite-horizon adjoint duality <lambda^+, R m^-> = <R^T lambda^+, m^->.
    """
    generator = DyadicSOEGenerator()
    t = 4.0
    soe_old = generator.generate(beta=0.75, delta_t=0.01, T=5.0, tol=1e-3, num_modes=8)
    soe_new = generator.generate(beta=0.75, delta_t=0.01, T=5.0, tol=1e-3, num_modes=16)

    R_fin = compute_projection_matrix(
        soe_old.lambdas, soe_new.lambdas, regularization=1e-10, horizon=t
    )
    assert R_fin.shape == (16, 8)
    assert torch.isfinite(R_fin).all()

    # Exact integral for f(s) = 1: m_k(t) = (1 - exp(-lam_k * t)) / lam_k (with Taylor guard)
    lam_old = torch.tensor(soe_old.lambdas, dtype=torch.float64)
    lam_new = torch.tensor(soe_new.lambdas, dtype=torch.float64)

    def exact_const(lam: torch.Tensor) -> torch.Tensor:
        lt = lam * t
        small = lt < 1e-6
        taylor = t * (1.0 - 0.5 * lt + (lt ** 2) / 6.0 - (lt ** 3) / 24.0)
        exact = (1.0 - torch.exp(-lt)) / torch.where(small, torch.ones_like(lam), lam)
        return torch.where(small, taylor, exact)

    m_old = exact_const(lam_old)
    m_new_exact = exact_const(lam_new)

    m_new_hat = apply_state_transition(m_old, R_fin)
    rel_err = torch.norm(m_new_hat - m_new_exact) / torch.norm(m_new_exact)
    assert rel_err.item() < 1e-6, f"Finite-horizon constant forcing rel_err={rel_err.item()}"

    # Exact duality check on finite-horizon R
    torch.manual_seed(7)
    lam_vec = torch.randn(16, dtype=torch.float64)
    ip1 = torch.dot(lam_vec, apply_state_transition(m_old, R_fin))
    ip2 = torch.dot(apply_adjoint_transition(lam_vec, R_fin), m_old)
    assert torch.abs(ip1 - ip2) < 1e-12


def test_finite_horizon_python_rust_parity():
    """Verify CPU PyTorch fallback and Rust compute_projection_matrix match on finite horizon."""
    from core.rust_backend import RUST_AVAILABLE, _adamem_rs

    if not RUST_AVAILABLE:
        pytest.skip("_adamem_rs not built")

    generator = DyadicSOEGenerator()
    soe_old = generator.generate(beta=0.75, delta_t=0.01, T=5.0, num_modes=12)
    soe_new = generator.generate(beta=0.75, delta_t=0.01, T=5.0, num_modes=20)

    r_rs = torch.from_numpy(
        np.array(_adamem_rs.compute_projection_matrix(soe_old.lambdas, soe_new.lambdas, 1e-10, 2.5))
    )
    # Force pure PyTorch via _finite_horizon_gram
    from core.soe.projection import _finite_horizon_gram

    l_old = torch.tensor(soe_old.lambdas, dtype=torch.float64)
    l_new = torch.tensor(soe_new.lambdas, dtype=torch.float64)
    G = _finite_horizon_gram(l_old, l_old, 2.5)
    H = _finite_horizon_gram(l_new, l_old, 2.5)
    dmax = float(torch.max(torch.diag(G)).item())
    G_reg = G + (1e-10 * dmax) * torch.eye(12, dtype=torch.float64)
    r_pt = torch.linalg.solve(G_reg, H.T).T

    # Conditioning of G_reg is ~1e10, so LAPACK vs custom LU relative norm diff is ~1e-6
    rel_diff = (torch.norm(r_rs - r_pt) / torch.norm(r_pt)).item()
    assert rel_diff < 1e-5, f"Finite-horizon projection Rust-PyTorch rel_diff={rel_diff}"


def test_prune_then_expand_irreversibility():
    """Verify that pruning 32 -> 8 permanently discards non-8D history components for localized pulses."""
    from experiments.run_phase11a_projection_audit import integrate_exact_memory

    generator = DyadicSOEGenerator()
    t = 4.0
    pulse = lambda s: np.exp(-(((s - 1.2) / 0.08) ** 2))
    soe32 = generator.generate(beta=0.75, delta_t=0.01, T=5.0, tol=1e-3, num_modes=32)
    soe8 = generator.generate(beta=0.75, delta_t=0.01, T=5.0, tol=1e-3, num_modes=8)

    m32 = torch.tensor(integrate_exact_memory(soe32.lambdas, pulse, t), dtype=torch.float64)
    R_down = compute_projection_matrix(soe32.lambdas, soe8.lambdas, regularization=1e-10, horizon=t)
    R_up = compute_projection_matrix(soe8.lambdas, soe32.lambdas, regularization=1e-10, horizon=t)

    m32_rec = apply_state_transition(apply_state_transition(m32, R_down), R_up)
    rel_loss = (torch.norm(m32_rec - m32) / torch.norm(m32)).item()
    # Discarding 24 dimensions cannot be losslessly undone by rank <= 8 expansion
    assert rel_loss > 1e-3, f"Expected non-zero irreversibility loss, got {rel_loss}"

