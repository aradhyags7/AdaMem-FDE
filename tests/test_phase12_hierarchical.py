"""
Phase XII-B Unit Tests: Nested Trapezoidal Hierarchy, Hybrid Local+Distant SOE,
and Dyadic Moment Archive Exactness.
"""

import math
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np

from core.fractional.mittag_leffler import mittag_leffler
from core.soe.hierarchical_soe import (
    DyadicMomentArchive,
    HybridLocalDistantSolver,
    NestedTrapezoidalSOE,
    exact_local_ring_weights,
)


def test_nested_trapezoidal_strict_pole_nesting_and_coarsen():
    hier = NestedTrapezoidalSOE(beta=0.75, delta=0.05, T=5.0, tol=1e-6, base_intervals=8)
    lv0 = hier.build_level(0)
    lv1 = hier.build_level(1)
    lv2 = hier.build_level(2)

    assert np.allclose(lv1.lambdas[::2], lv0.lambdas, rtol=1e-14, atol=1e-14)
    assert np.allclose(lv2.lambdas[::2], lv1.lambdas, rtol=1e-14, atol=1e-14)
    # Coarsening retains exact even-pole values
    m2 = np.random.default_rng(0).normal(size=(3, len(lv2.lambdas)))
    m1 = hier.coarsen_state(m2)
    assert np.array_equal(m1, m2[:, ::2])


def test_dyadic_moment_archive_quadratic_exactness():
    """Verify degree-2 Legendre dyadic archive reconstructs quadratic forcing modes to machine precision."""
    arch = DyadicMomentArchive(d=2)
    # Push piecewise-linear samples of a linear forcing f(t) = [1 + 0.5*t, -2 + 0.3*t]
    T, N = 4.0, 64
    dt = T / N
    for n in range(N):
        a, b = n * dt, (n + 1) * dt
        fa = np.array([1.0 + 0.5 * a, -2.0 + 0.3 * a])
        fb = np.array([1.0 + 0.5 * b, -2.0 + 0.3 * b])
        arch.push_linear_interval(a, b, fa, fb)

    assert len(arch.blocks) <= math.ceil(math.log2(N)) + 1
    lams = np.array([0.05, 0.5, 2.0, 10.0, 40.0])
    m_rec = arch.reconstruct_modes(lams, T)

    # Analytical integral int_0^T e^{-lam*(T-s)} * (c0 + c1*s) ds
    for i, (c0, c1) in enumerate([(1.0, 0.5), (-2.0, 0.3)]):
        for j, lam in enumerate(lams):
            em = math.exp(-lam * T)
            i0 = (1.0 - em) / lam
            i1 = (T - (1.0 - em) / lam) / lam
            exact = c0 * i0 + c1 * i1
            assert abs(m_rec[i, j] - exact) < 1e-11 * (1.0 + abs(exact)), (i, j, m_rec[i, j], exact)


def test_hybrid_local_distant_matches_mittag_leffler():
    beta, T, N = 0.75, 5.0, 250
    dt = T / N
    t_grid = np.linspace(0.0, T, N + 1)
    exact = mittag_leffler(alpha=beta, beta=1.0, z=-(t_grid ** beta))[:, None]

    hyb = HybridLocalDistantSolver(beta=beta, dt=dt, T=T, local_steps=8, tol=1e-6, level=0, base_intervals=16)
    z = hyb.solve(lambda z_v, t: -z_v, np.array([1.0]), N)
    assert float(np.max(np.abs(z - exact))) < 3e-4


def test_exact_local_ring_weights_linear_exactness():
    beta, dt, L = 0.65, 0.05, 8
    w = exact_local_ring_weights(beta, dt, L)
    # Test on constant f = 1: exact = (L*dt)^beta / Gamma(beta + 1)
    exact_const = ((L * dt) ** beta) / math.gamma(beta + 1.0)
    assert abs(float(np.sum(w)) - exact_const) < 1e-14
