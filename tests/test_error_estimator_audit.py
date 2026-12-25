"""
Phase XI-C Unit Tests: Adaptive Error Estimator Validation & Python-Rust Parity.
"""

import math
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import torch

from benchmarks.systems import FractionalDuffing
from core.controllers.embedded_controller import MemoryErrorController
from core.rust_backend import _adamem_rs
from core.soe.dyadic_quadrature import DyadicSOEGenerator
from core.solvers.adaptive_soe import AdaptiveSOEFDESolver


def test_independent_shadow_zero_extra_rhs_evals():
    """Verify independent shadow estimator triggers zero extra RHS evaluations."""
    call_count = 0

    def counting_rhs(z, t):
        nonlocal call_count
        call_count += 1
        return -1.0 * z

    t_grid = torch.linspace(0.0, 2.0, 41, dtype=torch.float64)
    z0 = torch.tensor([1.0], dtype=torch.float64)

    solver_proj = AdaptiveSOEFDESolver(beta=0.75, tol=1e-3, K_init=8, K_min=4, K_max=32, estimator_mode="projected")
    solver_proj.solve(counting_rhs, z0, t_grid)
    calls_proj = call_count

    call_count = 0
    solver_ind = AdaptiveSOEFDESolver(beta=0.75, tol=1e-3, K_init=8, K_min=4, K_max=32, estimator_mode="independent")
    solver_ind.solve(counting_rhs, z0, t_grid)
    calls_ind = call_count

    assert calls_ind == 2 * (len(t_grid) - 1)
    assert calls_ind == calls_proj


def test_independent_shadow_python_rust_parity():
    """Verify Python and Rust independent-shadow adaptive solvers match closely on Duffing."""
    duff = FractionalDuffing(beta=0.80, alpha=-1.0, mu=1.0, delta=0.2, gamma=0.3, omega=1.2)
    z0 = torch.tensor([1.0, 0.0], dtype=torch.float64)
    t_grid = torch.linspace(0.0, 4.0, 81, dtype=torch.float64)

    # Rust path (dispatched automatically for builtin FractionalDuffing)
    solver_rs = AdaptiveSOEFDESolver(
        beta=0.80, tol=1e-3, K_init=8, K_min=4, K_max=36,
        estimator_mode="independent", grace_steps=1, expand_cooldown=2, prune_cooldown=6
    )
    sol_rs = solver_rs.solve(duff.rhs, z0, t_grid)

    # Pure Python path (wrapped lambda bypasses Rust builtin dispatch)
    solver_py = AdaptiveSOEFDESolver(
        beta=0.80, tol=1e-3, K_init=8, K_min=4, K_max=36,
        estimator_mode="independent", grace_steps=1, expand_cooldown=2, prune_cooldown=6
    )
    sol_py = solver_py.solve(lambda z, t: duff.rhs(z, t), z0, t_grid)

    assert sol_rs.modes_history == sol_py.modes_history
    assert len(sol_rs.events) == len(sol_py.events)
    max_diff = float(torch.max(torch.abs(sol_rs.z - sol_py.z)).item())
    assert max_diff < 1e-11, f"Rust/Python independent shadow parity diff {max_diff}"


def test_independent_shadow_improves_effectivity_on_linear_decay():
    """Verify independent shadow maintains tighter effectivity and lower underestimation than legacy."""
    beta, T, N, tol = 0.75, 2.0, 40, 1e-3
    t_grid = torch.linspace(0.0, T, N + 1, dtype=torch.float64)
    dt = float((t_grid[1] - t_grid[0]).item())
    z0 = torch.tensor([1.0], dtype=torch.float64)
    gen = DyadicSOEGenerator()
    ref_soe = gen.generate(beta=beta, delta_t=dt, T=T, tol=tol, num_modes=128)
    l_ref, w_ref = ref_soe.to_torch(dtype=torch.float64)
    gf = 1.0 / math.gamma(beta)

    def eval_underestimation(mode):
        ctrl = MemoryErrorController(
            beta=beta, delta_t=dt, T=T, tol=tol, K_init=8, K_min=4, K_max=32, estimator_mode=mode
        )
        ctrl.init_shadow(z0.shape)
        m = torch.zeros(z0.shape + (ctrl.current_K,), dtype=torch.float64)
        m_ref = torch.zeros(z0.shape + (128,), dtype=torch.float64)
        z = z0.clone()
        under = 0
        total = 0
        for n in range(N):
            tc, tn = float(t_grid[n].item()), float(t_grid[n + 1].item())
            m, _ = ctrl.step_adaptation(n, tc, m, z)
            est = ctrl.estimate_error(m, z)
            I_c = ctrl.compute_memory_contribution(m)
            I_r = gf * torch.sum(m_ref * w_ref, dim=-1)
            true_e = float(torch.norm(I_c - I_r).item() / (torch.norm(z).item() + 1.0))
            if n >= 3:
                total += 1
                if est < true_e:
                    under += 1

            l_t, w_t = ctrl.current_soe.to_torch(dtype=torch.float64)
            E, p1, p2 = AdaptiveSOEFDESolver._compute_etd_operators(l_t, dt)
            Fc = -z
            m_p = E * m + dt * (p1 * Fc.unsqueeze(-1))
            z_p = z0 + gf * torch.sum(m_p * w_t, dim=-1)
            Fp = -z_p
            m = m_p + dt * (p2 * (Fp - Fc).unsqueeze(-1))
            z = z0 + gf * torch.sum(m * w_t, dim=-1)
            ctrl.update_shadow_step(Fc, Fp, dt)

            Er, p1r, p2r = AdaptiveSOEFDESolver._compute_etd_operators(l_ref, dt)
            m_ref = Er * m_ref + dt * (p1r * Fc.unsqueeze(-1)) + dt * (p2r * (Fp - Fc).unsqueeze(-1))
        return under / total

    under_leg = eval_underestimation("projected")
    under_ind = eval_underestimation("independent")
    assert under_ind < under_leg and under_ind < 0.25, f"ind={under_ind}, leg={under_leg}"


def test_high_beta_ir_clamp_floor_quantification():
    """Verify analytical lambda_0=0 IR remainder removes the beta=0.90 1e-15 clamp floor."""
    beta, dt, T, tol = 0.90, 0.05, 5.0, 1e-3
    gen = DyadicSOEGenerator()
    soe = gen.generate(beta=beta, delta_t=dt, T=T, tol=tol, num_modes=48)
    taus = np.geomspace(dt, T, 200)
    gf = 1.0 / math.gamma(beta)
    exact_k = (taus ** (beta - 1.0)) * gf
    approx_raw = gf * np.sum(soe.weights[:, None] * np.exp(-soe.lambdas[:, None] * taus[None, :]), axis=0)

    gamma_ord = 1.0 - beta
    lam_min = math.exp(math.log(max(1e-15, (gamma_ord * tol) ** (1.0 / gamma_ord) / T)))
    w0 = (lam_min ** gamma_ord) / math.gamma(1.0 + gamma_ord)
    approx_ir = approx_raw + gf * w0

    err_raw = float(np.max(np.abs(approx_raw - exact_k) / exact_k))
    err_ir = float(np.max(np.abs(approx_ir - exact_k) / exact_k))
    assert err_raw > 0.03
    assert err_ir < 2e-4
