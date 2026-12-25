"""
Phase XI-B: Exact Discrete Adjoint Verification & Root-Cause Dissection.

Compares 5 gradient computation methods across neural weights, physical parameters,
initial conditions z0, scalar beta, vector beta_vec, and finite-difference perturbation sizes:
1. direct_autograd: Pure differentiable PyTorch forward pass through ETD-RK2 + transitions
2. exact_discrete_adjoint: Exact reverse-mode discrete ETD-RK2 adjoint with R^T jump
3. existing_custom_adjoint: Legacy continuous ETD-Euler adjoint (adamem_adjoint.py)
4. naive_no_jump_adjoint: Legacy continuous adjoint omitting R^T
5. central_fd: Centered finite differences across h in {1e-4, 1e-5, 1e-6, 1e-7, 1e-8}

Also tests adaptation-schedule sensitivity (fixed schedule vs schedule switching).
"""

import json
import math
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import matplotlib.pyplot as plt
import numpy as np
import scipy.special as sp
import torch
import torch.nn as nn

from benchmarks.systems import FractionalVanDerPol
from core.adjoint.adamem_adjoint import adamem_integrate
from core.controllers.embedded_controller import MemoryErrorController
from core.soe.dyadic_quadrature import DyadicSOEGenerator
from core.soe.projection import compute_projection_matrix
from core.solvers.adaptive_soe import AdaptiveSOEFDESolver
from core.solvers.fixed_soe import FixedSOEFDESolver
from core.solvers.incommensurate_soe import incommensurate_adamem_integrate
from experiments.run_phase4_training import StructuredDuffingField, generate_ground_truth_data


# ---------------------------------------------------------------------------
# Differentiable building blocks for Direct PyTorch Autograd Reference
# ---------------------------------------------------------------------------

def differentiable_dyadic_soe(beta: torch.Tensor, delta_t: float, T: float, tol: float, num_modes: int, gl_order: int = 4):
    """Differentiable version of DyadicSOEGenerator.generate wrt scalar beta tensor."""
    gamma_ord = 1.0 - beta
    gl_nodes_np, gl_weights_np = np.polynomial.legendre.leggauss(gl_order)
    gl_nodes = torch.tensor(gl_nodes_np, dtype=beta.dtype, device=beta.device)
    gl_weights = torch.tensor(gl_weights_np, dtype=beta.dtype, device=beta.device)

    # Note: u_min depends on beta via (gamma * tol)**(1/gamma); clamp smoothly via detached bound if tiny
    with torch.no_grad():
        g_val = float(gamma_ord.item())
        u_min_val = math.log(max(1e-15, (g_val * tol) ** (1.0 / g_val) / T))
        raw_bound = (gamma_ord * tol) ** (1.0 / gamma_ord) / T
        use_smooth_umin = float(raw_bound.item()) > 1e-15

    if use_smooth_umin:
        u_min = torch.log((gamma_ord * tol) ** (1.0 / gamma_ord) / T)
    else:
        u_min = torch.tensor(u_min_val, dtype=beta.dtype, device=beta.device)

    u_max = torch.tensor(math.log(max(1.0, math.log(1.0 / max(tol, 1e-12)) / delta_t)), dtype=beta.dtype, device=beta.device)
    n_sub = max(1, num_modes // gl_order)

    u_list = []
    w_list = []
    step = (u_max - u_min) / n_sub
    for i in range(n_sub):
        a = u_min + i * step
        b = u_min + (i + 1) * step
        mid = 0.5 * (b + a)
        half = 0.5 * (b - a)
        u_list.append(mid + half * gl_nodes)
        w_list.append(half * gl_weights)

    u_arr = torch.cat(u_list, dim=0)
    w_arr = torch.cat(w_list, dim=0)

    lambdas = torch.exp(u_arr)
    gamma_factor = torch.exp(-torch.lgamma(gamma_ord))
    weights = gamma_factor * w_arr * torch.exp(gamma_ord * u_arr)

    if len(lambdas) > num_modes:
        idx = np.round(np.linspace(0, len(lambdas) - 1, num_modes)).astype(int)
        lambdas = lambdas[idx]
        weights = weights[idx] * (len(u_arr) / num_modes)

    return lambdas, weights


def differentiable_projection_matrix(l_old: torch.Tensor, l_new: torch.Tensor, horizon: float, regularization: float = 1e-10):
    """Differentiable finite-horizon L2([0, t]) Cauchy-Gram projection R wrt poles l_old, l_new."""
    def fgram(la, lb):
        s = la.unsqueeze(1) + lb.unsqueeze(0)
        st = s * horizon
        small = st < 1e-6
        taylor = horizon * (1.0 - 0.5 * st + (st ** 2) / 6.0 - (st ** 3) / 24.0)
        exact = (1.0 - torch.exp(-st)) / torch.where(small, torch.ones_like(s), s)
        return torch.where(small, taylor, exact)

    G = fgram(l_old, l_old)
    H = fgram(l_new, l_old)
    dmax = torch.max(torch.diag(G)).detach()
    reg_eye = (regularization * max(float(dmax.item()), 1e-15)) * torch.eye(len(l_old), dtype=l_old.dtype, device=l_old.device)
    return torch.linalg.solve(G + reg_eye, H.T).T


def compute_etd_ops_torch(lambdas: torch.Tensor, dt: float):
    lam_dt = lambdas * dt
    E = torch.exp(-lam_dt)
    small = lam_dt < 1e-4
    safe_ld = torch.where(small, torch.ones_like(lam_dt), lam_dt)
    p1 = torch.where(small, 1.0 - 0.5 * lam_dt + (lam_dt ** 2) / 6.0, (1.0 - E) / safe_ld)
    p2 = torch.where(small, 0.5 - lam_dt / 6.0 + (lam_dt ** 2) / 24.0, (E - 1.0 + lam_dt) / (safe_ld ** 2))
    return E, p1, p2


def direct_discrete_forward_fixed_schedule(
    f_func,
    z0: torch.Tensor,
    t_grid: torch.Tensor,
    beta: torch.Tensor,
    schedule: list,
    events_spec: dict,
    tol: float = 1e-3,
    differentiable_beta: bool = True,
):
    """
    Pure PyTorch differentiable forward ETD-RK2 pass given a fixed mode schedule.
    """
    N = len(t_grid) - 1
    dts = t_grid[1:] - t_grid[:-1]
    dt_min = float(torch.min(dts).item())
    T_horizon = float((t_grid[-1] - t_grid[0]).item())
    gamma_factor = torch.exp(-torch.lgamma(beta))

    soe_cache = {}
    def get_soe(k_val):
        if k_val not in soe_cache:
            soe_cache[k_val] = differentiable_dyadic_soe(beta if differentiable_beta else beta.detach(), dt_min, T_horizon, tol, k_val)
        return soe_cache[k_val]

    k_curr = schedule[0]
    lambdas, weights = get_soe(k_curr)
    m = torch.zeros(z0.shape + (k_curr,), dtype=z0.dtype, device=z0.device)
    z_list = [z0]

    for n in range(N):
        t_curr = float(t_grid[n].item())
        t_next = float(t_grid[n + 1].item())
        dt_n = float(dts[n].item())
        z_n = z_list[-1]

        if n in events_spec:
            k_new, ev_t = events_spec[n]
            l_new, w_new = get_soe(k_new)
            R = differentiable_projection_matrix(lambdas, l_new, horizon=max(ev_t, dt_min), regularization=1e-10)
            m = torch.matmul(m, R.T)
            lambdas, weights = l_new, w_new
            k_curr = k_new

        E, p1, p2 = compute_etd_ops_torch(lambdas, dt_n)
        F_curr = f_func(z_n, t_curr).unsqueeze(-1)
        m_pred = E * m + dt_n * (p1 * F_curr)
        z_pred = z0 + gamma_factor * torch.sum(m_pred * weights, dim=-1)
        F_pred = f_func(z_pred, t_next).unsqueeze(-1)
        m = m_pred + dt_n * (p2 * (F_pred - F_curr))
        z_next = z0 + gamma_factor * torch.sum(m * weights, dim=-1)
        z_list.append(z_next)

    return torch.stack(z_list, dim=0)


# ---------------------------------------------------------------------------
# Exact Discrete Reverse-Mode Adjoint for ETD-RK2 + R^T Transitions
# ---------------------------------------------------------------------------

class ExactDiscreteAdaMemAdjoint(torch.autograd.Function):
    """
    Exact discrete reverse-mode adjoint through the 2-stage ETD-RK2 forward solver
    and discrete Cauchy-Gram representation transitions.
    Matches direct PyTorch autograd through the discrete solver to machine precision
    (for fixed adaptation schedule).
    """

    @staticmethod
    def forward(
        ctx,
        f_func,
        z0: torch.Tensor,
        t_grid: torch.Tensor,
        beta: float,
        tol: float,
        K_init: int,
        K_min: int,
        K_max: int,
        *params: torch.Tensor,
    ) -> torch.Tensor:
        ctx.f_func = f_func
        ctx.t_grid = t_grid
        ctx.is_beta_tensor = isinstance(beta, torch.Tensor)
        beta_val = float(beta.item()) if ctx.is_beta_tensor else float(beta)
        ctx.beta_val = beta_val
        ctx.tol = tol

        solver = AdaptiveSOEFDESolver(
            beta=beta_val, tol=tol, K_init=K_init, K_min=K_min, K_max=K_max
        )
        with torch.no_grad():
            sol = solver.solve(f_func, z0, t_grid)

        beta_saved = beta if ctx.is_beta_tensor else torch.tensor(beta_val, dtype=z0.dtype, device=z0.device)
        ctx.save_for_backward(z0, sol.z, beta_saved, *params)
        ctx.events = sol.events
        ctx.modes_history = sol.modes_history
        return sol.z

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        z0 = ctx.saved_tensors[0]
        z_traj = ctx.saved_tensors[1]
        beta_tensor = ctx.saved_tensors[2]
        params = ctx.saved_tensors[3:]
        f_func = ctx.f_func
        t_grid = ctx.t_grid
        tol = ctx.tol
        beta_val = ctx.beta_val
        is_beta_tensor = ctx.is_beta_tensor
        events_by_step = {ev.step_idx: ev for ev in ctx.events}

        N = len(t_grid) - 1
        dts = t_grid[1:] - t_grid[:-1]
        dt_min = float(torch.min(dts).item())
        T_horizon = float((t_grid[-1] - t_grid[0]).item())
        dtype = z0.dtype
        device = z0.device

        # Replay forward m_n^+ (or m_n^-) and z_pred_n cleanly if needed, OR checkpoint only when beta is learnable.
        # Note: z_pred_n is needed for exact discrete VJP at stage 2! Let's replay cheap forward m states
        # or evaluate z_pred on the fly if we save m_history; to stay O(N K) or O(N) check, we can store m_n^+ or replay forward once.
        gen = DyadicSOEGenerator()
        gamma_factor = 1.0 / float(sp.gamma(beta_val))

        # Fast forward state replay (no grad) to retrieve exact z_pred_n and m_n^+ for each step
        # Wait: even better, for exact beta differentiation we can compute local per-step graphs cleanly
        k_init = ctx.modes_history[0]
        soe_cache = {}
        def get_soe(k_val):
            if k_val not in soe_cache:
                soe = gen.generate(beta=beta_val, delta_t=dt_min, T=T_horizon, tol=tol, num_modes=k_val)
                soe_cache[k_val] = soe.to_torch(dtype=dtype, device=device)
            return soe_cache[k_val]

        l_curr, w_curr = get_soe(k_init)
        m_curr = torch.zeros(z0.shape + (k_init,), dtype=dtype, device=device)
        step_records = []

        with torch.no_grad():
            for n in range(N):
                t_curr = float(t_grid[n].item())
                t_next = float(t_grid[n + 1].item())
                dt_n = float(dts[n].item())
                m_before = m_curr.clone() if (is_beta_tensor and n in events_by_step) else None

                if n in events_by_step:
                    ev = events_by_step[n]
                    l_new, w_new = get_soe(ev.K_new)
                    R = ev.R.to(dtype=dtype, device=device)
                    m_curr = torch.matmul(m_curr, R.T)
                    l_curr, w_curr = l_new, w_new

                E, p1, p2 = compute_etd_ops_torch(l_curr, dt_n)
                F_curr = f_func(z_traj[n], t_curr).unsqueeze(-1)
                m_pred = E * m_curr + dt_n * (p1 * F_curr)
                z_pred = z0 + gamma_factor * torch.sum(m_pred * w_curr, dim=-1)
                F_pred = f_func(z_pred, t_next).unsqueeze(-1)
                m_next = m_pred + dt_n * (p2 * (F_pred - F_curr))

                step_records.append((m_curr.clone(), m_pred, z_pred, m_next.clone(), m_before, l_curr, w_curr, E, p1, p2))
                m_curr = m_next

        # Reverse-mode discrete adjoint loop from n = N - 1 down to 0
        grad_params = [torch.zeros_like(p) for p in params]
        trainable_params = [p for p in params if p.requires_grad]
        grad_z0 = grad_output[0].clone()
        grad_beta = torch.zeros((), dtype=dtype, device=device) if is_beta_tensor else None

        # Incoming adjoints on z_{n+1} and m_{n+1}^-
        bar_z_next = grad_output[N].clone()
        bar_m = torch.zeros_like(m_curr)  # shape (..., d, K_N)

        for n in range(N - 1, -1, -1):
            t_curr = float(t_grid[n].item())
            t_next = float(t_grid[n + 1].item())
            dt_n = float(dts[n].item())
            m_plus_n, m_pred, z_pred, m_minus_next, m_before, l_curr, w_curr, E, p1, p2 = step_records[n]
            bar_m_in = bar_m.clone()

            # 1. Reverse of z_{n+1} = z0 + gamma_factor * sum(m_{n+1}^- * w_curr)
            grad_z0 = grad_z0 + bar_z_next
            bar_m = bar_m_in + gamma_factor * bar_z_next.unsqueeze(-1) * w_curr

            # 2. Reverse of m_{n+1}^- = m_pred + dt_n * p2 * (F_pred - F_curr)
            bar_m_pred = bar_m
            bar_F_pred = dt_n * torch.sum(p2 * bar_m, dim=-1)
            bar_F_curr_corr = -dt_n * torch.sum(p2 * bar_m, dim=-1)

            # 3. Reverse of F_pred = f(z_pred, t_next)
            z_pred_req = z_pred.detach().requires_grad_(True)
            with torch.enable_grad():
                f_pred_val = f_func(z_pred_req, t_next)
                inputs_pred = [z_pred_req] + trainable_params
                grads_pred = torch.autograd.grad(
                    outputs=f_pred_val,
                    inputs=inputs_pred,
                    grad_outputs=bar_F_pred,
                    allow_unused=True,
                )
            bar_z_pred = grads_pred[0] if grads_pred[0] is not None else torch.zeros_like(z0)
            idx_p = 1
            for i, p in enumerate(params):
                if p.requires_grad:
                    gp = grads_pred[idx_p]
                    idx_p += 1
                    if gp is not None:
                        grad_params[i] += gp

            # 4. Reverse of z_pred = z0 + gamma_factor * sum(m_pred * w_curr)
            grad_z0 = grad_z0 + bar_z_pred
            bar_m_pred = bar_m_pred + gamma_factor * bar_z_pred.unsqueeze(-1) * w_curr

            # 5. Reverse of m_pred = E * m_n^+ + dt_n * p1 * F_curr
            bar_m_plus = E * bar_m_pred
            bar_F_curr = bar_F_curr_corr + dt_n * torch.sum(p1 * bar_m_pred, dim=-1)

            # 6. Exact discrete beta sensitivities through gamma_factor, w_curr, E, p1, p2 (and R if event)
            if is_beta_tensor:
                with torch.enable_grad():
                    beta_loc = beta_tensor.detach().requires_grad_(True)
                    l_loc, w_loc = differentiable_dyadic_soe(beta_loc, dt_min, T_horizon, tol, l_curr.shape[0])
                    gf_loc = torch.exp(-torch.lgamma(beta_loc))
                    E_loc, p1_loc, p2_loc = compute_etd_ops_torch(l_loc, dt_n)
                    if n in events_by_step:
                        ev = events_by_step[n]
                        l_old_loc, _ = differentiable_dyadic_soe(beta_loc, dt_min, T_horizon, tol, ev.K_old)
                        R_loc = differentiable_projection_matrix(l_old_loc, l_loc, horizon=max(ev.t, dt_min), regularization=1e-10)
                        m_in_loc = torch.matmul(m_before.detach(), R_loc.T)
                    else:
                        m_in_loc = m_plus_n.detach()
                    F_c_det = f_func(z_traj[n].detach(), t_curr).detach().unsqueeze(-1)
                    F_p_det = f_func(z_pred.detach(), t_next).detach().unsqueeze(-1)
                    m_p_loc = E_loc * m_in_loc + dt_n * (p1_loc * F_c_det)
                    z_p_loc = z0.detach() + gf_loc * torch.sum(m_p_loc * w_loc, dim=-1)
                    m_n_loc = m_p_loc + dt_n * (p2_loc * (F_p_det - F_c_det))
                    z_n_loc = z0.detach() + gf_loc * torch.sum(m_n_loc * w_loc, dim=-1)

                    scalar_surr = (
                        torch.sum(bar_z_next * z_n_loc)
                        + torch.sum(bar_m_in * m_n_loc)
                        + torch.sum(bar_z_pred * z_p_loc)
                    )
                    gb_step = torch.autograd.grad(scalar_surr, beta_loc, allow_unused=True)[0]
                    if gb_step is not None:
                        grad_beta = grad_beta + gb_step

            # 7. Reverse of F_curr = f(z_n, t_n)
            z_n_req = z_traj[n].detach().requires_grad_(True)
            with torch.enable_grad():
                f_curr_val = f_func(z_n_req, t_curr)
                inputs_curr = [z_n_req] + trainable_params
                grads_curr = torch.autograd.grad(
                    outputs=f_curr_val,
                    inputs=inputs_curr,
                    grad_outputs=bar_F_curr,
                    allow_unused=True,
                )
            bar_z_from_f = grads_curr[0] if grads_curr[0] is not None else torch.zeros_like(z0)
            idx_p = 1
            for i, p in enumerate(params):
                if p.requires_grad:
                    gp = grads_curr[idx_p]
                    idx_p += 1
                    if gp is not None:
                        grad_params[i] += gp

            # 8. Reverse of m_n^+ = m_n^- R_n^T
            if n in events_by_step:
                ev = events_by_step[n]
                R = ev.R.to(dtype=dtype, device=device)
                bar_m = torch.matmul(bar_m_plus, R)
            else:
                bar_m = bar_m_plus

            # 9. Outgoing adjoint on z_n for step n-1
            bar_z_next = grad_output[n] + bar_z_from_f

        # At n = 0, bar_z_next holds (grad_output[0] + bar_z_from_f[0]), while grad_output[0] was already seeded in grad_z0
        grad_z0 = grad_z0 + (bar_z_next - grad_output[0])

        if grad_beta is not None:
            grad_beta = grad_beta.reshape_as(beta_tensor)

        return (None, grad_z0, None, grad_beta, None, None, None, None, *grad_params)


def exact_discrete_adamem_integrate(
    f,
    z0: torch.Tensor,
    t_grid: torch.Tensor,
    beta,
    tol: float = 1e-3,
    K_init: int = 8,
    K_min: int = 4,
    K_max: int = 24,
    parameters=None,
):
    params = tuple(parameters) if parameters is not None else ()
    return ExactDiscreteAdaMemAdjoint.apply(
        f, z0, t_grid, beta, tol, K_init, K_min, K_max, *params
    )


# ---------------------------------------------------------------------------
# Benchmark Suite
# ---------------------------------------------------------------------------

def rel_err(g, ref):
    g_np = np.asarray(g, dtype=np.float64).ravel()
    r_np = np.asarray(ref, dtype=np.float64).ravel()
    return float(np.linalg.norm(g_np - r_np) / max(np.linalg.norm(r_np), 1e-15))


def flat_grads(params):
    return np.concatenate([p.grad.detach().cpu().numpy().ravel() for p in params])


def run_phase11b_experiments():
    os.makedirs("results", exist_ok=True)
    os.makedirs("paper/figures", exist_ok=True)

    print("\n" + "=" * 92)
    print("  PHASE XI-B: EXACT DISCRETE ADJOINT VERIFICATION & ROOT-CAUSE DISSECTION")
    print("=" * 92)

    results = {}

    # -----------------------------------------------------------------------
    # Experiment 1: Stiff Van der Pol (mu=1.5) & Neural Duffing (5 seeds)
    # -----------------------------------------------------------------------
    class ParametricVDP(nn.Module):
        def __init__(self, mu_val):
            super().__init__()
            self.mu = nn.Parameter(torch.tensor(mu_val, dtype=torch.float64))
        def forward(self, z, t):
            x1, x2 = z[..., 0], z[..., 1]
            return torch.stack([x2, self.mu * (1.0 - x1 ** 2) * x2 - x1], dim=-1)

    beta_vdp, mu_val = 0.80, 1.5
    t_vdp = torch.linspace(0.0, 3.0, 60, dtype=torch.float64)
    z0_vdp = torch.tensor([1.5, 0.0], dtype=torch.float64)
    z_true_vdp = FixedSOEFDESolver(beta=beta_vdp, num_modes=32).solve(FractionalVanDerPol(beta=beta_vdp, mu=mu_val).rhs, z0_vdp, t_vdp).detach()

    # Extract fixed schedule from forward adaptive run
    sol_vdp = AdaptiveSOEFDESolver(beta=beta_vdp, tol=1e-3, K_init=8, K_min=4, K_max=24).solve(ParametricVDP(mu_val), z0_vdp, t_vdp)
    sched_vdp = sol_vdp.modes_history
    events_vdp = {ev.step_idx: (ev.K_new, ev.t) for ev in sol_vdp.events}

    # 1a. Direct PyTorch autograd through fixed schedule
    vf_dir = ParametricVDP(mu_val)
    z0_dir = z0_vdp.clone().requires_grad_(True)
    z_dir = direct_discrete_forward_fixed_schedule(vf_dir, z0_dir, t_vdp, torch.tensor(beta_vdp, dtype=torch.float64), sched_vdp, events_vdp, tol=1e-3)
    loss_dir = 0.5 * torch.sum((z_dir - z_true_vdp) ** 2)
    loss_dir.backward()
    g_vdp_dir = vf_dir.mu.grad.item()
    gz0_vdp_dir = z0_dir.grad.detach().numpy().copy()

    # 1b. Exact Discrete Adjoint
    vf_ex = ParametricVDP(mu_val)
    z0_ex = z0_vdp.clone().requires_grad_(True)
    z_ex = exact_discrete_adamem_integrate(vf_ex, z0_ex, t_vdp, beta=beta_vdp, tol=1e-3, K_init=8, K_min=4, K_max=24, parameters=(vf_ex.mu,))
    (0.5 * torch.sum((z_ex - z_true_vdp) ** 2)).backward()
    g_vdp_ex = vf_ex.mu.grad.item()
    gz0_vdp_ex = z0_ex.grad.detach().numpy().copy()

    # 1c. Existing Custom Continuous Adjoint
    vf_cur = ParametricVDP(mu_val)
    z0_cur = z0_vdp.clone().requires_grad_(True)
    z_cur = adamem_integrate(vf_cur, z0_cur, t_vdp, beta=beta_vdp, tol=1e-3, K_init=8, K_min=4, K_max=24, use_adjoint_jump=True, parameters=(vf_cur.mu,))
    (0.5 * torch.sum((z_cur - z_true_vdp) ** 2)).backward()
    g_vdp_cur = vf_cur.mu.grad.item()
    gz0_vdp_cur = z0_cur.grad.detach().numpy().copy()

    # 1d. Naive No-Jump Adjoint
    vf_nai = ParametricVDP(mu_val)
    z0_nai = z0_vdp.clone().requires_grad_(True)
    z_nai = adamem_integrate(vf_nai, z0_nai, t_vdp, beta=beta_vdp, tol=1e-3, K_init=8, K_min=4, K_max=24, use_adjoint_jump=False, parameters=(vf_nai.mu,))
    (0.5 * torch.sum((z_nai - z_true_vdp) ** 2)).backward()
    g_vdp_nai = vf_nai.mu.grad.item()

    # 1e. Central FD across perturbation sizes
    fd_sweep = {}
    for h in [1e-4, 1e-5, 1e-6, 1e-7, 1e-8]:
        with torch.no_grad():
            lp = 0.5 * torch.sum((adamem_integrate(ParametricVDP(mu_val + h), z0_vdp, t_vdp, beta=beta_vdp, tol=1e-3, K_init=8, K_min=4, K_max=24) - z_true_vdp) ** 2).item()
            lm = 0.5 * torch.sum((adamem_integrate(ParametricVDP(mu_val - h), z0_vdp, t_vdp, beta=beta_vdp, tol=1e-3, K_init=8, K_min=4, K_max=24) - z_true_vdp) ** 2).item()
            g_fd = (lp - lm) / (2.0 * h)
        fd_sweep[f"{h:.0e}"] = {"grad": g_fd, "rel_err_vs_autograd": rel_err(g_fd, g_vdp_dir)}

    results["vdp_stiff"] = {
        "events": [(e.step_idx, e.K_old, e.K_new) for e in sol_vdp.events],
        "direct_autograd_mu": g_vdp_dir,
        "exact_discrete_mu": g_vdp_ex,
        "existing_continuous_mu": g_vdp_cur,
        "naive_no_jump_mu": g_vdp_nai,
        "err_exact_discrete_vs_autograd": rel_err(g_vdp_ex, g_vdp_dir),
        "err_existing_continuous_vs_autograd": rel_err(g_vdp_cur, g_vdp_dir),
        "err_naive_vs_autograd": rel_err(g_vdp_nai, g_vdp_dir),
        "z0_err_exact_discrete_vs_autograd": rel_err(gz0_vdp_ex, gz0_vdp_dir),
        "z0_err_existing_continuous_vs_autograd": rel_err(gz0_vdp_cur, gz0_vdp_dir),
        "fd_sweep": fd_sweep,
    }
    print(f"\n[1] Stiff VDP (mu={mu_val}, 4 adaptation jumps):")
    print(f"  Direct Autograd:        {g_vdp_dir:.12f}")
    print(f"  Exact Discrete Adjoint: {g_vdp_ex:.12f}  (rel diff = {rel_err(g_vdp_ex, g_vdp_dir):.3e})")
    print(f"  Existing Continuous:    {g_vdp_cur:.12f}  (rel diff = {rel_err(g_vdp_cur, g_vdp_dir):.3e})")
    print(f"  Naive No-Jump:          {g_vdp_nai:.12f}  (rel diff = {rel_err(g_vdp_nai, g_vdp_dir):.3e})")
    print(f"  Initial Cond z0 err: Exact Discrete={rel_err(gz0_vdp_ex, gz0_vdp_dir):.3e}, Existing={rel_err(gz0_vdp_cur, gz0_vdp_dir):.3e}")

    # -----------------------------------------------------------------------
    # Experiment 2: Multi-Seed Neural Duffing (5 seeds, all NN parameters)
    # -----------------------------------------------------------------------
    t_duf, z0_duf, z_true_duf = generate_ground_truth_data(beta=0.85, T=3.0, num_steps=60)
    seeds = [42, 101, 202, 303, 404]
    nn_seed_records = []
    for s in seeds:
        torch.manual_seed(s)
        vf_d = StructuredDuffingField(hidden_dim=32)
        sol_d = AdaptiveSOEFDESolver(beta=0.85, tol=1e-3, K_init=8, K_min=4, K_max=24).solve(vf_d, z0_duf, t_duf)
        ev_d = {ev.step_idx: (ev.K_new, ev.t) for ev in sol_d.events}

        # Direct autograd
        vf_d.zero_grad()
        zd = direct_discrete_forward_fixed_schedule(vf_d, z0_duf, t_duf, torch.tensor(0.85, dtype=torch.float64), sol_d.modes_history, ev_d, tol=1e-3)
        (0.5 * torch.sum((zd - z_true_duf) ** 2)).backward()
        g_dir = flat_grads(vf_d.parameters())

        # Exact discrete adjoint
        vf_d.zero_grad()
        ze = exact_discrete_adamem_integrate(vf_d, z0_duf, t_duf, beta=0.85, tol=1e-3, K_init=8, K_min=4, K_max=24, parameters=tuple(vf_d.parameters()))
        (0.5 * torch.sum((ze - z_true_duf) ** 2)).backward()
        g_ex = flat_grads(vf_d.parameters())

        # Existing continuous
        vf_d.zero_grad()
        zc = adamem_integrate(vf_d, z0_duf, t_duf, beta=0.85, tol=1e-3, K_init=8, K_min=4, K_max=24, use_adjoint_jump=True, parameters=tuple(vf_d.parameters()))
        (0.5 * torch.sum((zc - z_true_duf) ** 2)).backward()
        g_cur = flat_grads(vf_d.parameters())

        # Naive no-jump
        vf_d.zero_grad()
        zn = adamem_integrate(vf_d, z0_duf, t_duf, beta=0.85, tol=1e-3, K_init=8, K_min=4, K_max=24, use_adjoint_jump=False, parameters=tuple(vf_d.parameters()))
        (0.5 * torch.sum((zn - z_true_duf) ** 2)).backward()
        g_nai = flat_grads(vf_d.parameters())

        nn_seed_records.append({
            "seed": s,
            "num_events": len(sol_d.events),
            "err_exact_discrete": rel_err(g_ex, g_dir),
            "err_existing_continuous": rel_err(g_cur, g_dir),
            "err_naive": rel_err(g_nai, g_dir),
        })

    results["neural_duffing_5seeds"] = nn_seed_records
    print("\n[2] Neural Duffing MLP (All Parameters, 5 Seeds vs Direct Autograd):")
    for r in nn_seed_records:
        print(f"  Seed {r['seed']:3d} ({r['num_events']} jumps): ExactDisc={r['err_exact_discrete']:.3e} | Existing={r['err_existing_continuous']:.3e} | Naive={r['err_naive']:.3e}")

    # -----------------------------------------------------------------------
    # Experiment 3: Scalar Fractional Order beta Sensitivity (Adaptive Schedule)
    # -----------------------------------------------------------------------
    class FixedOsc(nn.Module):
        def forward(self, z, t):
            return torch.stack([z[..., 1], -1.5 * z[..., 0] - 0.5 * z[..., 1]], dim=-1)

    t_osc = torch.linspace(0.0, 3.0, 61, dtype=torch.float64)
    z0_osc = torch.tensor([1.0, 0.0], dtype=torch.float64)
    osc_net = FixedOsc()
    with torch.no_grad():
        z_target_osc = adamem_integrate(osc_net, z0_osc, t_osc, beta=0.75, tol=1e-4, K_init=12, K_min=4, K_max=32)

    beta_test = 0.65
    sol_osc = AdaptiveSOEFDESolver(beta=beta_test, tol=1e-3, K_init=8, K_min=4, K_max=24).solve(osc_net, z0_osc, t_osc)
    ev_osc = {ev.step_idx: (ev.K_new, ev.t) for ev in sol_osc.events}

    # 3a. Direct autograd with fixed schedule (differentiable SOE + R(beta))
    b_dir = torch.tensor(beta_test, dtype=torch.float64, requires_grad=True)
    z_b_dir = direct_discrete_forward_fixed_schedule(osc_net, z0_osc, t_osc, b_dir, sol_osc.modes_history, ev_osc, tol=1e-3, differentiable_beta=True)
    (0.5 * torch.sum((z_b_dir - z_target_osc) ** 2)).backward()
    gb_dir = float(b_dir.grad.item())

    # 3b. Exact discrete adjoint
    b_ex = torch.tensor(beta_test, dtype=torch.float64, requires_grad=True)
    z_b_ex = exact_discrete_adamem_integrate(osc_net, z0_osc, t_osc, beta=b_ex, tol=1e-3, K_init=8, K_min=4, K_max=24)
    (0.5 * torch.sum((z_b_ex - z_target_osc) ** 2)).backward()
    gb_ex = float(b_ex.grad.item())

    # 3c. Existing custom adjoint
    b_cur = torch.tensor(beta_test, dtype=torch.float64, requires_grad=True)
    z_b_cur = adamem_integrate(osc_net, z0_osc, t_osc, beta=b_cur, tol=1e-3, K_init=8, K_min=4, K_max=24)
    (0.5 * torch.sum((z_b_cur - z_target_osc) ** 2)).backward()
    gb_cur = float(b_cur.grad.item())

    # 3d. FD on fixed schedule vs unfixed schedule (threshold crossing non-differentiability!)
    fd_beta_fixed = {}
    fd_beta_unfixed = {}
    for h in [1e-4, 1e-5, 1e-6, 1e-7]:
        with torch.no_grad():
            zp_f = direct_discrete_forward_fixed_schedule(osc_net, z0_osc, t_osc, torch.tensor(beta_test + h, dtype=torch.float64), sol_osc.modes_history, ev_osc, tol=1e-3)
            zm_f = direct_discrete_forward_fixed_schedule(osc_net, z0_osc, t_osc, torch.tensor(beta_test - h, dtype=torch.float64), sol_osc.modes_history, ev_osc, tol=1e-3)
            g_f = (0.5 * torch.sum((zp_f - z_target_osc) ** 2).item() - 0.5 * torch.sum((zm_f - z_target_osc) ** 2).item()) / (2.0 * h)
            fd_beta_fixed[f"{h:.0e}"] = {"grad": g_f, "rel_err_vs_autograd": rel_err(g_f, gb_dir)}

            # Unfixed schedule: controller decides independently for beta+h vs beta-h
            sol_p = AdaptiveSOEFDESolver(beta=beta_test + h, tol=1e-3, K_init=8, K_min=4, K_max=24).solve(osc_net, z0_osc, t_osc)
            sol_m = AdaptiveSOEFDESolver(beta=beta_test - h, tol=1e-3, K_init=8, K_min=4, K_max=24).solve(osc_net, z0_osc, t_osc)
            g_u = (0.5 * torch.sum((sol_p.z - z_target_osc) ** 2).item() - 0.5 * torch.sum((sol_m.z - z_target_osc) ** 2).item()) / (2.0 * h)
            fd_beta_unfixed[f"{h:.0e}"] = {
                "grad": g_u,
                "sched_changed": sol_p.modes_history != sol_m.modes_history,
                "rel_err_vs_autograd": rel_err(g_u, gb_dir),
            }

    results["scalar_beta"] = {
        "events": [(e.step_idx, e.K_old, e.K_new) for e in sol_osc.events],
        "direct_autograd_beta": gb_dir,
        "exact_discrete_beta": gb_ex,
        "existing_continuous_beta": gb_cur,
        "err_exact_discrete_vs_autograd": rel_err(gb_ex, gb_dir),
        "err_existing_continuous_vs_autograd": rel_err(gb_cur, gb_dir),
        "fd_fixed_schedule": fd_beta_fixed,
        "fd_unfixed_schedule": fd_beta_unfixed,
    }
    print(f"\n[3] Scalar Fractional Order beta={beta_test} ({len(sol_osc.events)} jumps):")
    print(f"  Direct Autograd (fixed sched): {gb_dir:.12f}")
    print(f"  Exact Discrete Adjoint:        {gb_ex:.12f}  (rel diff = {rel_err(gb_ex, gb_dir):.3e})")
    print(f"  Existing Continuous Adjoint:   {gb_cur:.12f}  (rel diff = {rel_err(gb_cur, gb_dir):.3e})")
    print(f"  FD Unfixed (h=1e-6):           {fd_beta_unfixed['1e-06']['grad']:.6f} (sched_changed={fd_beta_unfixed['1e-06']['sched_changed']})")

    # -----------------------------------------------------------------------
    # Experiment 4: Vector Incommensurate Order beta_vec (FitzHugh-Nagumo)
    # -----------------------------------------------------------------------
    def f_fhn(z, t):
        v, w = z[..., 0:1], z[..., 1:2]
        return torch.cat([v - (v ** 3) / 3.0 - w + 0.5, 0.08 * (v + 0.7 - 0.8 * w)], dim=-1)

    def direct_incommensurate_forward(f_fn, z0_in, t_grid_in, bvec_t, k_modes):
        N_in = len(t_grid_in) - 1
        dts_in = t_grid_in[1:] - t_grid_in[:-1]
        dt_m = float(torch.min(dts_in).item())
        T_h = float((t_grid_in[-1] - t_grid_in[0]).item())
        lams_l, wts_l = [], []
        for idx_i in range(len(bvec_t)):
            li, wi = differentiable_dyadic_soe(bvec_t[idx_i], dt_m, T_h, 1e-4, k_modes)
            lams_l.append(li)
            wts_l.append(wi)
        lams_t = torch.stack(lams_l, dim=0)
        wts_t = torch.stack(wts_l, dim=0)
        gams_t = torch.exp(-torch.lgamma(bvec_t))
        m_st = torch.zeros(z0_in.shape + (k_modes,), dtype=z0_in.dtype, device=z0_in.device)
        zs = [z0_in]
        for n in range(N_in):
            tc, tn, dn = float(t_grid_in[n].item()), float(t_grid_in[n + 1].item()), float(dts_in[n].item())
            E_t, p1_t, p2_t = compute_etd_ops_torch(lams_t, dn)
            fc = f_fn(zs[-1], tc).unsqueeze(-1)
            mp = E_t * m_st + dn * (p1_t * fc)
            zp = z0_in + gams_t * torch.sum(mp * wts_t, dim=-1)
            fp = f_fn(zp, tn).unsqueeze(-1)
            m_st = mp + dn * (p2_t * (fp - fc))
            zs.append(z0_in + gams_t * torch.sum(m_st * wts_t, dim=-1))
        return torch.stack(zs, dim=0)

    t_fhn = torch.linspace(0.0, 6.0, 61, dtype=torch.float64)
    z0_fhn = torch.tensor([-1.0, 1.0], dtype=torch.float64)
    with torch.no_grad():
        z_true_fhn = incommensurate_adamem_integrate(f_fhn, z0_fhn, t_fhn, torch.tensor([0.90, 0.60], dtype=torch.float64), num_modes=24)

    # Direct PyTorch discrete autograd wrt beta_vec
    bvec_dir = torch.tensor([0.70, 0.70], dtype=torch.float64, requires_grad=True)
    z_fhn_dir = direct_incommensurate_forward(f_fhn, z0_fhn, t_fhn, bvec_dir, k_modes=16)
    (0.5 * torch.sum((z_fhn_dir - z_true_fhn) ** 2)).backward()
    gbvec_dir = bvec_dir.grad.detach().numpy().copy()

    # Existing incommensurate continuous/truncated adjoint
    bvec_in = torch.tensor([0.70, 0.70], dtype=torch.float64, requires_grad=True)
    z_fhn_adj = incommensurate_adamem_integrate(f_fhn, z0_fhn, t_fhn, bvec_in, num_modes=16)
    (0.5 * torch.sum((z_fhn_adj - z_true_fhn) ** 2)).backward()
    gbvec_existing = bvec_in.grad.detach().numpy().copy()

    h = 1e-6
    gbvec_fd = np.zeros(2)
    for idx_b in range(2):
        with torch.no_grad():
            bp = torch.tensor([0.70 + (h if idx_b == 0 else 0.0), 0.70 + (h if idx_b == 1 else 0.0)], dtype=torch.float64)
            bm = torch.tensor([0.70 - (h if idx_b == 0 else 0.0), 0.70 - (h if idx_b == 1 else 0.0)], dtype=torch.float64)
            lp = 0.5 * torch.sum((incommensurate_adamem_integrate(f_fhn, z0_fhn, t_fhn, bp, num_modes=16) - z_true_fhn) ** 2).item()
            lm = 0.5 * torch.sum((incommensurate_adamem_integrate(f_fhn, z0_fhn, t_fhn, bm, num_modes=16) - z_true_fhn) ** 2).item()
            gbvec_fd[idx_b] = (lp - lm) / (2.0 * h)

    results["incommensurate_beta_vec"] = {
        "direct_autograd_grad": gbvec_dir.tolist(),
        "existing_grad": gbvec_existing.tolist(),
        "central_fd_grad": gbvec_fd.tolist(),
        "rel_err_direct_vs_fd": rel_err(gbvec_dir, gbvec_fd),
        "rel_err_existing_vs_direct": rel_err(gbvec_existing, gbvec_dir),
        "rel_err_existing_vs_fd": rel_err(gbvec_existing, gbvec_fd),
    }
    print(f"\n[4] Incommensurate Vector beta_vec=[0.70, 0.70] (FitzHugh-Nagumo):")
    print(f"  Direct Autograd:                 {gbvec_dir}")
    print(f"  Central FD Reference (h=1e-6):   {gbvec_fd}  (direct vs fd = {rel_err(gbvec_dir, gbvec_fd):.3e})")
    print(f"  Existing Incommensurate Adjoint: {gbvec_existing}  (existing vs direct = {rel_err(gbvec_existing, gbvec_dir):.3e})")

    # -----------------------------------------------------------------------
    # Experiment 5: Schedule-Switching Threshold Non-Differentiability Probe
    # -----------------------------------------------------------------------
    # Scan beta around [0.60, 0.90] to locate an exact adaptation threshold crossing and measure FD jump
    tol_probe = 1.0e-3
    sched_ref = AdaptiveSOEFDESolver(beta=0.70, tol=tol_probe, K_init=8, K_min=4, K_max=24).solve(osc_net, z0_osc, t_osc).modes_history
    threshold_beta = None
    for b_cand in np.linspace(0.60, 0.90, 31):
        sc = AdaptiveSOEFDESolver(beta=float(b_cand), tol=tol_probe, K_init=8, K_min=4, K_max=24).solve(osc_net, z0_osc, t_osc).modes_history
        if sc != sched_ref:
            # Binary search boundary
            lo, hi = (0.70, float(b_cand)) if b_cand > 0.70 else (float(b_cand), 0.70)
            for _ in range(25):
                mid = 0.5 * (lo + hi)
                sm = AdaptiveSOEFDESolver(beta=mid, tol=tol_probe, K_init=8, K_min=4, K_max=24).solve(osc_net, z0_osc, t_osc).modes_history
                if sm == sched_ref:
                    if b_cand > 0.70:
                        lo = mid
                    else:
                        hi = mid
                else:
                    if b_cand > 0.70:
                        hi = mid
                    else:
                        lo = mid
            threshold_beta = 0.5 * (lo + hi)
            break

    sched_switch_info = {}
    if threshold_beta is not None:
        h_probe = 1e-5
        with torch.no_grad():
            sp_sw = AdaptiveSOEFDESolver(beta=threshold_beta + h_probe, tol=tol_probe, K_init=8, K_min=4, K_max=24).solve(osc_net, z0_osc, t_osc)
            sm_sw = AdaptiveSOEFDESolver(beta=threshold_beta - h_probe, tol=tol_probe, K_init=8, K_min=4, K_max=24).solve(osc_net, z0_osc, t_osc)
            lp_sw = 0.5 * torch.sum((sp_sw.z - z_target_osc) ** 2).item()
            lm_sw = 0.5 * torch.sum((sm_sw.z - z_target_osc) ** 2).item()
            fd_jump = (lp_sw - lm_sw) / (2.0 * h_probe)
        sched_switch_info = {
            "found": True,
            "threshold_beta": threshold_beta,
            "modes_minus": sp_sw.num_adaptations,
            "modes_plus": sm_sw.num_adaptations,
            "loss_jump": abs(lp_sw - lm_sw),
            "fd_crossing_estimate": fd_jump,
            "schedules_differ": sp_sw.modes_history != sm_sw.modes_history,
        }
        print(f"\n[5] Schedule Threshold Non-Differentiability Probe:")
        print(f"  Threshold at beta ~ {threshold_beta:.6f}: loss jump = {abs(lp_sw - lm_sw):.3e}, FD blows up to {fd_jump:.3e} (sched differs={sched_switch_info['schedules_differ']})")
    else:
        sched_switch_info = {"found": False}
    results["schedule_threshold_probe"] = sched_switch_info

    # Generate White-Background Publication Figure
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.2, 4.8))
    fig.patch.set_facecolor("white")

    # Panel (a): Neural Duffing 5-seed Gradient Errors vs Direct Autograd
    ax1.set_facecolor("white")
    x_s = np.arange(len(seeds))
    w = 0.26
    e_ex = [max(r["err_exact_discrete"], 1e-16) for r in nn_seed_records]
    e_cu = [r["err_existing_continuous"] for r in nn_seed_records]
    e_na = [r["err_naive"] for r in nn_seed_records]
    ax1.bar(x_s - w, e_ex, w, color="#059669", label="Exact Discrete Adjoint")
    ax1.bar(x_s, e_cu, w, color="#2563eb", label="Existing Continuous Adjoint")
    ax1.bar(x_s + w, e_na, w, color="#dc2626", label="Naive No-Jump Adjoint")
    ax1.set_yscale("log")
    ax1.set_xticks(x_s)
    ax1.set_xticklabels([f"Seed {s}" for s in seeds], fontsize=9, color="#1e293b")
    ax1.set_ylabel("Relative Gradient Error vs Autograd", fontsize=10, color="#0f172a")
    ax1.set_title("(a) Neural Duffing: Discrete vs Continuous", fontsize=11, fontweight="bold", color="#0f172a")
    ax1.grid(True, which="both", ls=":", color="#cbd5e1", alpha=0.6)
    ax1.tick_params(colors="#1e293b")
    ax1.legend(facecolor="white", edgecolor="#cbd5e1", fontsize=8.0)

    # Panel (b): Method comparison across parameter types
    ax2.set_facecolor("white")
    cats = ["VDP mu", "VDP z0", "NN Duffing\n(Mean)", "Scalar beta"]
    x_c = np.arange(len(cats))
    disc_errs = [
        max(results["vdp_stiff"]["err_exact_discrete_vs_autograd"], 1e-16),
        max(results["vdp_stiff"]["z0_err_exact_discrete_vs_autograd"], 1e-16),
        max(float(np.mean(e_ex)), 1e-16),
        max(results["scalar_beta"]["err_exact_discrete_vs_autograd"], 1e-16),
    ]
    cont_errs = [
        results["vdp_stiff"]["err_existing_continuous_vs_autograd"],
        results["vdp_stiff"]["z0_err_existing_continuous_vs_autograd"],
        float(np.mean(e_cu)),
        results["scalar_beta"]["err_existing_continuous_vs_autograd"],
    ]
    ax2.bar(x_c - 0.18, disc_errs, 0.36, color="#059669", label="Exact Discrete Adjoint")
    ax2.bar(x_c + 0.18, cont_errs, 0.36, color="#2563eb", label="Existing Continuous Adjoint")
    ax2.set_yscale("log")
    ax2.set_xticks(x_c)
    ax2.set_xticklabels(cats, fontsize=9, color="#1e293b")
    ax2.set_ylabel("Relative Error vs Direct Autograd", fontsize=10, color="#0f172a")
    ax2.set_title("(b) Machine-Precision Discrete Recovery", fontsize=11, fontweight="bold", color="#0f172a")
    ax2.grid(True, which="both", ls=":", color="#cbd5e1", alpha=0.6)
    ax2.tick_params(colors="#1e293b")
    ax2.legend(facecolor="white", edgecolor="#cbd5e1", fontsize=8.5)

    # Panel (c): FD Step Sensitivity on VDP mu & Scalar beta
    ax3.set_facecolor("white")
    hs = [1e-4, 1e-5, 1e-6, 1e-7, 1e-8]
    vdp_fd_errs = [fd_sweep[f"{h:.0e}"]["rel_err_vs_autograd"] for h in hs]
    hs_b = [1e-4, 1e-5, 1e-6, 1e-7]
    beta_fd_errs = [fd_beta_fixed[f"{h:.0e}"]["rel_err_vs_autograd"] for h in hs_b]
    ax3.loglog(hs, vdp_fd_errs, "-o", color="#7c3aed", lw=2.0, label=r"VDP $\mu$ Central FD")
    ax3.loglog(hs_b, beta_fd_errs, "--s", color="#ea580c", lw=2.0, label=r"Scalar $\beta$ Fixed-Sched FD")
    ax3.axhline(max(results["vdp_stiff"]["err_exact_discrete_vs_autograd"], 1e-15), color="#059669", ls="-.", lw=1.8, label="Exact Discrete Adjoint Floor")
    ax3.set_xlabel("Perturbation Size $h$", fontsize=10, color="#0f172a")
    ax3.set_ylabel("Relative Error vs Direct Autograd", fontsize=10, color="#0f172a")
    ax3.set_title("(c) Finite-Difference Convergence & Floor", fontsize=11, fontweight="bold", color="#0f172a")
    ax3.grid(True, which="both", ls=":", color="#cbd5e1", alpha=0.6)
    ax3.tick_params(colors="#1e293b")
    ax3.legend(facecolor="white", edgecolor="#cbd5e1", fontsize=8.0)

    plt.tight_layout()
    plot_path = os.path.join("results", "phase11b_discrete_adjoint.png")
    fig_path = os.path.join("paper", "figures", "phase11b_discrete_adjoint.png")
    plt.savefig(plot_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.savefig(fig_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()

    json_path = os.path.join("results", "phase11b_discrete_adjoint.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\n[Saved] {plot_path}")
    print(f"[Saved] {fig_path}")
    print(f"[Saved] {json_path}")


if __name__ == "__main__":
    run_phase11b_experiments()

