r"""
Custom PyTorch Autograd Adjoint Solver with Dynamic Memory Representation Transitions.

Supports both:
- `adjoint_mode="discrete"` (default): Exact discrete reverse-mode backpropagation through
  the 2-stage ETD-RK2 predictor-corrector step, discrete Cauchy-Gram jump R^T, and
  analytical/local sensitivities wrt fractional order beta (conditioned on the forward
  adaptation schedule).
- `adjoint_mode="continuous"`: Legacy 1-stage ETD-Euler continuous-adjoint approximation,
  retained for comparative numerical ablation.
"""

import math
from typing import Callable, List, Optional, Tuple, Union
import numpy as np
import scipy.special as sp
import torch

from core.solvers.adaptive_soe import AdaptiveSOEFDESolver, SolverSolution
from core.soe.dyadic_quadrature import DyadicSOEGenerator
from core.soe.projection import apply_adjoint_transition


def _compute_etd_ops(lambdas: torch.Tensor, dt: float) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Computes exact ETD-RK2 operators (E, phi_1, phi_2) with small-argument Taylor guard."""
    lam_dt = lambdas * dt
    E = torch.exp(-lam_dt)
    small = lam_dt < 1e-4
    safe_ld = torch.where(small, torch.ones_like(lam_dt), lam_dt)
    phi_1 = torch.where(
        small,
        1.0 - 0.5 * lam_dt + (1.0 / 6.0) * (lam_dt ** 2),
        (1.0 - E) / safe_ld,
    )
    phi_2 = torch.where(
        small,
        0.5 - (1.0 / 6.0) * lam_dt + (1.0 / 24.0) * (lam_dt ** 2),
        (E - 1.0 + lam_dt) / (safe_ld ** 2),
    )
    return E, phi_1, phi_2


def _differentiable_dyadic_soe(
    beta: torch.Tensor,
    delta_t: float,
    T: float,
    tol: float,
    num_modes: int,
    gl_order: int = 4,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Differentiable dyadic SOE node and weight evaluation with respect to scalar beta."""
    gamma_ord = 1.0 - beta
    gl_nodes_np, gl_weights_np = np.polynomial.legendre.leggauss(gl_order)
    gl_nodes = torch.tensor(gl_nodes_np, dtype=beta.dtype, device=beta.device)
    gl_weights = torch.tensor(gl_weights_np, dtype=beta.dtype, device=beta.device)

    with torch.no_grad():
        g_val = float(gamma_ord.item())
        raw_bound = (g_val * tol) ** (1.0 / g_val) / T
        use_smooth_umin = raw_bound > 1e-15
        u_min_val = math.log(max(1e-15, raw_bound))

    if use_smooth_umin:
        u_min = torch.log((gamma_ord * tol) ** (1.0 / gamma_ord) / T)
    else:
        u_min = torch.tensor(u_min_val, dtype=beta.dtype, device=beta.device)

    u_max = torch.tensor(
        math.log(max(1.0, math.log(1.0 / max(tol, 1e-12)) / delta_t)),
        dtype=beta.dtype,
        device=beta.device,
    )
    n_sub = max(1, num_modes // gl_order)
    step = (u_max - u_min) / n_sub

    u_list, w_list = [], []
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


def _differentiable_finite_horizon_projection(
    l_old: torch.Tensor,
    l_new: torch.Tensor,
    horizon: float,
    regularization: float = 1e-10,
) -> torch.Tensor:
    """Differentiable finite-horizon L2([0, horizon]) projection matrix R wrt poles."""
    def fgram(la: torch.Tensor, lb: torch.Tensor) -> torch.Tensor:
        s = la.unsqueeze(1) + lb.unsqueeze(0)
        st = s * horizon
        small = st < 1e-6
        taylor = horizon * (1.0 - 0.5 * st + (st ** 2) / 6.0 - (st ** 3) / 24.0)
        exact = (1.0 - torch.exp(-st)) / torch.where(small, torch.ones_like(s), s)
        return torch.where(small, taylor, exact)

    G = fgram(l_old, l_old)
    H = fgram(l_new, l_old)
    dmax = max(float(torch.max(torch.diag(G)).detach().item()), 1e-15)
    reg_eye = (regularization * dmax) * torch.eye(len(l_old), dtype=l_old.dtype, device=l_old.device)
    return torch.linalg.solve(G + reg_eye, H.T).T


class AdaMemAdjointFunction(torch.autograd.Function):
    """
    Custom torch.autograd.Function that performs error-adaptive forward integration
    and backward adjoint sensitivity propagation with discrete R^T jumps.
    """

    @staticmethod
    def forward(
        ctx,
        f_func: Callable[[torch.Tensor, float], torch.Tensor],
        z0: torch.Tensor,
        t_grid: torch.Tensor,
        beta: Union[float, torch.Tensor],
        tol: float,
        K_init: int,
        K_min: int,
        K_max: int,
        use_adjoint_jump: bool,
        adjoint_mode: str,
        *params: torch.Tensor,
    ) -> torch.Tensor:
        ctx.f_func = f_func
        ctx.is_beta_tensor = isinstance(beta, torch.Tensor)
        beta_val = float(beta.item()) if ctx.is_beta_tensor else float(beta)
        ctx.beta_val = beta_val
        ctx.tol = float(tol)
        ctx.use_adjoint_jump = use_adjoint_jump
        ctx.adjoint_mode = adjoint_mode
        ctx.t_grid = t_grid
        ctx.num_params = len(params)

        solver = AdaptiveSOEFDESolver(
            beta=beta_val,
            tol=tol,
            K_init=K_init,
            K_min=K_min,
            K_max=K_max,
        )

        with torch.no_grad():
            sol: SolverSolution = solver.solve(f_func, z0, t_grid)

        beta_saved = beta if ctx.is_beta_tensor else torch.tensor(beta_val, dtype=z0.dtype, device=z0.device)
        ctx.save_for_backward(z0, sol.z, beta_saved, *params)
        ctx.events = sol.events
        # _backward_discrete replays m cleanly without m_history; only legacy continuous+beta needs it
        ctx.m_history = sol.m_history if (adjoint_mode == "continuous" and ctx.is_beta_tensor) else None
        dts = t_grid[1:] - t_grid[:-1]
        ctx.dt_min = float(torch.min(dts).item())
        ctx.dt = float(dts[0].item())
        ctx.modes_history = sol.modes_history

        return sol.z

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        if ctx.adjoint_mode == "continuous":
            return AdaMemAdjointFunction._backward_continuous(ctx, grad_output)
        return AdaMemAdjointFunction._backward_discrete(ctx, grad_output)

    @staticmethod
    def _backward_discrete(ctx, grad_output: torch.Tensor):
        """
        Exact discrete reverse-mode adjoint through the implemented 2-stage ETD-RK2
        step, finite-horizon projection jumps R^T, and parameter/order sensitivities
        conditioned on the forward adaptation schedule.
        """
        z0 = ctx.saved_tensors[0]
        z_traj = ctx.saved_tensors[1]
        beta_tensor = ctx.saved_tensors[2]
        params = ctx.saved_tensors[3:]
        f_func = ctx.f_func
        beta = ctx.beta_val
        tol = ctx.tol
        is_beta_tensor = ctx.is_beta_tensor
        use_adjoint_jump = ctx.use_adjoint_jump
        t_grid = ctx.t_grid
        events_by_step = {ev.step_idx: ev for ev in ctx.events}

        N = len(t_grid) - 1
        dts = t_grid[1:] - t_grid[:-1]
        dt_min = ctx.dt_min
        T_horizon = float((t_grid[-1] - t_grid[0]).item())
        device = z0.device
        dtype = z0.dtype

        generator = DyadicSOEGenerator()
        gamma_factor = 1.0 / float(sp.gamma(beta))
        soe_cache = {}
        etd_cache = {}

        def get_soe(k_val: int):
            if k_val not in soe_cache:
                soe = generator.generate(beta=beta, delta_t=dt_min, T=T_horizon, tol=tol, num_modes=k_val)
                soe_cache[k_val] = soe.to_torch(dtype=dtype, device=device)
            return soe_cache[k_val]

        def get_etd(k_val: int, dt_n: float):
            key = (k_val, round(dt_n, 15))
            if key not in etd_cache:
                l_t, _ = get_soe(k_val)
                etd_cache[key] = _compute_etd_ops(l_t, dt_n)
            return etd_cache[key]

        # Replay forward memory transitions and predictor states
        k_curr = ctx.modes_history[0]
        l_curr, w_curr = get_soe(k_curr)
        m_curr = torch.zeros(z0.shape + (k_curr,), dtype=dtype, device=device)
        step_records = []

        with torch.no_grad():
            for n in range(N):
                t_curr = float(t_grid[n].item())
                t_next = float(t_grid[n + 1].item())
                dt_n = float(dts[n].item())
                m_before = m_curr.clone() if (is_beta_tensor and n in events_by_step) else None

                if n in events_by_step:
                    ev = events_by_step[n]
                    k_curr = ev.K_new
                    l_curr, w_curr = get_soe(k_curr)
                    R = ev.R.to(dtype=dtype, device=device)
                    m_curr = torch.matmul(m_curr, R.T)

                E, p1, p2 = get_etd(k_curr, dt_n)
                F_curr = f_func(z_traj[n], t_curr).unsqueeze(-1)
                m_pred = E * m_curr + dt_n * (p1 * F_curr)
                z_pred = z0 + gamma_factor * torch.sum(m_pred * w_curr, dim=-1)
                F_pred = f_func(z_pred, t_next).unsqueeze(-1)
                m_next = m_pred + dt_n * (p2 * (F_pred - F_curr))

                step_records.append((m_curr, m_pred, z_pred, m_before, k_curr, l_curr, w_curr, E, p1, p2))
                m_curr = m_next

        grad_params = [torch.zeros_like(p) for p in params]
        trainable_params = [p for p in params if p.requires_grad]
        grad_z0 = grad_output[0].clone()
        grad_beta = torch.zeros((), dtype=dtype, device=device) if is_beta_tensor else None

        bar_z_next = grad_output[N].clone()
        bar_m = torch.zeros_like(m_curr)

        for n in range(N - 1, -1, -1):
            t_curr = float(t_grid[n].item())
            t_next = float(t_grid[n + 1].item())
            dt_n = float(dts[n].item())
            m_plus_n, m_pred, z_pred, m_before, k_step, l_curr, w_curr, E, p1, p2 = step_records[n]
            bar_m_in = bar_m

            # 1. z_{n+1} = z0 + gamma_factor * sum(m_{n+1}^- * w_curr)
            grad_z0 = grad_z0 + bar_z_next
            bar_m_total = bar_m_in + gamma_factor * bar_z_next.unsqueeze(-1) * w_curr

            # 2. m_{n+1}^- = m_pred + dt_n * p2 * (F_pred - F_curr)
            bar_m_pred = bar_m_total
            bar_F_pred = dt_n * torch.sum(p2 * bar_m_total, dim=-1)
            bar_F_curr_corr = -dt_n * torch.sum(p2 * bar_m_total, dim=-1)

            # 3. F_pred = f(z_pred, t_next)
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

            # 4. z_pred = z0 + gamma_factor * sum(m_pred * w_curr)
            grad_z0 = grad_z0 + bar_z_pred
            bar_m_pred = bar_m_pred + gamma_factor * bar_z_pred.unsqueeze(-1) * w_curr

            # 5. m_pred = E * m_n^+ + dt_n * p1 * F_curr
            bar_m_plus = E * bar_m_pred
            bar_F_curr = bar_F_curr_corr + dt_n * torch.sum(p1 * bar_m_pred, dim=-1)

            # 6. Exact discrete beta sensitivity through (gamma_factor, w, E, p1, p2, R)
            # Run SOE quadrature and Cauchy-Gram solve in float64 to avoid float32 conditioning blowup
            if is_beta_tensor:
                with torch.enable_grad():
                    beta_loc = beta_tensor.detach().to(dtype=torch.float64, device=device).requires_grad_(True)
                    l_loc, w_loc = _differentiable_dyadic_soe(beta_loc, dt_min, T_horizon, tol, k_step)
                    gf_loc = torch.exp(-torch.lgamma(beta_loc))
                    E_loc, p1_loc, p2_loc = _compute_etd_ops(l_loc, dt_n)
                    if n in events_by_step and use_adjoint_jump:
                        ev = events_by_step[n]
                        l_old_loc, _ = _differentiable_dyadic_soe(beta_loc, dt_min, T_horizon, tol, ev.K_old)
                        R_loc = _differentiable_finite_horizon_projection(
                            l_old_loc, l_loc, horizon=max(ev.t, dt_min), regularization=1e-10
                        )
                        m_in_loc = torch.matmul(m_before.detach().to(torch.float64), R_loc.T)
                    else:
                        m_in_loc = m_plus_n.detach().to(torch.float64)
                    F_c_det = f_func(z_traj[n].detach(), t_curr).detach().to(torch.float64).unsqueeze(-1)
                    F_p_det = f_func(z_pred.detach(), t_next).detach().to(torch.float64).unsqueeze(-1)
                    z0_64 = z0.detach().to(torch.float64)
                    m_p_loc = E_loc * m_in_loc + dt_n * (p1_loc * F_c_det)
                    z_p_loc = z0_64 + gf_loc * torch.sum(m_p_loc * w_loc, dim=-1)
                    m_n_loc = m_p_loc + dt_n * (p2_loc * (F_p_det - F_c_det))
                    z_n_loc = z0_64 + gf_loc * torch.sum(m_n_loc * w_loc, dim=-1)

                    scalar_surr = (
                        torch.sum(bar_z_next.to(torch.float64) * z_n_loc)
                        + torch.sum(bar_m_in.to(torch.float64) * m_n_loc)
                        + torch.sum(bar_z_pred.to(torch.float64) * z_p_loc)
                    )
                    gb_step = torch.autograd.grad(scalar_surr, beta_loc, allow_unused=True)[0]
                    if gb_step is not None:
                        grad_beta = grad_beta + gb_step.to(dtype=dtype)

            # 7. F_curr = f(z_n, t_n)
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

            # 8. Representation transition m_n^+ = m_n^- R_n^T
            if n in events_by_step:
                ev = events_by_step[n]
                if use_adjoint_jump:
                    bar_m = apply_adjoint_transition(bar_m_plus, ev.R.to(dtype=dtype, device=device))
                else:
                    if ev.K_old > ev.K_new:
                        pad = torch.zeros(z0.shape + (ev.K_old - ev.K_new,), dtype=dtype, device=device)
                        bar_m = torch.cat([bar_m_plus, pad], dim=-1)
                    else:
                        bar_m = bar_m_plus[..., : ev.K_old]
            else:
                bar_m = bar_m_plus

            # 9. Outgoing adjoint on z_n for step n - 1
            bar_z_next = grad_output[n] + bar_z_from_f

        grad_z0 = grad_z0 + (bar_z_next - grad_output[0])
        if grad_beta is not None:
            grad_beta = grad_beta.to(dtype=beta_tensor.dtype, device=beta_tensor.device).reshape_as(beta_tensor)

        return (None, grad_z0, None, grad_beta, None, None, None, None, None, None, *grad_params)

    @staticmethod
    def _backward_continuous(ctx, grad_output: torch.Tensor):
        """
        Legacy 1-stage ETD-Euler continuous adjoint sensitivity integration
        (retained for comparative ablation against discrete reverse-mode adjoint).
        """
        z0 = ctx.saved_tensors[0]
        z_traj = ctx.saved_tensors[1]
        beta_tensor = ctx.saved_tensors[2]
        params = ctx.saved_tensors[3:]
        f_func = ctx.f_func
        beta = ctx.beta_val
        is_beta_tensor = ctx.is_beta_tensor
        use_adjoint_jump = ctx.use_adjoint_jump
        t_grid = ctx.t_grid
        events = ctx.events
        gamma_factor = 1.0 / sp.gamma(beta)
        psi_beta = float(sp.digamma(beta))
        psi_1_beta = float(sp.digamma(1.0 - beta))

        N = len(t_grid) - 1
        device = z0.device
        dtype = z0.dtype

        events_by_step = {ev.step_idx: ev for ev in events}

        grad_params = [torch.zeros_like(p) for p in params]
        grad_z0 = torch.zeros_like(z0)
        grad_beta = torch.zeros((), dtype=dtype, device=device) if is_beta_tensor else None

        generator = DyadicSOEGenerator()
        T_horizon = float((t_grid[-1] - t_grid[0]).item())

        current_K = ctx.modes_history[-1]
        current_soe = generator.generate(
            beta=beta, delta_t=ctx.dt_min, T=T_horizon, tol=ctx.tol, num_modes=current_K
        )
        lambdas_t, weights_t = current_soe.to_torch(dtype=dtype, device=device)

        dL_dz_N = grad_output[N]
        w_exp = weights_t.unsqueeze(0).expand(z0.shape + (current_K,))
        a_m = gamma_factor * dL_dz_N.unsqueeze(-1) * w_exp
        grad_z0 = grad_z0 + dL_dz_N

        if is_beta_tensor and ctx.m_history is not None:
            m_N = ctx.m_history[N]
            dw_dbeta_N = weights_t * (psi_1_beta - torch.log(lambdas_t))
            sum_wm_N = torch.sum(m_N * weights_t, dim=-1)
            sum_dwm_N = torch.sum(m_N * dw_dbeta_N, dim=-1)
            dz_dbeta_N = (-psi_beta * gamma_factor) * sum_wm_N + gamma_factor * sum_dwm_N
            grad_beta = grad_beta + torch.sum(dL_dz_N * dz_dbeta_N)

        for n in range(N - 1, -1, -1):
            t_curr = float(t_grid[n].item())
            dt_n = float((t_grid[n + 1] - t_grid[n]).item())
            z_n = z_traj[n].detach().requires_grad_(True)

            v = torch.sum(a_m, dim=-1)

            with torch.enable_grad():
                f_n = f_func(z_n, t_curr)
                trainable_params = [p for p in params if p.requires_grad]
                if len(trainable_params) > 0:
                    vjp_params = torch.autograd.grad(
                        outputs=f_n,
                        inputs=trainable_params,
                        grad_outputs=v,
                        retain_graph=True,
                        allow_unused=True,
                    )
                    idx = 0
                    for i, p in enumerate(params):
                        if p.requires_grad:
                            g = vjp_params[idx]
                            idx += 1
                            if g is not None:
                                grad_params[i] += dt_n * g

                vjp_z = torch.autograd.grad(
                    outputs=f_n,
                    inputs=z_n,
                    grad_outputs=v,
                    retain_graph=False,
                    allow_unused=True,
                )[0]

            lam_dt = lambdas_t * dt_n
            E = torch.exp(-lam_dt)
            small_mask = lam_dt < 1e-4
            phi_1 = torch.where(
                small_mask,
                1.0 - 0.5 * lam_dt + (1.0 / 6.0) * (lam_dt ** 2),
                (1.0 - E) / lam_dt,
            )

            coupling = gamma_factor * (vjp_z.unsqueeze(-1) if vjp_z is not None else 0.0) * w_exp
            a_m = E * a_m + dt_n * (phi_1 * coupling)

            if torch.any(grad_output[n] != 0.0):
                dL_dz_n = grad_output[n]
                grad_z0 = grad_z0 + dL_dz_n
                a_m = a_m + gamma_factor * dL_dz_n.unsqueeze(-1) * w_exp

            if is_beta_tensor and ctx.m_history is not None:
                m_n = ctx.m_history[n]
                dw_dbeta = weights_t * (psi_1_beta - torch.log(lambdas_t))
                sum_wm = torch.sum(m_n * weights_t, dim=-1)
                sum_dwm = torch.sum(m_n * dw_dbeta, dim=-1)
                dz_dbeta_n = (-psi_beta * gamma_factor) * sum_wm + gamma_factor * sum_dwm
                total_sens = grad_output[n] + dt_n * (vjp_z if vjp_z is not None else 0.0)
                grad_beta = grad_beta + torch.sum(total_sens * dz_dbeta_n)

            if n in events_by_step:
                ev = events_by_step[n]
                if use_adjoint_jump:
                    a_m = apply_adjoint_transition(a_m, ev.R)
                else:
                    if ev.K_old > ev.K_new:
                        pad = torch.zeros(
                            z0.shape + (ev.K_old - ev.K_new,), dtype=dtype, device=device
                        )
                        a_m = torch.cat([a_m, pad], dim=-1)
                    else:
                        a_m = a_m[..., : ev.K_old]

                current_K = ev.K_old
                current_soe = generator.generate(
                    beta=beta, delta_t=ctx.dt_min, T=T_horizon, tol=ctx.tol, num_modes=current_K
                )
                lambdas_t, weights_t = current_soe.to_torch(dtype=dtype, device=device)
                w_exp = weights_t.unsqueeze(0).expand(z0.shape + (current_K,))

        if grad_beta is not None:
            grad_beta = grad_beta.reshape_as(beta_tensor)

        return (None, grad_z0, None, grad_beta, None, None, None, None, None, None, *grad_params)


def adamem_integrate(
    f: Callable[[torch.Tensor, float], torch.Tensor],
    z0: torch.Tensor,
    t_grid: torch.Tensor,
    beta: Union[float, torch.Tensor],
    tol: float = 1e-4,
    K_init: int = 12,
    K_min: int = 4,
    K_max: int = 48,
    use_adjoint_jump: bool = True,
    parameters: Optional[Tuple[torch.nn.Parameter, ...]] = None,
    adjoint_mode: str = "discrete",
) -> torch.Tensor:
    r"""
    High-level integration function for AdaMem-FDE with custom adjoint backprop.

    Args:
        f: Vector field f(z, t).
        z0: Initial state (..., d).
        t_grid: Time grid [t_0, ..., t_N].
        beta: Fractional order 0 < beta <= 1.
        tol: Memory error tolerance \epsilon_{tol}.
        K_init: Initial number of modes.
        K_min: Minimum modes floor.
        K_max: Maximum modes ceiling.
        use_adjoint_jump: True for AdaMem-FDE; False for Baseline 4 ablation.
        parameters: Tuple of trainable model parameters for gradient propagation.
        adjoint_mode: "discrete" (exact reverse-mode ETD-RK2 adjoint, default) or
            "continuous" (legacy 1-stage ETD-Euler continuous adjoint).

    Returns:
        Trajectory tensor of shape (N+1, ..., d).
    """
    params = tuple(parameters) if parameters is not None else ()
    return AdaMemAdjointFunction.apply(
        f,
        z0,
        t_grid,
        beta,
        tol,
        K_init,
        K_min,
        K_max,
        use_adjoint_jump,
        adjoint_mode,
        *params,
    )
