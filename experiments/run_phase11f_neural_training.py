"""
Phase XI-F: End-to-End Trainable Neural FDE Benchmarks.

Evaluates actual trainable Neural FDEs (not native analytical vector fields) on CPU
across:
- Task 1: Nonlinear Duffing Trajectory Learning (Direct Autograd Fixed K=16/32,
  Adaptive Discrete Adjoint, Adaptive Continuous Adjoint, Adaptive Naive No-Jump,
  and Differentiable Full-History ABM).
- Task 2: Joint Vector-Field + Learnable Fractional Order beta Recovery
  (Direct Autograd vs Discrete Adjoint vs Legacy Continuous Adjoint).
- Task 3: Neural Step Cost Breakdown & Python-Rust Boundary Analysis (distinguishing
  105.5x analytical forward speedup from realistic neural training overhead).
"""

import gc
import json
import math
import os
import platform
import statistics
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from benchmarks.systems import FractionalDuffing, MittagLefflerDecay
from core.adjoint.adamem_adjoint import (
    _compute_etd_ops,
    _differentiable_dyadic_soe,
    adamem_integrate,
)
from core.rust_backend import RUST_AVAILABLE, _adamem_rs
from core.soe.dyadic_quadrature import DyadicSOEGenerator
from core.solvers.full_history import FullHistoryFDESolver
from models.neural_fde import NeuralFDE, VectorFieldNetwork


def measure_live_torch_bytes() -> int:
    seen = set()
    total = 0
    for obj in gc.get_objects():
        try:
            if torch.is_tensor(obj):
                st = obj.untyped_storage()
                ptr = st.data_ptr()
                if ptr != 0 and ptr not in seen:
                    seen.add(ptr)
                    total += st.nbytes()
        except Exception:
            pass
    return int(total)


def direct_fixed_soe_forward(vf, z0, t_grid, beta, K, tol=1e-3):
    N = len(t_grid) - 1
    dts = t_grid[1:] - t_grid[:-1]
    dt_min = float(torch.min(dts).item())
    T_hor = float((t_grid[-1] - t_grid[0]).item())
    beta_t = beta if isinstance(beta, torch.Tensor) else torch.tensor(float(beta), dtype=z0.dtype, device=z0.device)

    if isinstance(beta, torch.Tensor) and beta.requires_grad:
        lam, w = _differentiable_dyadic_soe(beta_t, dt_min, T_hor, tol, K)
        gf = torch.exp(-torch.lgamma(beta_t))
    else:
        soe = DyadicSOEGenerator().generate(float(beta_t.item()), dt_min, T_hor, tol, num_modes=K)
        lam, w = soe.to_torch(dtype=z0.dtype, device=z0.device)
        gf = 1.0 / math.gamma(float(beta_t.item()))

    m = torch.zeros(z0.shape + (K,), dtype=z0.dtype, device=z0.device)
    zs = [z0]
    E, p1, p2 = _compute_etd_ops(lam, float(dts[0].item()))
    for n in range(N):
        dt_n = float(dts[n].item())
        tc = float(t_grid[n].item())
        tn = float(t_grid[n + 1].item())
        Fc = vf(zs[-1], tc).unsqueeze(-1)
        mp = E * m + dt_n * (p1 * Fc)
        zp = z0 + gf * torch.sum(mp * w, dim=-1)
        Fp = vf(zp, tn).unsqueeze(-1)
        m = mp + dt_n * (p2 * (Fp - Fc))
        zs.append(z0 + gf * torch.sum(m * w, dim=-1))
    return torch.stack(zs, dim=0)


def flatten_grads(params):
    return torch.cat([p.grad.detach().reshape(-1) if p.grad is not None else torch.zeros_like(p).reshape(-1) for p in params])


def run_task1_duffing_neural():
    print("\n--- Task 1: Duffing Neural FDE Training (N=60, batch=16, H=64, 3 seeds x 40 epochs) ---")
    duff = FractionalDuffing(beta=0.80, alpha=-1.0, mu=1.0, delta=0.2, gamma=0.3, omega=1.2)
    t_grid = torch.linspace(0.0, 2.0, 61, dtype=torch.float32)

    torch.manual_seed(123)
    z0_train = torch.randn(16, 2, dtype=torch.float32) * 0.8
    z0_test = torch.randn(16, 2, dtype=torch.float32) * 0.8
    fh_ref = FullHistoryFDESolver(beta=0.80)
    with torch.no_grad():
        y_train = fh_ref.solve(duff.rhs, z0_train.to(torch.float64), t_grid.to(torch.float64)).to(torch.float32)
        y_test = fh_ref.solve(duff.rhs, z0_test.to(torch.float64), t_grid.to(torch.float64)).to(torch.float32)

    methods = [
        "DirectAutograd_FixedK16",
        "DirectAutograd_FixedK32",
        "Adaptive_DiscreteAdjoint",
        "Adaptive_ContinuousAdjoint",
        "Adaptive_NaiveNoJump",
        "DirectAutograd_FullHistory",
    ]

    seeds = [0, 1, 2]
    results = {m: [] for m in methods}

    for seed in seeds:
        # Compute reference exact discrete adaptive gradient at epoch 0 on identical init
        from core.solvers.adaptive_soe import AdaptiveSOEFDESolver
        torch.manual_seed(seed)
        vf_ref = VectorFieldNetwork(state_dim=2, hidden_dim=64, num_layers=3, time_dependent=True)
        with torch.no_grad():
            sol_sched = AdaptiveSOEFDESolver(beta=0.80, tol=1e-3, K_init=8, K_min=4, K_max=32).solve(
                vf_ref, z0_train, t_grid
            )
        ev_map = {e.step_idx: e for e in sol_sched.events}
        dt_m = float(t_grid[1] - t_grid[0]); T_h = float(t_grid[-1] - t_grid[0])
        k_c = sol_sched.modes_history[0]
        lam_c, w_c = DyadicSOEGenerator().generate(0.80, dt_m, T_h, 1e-3, num_modes=k_c).to_torch(dtype=torch.float32)
        m_c = torch.zeros(z0_train.shape + (k_c,), dtype=torch.float32)
        gf_c = 1.0 / math.gamma(0.80)
        z_l = [z0_train]
        for s_i in range(len(t_grid) - 1):
            if s_i in ev_map:
                ev = ev_map[s_i]
                m_c = torch.matmul(m_c, ev.R.to(dtype=torch.float32).T)
                k_c = ev.K_new
                lam_c, w_c = DyadicSOEGenerator().generate(0.80, dt_m, T_h, 1e-3, num_modes=k_c).to_torch(dtype=torch.float32)
            E_c, p1_c, p2_c = _compute_etd_ops(lam_c, dt_m)
            tc = float(t_grid[s_i].item()); tn = float(t_grid[s_i + 1].item())
            Fc = vf_ref(z_l[-1], tc).unsqueeze(-1)
            mp = E_c * m_c + dt_m * (p1_c * Fc)
            zp = z0_train + gf_c * torch.sum(mp * w_c, dim=-1)
            Fp = vf_ref(zp, tn).unsqueeze(-1)
            m_c = mp + dt_m * (p2_c * (Fp - Fc))
            z_l.append(z0_train + gf_c * torch.sum(m_c * w_c, dim=-1))
        traj_ref_auto = torch.stack(z_l, dim=0)
        loss_ref = torch.mean((traj_ref_auto - y_train) ** 2)
        loss_ref.backward()
        g_ref_adapt = flatten_grads(list(vf_ref.parameters()))

        for mname in methods:
            torch.manual_seed(seed)
            vf = VectorFieldNetwork(state_dim=2, hidden_dim=64, num_layers=3, time_dependent=True)
            opt = torch.optim.Adam(vf.parameters(), lr=3e-3)
            fh_solver = FullHistoryFDESolver(beta=0.80) if "FullHistory" in mname else None

            fwd_times, bwd_times, step_times = [], [], []
            live_bytes_fwd = 0
            grad_err_ep0 = None
            loss_curve = []

            for ep in range(40):
                opt.zero_grad()
                t0 = time.perf_counter()
                if mname == "DirectAutograd_FixedK16":
                    pred = direct_fixed_soe_forward(vf, z0_train, t_grid, 0.80, 16, tol=1e-3)
                elif mname == "DirectAutograd_FixedK32":
                    pred = direct_fixed_soe_forward(vf, z0_train, t_grid, 0.80, 32, tol=1e-3)
                elif mname == "Adaptive_DiscreteAdjoint":
                    pred = adamem_integrate(
                        vf, z0_train, t_grid, beta=0.80, tol=1e-3, K_init=8, K_min=4, K_max=32,
                        use_adjoint_jump=True, adjoint_mode="discrete", parameters=tuple(vf.parameters())
                    )
                elif mname == "Adaptive_ContinuousAdjoint":
                    pred = adamem_integrate(
                        vf, z0_train, t_grid, beta=0.80, tol=1e-3, K_init=8, K_min=4, K_max=32,
                        use_adjoint_jump=True, adjoint_mode="continuous", parameters=tuple(vf.parameters())
                    )
                elif mname == "Adaptive_NaiveNoJump":
                    pred = adamem_integrate(
                        vf, z0_train, t_grid, beta=0.80, tol=1e-3, K_init=8, K_min=4, K_max=32,
                        use_adjoint_jump=False, adjoint_mode="continuous", parameters=tuple(vf.parameters())
                    )
                elif mname == "DirectAutograd_FullHistory":
                    pred = fh_solver.solve(vf, z0_train, t_grid)
                else:
                    raise ValueError(mname)
                loss = torch.mean((pred - y_train) ** 2)
                t1 = time.perf_counter()

                if ep == 1:
                    live_bytes_fwd = measure_live_torch_bytes()

                loss.backward()
                t2 = time.perf_counter()

                if ep == 0 and "Adaptive" in mname:
                    g_cur = flatten_grads(list(vf.parameters()))
                    grad_err_ep0 = float(torch.norm(g_cur - g_ref_adapt).item() / (torch.norm(g_ref_adapt).item() + 1e-12))

                opt.step()
                t3 = time.perf_counter()

                loss_curve.append(float(loss.item()))
                if ep >= 2:  # exclude warmup epochs 0-1
                    fwd_times.append((t1 - t0) * 1e3)
                    bwd_times.append((t2 - t1) * 1e3)
                    step_times.append((t3 - t0) * 1e3)

            with torch.no_grad():
                if mname == "DirectAutograd_FixedK16":
                    yp_test = direct_fixed_soe_forward(vf, z0_test, t_grid, 0.80, 16, tol=1e-3)
                elif mname == "DirectAutograd_FixedK32":
                    yp_test = direct_fixed_soe_forward(vf, z0_test, t_grid, 0.80, 32, tol=1e-3)
                elif mname == "DirectAutograd_FullHistory":
                    yp_test = fh_solver.solve(vf, z0_test, t_grid)
                else:
                    yp_test = adamem_integrate(vf, z0_test, t_grid, beta=0.80, tol=1e-3, K_init=8, K_min=4, K_max=32)
                test_mse = float(torch.mean((yp_test - y_test) ** 2).item())

            results[mname].append({
                "seed": seed,
                "fwd_ms_median": float(statistics.median(fwd_times)),
                "bwd_ms_median": float(statistics.median(bwd_times)),
                "step_ms_median": float(statistics.median(step_times)),
                "live_fwd_kb": float(live_bytes_fwd / 1024.0),
                "grad_rel_err_ep0": grad_err_ep0,
                "final_train_mse": loss_curve[-1],
                "test_mse": test_mse,
                "loss_curve": loss_curve,
            })

    summary = {}
    for mname in methods:
        runs = results[mname]
        summary[mname] = {
            "fwd_ms_median": float(np.mean([r["fwd_ms_median"] for r in runs])),
            "bwd_ms_median": float(np.mean([r["bwd_ms_median"] for r in runs])),
            "step_ms_median": float(np.mean([r["step_ms_median"] for r in runs])),
            "live_fwd_kb": float(np.mean([r["live_fwd_kb"] for r in runs])),
            "grad_rel_err_ep0": float(np.mean([r["grad_rel_err_ep0"] for r in runs])) if runs[0]["grad_rel_err_ep0"] is not None else None,
            "final_train_mse_mean": float(np.mean([r["final_train_mse"] for r in runs])),
            "final_train_mse_std": float(np.std([r["final_train_mse"] for r in runs])),
            "test_mse_mean": float(np.mean([r["test_mse"] for r in runs])),
            "test_mse_std": float(np.std([r["test_mse"] for r in runs])),
            "mean_loss_curve": list(np.mean([r["loss_curve"] for r in runs], axis=0)),
        }
        s = summary[mname]
        ge_s = f"{s['grad_rel_err_ep0']:.2e}" if s["grad_rel_err_ep0"] is not None else "    ref"
        print(
            f"  {mname:28s}: fwd={s['fwd_ms_median']:5.1f}ms bwd={s['bwd_ms_median']:5.1f}ms step={s['step_ms_median']:5.1f}ms "
            f"| mem={s['live_fwd_kb']:6.1f}KB | gErr={ge_s} | train={s['final_train_mse_mean']:.2e} test={s['test_mse_mean']:.2e}"
        )
    return summary


class LearnableResidualDecay(nn.Module):
    def __init__(self, init_theta=-0.8, hidden_dim=16):
        super().__init__()
        self.theta = nn.Parameter(torch.tensor([init_theta], dtype=torch.float32))
        self.net = nn.Sequential(nn.Linear(1, hidden_dim), nn.Tanh(), nn.Linear(hidden_dim, 1))
        for p in self.net.parameters():
            nn.init.zeros_(p)  # start near pure linear residual

    def forward(self, z, t):
        return self.theta * z + 0.05 * self.net(z)


def run_task2_learnable_beta():
    print("\n--- Task 2: Joint Neural Field + Learnable beta Recovery (beta*=0.72, 50 epochs, 3 seeds) ---")
    t_grid = torch.linspace(0.0, 1.5, 41, dtype=torch.float32)
    z0 = torch.tensor([[1.0], [0.6]], dtype=torch.float32)
    true_sys = MittagLefflerDecay(beta=0.72, decay_rate=1.2)
    with torch.no_grad():
        # exact Mittag-Leffler trajectory batched over z0
        y_true = torch.stack([z0[b, 0] * true_sys.exact_solution(t_grid) for b in range(2)], dim=1).unsqueeze(-1)

    methods = ["DirectAutograd_FixedK24", "Adaptive_DiscreteAdjoint", "Adaptive_ContinuousAdjoint"]
    seeds = [0, 1, 2]
    res = {m: [] for m in methods}

    for seed in seeds:
        for mname in methods:
            torch.manual_seed(seed)
            vf = LearnableResidualDecay(init_theta=-0.85, hidden_dim=16)
            model = NeuralFDE(vf, beta=0.45, learnable_beta=True, default_tol=1e-3, K_init=8, K_min=4, K_max=28)
            opt = torch.optim.Adam(model.parameters(), lr=0.05, betas=(0.8, 0.999))
            step_ts, beta_hist = [], []
            for ep in range(50):
                opt.zero_grad()
                t0 = time.perf_counter()
                if mname == "DirectAutograd_FixedK24":
                    pred = direct_fixed_soe_forward(vf, z0, t_grid, model.beta, 24, tol=1e-3)
                elif mname == "Adaptive_DiscreteAdjoint":
                    pred = adamem_integrate(
                        vf, z0, t_grid, beta=model.beta, tol=1e-3, K_init=8, K_min=4, K_max=28,
                        adjoint_mode="discrete", parameters=tuple(vf.parameters())
                    )
                else:
                    pred = adamem_integrate(
                        vf, z0, t_grid, beta=model.beta, tol=1e-3, K_init=8, K_min=4, K_max=28,
                        adjoint_mode="continuous", parameters=tuple(vf.parameters())
                    )
                loss = torch.mean((pred - y_true) ** 2)
                loss.backward()
                opt.step()
                if ep >= 2:
                    step_ts.append((time.perf_counter() - t0) * 1e3)
                beta_hist.append(model.get_beta_value())

            res[mname].append({
                "seed": seed,
                "step_ms_median": float(statistics.median(step_ts)),
                "final_loss": float(loss.item()),
                "recovered_beta": float(model.get_beta_value()),
                "beta_abs_err": float(abs(model.get_beta_value() - 0.72)),
                "beta_hist": beta_hist,
            })

    summary = {}
    for mname in methods:
        runs = res[mname]
        summary[mname] = {
            "step_ms_median": float(np.mean([r["step_ms_median"] for r in runs])),
            "final_loss_mean": float(np.mean([r["final_loss"] for r in runs])),
            "recovered_beta_mean": float(np.mean([r["recovered_beta"] for r in runs])),
            "beta_abs_err_mean": float(np.mean([r["beta_abs_err"] for r in runs])),
            "beta_abs_err_std": float(np.std([r["beta_abs_err"] for r in runs])),
            "mean_beta_curve": list(np.mean([r["beta_hist"] for r in runs], axis=0)),
        }
        s = summary[mname]
        print(
            f"  {mname:28s}: step={s['step_ms_median']:5.1f}ms | beta={s['recovered_beta_mean']:.4f} "
            f"(|err|={s['beta_abs_err_mean']:.4f} +- {s['beta_abs_err_std']:.4f}) | loss={s['final_loss_mean']:.2e}"
        )
    return summary


def run_task3_rust_boundary_audit():
    print("\n--- Task 3: Neural Step Cost Breakdown & Python-Rust Boundary Analysis ---")
    # 1. Pure SOE + Gram setup speedup (Rust vs pure Python/SciPy fallback)
    from core.soe.dyadic_quadrature import DyadicSOEGenerator
    import core.soe.dyadic_quadrature as dq_mod
    gen = DyadicSOEGenerator()

    t_rs_soe = []
    for _ in range(30):
        t0 = time.perf_counter()
        _adamem_rs.dyadic_generate(0.75, 0.01, 5.0, 1e-4, 24, 4)
        t_rs_soe.append((time.perf_counter() - t0) * 1e6)

    # Pure Python quadrature generation reference
    def py_dyadic(beta, dt, T, tol, K):
        g = 1.0 - beta
        u_min = math.log(max(1e-15, (g * tol) ** (1.0 / g) / T))
        u_max = math.log(max(1.0, math.log(1.0 / tol) / dt))
        n_sub = max(1, K // 4)
        gl_n, gl_w = np.polynomial.legendre.leggauss(4)
        edges = np.linspace(u_min, u_max, n_sub + 1)
        u_l, w_l = [], []
        for i in range(n_sub):
            mid = 0.5 * (edges[i] + edges[i + 1])
            half = 0.5 * (edges[i + 1] - edges[i])
            u_l.append(mid + half * gl_n)
            w_l.append(half * gl_w)
        u = np.concatenate(u_l)
        w = np.concatenate(w_l)
        return np.exp(u), w * np.exp(g * u) / math.gamma(g)

    t_py_soe = []
    for _ in range(30):
        t0 = time.perf_counter()
        py_dyadic(0.75, 0.01, 5.0, 1e-4, 24)
        t_py_soe.append((time.perf_counter() - t0) * 1e6)

    soe_speedup = float(statistics.median(t_py_soe) / statistics.median(t_rs_soe))

    # 2. Neural FDE step breakdown: MLP eval+VJP vs PyTorch ETD memory math
    breakdown = []
    t_grid = torch.linspace(0.0, 2.0, 101, dtype=torch.float32)
    z0 = torch.randn(16, 4, dtype=torch.float32)
    for hidden_dim in [32, 64, 128]:
        vf = VectorFieldNetwork(state_dim=4, hidden_dim=hidden_dim, num_layers=3, time_dependent=True)
        # Measure pure 200 MLP fwd+bwd calls (100 steps * 2 stages)
        z_in = z0.detach().requires_grad_(True)
        ts_mlp = []
        for _ in range(5):
            t0 = time.perf_counter()
            for s in range(200):
                out = vf(z_in, 0.1)
                g_z, *_ = torch.autograd.grad(out.sum(), [z_in] + list(vf.parameters()), retain_graph=False)
            ts_mlp.append((time.perf_counter() - t0) * 1e3)

        # Measure full AdaMem Discrete Adjoint forward+backward step
        ts_full = []
        for _ in range(5):
            t0 = time.perf_counter()
            traj = adamem_integrate(
                vf, z0, t_grid, beta=0.80, tol=1e-3, K_init=8, K_min=4, K_max=32,
                adjoint_mode="discrete", parameters=tuple(vf.parameters())
            )
            torch.mean(traj ** 2).backward()
            ts_full.append((time.perf_counter() - t0) * 1e3)

        mlp_ms = float(statistics.median(ts_mlp))
        full_ms = float(statistics.median(ts_full))
        mlp_share = min(100.0, 100.0 * mlp_ms / full_ms)
        breakdown.append({
            "hidden_dim": hidden_dim,
            "mlp_200_fwd_bwd_ms": mlp_ms,
            "full_adamem_fwd_bwd_ms": full_ms,
            "mlp_vjp_share_pct": mlp_share,
            "etd_and_control_share_pct": max(0.0, 100.0 - mlp_share),
        })
        print(f"  H={hidden_dim:3d} (N=100,B=16,d=4): MLP(fwd+VJP)={mlp_ms:5.1f}ms vs FullAdaMem={full_ms:5.1f}ms -> MLP share={mlp_share:4.1f}%")

    print(f"  Rust dyadic_generate speedup over NumPy/SciPy: {soe_speedup:.1f}x ({statistics.median(t_rs_soe):.2f}us vs {statistics.median(t_py_soe):.2f}us)")
    return {
        "soe_setup_rust_us": float(statistics.median(t_rs_soe)),
        "soe_setup_python_us": float(statistics.median(t_py_soe)),
        "soe_setup_rust_speedup": soe_speedup,
        "neural_step_breakdown": breakdown,
    }


def main():
    print("=" * 95)
    print("PHASE XI-F: END-TO-END NEURAL TRAINING BENCHMARKS")
    print("=" * 95)
    print(f"Device: CPU ({platform.processor()}), CUDA available: {torch.cuda.is_available()}, Threads: {torch.get_num_threads()}")

    t1 = run_task1_duffing_neural()
    t2 = run_task2_learnable_beta()
    t3 = run_task3_rust_boundary_audit()

    payload = {
        "metadata": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "cpu_threads": int(torch.get_num_threads()),
            "rust_available": bool(RUST_AVAILABLE),
        },
        "task1_duffing_neural_training": t1,
        "task2_learnable_beta_recovery": t2,
        "task3_rust_boundary_breakdown": t3,
    }

    os.makedirs("results", exist_ok=True)
    os.makedirs("paper/figures", exist_ok=True)
    with open("results/phase11f_neural_training.json", "w") as fp:
        json.dump(payload, fp, indent=2)

    # Light-mode 4-panel Publication Figure
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))
    fig.patch.set_facecolor("white")
    for ax in axes.flat:
        ax.set_facecolor("white")
        ax.grid(True, which="both", ls=":", color="#cbd5e1", alpha=0.6)
        ax.tick_params(colors="#1e293b", which="both")
        for sp_line in ax.spines.values():
            sp_line.set_color("#94a3b8")

    # Panel A: Training Loss Curves (Task 1)
    ax = axes[0, 0]
    styles = {
        "DirectAutograd_FixedK16": ("--", "#475569", "Direct Autograd Fixed K=16"),
        "DirectAutograd_FixedK32": ("-", "#0f172a", "Direct Autograd Fixed K=32"),
        "Adaptive_DiscreteAdjoint": ("-", "#2563eb", "Adaptive Discrete Adjoint"),
        "Adaptive_ContinuousAdjoint": ("-.", "#d97706", "Adaptive Legacy Continuous"),
        "Adaptive_NaiveNoJump": (":", "#dc2626", "Adaptive Naive No-Jump"),
        "DirectAutograd_FullHistory": ("--", "#059669", "Full-History ABM"),
    }
    epochs_1 = np.arange(1, 41)
    for m, (ls, col, lbl) in styles.items():
        ax.semilogy(epochs_1, t1[m]["mean_loss_curve"], ls=ls, color=col, lw=1.8, label=lbl)
    ax.set_title("A. Duffing Neural FDE Training Convergence (3 Seeds)", color="#0f172a", fontweight="bold", fontsize=11)
    ax.set_xlabel("Adam Epoch", color="#1e293b")
    ax.set_ylabel("Mean Training MSE", color="#1e293b")
    ax.legend(facecolor="white", edgecolor="#cbd5e1", fontsize=8.2)

    # Panel B: Optimizer Step Time vs Live Forward Tensor Storage (Task 1)
    ax = axes[0, 1]
    short_names = {
        "DirectAutograd_FixedK16": "Auto K=16",
        "DirectAutograd_FixedK32": "Auto K=32",
        "Adaptive_DiscreteAdjoint": "AdaMem\nDiscrete",
        "Adaptive_ContinuousAdjoint": "AdaMem\nCont.",
        "Adaptive_NaiveNoJump": "Naive\nNo-Jump",
        "DirectAutograd_FullHistory": "Full-Hist\nABM",
    }
    m_keys = list(short_names.keys())
    x = np.arange(len(m_keys))
    step_ms = [t1[k]["step_ms_median"] for k in m_keys]
    mem_kb = [t1[k]["live_fwd_kb"] for k in m_keys]
    ax2 = ax.twinx()
    b1 = ax.bar(x - 0.18, step_ms, width=0.35, color="#2563eb", edgecolor="#1e3a8a", label="Step Time (ms)")
    b2 = ax2.bar(x + 0.18, mem_kb, width=0.35, color="#f59e0b", edgecolor="#92400e", label="Live Fwd Tensors (KB)")
    ax.set_xticks(x)
    ax.set_xticklabels([short_names[k] for k in m_keys], color="#1e293b", fontsize=8.5)
    ax.set_ylabel("Step Time (ms)", color="#1e3a8a")
    ax2.set_ylabel("Retained Tensor Memory (KB)", color="#92400e")
    ax.set_title("B. Optimizer Step Time vs Forward Retained Memory", color="#0f172a", fontweight="bold", fontsize=11)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", facecolor="white", edgecolor="#cbd5e1", fontsize=8.2)

    # Panel C: Learnable beta Recovery Curves (Task 2)
    ax = axes[1, 0]
    ep2 = np.arange(1, 51)
    ax.plot(ep2, t2["DirectAutograd_FixedK24"]["mean_beta_curve"], "-", color="#0f172a", lw=2.0, label="Direct Autograd Fixed K=24")
    ax.plot(ep2, t2["Adaptive_DiscreteAdjoint"]["mean_beta_curve"], "--", color="#2563eb", lw=2.0, label="Adaptive Discrete Adjoint")
    ax.plot(ep2, t2["Adaptive_ContinuousAdjoint"]["mean_beta_curve"], ":", color="#dc2626", lw=2.0, label="Adaptive Continuous Adjoint")
    ax.axhline(0.72, color="#059669", ls="-.", lw=1.4, label="True beta* = 0.72")
    ax.set_title("C. Joint Neural Residual + Fractional Order Recovery", color="#0f172a", fontweight="bold", fontsize=11)
    ax.set_xlabel("Adam Epoch", color="#1e293b")
    ax.set_ylabel("Learned Fractional Order beta", color="#1e293b")
    ax.legend(facecolor="white", edgecolor="#cbd5e1", fontsize=8.5)

    # Panel D: Neural Step Cost Breakdown (Task 3)
    ax = axes[1, 1]
    hs = [str(b["hidden_dim"]) for b in t3["neural_step_breakdown"]]
    mlp_pct = [b["mlp_vjp_share_pct"] for b in t3["neural_step_breakdown"]]
    etd_pct = [b["etd_and_control_share_pct"] for b in t3["neural_step_breakdown"]]
    xh = np.arange(len(hs))
    ax.bar(xh, mlp_pct, width=0.5, color="#2563eb", edgecolor="#1e3a8a", label="PyTorch MLP Eval + VJP Share (%)")
    ax.bar(xh, etd_pct, bottom=mlp_pct, width=0.5, color="#cbd5e1", edgecolor="#475569", label="ETD Ops + Control + Python Overhead (%)")
    for xi, mp in enumerate(mlp_pct):
        ax.text(xi, mp / 2.0, f"{mp:.1f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=9.5)
    ax.set_xticks(xh)
    ax.set_xticklabels([f"H={h}" for h in hs], color="#1e293b", fontsize=9.5)
    ax.set_ylim(0, 108)
    ax.set_title("D. Why Rust 105x Does Not Transfer: Neural Step Breakdown", color="#0f172a", fontweight="bold", fontsize=11)
    ax.set_ylabel("Share of Forward+Backward Time (%)", color="#1e293b")
    ax.legend(facecolor="white", edgecolor="#cbd5e1", fontsize=8.5)

    plt.tight_layout()
    plt.savefig("results/phase11f_neural_training.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.savefig("paper/figures/phase11f_neural_training.png", dpi=300, bbox_inches="tight", facecolor="white")
    print("\nSaved results/phase11f_neural_training.json and light-mode figures.")


if __name__ == "__main__":
    main()
