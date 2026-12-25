"""
Phase XIII-K: Unified Non-Clairvoyant Automatic Solver Selector.

Selects an appropriate fractional solver configuration using ONLY problem inputs
known before execution (beta, dt, N, d, target tolerance, runtime mode) — NEVER
using future trajectories or oracle timing!
"""

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class SolverRecommendation:
    backend: str
    solver: str
    level: int
    macro_m: int
    local_steps: int
    use_multirate: bool
    use_graded_startup: bool
    reason: str
    warning: str = ""


def select_solver(
    beta: float,
    dt: float,
    n_steps: int,
    state_dim: int = 2,
    tol: float = 1e-6,
    batch_size: int = 1,
    require_autograd: bool = False,
) -> SolverRecommendation:
    """
    Non-clairvoyant automatic solver selector validated by Phase XII & XIII benchmarks:
    - beta <= 0.025: flags float64 startup resolution limit explicitly.
    - 0.025 < beta < 0.25: recommends geometric-startup product-trapezoidal mesh
      (avoids power-graded IEEE-754 underflow and uniform-mesh boundary-layer failure).
    - Short horizons (N < 256): explicit fixed-memory Hybrid+IR fallback (no adaptation overhead).
    - Tight tolerances / large K (tol <= 1e-7 or N >= 20000): Rust MultirateHybridSolver
      (1.65x-2.74x faster than single-rate Hybrid+IR at <= 2e-7 diff!).
    - Moderate tolerances (tol > 1e-7): Rust Fixed Hybrid+IR L1 (K=17, fastest Pareto choice).
    - Differentiable PyTorch Neural FDE training: smooth-gated / frozen-schedule exact
      discrete adjoint with Revolve checkpointing when N >= 250.
    """
    if require_autograd:
        if n_steps >= 250:
            return SolverRecommendation(
                backend="pytorch",
                solver="discrete_etd_rk2_revolve",
                level=1,
                macro_m=1,
                local_steps=8,
                use_multirate=False,
                use_graded_startup=beta < 0.25,
                reason="Long-horizon neural training: exact discrete adjoint + Revolve checkpointing saves 11x-50x replay RAM.",
            )
        return SolverRecommendation(
            backend="pytorch",
            solver="smooth_gated_hybrid_autograd",
            level=1,
            macro_m=1,
            local_steps=8,
            use_multirate=False,
            use_graded_startup=beta < 0.25,
            reason="Short/medium neural training: smooth-gated direct/discrete autograd avoids schedule cliffs and is fastest when graph fits in RAM.",
        )

    if beta <= 0.025:
        return SolverRecommendation(
            backend="python_ref",
            solver="geometric_startup_trap",
            level=2,
            macro_m=1,
            local_steps=8,
            use_multirate=False,
            use_graded_startup=True,
            reason="Extreme low fractional order requires geometric startup mesh.",
            warning="beta <= 0.025 exhibits severe t^beta initial layer below 1e-12 in float64; consider analytical tau=t^beta reformulation.",
        )

    if beta < 0.25:
        return SolverRecommendation(
            backend="python_ref",
            solver="geometric_startup_trap",
            level=2,
            macro_m=1,
            local_steps=8,
            use_multirate=False,
            use_graded_startup=True,
            reason="Low-order regime (0.025 < beta < 0.25): geometric startup eliminates power-graded underflow and cuts interior error 16x-33x vs uniform Hybrid+IR.",
        )

    if n_steps < 256:
        return SolverRecommendation(
            backend="rust",
            solver="hybrid_local_distant_ir",
            level=1,
            macro_m=1,
            local_steps=8,
            use_multirate=False,
            use_graded_startup=False,
            reason="Short horizon (N < 256): explicit fixed-memory Hybrid+IR fallback avoids adaptation/macro-step overhead.",
        )

    if tol <= 1e-7 or (n_steps >= 20000 and tol <= 1e-6) or state_dim >= 32:
        lv = 3 if tol <= 1e-9 else 2
        mm = 32 if (lv >= 3 and n_steps >= 50000) else 16
        return SolverRecommendation(
            backend="rust",
            solver="multirate_hybrid_ir",
            level=lv,
            macro_m=mm,
            local_steps=8,
            use_multirate=True,
            use_graded_startup=False,
            reason=f"Tight-tolerance / long-horizon / high-dim regime: Candidate B multirate delivers 1.65x-2.74x speedup over fixed Hybrid+IR (batch={batch_size} uses zero-copy GIL-free API).",
        )

    return SolverRecommendation(
        backend="rust",
        solver="hybrid_local_distant_ir",
        level=1,
        macro_m=1,
        local_steps=8,
        use_multirate=False,
        use_graded_startup=False,
        reason="Moderate-tolerance regime: fixed Hybrid+IR L1 (K=17) sits on the Pareto optimum (1.68x-1.91x faster and more accurate than GL-4 K=64).",
    )


def recommendation_to_dict(rec: SolverRecommendation) -> Dict:
    return rec.__dict__.copy()
