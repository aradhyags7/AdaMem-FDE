"""
Bridge to the compiled Rust numerical engine (`_adamem_rs`).

Provides safe runtime detection and helper utilities to dispatch supported
analytical dynamical systems and core SOE/projection/mesh operations to the
native Rust backend while preserving transparent pure-Python/PyTorch fallbacks.
"""

from typing import Any, Callable, Dict, Optional, Tuple

try:
    import _adamem_rs  # type: ignore

    RUST_AVAILABLE = True
except ImportError:
    _adamem_rs = None
    RUST_AVAILABLE = False


def resolve_builtin_system(f: Callable[..., Any]) -> Optional[Tuple[str, Dict[str, float]]]:
    """
    Maps a bound `.rhs` method on a standard benchmark system in `benchmarks.systems`
    to `(system_name, system_params)` for zero-callback pure-Rust execution.
    Returns `None` for custom Python callables or PyTorch `nn.Module` vector fields.
    """
    if not RUST_AVAILABLE:
        return None
    owner = getattr(f, "__self__", None)
    func_name = getattr(f, "__name__", None)
    if owner is None or func_name != "rhs":
        return None

    cls = type(owner)
    mod = getattr(cls, "__module__", "")
    if mod != "benchmarks.systems":
        return None

    name = cls.__name__
    if name == "MittagLefflerDecay":
        return ("mittag_leffler", {"decay_rate": float(owner.decay_rate)})
    if name == "FractionalDuffing":
        return (
            "duffing",
            {
                "alpha": float(owner.alpha),
                "mu": float(owner.mu),
                "delta": float(owner.delta),
                "gamma": float(owner.gamma),
                "omega": float(owner.omega),
            },
        )
    if name == "FractionalVanDerPol":
        return ("van_der_pol", {"mu": float(owner.mu)})
    if name == "FractionalLorenz":
        return (
            "lorenz",
            {
                "sigma": float(owner.sigma),
                "rho": float(owner.rho),
                "beta_l": float(owner.beta_L),
            },
        )
    if name == "FractionalFitzHughNagumo":
        return (
            "fitzhugh_nagumo",
            {
                "a": float(owner.a),
                "b": float(owner.b),
                "tau": float(owner.tau),
                "i_ext": float(owner.i_ext),
            },
        )
    if name == "MultiscaleTransient":
        return (
            "multiscale_transient",
            {
                "decay_rate": float(owner.decay_rate),
                "burst_amp": float(owner.burst_amp),
                "burst_center": float(owner.burst_center),
                "burst_width": float(owner.burst_width),
                "burst_freq": float(owner.burst_freq),
            },
        )
    return None
