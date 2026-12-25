"""
State transition operators and adjoint jump maps for dynamic memory adaptation.

Mathematical Derivation:
Each auxiliary state represents a projection of past history f(t - \tau) against e^{-\lambda_k \tau}:
    m_k(t) = \int_0^t e^{-\lambda_k \tau} f(t - \tau) d\tau

When transitioning from K^- modes with decay rates \lambda^- to K^+ modes with \lambda^+,
we find the linear operator R \in \mathbb{R}^{K^+ \times K^-} such that:
    e^{-\lambda_j^+ \tau} \approx \sum_{k=1}^{K^-} R_{j, k} e^{-\lambda_k^- \tau}

Using the L_2([0, \infty)) inner product:
    \langle e^{-a \tau}, e^{-b \tau} \rangle = \int_0^\infty e^{-(a+b)\tau} d\tau = \frac{1}{a + b}

This yields the Cauchy-Gram system:
    G^-_{k, l} = \frac{1}{\lambda_k^- + \lambda_l^-} \in \mathbb{R}^{K^- \times K^-}
    H_{j, k} = \frac{1}{\lambda_j^+ + \lambda_k^-} \in \mathbb{R}^{K^+ \times K^-}
    R = H (G^- + \sigma I)^{-1}

Consequently:
    Forward Transition:  m^+ = R m^-
    Adjoint Transition:  \lambda^- = R^T \lambda^+
"""

import numpy as np
import torch
from typing import Callable, Tuple, Union

from core.rust_backend import RUST_AVAILABLE, _adamem_rs


def _can_use_rust_cpu(tensor: torch.Tensor, ref: torch.Tensor) -> bool:
    return (
        RUST_AVAILABLE
        and tensor.device.type == "cpu"
        and ref.device.type == "cpu"
        and tensor.dtype == torch.float64
    )


def _apply_rust_transition(
    vec: torch.Tensor,
    R: torch.Tensor,
    rust_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
) -> torch.Tensor:
    orig_shape = vec.shape
    k_in = orig_shape[-1]
    vec_2d = np.ascontiguousarray(vec.detach().reshape(-1, k_in).numpy(), dtype=np.float64)
    r_2d = np.ascontiguousarray(R.detach().to(dtype=torch.float64).numpy(), dtype=np.float64)
    out_2d = rust_fn(vec_2d, r_2d)
    out_shape = orig_shape[:-1] + (out_2d.shape[-1],)
    return torch.from_numpy(np.array(out_2d, dtype=np.float64)).reshape(out_shape)


def _finite_horizon_gram(
    l_a: torch.Tensor,
    l_b: torch.Tensor,
    horizon: float,
) -> torch.Tensor:
    """Computes <e^{-l_a s}, e^{-l_b s}>_{L2([0, horizon])} = (1 - e^{-(l_a+l_b) t}) / (l_a+l_b)."""
    s = l_a.unsqueeze(1) + l_b.unsqueeze(0)
    st = s * horizon
    small = st < 1e-6
    taylor = horizon * (1.0 - 0.5 * st + (st ** 2) / 6.0 - (st ** 3) / 24.0)
    exact = (1.0 - torch.exp(-st)) / torch.where(small, torch.ones_like(s), s)
    return torch.where(small, taylor, exact)


def compute_projection_matrix(
    lambdas_old: Union[np.ndarray, torch.Tensor],
    lambdas_new: Union[np.ndarray, torch.Tensor],
    regularization: float = 1e-8,
    horizon: Union[float, None] = None,
) -> torch.Tensor:
    """
    Computes the optimal least-squares transition matrix R: R^{K^-} -> R^{K^+}.

    Args:
        lambdas_old: Decay rates of old memory representation \lambda^-, shape (K^-).
        lambdas_new: Decay rates of new memory representation \lambda^+, shape (K^+).
        regularization: Ridge parameter \sigma for numerical stability (relative to max(diag(G)) when horizon is given).
        horizon: Optional finite history support [0, horizon] (recommended: transition time t_j).
            When None, falls back to L2([0, inf)) Cauchy-Gram inner products.

    Returns:
        R: Transition matrix of shape (K^+, K^-) as a PyTorch tensor (float64).
    """
    if RUST_AVAILABLE:
        old_is_cpu = isinstance(lambdas_old, np.ndarray) or lambdas_old.device.type == "cpu"
        new_is_cpu = isinstance(lambdas_new, np.ndarray) or lambdas_new.device.type == "cpu"
        if old_is_cpu and new_is_cpu:
            old_np = np.ascontiguousarray(
                lambdas_old if isinstance(lambdas_old, np.ndarray) else lambdas_old.detach().numpy(),
                dtype=np.float64,
            )
            new_np = np.ascontiguousarray(
                lambdas_new if isinstance(lambdas_new, np.ndarray) else lambdas_new.detach().numpy(),
                dtype=np.float64,
            )
            h_val = float(horizon) if (horizon is not None and horizon > 0.0) else None
            r_np = _adamem_rs.compute_projection_matrix(old_np, new_np, float(regularization), h_val)
            return torch.from_numpy(np.array(r_np, dtype=np.float64))

    if isinstance(lambdas_old, np.ndarray):
        l_old = torch.tensor(lambdas_old, dtype=torch.float64)
    else:
        l_old = lambdas_old.to(dtype=torch.float64)

    if isinstance(lambdas_new, np.ndarray):
        l_new = torch.tensor(lambdas_new, dtype=torch.float64)
    else:
        l_new = lambdas_new.to(dtype=torch.float64)

    K_old = l_old.shape[0]
    if horizon is not None and horizon > 0.0:
        G = _finite_horizon_gram(l_old, l_old, float(horizon))
        H = _finite_horizon_gram(l_new, l_old, float(horizon))
        dmax = max(float(torch.max(torch.diag(G)).item()), 1e-15)
        reg_eye = (regularization * dmax) * torch.eye(K_old, dtype=torch.float64, device=l_old.device)
    else:
        G = 1.0 / (l_old.unsqueeze(1) + l_old.unsqueeze(0))
        H = 1.0 / (l_new.unsqueeze(1) + l_old.unsqueeze(0))
        reg_eye = regularization * torch.eye(K_old, dtype=torch.float64, device=l_old.device)

    G_reg = G + reg_eye
    R = torch.linalg.solve(G_reg, H.T).T

    return R


def apply_state_transition(
    m_old: torch.Tensor,
    R: torch.Tensor,
) -> torch.Tensor:
    """
    Applies forward memory state transition: m^+ = R m^-.

    Args:
        m_old: Old memory state vector, shape (..., K^-).
        R: Transition matrix, shape (K^+, K^-).

    Returns:
        m_new: New memory state vector, shape (..., K^+).
    """
    # Matrix multiplication on the last dimension: (..., K^-) @ (K^+, K^-)^T => (..., K^+)
    if _can_use_rust_cpu(m_old, R) and not m_old.requires_grad and not R.requires_grad:
        return _apply_rust_transition(m_old, R, _adamem_rs.apply_state_transition)
    return torch.matmul(m_old, R.T.to(m_old.dtype))


def apply_adjoint_transition(
    lambda_new: torch.Tensor,
    R: torch.Tensor,
) -> torch.Tensor:
    """
    Applies backward adjoint transition: \lambda^- = R^T \lambda^+.

    Args:
        lambda_new: Adjoint state vector after transition, shape (..., K^+).
        R: Transition matrix, shape (K^+, K^-).

    Returns:
        lambda_old: Adjoint state vector before transition, shape (..., K^-).
    """
    # lambda^- = lambda^+ @ R => shape (..., K^-)
    if _can_use_rust_cpu(lambda_new, R) and not lambda_new.requires_grad and not R.requires_grad:
        return _apply_rust_transition(lambda_new, R, _adamem_rs.apply_adjoint_transition)
    return torch.matmul(lambda_new, R.to(lambda_new.dtype))
