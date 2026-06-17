"""
Analytical differential of the projection operator (Corollary 1).

Computes the gradient of a downstream functional J(ψ) with respect to
the pre-projection perturbation ψ̃. Requires only a single 2×2 linear
solve, independent of the number of forward iterations.
"""

import numpy as np


def analytical_adjoint(
    psi: np.ndarray,
    theta: np.ndarray,
    D: np.ndarray,
    psi_bar: np.ndarray,
    M: int,
    delta: float = 1e-6,
) -> np.ndarray:
    """
    Analytical adjoint of the projection operator.

    Implements Corollary 1: given the adjoint source ψ̄ = ∇_ψ J(ψ),
    computes the gradient of J ∘ P with respect to ψ̃ in O(M) operations.

    Parameters
    ----------
    psi : np.ndarray, shape (M,)
        Projected perturbation at the solution.
    theta : np.ndarray, shape (M,)
        Tangent angle θ(s) = s + ψ(s).
    D : np.ndarray, shape (M,)
        D(s) = λ₁ cos(θ) + λ₂ sin(θ) at the solution.
    psi_bar : np.ndarray, shape (M,)
        Adjoint source: gradient of J with respect to ψ.
    M : int
        Number of discretisation points.
    delta : float
        Denominator clamping threshold (default 1e-6).

    Returns
    -------
    dpsi_dpsi_tilde : np.ndarray, shape (M,)
        Gradient of J with respect to ψ̃.
    """
    ds = 2 * np.pi / M

    # Signed clamping (same as forward solver)
    d = 1.0 - D
    d_hat = np.sign(d) * np.maximum(np.abs(d), delta)

    sin_t = np.sin(theta)
    cos_t = np.cos(theta)

    # Assemble 2×2 matrix K (Eqs. 20-22)
    K11 = ds * np.sum(sin_t**2 / d_hat)
    K12 = -ds * np.sum(sin_t * cos_t / d_hat)
    K22 = ds * np.sum(cos_t**2 / d_hat)
    K = np.array([[K11, K12], [K12, K22]])

    # Right-hand side from adjoint source
    b1 = ds * np.sum(psi_bar * sin_t / d_hat)
    b2 = -ds * np.sum(psi_bar * cos_t / d_hat)
    b = np.array([b1, b2])

    # Solve 2×2 system for μ
    mu = np.linalg.solve(K, b)

    # Pointwise formula (Eq. 25)
    dpsi_dpsi_tilde = (psi_bar - mu[0] * sin_t + mu[1] * cos_t) / d_hat

    return dpsi_dpsi_tilde