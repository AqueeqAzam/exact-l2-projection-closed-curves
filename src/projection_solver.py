"""
Exact L² Projection onto the Closure Manifold (Algorithm 1).

Reference:
    Azam, "An Exact L² Projection for Closed Planar Curves with Analytical
    Adjoint and Application to Airfoil Optimization", Proc. R. Soc. A, 2026.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Tuple


@dataclass
class SolverStats:
    """Convergence statistics from the projection solver."""
    converged: bool = False
    outer_iters: int = 0
    inner_iters: int = 0
    F_history: np.ndarray = field(default_factory=lambda: np.array([]))
    lambda_history: np.ndarray = field(default_factory=lambda: np.array([]))
    final_F_norm: float = 0.0


def projection_solver(
    psi_tilde: np.ndarray,
    M: Optional[int] = None,
    tol_psi: float = 1e-6,
    tol_F: float = 1e-12,
    max_outer: int = 50,
    max_inner: int = 200,
    delta: float = 1e-6,
    verbose: bool = False,
) -> Tuple[np.ndarray, np.ndarray, SolverStats]:
    """
    Exact L² projection of a tangent-angle perturbation onto the closure manifold.

    Implements Algorithm 1: a nested fixed-point-Newton solver for the KKT system.

    Parameters
    ----------
    psi_tilde : np.ndarray, shape (M,)
        Input perturbation (must have zero mean).
    M : int, optional
        Number of discretisation points. Inferred if None.
    tol_psi : float
        Inner fixed-point tolerance (default 1e-6).
    tol_F : float
        Outer Newton tolerance (default 1e-12).
    max_outer : int
        Maximum Newton iterations.
    max_inner : int
        Maximum fixed-point iterations per Newton step.
    delta : float
        Denominator clamping threshold.
    verbose : bool
        If True, print convergence history.

    Returns
    -------
    psi : np.ndarray
        Projected perturbation (closed curve).
    lambda_ : np.ndarray
        Lagrange multipliers [λ₁, λ₂].
    stats : SolverStats
        Convergence statistics.
    """
    if M is None:
        M = len(psi_tilde)

    psi_tilde = np.asarray(psi_tilde, dtype=np.float64).ravel()
    if len(psi_tilde) != M:
        raise ValueError(f"psi_tilde length {len(psi_tilde)} != M ({M})")

    # Grid and quadrature
    s = np.linspace(0, 2 * np.pi, M, endpoint=False)
    ds = 2 * np.pi / M

    # Initialise (lines 2-3 of Algorithm 1)
    lambda_ = np.zeros(2)
    psi = psi_tilde.copy()

    F_history = np.zeros(max_outer)
    lambda_history = np.zeros((max_outer, 2))
    total_inner = 0
    converged = False

    if verbose:
        print("=" * 62)
        print("  PROJECTION SOLVER (Algorithm 1)")
        print(f"  M = {M}, tol_psi = {tol_psi:.1e}, tol_F = {tol_F:.1e}")
        print("=" * 62)
        print(f"  {'Outer':>5s} | {'‖F(λ)‖₂':>10s} | {'λ₁':>9s} | {'λ₂':>9s} | {'Inner':>5s}")
        print("-" * 62)

    # Outer Newton loop
    for outer in range(max_outer):
        # --- Inner fixed-point iteration ---
        damped = False
        for inner in range(max_inner):
            psi_old = psi
            theta = s + psi_old

            # T_λ operator (Eq. 14)
            psi_new = psi_tilde + lambda_[0] * np.sin(theta) - lambda_[1] * np.cos(theta)

            # Contractivity check (Eqs. 15-16)
            D = lambda_[0] * np.cos(theta) + lambda_[1] * np.sin(theta)
            kappa = np.max(np.abs(D))

            # Damping (Remark 1)
            if kappa > 0.95:
                alpha = 1.0 / max(1.0, kappa)
                psi_new = (1.0 - alpha) * psi_old + alpha * psi_new
                damped = True

            psi = psi_new
            if np.max(np.abs(psi - psi_old)) < tol_psi:
                break

        total_inner += inner + 1

        # --- Closure residuals (Eqs. 9-10) ---
        theta = s + psi
        r1 = ds * np.sum(np.cos(theta))
        r2 = ds * np.sum(np.sin(theta))
        F_norm = np.sqrt(r1**2 + r2**2)

        F_history[outer] = F_norm
        lambda_history[outer] = lambda_

        if verbose:
            msg = f"   {outer:3d}  |  {F_norm:10.3e}  | {lambda_[0]:+9.6f} | {lambda_[1]:+9.6f} |  {inner+1:3d}"
            if damped and inner > 0:
                msg += " (damped)"
            print(msg)

        # --- Convergence check (line 9) ---
        if F_norm < tol_F:
            converged = True
            break

        # --- Assemble Newton matrix K (Eqs. 20-22) ---
        D = lambda_[0] * np.cos(theta) + lambda_[1] * np.sin(theta)
        d = 1.0 - D
        d_hat = np.sign(d) * np.maximum(np.abs(d), delta)

        sin_t = np.sin(theta)
        cos_t = np.cos(theta)

        K11 = ds * np.sum(sin_t**2 / d_hat)
        K12 = -ds * np.sum(sin_t * cos_t / d_hat)
        K22 = ds * np.sum(cos_t**2 / d_hat)

        K = np.array([[K11, K12], [K12, K22]])

        # --- Newton update (Eqs. 18-19) ---
        rhs = np.array([r1, r2])
                # Solve with regularisation for robustness
        try:
            delta_lambda = np.linalg.solve(K, rhs)
        except np.linalg.LinAlgError:
            # Add small regularisation if K is near-singular
            reg = 1e-10 * np.eye(2)
            delta_lambda = np.linalg.solve(K + reg, rhs)
        lambda_ = lambda_ + delta_lambda

    stats = SolverStats(
        converged=converged,
        outer_iters=outer + 1,
        inner_iters=total_inner,
        F_history=F_history[:outer + 1],
        lambda_history=lambda_history[:outer + 1],
        final_F_norm=F_norm,
    )

    if verbose:
        print("-" * 62)
        if converged:
            print(f"  CONVERGED in {outer+1} outer, {total_inner} total inner iterations.")
        else:
            print(f"  DID NOT CONVERGE. Final ‖F‖ = {F_norm:.3e}")
        print(f"  Final λ = [{lambda_[0]:+.10f}, {lambda_[1]:+.10f}]")
        print("=" * 62 + "\n")

    return psi, lambda_, stats


# Quick self-test
if __name__ == "__main__":
    M = 512
    rng = np.random.default_rng(42)
    s = np.linspace(0, 2 * np.pi, M, endpoint=False)
    psi_tilde = rng.standard_normal(M)
    psi_tilde -= psi_tilde.mean()

    psi, lam, stats = projection_solver(psi_tilde, verbose=True)

    theta = s + psi
    ReC = (2 * np.pi / M) * np.sum(np.cos(theta))
    ImC = (2 * np.pi / M) * np.sum(np.sin(theta))
    print(f"Closure residual: ‖C‖ = {np.sqrt(ReC**2 + ImC**2):.2e}")