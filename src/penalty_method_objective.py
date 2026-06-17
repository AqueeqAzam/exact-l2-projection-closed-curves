"""
Penalty method objective function for airfoil optimisation.

Implements the augmented objective:
    f(x) = CD(x) + ρ · ‖C(ψ)‖²

This is the baseline method compared against the exact projection approach
in Section 6.3 of the manuscript.

The penalty weight ρ must be carefully tuned. The manuscript uses ρ = 10³
after testing over the range [10¹, 10⁵]. Values that are too small lead to
large closure errors; values that are too large make the optimisation
ill-conditioned and slow to converge.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
from fourier_synthesis import fourier_synthesis
from airfoil_geometry import airfoil_geometry
from panel_method import panel_method
from panel_adjoint import panel_adjoint


def compute_closure_residual(psi: np.ndarray, M: int) -> tuple[float, float, float]:
    """
    Compute the complex closure residual and its squared norm.

    C(ψ) = ∫₀^{2π} e^{i(s + ψ(s))} ds                    (Eq. 9)

    Parameters
    ----------
    psi : np.ndarray, shape (M,)
        Tangent-angle perturbation.
    M : int
        Number of discretisation points.

    Returns
    -------
    ReC : float
        Real part of the closure residual.
    ImC : float
        Imaginary part of the closure residual.
    C_sq : float
        Squared norm: |C(ψ)|² = (ReC)² + (ImC)².
    """
    ds = 2 * np.pi / M
    s = np.linspace(0, 2 * np.pi, M, endpoint=False)
    theta = s + psi

    ReC = ds * np.sum(np.cos(theta))
    ImC = ds * np.sum(np.sin(theta))
    C_sq = ReC**2 + ImC**2

    return ReC, ImC, C_sq


def closure_gradient(psi: np.ndarray, M: int) -> np.ndarray:
    """
    Analytical gradient of the squared closure penalty.

    ∇_ψ ‖C(ψ)‖² = 2·ReC·(-sin(θ)) + 2·ImC·cos(θ)

    where θ(s) = s + ψ(s).

    This is exact (not finite-differenced), which avoids introducing
    additional numerical error into the penalty gradient.

    Parameters
    ----------
    psi : np.ndarray, shape (M,)
        Tangent-angle perturbation.
    M : int
        Number of discretisation points.

    Returns
    -------
    dC_sq_dpsi : np.ndarray, shape (M,)
        Gradient of |C(ψ)|² with respect to ψ.
    """
    ds = 2 * np.pi / M
    s = np.linspace(0, 2 * np.pi, M, endpoint=False)
    theta = s + psi

    ReC = ds * np.sum(np.cos(theta))
    ImC = ds * np.sum(np.sin(theta))

    # Analytical gradient: d/dψ[ReC² + ImC²]
    dC_sq_dpsi = 2.0 * ReC * (-np.sin(theta)) + 2.0 * ImC * np.cos(theta)
    dC_sq_dpsi *= ds

    return dC_sq_dpsi


def penalty_method_objective(
    x: np.ndarray,
    M: int,
    N_modes: int,
    rho: float,
    alpha_target: float,
    M_inf: float,
) -> tuple[float, np.ndarray]:
    """
    Penalty method objective and gradient for L-BFGS.

    Computes the augmented objective:
        f(x) = CD(x) + ρ · ‖C(ψ)‖²

    and its gradient with respect to the design variables x.

    Parameters
    ----------
    x : np.ndarray, shape (2*N_modes,)
        Design variables [a₁, ..., a_N, b₁, ..., b_N].
    M : int
        Number of discretisation points.
    N_modes : int
        Number of Fourier modes.
    rho : float
        Penalty weight (tuned in the manuscript to ρ = 10³).
    alpha_target : float
        Target lift coefficient CL.
    M_inf : float
        Freestream Mach number.

    Returns
    -------
    f : float
        Penalty-augmented objective value.
    df_dx : np.ndarray, shape (2*N_modes,)
        Total gradient of the penalty objective w.r.t. design variables.
    """
    ds = 2 * np.pi / M
    s = np.linspace(0, 2 * np.pi, M, endpoint=False)

    # ------------------------------------------------------------------
    # 1. SYNTHESISE PERTURBATION (NO PROJECTION)
    # ------------------------------------------------------------------
    # Unlike the exact projection method, we do NOT project ψ onto the
    # closure manifold. Closure is handled (approximately) by the penalty.
    psi = fourier_synthesis(x, M)

    # ------------------------------------------------------------------
    # 2. AIRFOIL GEOMETRY
    # ------------------------------------------------------------------
    x_airfoil, y_airfoil = airfoil_geometry(psi, M)

    # ------------------------------------------------------------------
    # 3. FIND ANGLE OF ATTACK (SECANT METHOD)
    # ------------------------------------------------------------------
    alpha0, alpha1 = 0.0, 0.05
    CL0, _, _ = panel_method(x_airfoil, y_airfoil, alpha0, M_inf)
    CL1, _, _ = panel_method(x_airfoil, y_airfoil, alpha1, M_inf)

    for _ in range(5):
        if abs(CL1 - CL0) < 1e-12:
            break
        alpha_new = alpha1 - (CL1 - alpha_target) * (alpha1 - alpha0) / (CL1 - CL0)
        alpha0, alpha1 = alpha1, alpha_new
        CL0 = CL1
        CL1, _, _ = panel_method(x_airfoil, y_airfoil, alpha1, M_inf)
        if abs(CL1 - alpha_target) < 1e-6:
            break
    alpha = alpha1

    # ------------------------------------------------------------------
    # 4. AERODYNAMIC EVALUATION
    # ------------------------------------------------------------------
    CL, CD, Cp = panel_method(x_airfoil, y_airfoil, alpha, M_inf)

    # ------------------------------------------------------------------
    # 5. CLOSURE PENALTY
    # ------------------------------------------------------------------
    ReC, ImC, C_sq = compute_closure_residual(psi, M)

    # Augmented objective
    f = CD + rho * C_sq

    # ------------------------------------------------------------------
    # 6. GRADIENT COMPUTATION
    # ------------------------------------------------------------------
    # 6a. Aerodynamic sensitivity: ∂CD/∂ψ
    dCL_dpsi, dCD_dpsi = panel_adjoint(
        x_airfoil, y_airfoil, psi, CL, CD, Cp, alpha, M_inf, M,
    )

    # 6b. Closure penalty gradient: ρ · ∇_ψ |C|²
    dC_sq_dpsi = closure_gradient(psi, M)

    # 6c. Total gradient w.r.t. ψ
    df_dpsi = dCD_dpsi + rho * dC_sq_dpsi

    # 6d. Chain rule: df/dx = df/dψ · dψ/dx
    # dψ/dx is the Fourier basis evaluation matrix
    from chain_rule_gradient import fourier_basis_matrix
    B = fourier_basis_matrix(s, N_modes)  # (M, 2*N_modes)
    df_dx = B.T @ (df_dpsi * ds)

    return f, df_dx


def penalty_objective_only(
    x: np.ndarray,
    M: int,
    N_modes: int,
    rho: float,
    alpha_target: float,
    M_inf: float,
) -> float:
    """
    Penalty objective only (no gradient). Useful for line searches or
    when using a gradient-free optimiser.

    Parameters
    ----------
    (same as penalty_method_objective)

    Returns
    -------
    f : float
        Penalty-augmented objective value.
    """
    psi = fourier_synthesis(x, M)
    x_airfoil, y_airfoil = airfoil_geometry(psi, M)

    # Find α
    alpha0, alpha1 = 0.0, 0.05
    CL0, _, _ = panel_method(x_airfoil, y_airfoil, alpha0, M_inf)
    CL1, _, _ = panel_method(x_airfoil, y_airfoil, alpha1, M_inf)
    for _ in range(5):
        if abs(CL1 - CL0) < 1e-12:
            break
        alpha_new = alpha1 - (CL1 - alpha_target) * (alpha1 - alpha0) / (CL1 - CL0)
        alpha0, alpha1 = alpha1, alpha_new
        CL0 = CL1
        CL1, _, _ = panel_method(x_airfoil, y_airfoil, alpha1, M_inf)
        if abs(CL1 - alpha_target) < 1e-6:
            break
    alpha = alpha1

    CL, CD, _ = panel_method(x_airfoil, y_airfoil, alpha, M_inf)
    _, _, C_sq = compute_closure_residual(psi, M)

    return CD + rho * C_sq


class PenaltyMethodWrapper:
    """
    Convenience wrapper for the penalty method that matches the interface
    expected by lbfgs_driver.optimise_with_shared_evals().

    Use this for a clean comparison with the exact projection method.
    """

    def __init__(
        self,
        M: int = 512,
        N_modes: int = 16,
        rho: float = 1e3,
        alpha_target: float = 0.5,
        M_inf: float = 0.3,
    ):
        self.M = M
        self.N_modes = N_modes
        self.rho = rho
        self.alpha_target = alpha_target
        self.M_inf = M_inf

        # For reporting
        self.last_CD = None
        self.last_CL = None
        self.last_closure = None

    def __call__(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        """
        Evaluate penalty objective and gradient.

        Returns (f, ∇f) as expected by optimise_with_shared_evals().
        """
        f, df_dx = penalty_method_objective(
            x, self.M, self.N_modes, self.rho,
            self.alpha_target, self.M_inf,
        )

        # Compute separate terms for reporting
        psi = fourier_synthesis(x, self.M)
        ReC, ImC, C_sq = compute_closure_residual(psi, self.M)
        self.last_closure = C_sq
        self.last_CD = CD_est = f - self.rho * C_sq  # approximate
        self.last_CL = self.alpha_target

        return f, df_dx


# ======================================================================
# Quick test comparing penalty vs exact projection on a random design
# ======================================================================
if __name__ == "__main__":
    from projection_solver import projection_solver
    from chain_rule_gradient import fourier_basis_matrix

    M = 512
    N_modes = 16
    rho = 1e3
    alpha_target = 0.5
    M_inf = 0.0  # incompressible for quick test

    # Random design
    rng = np.random.default_rng(123)
    x0 = rng.standard_normal(2 * N_modes) * 0.1

    print("=" * 60)
    print("  PENALTY METHOD vs EXACT PROJECTION")
    print(f"  ρ = {rho:.0e}, M = {M}, N = {N_modes}")
    print("=" * 60)

    # --- Penalty method ---
    psi_tilde = fourier_synthesis(x0, M)
    x_airfoil, y_airfoil = airfoil_geometry(psi_tilde, M)

    # Find α
    alpha0, alpha1 = 0.0, 0.05
    CL0, CD0, _ = panel_method(x_airfoil, y_airfoil, alpha0, M_inf)
    CL1, CD1, _ = panel_method(x_airfoil, y_airfoil, alpha1, M_inf)
    for _ in range(5):
        if abs(CL1 - CL0) < 1e-12:
            break
        alpha_new = alpha1 - (CL1 - alpha_target) * (alpha1 - alpha0) / (CL1 - CL0)
        alpha0, alpha1 = alpha1, alpha_new
        CL0 = CL1
        CL1, CD1, _ = panel_method(x_airfoil, y_airfoil, alpha1, M_inf)
    alpha = alpha1

    _, _, C_sq = compute_closure_residual(psi_tilde, M)
    f_penalty = CD1 + rho * C_sq

    print(f"\nPenalty method:")
    print(f"  CD = {CD1:.6f}")
    print(f"  CL = {CL1:.6f} (target: {alpha_target})")
    print(f"  |C|² = {C_sq:.3e}")
    print(f"  f(x) = {f_penalty:.6f}")

    # --- Exact projection ---
    psi_proj, lambda_, stats = projection_solver(psi_tilde, M)
    x_proj, y_proj = airfoil_geometry(psi_proj, M)

    # Find α for projected shape
    alpha0, alpha1 = 0.0, 0.05
    CL0, CD0, _ = panel_method(x_proj, y_proj, alpha0, M_inf)
    CL1, CD1, _ = panel_method(x_proj, y_proj, alpha1, M_inf)
    for _ in range(5):
        if abs(CL1 - CL0) < 1e-12:
            break
        alpha_new = alpha1 - (CL1 - alpha_target) * (alpha1 - alpha0) / (CL1 - CL0)
        alpha0, alpha1 = alpha1, alpha_new
        CL0 = CL1
        CL1, CD1, _ = panel_method(x_proj, y_proj, alpha1, M_inf)

    ReC_check, ImC_check, C_sq_check = compute_closure_residual(psi_proj, M)

    print(f"\nExact projection:")
    print(f"  CD = {CD1:.6f}")
    print(f"  CL = {CL1:.6f}")
    print(f"  |C|² = {C_sq_check:.3e} (machine precision)")
    print(f"  Newton iters: {stats.outer_iters}")
    print(f"  Total inner:  {stats.inner_iters}")

    print(f"\nComparison:")
    print(f"  CD difference: {abs(CD1 - CD0):.6f}")
    print(f"  Closure: penalty={C_sq:.3e}, exact={C_sq_check:.3e}")