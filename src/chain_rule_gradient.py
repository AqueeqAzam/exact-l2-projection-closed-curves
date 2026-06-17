"""
Full gradient assembly via the chain rule with analytical projection adjoint.

Computes dCD/dx and dCL/dx for the airfoil optimisation problem using:
    d(·)/dx = d(·)/dψ · dψ/dψ̃ · dψ̃/dx

The projection Jacobian dψ/dψ̃ is computed analytically via Corollary 1,
requiring only a 2×2 linear solve regardless of forward iteration count.
"""

import numpy as np
from projection_solver import projection_solver
from analytical_adjoint import analytical_adjoint
from airfoil_geometry import airfoil_geometry
from fourier_synthesis import fourier_synthesis


def fourier_basis_matrix(s: np.ndarray, N: int) -> np.ndarray:
    """
    Evaluate Fourier basis functions at grid points.

    Parameters
    ----------
    s : np.ndarray, shape (M,)
        Grid points over [0, 2π).
    N : int
        Number of Fourier modes.

    Returns
    -------
    B : np.ndarray, shape (M, 2*N)
        Columns: [cos(s), cos(2s), ..., cos(Ns), sin(s), sin(2s), ..., sin(Ns)]
    """
    M = len(s)
    B = np.zeros((M, 2 * N))
    for k in range(1, N + 1):
        B[:, k - 1] = np.cos(k * s)
        B[:, N + k - 1] = np.sin(k * s)
    return B


def chain_rule_gradient(
    x: np.ndarray,
    psi_tilde: np.ndarray,
    psi: np.ndarray,
    theta: np.ndarray,
    D: np.ndarray,
    dCD_dpsi: np.ndarray,
    dCL_dpsi: np.ndarray,
    M: int,
    N_modes: int,
    delta: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute full gradient of aerodynamic coefficients w.r.t. design variables.

    Uses the chain rule:
        dCD/dx = dCD/dψ · dψ/dψ̃ · dψ̃/dx
        dCL/dx = dCL/dψ · dψ/dψ̃ · dψ̃/dx

    Parameters
    ----------
    x : np.ndarray, shape (2*N_modes,)
        Current design variables.
    psi_tilde : np.ndarray, shape (M,)
        Input perturbation before projection.
    psi : np.ndarray, shape (M,)
        Projected perturbation.
    theta : np.ndarray, shape (M,)
        Tangent angle θ = s + ψ at the solution.
    D : np.ndarray, shape (M,)
        D(s) = λ₁ cos(θ) + λ₂ sin(θ) at the solution.
    dCD_dpsi : np.ndarray, shape (M,)
        Aerodynamic sensitivity: gradient of CD w.r.t. ψ.
    dCL_dpsi : np.ndarray, shape (M,)
        Aerodynamic sensitivity: gradient of CL w.r.t. ψ.
    M : int
        Number of discretisation points.
    N_modes : int
        Number of Fourier modes.
    delta : float
        Denominator clamping for adjoint.

    Returns
    -------
    dCD_dx : np.ndarray, shape (2*N_modes,)
        Total gradient of drag coefficient w.r.t. design variables.
    dCL_dx : np.ndarray, shape (2*N_modes,)
        Total gradient of lift coefficient w.r.t. design variables.
    """
    ds = 2 * np.pi / M

    # Step 1: Projection adjoint (analytical, O(M))
    dCD_dpsi_tilde = analytical_adjoint(psi, theta, D, dCD_dpsi, M, delta)
    dCL_dpsi_tilde = analytical_adjoint(psi, theta, D, dCL_dpsi, M, delta)

    # Step 2: Design-to-perturbation Jacobian (Fourier basis)
    s = np.linspace(0, 2 * np.pi, M, endpoint=False)
    B = fourier_basis_matrix(s, N_modes)

    # Step 3: Chain rule assembly
    dCD_dx = B.T @ (dCD_dpsi_tilde * ds)
    dCL_dx = B.T @ (dCL_dpsi_tilde * ds)

    return dCD_dx, dCL_dx


class AirfoilOptimisationProblem:
    """
    Convenience class that bundles the full forward and gradient evaluation
    for the airfoil drag minimisation problem.
    """

    def __init__(
        self,
        M: int = 512,
        N_modes: int = 16,
        alpha_target: float = 0.5,
        M_inf: float = 0.3,
        panel_method=None,
        panel_adjoint=None,
    ):
        self.M = M
        self.N_modes = N_modes
        self.alpha_target = alpha_target
        self.M_inf = M_inf
        self.panel_method = panel_method
        self.panel_adjoint = panel_adjoint

        self.s = np.linspace(0, 2 * np.pi, M, endpoint=False)

        # Cached state
        self._psi_tilde = None
        self._psi = None
        self._theta = None
        self._D = None
        self._lambda = None
        self._CL = None
        self._CD = None
        self._Cp = None
        self._alpha = None
        self._x_airfoil = None
        self._y_airfoil = None

    def forward(self, x: np.ndarray) -> tuple[float, float]:
        """Forward evaluation: returns (CD, CL)."""
        psi_tilde = fourier_synthesis(x, self.M)
        psi, lambda_, stats = projection_solver(psi_tilde, self.M)
        x_airfoil, y_airfoil = airfoil_geometry(psi, self.M)
        alpha = self._find_alpha(x_airfoil, y_airfoil)
        CL, CD, Cp = self.panel_method(x_airfoil, y_airfoil, alpha, self.M_inf)

        # Cache
        self._psi_tilde = psi_tilde
        self._psi = psi
        self._theta = self.s + psi
        self._D = lambda_[0] * np.cos(self._theta) + lambda_[1] * np.sin(self._theta)
        self._lambda = lambda_
        self._CL = CL
        self._CD = CD
        self._Cp = Cp
        self._alpha = alpha
        self._x_airfoil = x_airfoil
        self._y_airfoil = y_airfoil

        return CD, CL

    def gradient(self, x: np.ndarray) -> np.ndarray:
        """Gradient of CD w.r.t. design variables."""
        dCL_dpsi, dCD_dpsi = self.panel_adjoint(
            self._x_airfoil, self._y_airfoil,
            self._psi, self._CL, self._CD, self._Cp,
            self._alpha, self.M_inf, self.M,
        )
        dCD_dx, dCL_dx = chain_rule_gradient(
            x, self._psi_tilde, self._psi,
            self._theta, self._D,
            dCD_dpsi, dCL_dpsi,
            self.M, self.N_modes,
        )
        return dCD_dx

    def _find_alpha(self, x_airfoil, y_airfoil):
        """Secant method for target CL."""
        a0, a1 = 0.0, 0.05
        CL0, _, _ = self.panel_method(x_airfoil, y_airfoil, a0, self.M_inf)
        CL1, _, _ = self.panel_method(x_airfoil, y_airfoil, a1, self.M_inf)
        for _ in range(8):
            if abs(CL1 - CL0) < 1e-12:
                break
            a_new = a1 - (CL1 - self.alpha_target) * (a1 - a0) / (CL1 - CL0)
            a0, a1 = a1, a_new
            CL0 = CL1
            CL1, _, _ = self.panel_method(x_airfoil, y_airfoil, a1, self.M_inf)
            if abs(CL1 - self.alpha_target) < 1e-6:
                break
        return a1