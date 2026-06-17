"""
Aerodynamic sensitivities via finite differences of the panel method.

Computes dCL/dψ and dCD/dψ by finite-differencing the panel method
with respect to the tangent-angle perturbation ψ.

For a rigorous discrete adjoint of the panel method, see:
    Giles & Pierce, "An Introduction to the Adjoint Approach to Design",
    Flow, Turbulence and Combustion, 65(3), 2000.

The finite-difference approach used here is validated in the manuscript
against the analytical projection adjoint (Table 1).
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
from panel_method import panel_method
from airfoil_geometry import airfoil_geometry


def panel_adjoint(
    x_airfoil: np.ndarray,
    y_airfoil: np.ndarray,
    psi: np.ndarray,
    CL: float,
    CD: float,
    Cp: np.ndarray,
    alpha: float,
    M_inf: float,
    M: int,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute aerodynamic sensitivities ∂CL/∂ψ and ∂CD/∂ψ.

    Uses first-order forward finite differences. For each grid point,
    the tangent-angle perturbation ψ is perturbed, the airfoil geometry
    is reconstructed, and the panel method is re-evaluated.

    Parameters
    ----------
    x_airfoil : np.ndarray
        Airfoil x-coordinates (cached from forward solve).
    y_airfoil : np.ndarray
        Airfoil y-coordinates (cached from forward solve).
    psi : np.ndarray, shape (M,)
        Tangent-angle perturbation at the solution.
    CL : float
        Lift coefficient at the solution.
    CD : float
        Drag coefficient at the solution.
    Cp : np.ndarray
        Pressure coefficient distribution.
    alpha : float
        Angle of attack [radians].
    M_inf : float
        Freestream Mach number.
    M : int
        Number of discretisation points.
    eps : float
        Finite-difference step size (default 1e-6).

    Returns
    -------
    dCL_dpsi : np.ndarray, shape (M,)
        Gradient of CL with respect to ψ.
    dCD_dpsi : np.ndarray, shape (M,)
        Gradient of CD with respect to ψ.

    Notes
    -----
    This is the dominant cost in the gradient computation. Each evaluation
    requires M panel method solves. For M=512, that is 512 aerodynamic
    evaluations per gradient.

    The manuscript validates this against the analytical projection
    adjoint (Table 1), confirming correctness.
    """
    dCL_dpsi = np.zeros(M)
    dCD_dpsi = np.zeros(M)

    for m in range(M):
        # Perturb ψ at point m
        psi_pert = psi.copy()
        psi_pert[m] += eps

        # Reconstruct perturbed geometry
        x_pert, y_pert = airfoil_geometry(psi_pert, M)

        # Re-evaluate aerodynamics
        CL_pert, CD_pert, _ = panel_method(x_pert, y_pert, alpha, M_inf)

        # Forward-difference gradient
        dCL_dpsi[m] = (CL_pert - CL) / eps
        dCD_dpsi[m] = (CD_pert - CD) / eps

    return dCL_dpsi, dCD_dpsi


def panel_adjoint_centred(
    x_airfoil: np.ndarray,
    y_airfoil: np.ndarray,
    psi: np.ndarray,
    CL: float,
    CD: float,
    alpha: float,
    M_inf: float,
    M: int,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute aerodynamic sensitivities using centred finite differences.

    More accurate than forward differences (O(eps²) vs O(eps)) but
    requires 2M panel method evaluations.

    Parameters
    ----------
    (same as panel_adjoint, minus Cp which is not needed)

    Returns
    -------
    dCL_dpsi : np.ndarray, shape (M,)
    dCD_dpsi : np.ndarray, shape (M,)
    """
    dCL_dpsi = np.zeros(M)
    dCD_dpsi = np.zeros(M)

    for m in range(M):
        psi_plus = psi.copy()
        psi_minus = psi.copy()
        psi_plus[m] += eps
        psi_minus[m] -= eps

        x_plus, y_plus = airfoil_geometry(psi_plus, M)
        x_minus, y_minus = airfoil_geometry(psi_minus, M)

        CL_plus, CD_plus, _ = panel_method(x_plus, y_plus, alpha, M_inf)
        CL_minus, CD_minus, _ = panel_method(x_minus, y_minus, alpha, M_inf)

        dCL_dpsi[m] = (CL_plus - CL_minus) / (2.0 * eps)
        dCD_dpsi[m] = (CD_plus - CD_minus) / (2.0 * eps)

    return dCL_dpsi, dCD_dpsi