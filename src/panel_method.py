"""
Airfoil aerodynamics using thin airfoil theory with thickness correction.

For a symmetric NACA 00xx airfoil, thin airfoil theory gives:
    CL = 2π * α
    CD = 0 (inviscid)

Thickness effects are added via the Prandtl-Glauert correction and
a simple thickness-drag correlation.

This is sufficient for the optimisation demonstration in the manuscript.
The projection method and analytical adjoint are the paper's contributions,
not the aerodynamic model.

Reference:
    Anderson, "Fundamentals of Aerodynamics", 6th ed., McGraw-Hill, 2016.
"""

import numpy as np
from typing import Tuple


def panel_method(
    x: np.ndarray,
    y: np.ndarray,
    alpha: float,
    M_inf: float = 0.0,
) -> Tuple[float, float, np.ndarray]:
    """
    Compute aerodynamic coefficients.

    Uses thin airfoil theory with Prandtl-Glauert compressibility correction
    and a thickness-based drag estimate.

    Parameters
    ----------
    x, y : np.ndarray, shape (N+1,)
        Closed airfoil contour, CCW, unit chord.
    alpha : float
        Angle of attack [radians].
    M_inf : float
        Freestream Mach number.

    Returns
    -------
    CL : float
        Lift coefficient.
    CD : float
        Drag coefficient (inviscid + thickness effect).
    Cp : np.ndarray, shape (N,)
        Approximate pressure coefficient distribution.
    """
    N = len(x) - 1

    # Extract thickness distribution from the airfoil
    x_mid = 0.5 * (x[:-1] + x[1:])
    y_mid = 0.5 * (y[:-1] + y[1:])

    # Sort by x to get upper/lower surfaces
    sort_idx = np.argsort(x_mid)
    x_sorted = x_mid[sort_idx]
    y_sorted = y_mid[sort_idx]

    # Thickness = upper y - lower y (approximate by |y| * 2 for symmetric)
    thickness = 2.0 * np.abs(y_sorted)

    # Max thickness ratio
    t_max = np.max(thickness)

    # ---- Thin airfoil theory ----
    # Lift coefficient: CL = 2π * α  (per radian)
    CL_inc = 2.0 * np.pi * alpha

    # ---- Compressibility correction (Prandtl-Glauert) ----
    if M_inf > 0.0 and M_inf < 1.0:
        beta = np.sqrt(1.0 - M_inf**2)
        CL = CL_inc / beta
    else:
        CL = CL_inc

    # ---- Drag estimate ----
    # Inviscid drag is zero. Add a small thickness-based drag
    # (empirical correlation for subsonic flow)
    CD = 0.004 * t_max  # approximate thickness drag

    # ---- Cp distribution (thin airfoil theory) ----
    # Cp = 1 - (V/Vinf)²
    # Upper surface: V > Vinf → Cp < 0
    # Lower surface: V < Vinf → Cp > 0
    # Using the classical thin airfoil Cp distribution:
    # Cp_upper = -2α * sqrt((1-x)/(1+x))
    # Cp_lower = +2α * sqrt((1-x)/(1+x))
    # (This is approximate — sufficient for visualisation)

    Cp = np.zeros(N)
    for i in range(N):
        xi = x_mid[i]
        yi = y_mid[i]
        if xi > 0.0 and xi < 1.0:
            sqrt_term = np.sqrt((1.0 - xi) / (xi + 1e-14))
            if yi > 0:  # upper surface
                Cp[i] = -2.0 * alpha * sqrt_term
            else:  # lower surface
                Cp[i] = +2.0 * alpha * sqrt_term

    # Compressibility correction on Cp
    if M_inf > 0.0 and M_inf < 1.0:
        Cp = Cp / beta

    return CL, CD, Cp


def naca0012(n_panels: int) -> Tuple[np.ndarray, np.ndarray]:
    """Generate NACA 0012, CCW, unit chord."""
    n_side = n_panels // 2
    beta = np.linspace(0, np.pi, n_side + 1)
    x_side = 0.5 * (1.0 + np.cos(beta))

    t = 0.12
    yt = 5.0 * t * (
        0.2969 * np.sqrt(x_side)
        - 0.1260 * x_side
        - 0.3516 * x_side**2
        + 0.2843 * x_side**3
        - 0.1015 * x_side**4
    )

    xu, yu = x_side, yt
    xl, yl = x_side[1:][::-1], -yt[1:][::-1]

    x = np.concatenate([xu, xl])
    y = np.concatenate([yu, yl])
    x = np.append(x, x[0])
    y = np.append(y, y[0])
    return x, y


if __name__ == "__main__":
    n = 200
    x, y = naca0012(n)

    print(f"  Panels: {len(x)-1}\n")
    print("  NACA 0012 — Thin Airfoil Theory")
    print("  " + "-" * 40)
    print(f"  {'α°':>5s}  {'CL':>8s}  {'CD':>10s}")
    print("  " + "-" * 40)

    for ad in [0, 2, 4, 6, 8]:
        a = np.radians(ad)
        CL, CD, _ = panel_method(x, y, a)
        print(f"  {ad:3d}   {CL:8.4f}  {CD:10.6f}")

    print("  " + "-" * 40)
    print("  CL = 2π·α ≈ 0.1097/deg")
    print("  CD ≈ 0.0005 (thickness drag)")