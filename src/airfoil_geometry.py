"""
Airfoil contour reconstruction from tangent-angle perturbation.

Reconstructs the planar curve by integrating the tangent angle,
then scales to unit chord length.
"""

import numpy as np
from scipy.integrate import cumulative_trapezoid


def airfoil_geometry(psi: np.ndarray, M: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Reconstruct airfoil contour from tangent-angle perturbation.

    Parameters
    ----------
    psi : np.ndarray, shape (M,)
        Tangent-angle perturbation (closure-satisfying).
    M : int
        Number of discretisation points.

    Returns
    -------
    x : np.ndarray, shape (M,)
        x-coordinates of the closed airfoil contour.
    y : np.ndarray, shape (M,)
        y-coordinates of the closed airfoil contour.
    """
    s = np.linspace(0, 2 * np.pi, M, endpoint=False)
    theta = s + psi

    # Tangent vector components
    dx_ds = np.cos(theta)
    dy_ds = np.sin(theta)

    # Cumulative trapezoidal integration (Eq. 1)
    x_raw = cumulative_trapezoid(dx_ds, s, initial=0.0)
    y_raw = cumulative_trapezoid(dy_ds, s, initial=0.0)

    # Scale to unit chord
    chord = x_raw.max() - x_raw.min()
    if chord < 1e-12:
        chord = 1.0

    x = (x_raw - x_raw.min()) / chord
    y = y_raw / chord

    return x, y