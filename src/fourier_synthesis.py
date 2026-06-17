"""
Fourier synthesis of tangent-angle perturbations from design variables.
"""

import numpy as np


def fourier_synthesis(x: np.ndarray, M: int) -> np.ndarray:
    """
    Synthesise ψ̃ from Fourier coefficients.

    Parameters
    ----------
    x : np.ndarray, shape (2*N,)
        Design variables [a₁, ..., a_N, b₁, ..., b_N].
    M : int
        Number of discretisation points.

    Returns
    -------
    psi_tilde : np.ndarray, shape (M,)
        Tangent-angle perturbation (zero mean).
    """
    N = len(x) // 2
    s = np.linspace(0, 2 * np.pi, M, endpoint=False)

    psi_tilde = np.zeros(M)
    for k in range(1, N + 1):
        psi_tilde += x[k - 1] * np.cos(k * s) + x[N + k - 1] * np.sin(k * s)

    # Enforce zero mean
    psi_tilde -= psi_tilde.mean()

    return psi_tilde