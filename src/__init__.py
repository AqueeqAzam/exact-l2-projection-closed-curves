"""
Source code for:
"An Exact L² Projection for Closed Planar Curves with Analytical Adjoint
 and Application to Airfoil Optimization"
Proc. R. Soc. A, 2026 (RSPA-2026-0571)
"""

from .projection_solver import projection_solver, SolverStats
from .analytical_adjoint import analytical_adjoint
from .airfoil_geometry import airfoil_geometry
from .fourier_synthesis import fourier_synthesis

__all__ = [
    "projection_solver",
    "SolverStats",
    "analytical_adjoint",
    "airfoil_geometry",
    "fourier_synthesis",
]