"""
Reproduce Table 3: Wall-clock timing comparison.

Measures function and gradient evaluation times for both the exact
projection method and the penalty method.
"""


import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../src'))

import time
import numpy as np
from fourier_synthesis import fourier_synthesis
from projection_solver import projection_solver
from airfoil_geometry import airfoil_geometry
from panel_method import panel_method
from panel_adjoint import panel_adjoint
from analytical_adjoint import analytical_adjoint
from chain_rule_gradient import chain_rule_gradient
from penalty_method_objective import penalty_method_objective

# Parameters (matching Section 6.4 of manuscript)
M = 129
N_MODES = 16
N_VARS = 2 * N_MODES
ALPHA_TARGET = 0.5
M_INF = 0.3
RHO_PENALTY = 1e3
N_TIMING = 10  # Number of evaluations for timing
SEED = 42

print("=" * 60)
print("  TABLE 3: Wall-Clock Timing")
print(f"  M = {M}, N = {N_MODES}")
print(f"  Timing over {N_TIMING} evaluations")
print("=" * 60)

rng = np.random.default_rng(SEED)
s = np.linspace(0, 2 * np.pi, M, endpoint=False)

# Pre-generate random design vectors
x_list = [rng.standard_normal(N_VARS) * 0.05 for _ in range(N_TIMING)]

# ======================================================================
# EXACT PROJECTION TIMING
# ======================================================================

# --- Function evaluation ---
t_start = time.perf_counter()
for x in x_list[:N_TIMING]:
    psi_tilde = fourier_synthesis(x, M)
    psi_star, lambda_star, _ = projection_solver(psi_tilde, M, verbose=False)
    x_airfoil, y_airfoil = airfoil_geometry(psi_star, M)
    # Quick α search (2 iterations for timing)
    a0, a1 = 0.0, 0.05
    CL0, _, _ = panel_method(x_airfoil, y_airfoil, a0, M_INF)
    CL1, _, _ = panel_method(x_airfoil, y_airfoil, a1, M_INF)
    a_new = a1 - (CL1 - ALPHA_TARGET) * (a1 - a0) / (CL1 - CL0 + 1e-12)
    CL, CD, _ = panel_method(x_airfoil, y_airfoil, a_new, M_INF)
t_func_exact = (time.perf_counter() - t_start) / N_TIMING * 1000  # ms

print(f"  Exact projection — function: {t_func_exact:.1f} ms")

# --- Gradient evaluation ---
# Pre-compute one forward pass to get state
x0 = x_list[0]
psi_tilde = fourier_synthesis(x0, M)
psi_star, lambda_star, _ = projection_solver(psi_tilde, M, verbose=False)
x_airfoil, y_airfoil = airfoil_geometry(psi_star, M)
a0, a1 = 0.0, 0.05
CL0, _, _ = panel_method(x_airfoil, y_airfoil, a0, M_INF)
CL1, _, _ = panel_method(x_airfoil, y_airfoil, a1, M_INF)
alpha = a1 - (CL1 - ALPHA_TARGET) * (a1 - a0) / (CL1 - CL0 + 1e-12)
CL, CD, Cp = panel_method(x_airfoil, y_airfoil, alpha, M_INF)
theta_star = s + psi_star
D_star = lambda_star[0] * np.cos(theta_star) + lambda_star[1] * np.sin(theta_star)

t_start = time.perf_counter()
for _ in range(N_TIMING):
    dCL_dpsi, dCD_dpsi = panel_adjoint(
        x_airfoil, y_airfoil, psi_star, CL, CD, Cp, alpha, M_INF, M,
    )
    dCD_dx, dCL_dx = chain_rule_gradient(
        x0, psi_tilde, psi_star, theta_star, D_star,
        dCD_dpsi, dCL_dpsi, M, N_MODES,
    )
t_grad_exact = (time.perf_counter() - t_start) / N_TIMING * 1000  # ms

print(f"  Exact projection — gradient: {t_grad_exact:.1f} ms")

# ======================================================================
# PENALTY METHOD TIMING
# ======================================================================

# --- Function evaluation ---
t_start = time.perf_counter()
for x in x_list[:N_TIMING]:
    psi = fourier_synthesis(x, M)
    x_airfoil, y_airfoil = airfoil_geometry(psi, M)
    a0, a1 = 0.0, 0.05
    CL0, _, _ = panel_method(x_airfoil, y_airfoil, a0, M_INF)
    CL1, _, _ = panel_method(x_airfoil, y_airfoil, a1, M_INF)
    a_new = a1 - (CL1 - ALPHA_TARGET) * (a1 - a0) / (CL1 - CL0 + 1e-12)
    CL, CD, _ = panel_method(x_airfoil, y_airfoil, a_new, M_INF)
t_func_penalty = (time.perf_counter() - t_start) / N_TIMING * 1000  # ms

print(f"  Penalty method    — function: {t_func_penalty:.1f} ms")

# --- Gradient evaluation ---
t_start = time.perf_counter()
for x in x_list[:N_TIMING]:
    _, _ = penalty_method_objective(x, M, N_MODES, RHO_PENALTY, ALPHA_TARGET, M_INF)
t_grad_penalty = (time.perf_counter() - t_start) / N_TIMING * 1000  # ms

print(f"  Penalty method    — gradient: {t_grad_penalty:.1f} ms")

# ======================================================================
# SUMMARY TABLE
# ======================================================================
overhead_func = (t_func_exact - t_func_penalty) / t_func_penalty * 100
overhead_grad = (t_grad_exact - t_grad_penalty) / t_grad_penalty * 100

print("\n" + "=" * 60)
print("  TABLE 3: Wall-Clock Time per Evaluation (ms)")
print("=" * 60)
print(f"  {'Operation':<20s} {'Exact Projection':>16s} {'Penalty Method':>16s}")
print("  " + "-" * 54)
print(f"  {'Function evaluation':<20s} {t_func_exact:16.1f} {t_func_penalty:16.1f}")
print(f"  {'Gradient evaluation':<20s} {t_grad_exact:16.1f} {t_grad_penalty:16.1f}")
print("=" * 60)
print(f"\n  Projection overhead: function = +{overhead_func:.0f}%, "
      f"gradient = +{overhead_grad:.0f}%")
print(f"  (Manuscript reports: function = +33%, gradient = +5%)")

# Save timings
output_path = os.path.join(os.path.dirname(__file__), 'timing_results.npz')
np.savez(output_path,
         t_func_exact=t_func_exact,
         t_grad_exact=t_grad_exact,
         t_func_penalty=t_func_penalty,
         t_grad_penalty=t_grad_penalty)
print(f"  Results saved to: {output_path}")