"""
Reproduce Table 1: Verification of the analytical differential.

Computes the analytical directional derivative via Corollary 1 and compares
with centred finite differences across 100 random test cases.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../src'))

import numpy as np
from projection_solver import projection_solver
from analytical_adjoint import analytical_adjoint

# Parameters (matching Section 6.2 of manuscript)
M = 512
N_CASES = 100
h = 1e-6  # Finite-difference step size
SEED = 12345

print("=" * 60)
print("  TABLE 1: Gradient Verification")
print(f"  M = {M}, cases = {N_CASES}, h = {h:.0e}")
print("=" * 60)

rng = np.random.default_rng(SEED)

errors = []

for case in range(N_CASES):
    # Random base perturbation
    psi_tilde = rng.standard_normal(M)
    psi_tilde -= psi_tilde.mean()

    # Random perturbation direction (unit L² norm)
    delta_psi_tilde = rng.standard_normal(M)
    delta_psi_tilde -= delta_psi_tilde.mean()
    delta_psi_tilde /= np.sqrt(np.mean(delta_psi_tilde**2))

    # --- Analytical derivative via Corollary 1 ---
    # Forward solve to get solution state
    psi_star, lambda_star, _ = projection_solver(psi_tilde, M, verbose=False)

    s = np.linspace(0, 2 * np.pi, M, endpoint=False)
    theta_star = s + psi_star
    D_star = lambda_star[0] * np.cos(theta_star) + lambda_star[1] * np.sin(theta_star)

    # Analytical directional derivative
    delta_psi_ana = analytical_adjoint(psi_star, theta_star, D_star, delta_psi_tilde, M)

    # --- Finite-difference derivative ---
    psi_plus, _, _ = projection_solver(psi_tilde + h * delta_psi_tilde, M, verbose=False)
    psi_minus, _, _ = projection_solver(psi_tilde - h * delta_psi_tilde, M, verbose=False)

    delta_psi_fd = (psi_plus - psi_minus) / (2.0 * h)

    # --- Relative error ---
    diff_norm = np.sqrt(np.mean((delta_psi_ana - delta_psi_fd)**2))
    ana_norm = np.sqrt(np.mean(delta_psi_ana**2))
    rel_error = diff_norm / ana_norm

    errors.append(rel_error)

    if (case + 1) % 20 == 0:
        print(f"  Cases {case-18:3d}-{case+1:3d}: "
              f"min err = {min(errors[-20:]):.2e}, "
              f"max err = {max(errors[-20:]):.2e}")

# --- Summary statistics ---
errors = np.array(errors)
print("\n" + "=" * 60)
print("  RESULTS (Table 1)")
print("=" * 60)
print(f"  Minimum relative error:  {errors.min():.1e}")
print(f"  Mean relative error:     {errors.mean():.1e}")
print(f"  Maximum relative error:  {errors.max():.1e}")
print(f"  Std deviation:           {errors.std():.1e}")
print("=" * 60)

# Expected from manuscript:
# Minimum: 3.2e-9, Mean: 8.7e-8, Maximum: 1.9e-7

# Quick validation
assert errors.max() < 1e-6, f"Maximum error {errors.max():.1e} exceeds 1e-6 threshold!"
print("\n  ✅ Gradient verification PASSED (max error < 1e-6)")

# Save errors for reference
output_path = os.path.join(os.path.dirname(__file__), 'gradient_errors.npy')
np.save(output_path, errors)
print(f"  Errors saved to: {output_path}")