"""
Reproduce Figure 1: Quadratic convergence of the projection solver.

Generates 20 random tangent-angle perturbations, runs Algorithm 1 from
λ = (0,0)ᵀ for each, and plots ‖F(λ)‖₂ against Newton iteration number.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../src'))

import numpy as np
import matplotlib.pyplot as plt
from projection_solver import projection_solver

# Parameters (matching Section 6.1 of manuscript)
M = 512
N_CASES = 20
SEED = 42

print("=" * 60)
print("  FIGURE 1: Convergence of the Projection Solver")
print(f"  M = {M}, cases = {N_CASES}")
print("=" * 60)

rng = np.random.default_rng(SEED)

# Store results
all_F_history = []
outer_iters_list = []
inner_iters_list = []

for case in range(N_CASES):
    # Random perturbation (zero mean, scaled for varying non-closure)
    psi_tilde = rng.standard_normal(M)
    psi_tilde -= psi_tilde.mean()

    # Random scaling to vary the difficulty
    scale = 0.1 + 0.9 * rng.random()
    psi_tilde *= scale

    # Run projection solver
    _, _, stats = projection_solver(psi_tilde, M, verbose=False)

    all_F_history.append(stats.F_history)
    outer_iters_list.append(stats.outer_iters)
    inner_iters_list.append(stats.inner_iters)

    print(f"  Case {case+1:2d}: converged in {stats.outer_iters} outer, "
          f"{stats.inner_iters} inner, final ‖F‖ = {stats.final_F_norm:.2e}")

# --- Plot ---
fig, ax = plt.subplots(figsize=(8, 5))

for i, F_hist in enumerate(all_F_history):
    k = np.arange(len(F_hist))
    ax.semilogy(k, F_hist, 'o-', markersize=4, linewidth=1.0, alpha=0.7,
                label=f'Case {i+1}' if i < 3 else None)

# Quadratic reference line
k_ref = np.array([0, 1, 2, 3, 4, 5])
ref = 1e0 * (0.5) ** (2**k_ref)
ax.semilogy(k_ref, ref, 'k--', linewidth=1.5, label=r'$\mathcal{O}(h^{2^k})$ (quadratic)')

ax.set_xlabel('Newton iteration $k$', fontsize=12)
ax.set_ylabel(r'$\|F(\lambda^{(k)})\|_2$', fontsize=12)
ax.set_title('Quadratic Convergence of the Outer Newton Iteration (Figure 1)', fontsize=13)
ax.legend(fontsize=9, loc='lower left')
ax.grid(True, alpha=0.3)
ax.set_ylim(1e-16, 1e1)

plt.tight_layout()
output_path = os.path.join(os.path.dirname(__file__), 'convergence.pdf')
plt.savefig(output_path, dpi=300, bbox_inches='tight')
plt.close()

print(f"\n  Plot saved to: {output_path}")
print(f"  Mean outer iterations: {np.mean(outer_iters_list):.1f}")
print(f"  Mean inner iterations: {np.mean(inner_iters_list):.1f}")
print("=" * 60)