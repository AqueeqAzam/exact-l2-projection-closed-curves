# Exact L² Projection for Closed Planar Curves with Analytical Adjoint

**Manuscript:** RSPA-2026-0571  
**Journal:** Proceedings of the Royal Society A  
**Author:** Aqueeq Azam  

---

## Description

This repository contains all code, custom solver scripts, and datasets
required to reproduce the results reported in:

> Azam, A. "An Exact L² Projection for Closed Planar Curves with Analytical
> Adjoint and Application to Airfoil Optimization", *Proc. R. Soc. A*, 2026.

The core contributions implemented here are:

1. **Algorithm 1:** An exact orthogonal L² projection operator that maps
   arbitrary tangent-angle perturbations onto the submanifold of closed
   planar curves using a nested fixed-point–Newton solver.
2. **Corollary 1:** An analytical adjoint (differential) of the projection
   operator via the Implicit Function Theorem, requiring only a single
   2×2 linear solve regardless of forward iteration count.
3. **Application:** Aerodynamic shape optimisation of airfoil profiles
   under hard closure constraints, with comparison against a penalty method.

---

## System Requirements

- **Python** 3.9 or later
- **Packages:** NumPy, SciPy, Matplotlib

All code has been tested on Python 3.11 with the following versions:
- NumPy 2.4.6
- SciPy 1.17.1
- Matplotlib 3.11.0

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/exact-l2-projection-closed-curves.git
cd exact-l2-projection-closed-curves