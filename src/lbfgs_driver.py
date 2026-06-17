"""
L-BFGS optimisation driver for the airfoil drag minimisation problem.

Wraps scipy.optimize.minimize with the L-BFGS-B algorithm, providing
a clean interface for both the exact projection and penalty methods.
"""

import numpy as np
from scipy.optimize import minimize
from dataclasses import dataclass, field
from typing import Callable, Optional


@dataclass
class OptimisationResult:
    """Results from an optimisation run."""
    x_opt: np.ndarray
    f_opt: float
    converged: bool
    n_iter: int
    n_func_evals: int
    n_grad_evals: int
    final_grad_norm: float
    message: str
    history: list = field(default_factory=list)


def lbfgs_optimise(
    x0: np.ndarray,
    objective: Callable[[np.ndarray], float],
    gradient: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    bounds: Optional[list] = None,
    max_iter: int = 200,
    ftol: float = 1e-8,
    gtol: float = 1e-6,
    callback: Optional[Callable] = None,
    verbose: bool = True,
) -> OptimisationResult:
    """
    Minimise a scalar function using L-BFGS-B.
    """
    history = []

    def callback_wrapper(xk):
        fk = objective(xk)
        history.append(fk)
        if callback is not None:
            callback(xk)

    options = {
        'maxiter': max_iter,
        'ftol': ftol,
        'gtol': gtol,
        'maxcor': 10,
        'maxls': 20,
    }

    if verbose:
        print("=" * 60)
        print("  L-BFGS-B OPTIMISATION")
        print(f"  Design variables: {len(x0)}")
        print(f"  Max iterations:   {max_iter}")
        print(f"  Function tol:     {ftol:.1e}")
        print(f"  Gradient tol:     {gtol:.1e}")
        print("=" * 60)

    result = minimize(
        fun=objective,
        x0=x0,
        method='L-BFGS-B',
        jac=gradient,
        bounds=bounds,
        options=options,
        callback=callback_wrapper,
    )

    opt_result = OptimisationResult(
        x_opt=result.x,
        f_opt=result.fun,
        converged=result.success,
        n_iter=result.nit,
        n_func_evals=result.nfev,
        n_grad_evals=result.njev,
        final_grad_norm=np.max(np.abs(result.jac)) if result.jac is not None else np.nan,
        message=result.message,
        history=history,
    )

    if verbose:
        print("-" * 60)
        print(f"  Status:    {result.message}")
        print(f"  Iterations: {result.nit}")
        print(f"  Func evals: {result.nfev}")
        print(f"  Grad evals: {result.njev}")
        print(f"  Final obj:  {result.fun:.8f}")
        print(f"  Grad norm:  {opt_result.final_grad_norm:.2e}")
        print("=" * 60 + "\n")

    return opt_result


class LBFGSB_Wrapper:
    """
    Convenience wrapper that caches objective and gradient together.
    """

    def __init__(self, func_grad: Callable[[np.ndarray], tuple[float, np.ndarray]]):
        self.func_grad = func_grad
        self.x_last = None
        self.f_last = None
        self.g_last = None
        self.n_func_calls = 0
        self.n_grad_calls = 0

    def objective(self, x: np.ndarray) -> float:
        if not np.array_equal(x, self.x_last):
            self.x_last = x.copy()
            self.f_last, self.g_last = self.func_grad(x)
            self.n_func_calls += 1
            self.n_grad_calls += 1
        return self.f_last

    def gradient(self, x: np.ndarray) -> np.ndarray:
        if not np.array_equal(x, self.x_last):
            self.x_last = x.copy()
            self.f_last, self.g_last = self.func_grad(x)
            self.n_func_calls += 1
            self.n_grad_calls += 1
        return self.g_last


def optimise_with_shared_evals(
    x0: np.ndarray,
    func_grad: Callable[[np.ndarray], tuple[float, np.ndarray]],
    max_iter: int = 200,
    ftol: float = 1e-8,
    gtol: float = 1e-6,
    verbose: bool = True,
) -> OptimisationResult:
    """L-BFGS-B with shared objective-gradient evaluation."""
    wrapper = LBFGSB_Wrapper(func_grad)
    result = lbfgs_optimise(
        x0=x0,
        objective=wrapper.objective,
        gradient=wrapper.gradient,
        max_iter=max_iter,
        ftol=ftol,
        gtol=gtol,
        verbose=verbose,
    )
    result.n_func_evals = wrapper.n_func_calls
    result.n_grad_evals = wrapper.n_grad_calls
    return result


# ======================================================================
# Simple test on Rosenbrock
# ======================================================================
if __name__ == "__main__":
    def rosenbrock(x):
        return (1 - x[0])**2 + 100 * (x[1] - x[0]**2)**2

    def rosenbrock_grad(x):
        g = np.zeros(2)
        g[0] = -2 * (1 - x[0]) - 400 * x[0] * (x[1] - x[0]**2)
        g[1] = 200 * (x[1] - x[0]**2)
        return g

    def rosenbrock_func_grad(x):
        f = (1 - x[0])**2 + 100 * (x[1] - x[0]**2)**2
        g = np.zeros(2)
        g[0] = -2 * (1 - x[0]) - 400 * x[0] * (x[1] - x[0]**2)
        g[1] = 200 * (x[1] - x[0]**2)
        return f, g

    print("Testing L-BFGS on Rosenbrock function...\n")
    x0 = np.array([-1.2, 1.0])
    result = lbfgs_optimise(x0, rosenbrock, rosenbrock_grad, max_iter=50)
    print(f"Standard: x* = [{result.x_opt[0]:.6f}, {result.x_opt[1]:.6f}], "
          f"f* = {result.f_opt:.6e}, iters = {result.n_iter}")

    x0 = np.array([-1.2, 1.0])
    result2 = optimise_with_shared_evals(x0, rosenbrock_func_grad, max_iter=50)
    print(f"Shared:   x* = [{result2.x_opt[0]:.6f}, {result2.x_opt[1]:.6f}], "
          f"f* = {result2.f_opt:.6e}, iters = {result2.n_iter}")