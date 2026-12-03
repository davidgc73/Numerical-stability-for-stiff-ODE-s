"""One-step methods for scalar ODEs y' = f(t, y) and their stability functions.

Applied to the Dahlquist test equation y' = lambda * y, every one-step method
satisfies y_{n+1} = R(h * lambda) * y_n, where R is the stability function.
The method is absolutely stable when |R(z)| <= 1, with z = h * lambda.
"""

import numpy as np


# ---------------------------------------------------------------------------
# Time stepping
# ---------------------------------------------------------------------------

def _grid(t0, T, h):
    """Uniform time grid t0, t0 + h, ..., T and an empty solution array."""
    n = int(round((T - t0) / h))
    t = t0 + h * np.arange(n + 1)
    y = np.empty(n + 1)
    return n, t, y


def explicit_euler(f, y0, t0, T, h):
    """Explicit Euler method. Order 1. Stability function R(z) = 1 + z."""
    n, t, y = _grid(t0, T, h)
    y[0] = y0
    for k in range(n):
        y[k + 1] = y[k] + h * f(t[k], y[k])
    return t, y


def implicit_euler(f, dfdy, y0, t0, T, h, tol=1e-12, maxit=50):
    """Implicit Euler method. Order 1. Stability function R(z) = 1 / (1 - z).

    The nonlinear equation y_{n+1} = y_n + h f(t_{n+1}, y_{n+1}) is solved
    with Newton's method. `dfdy(t, y)` is the partial derivative of f with
    respect to y. For linear problems Newton converges in one iteration.
    """
    n, t, y = _grid(t0, T, h)
    y[0] = y0
    for k in range(n):
        tn1 = t[k + 1]
        yn1 = y[k]  # initial guess
        for _ in range(maxit):
            g = yn1 - y[k] - h * f(tn1, yn1)
            dg = 1.0 - h * dfdy(tn1, yn1)
            delta = g / dg
            yn1 = yn1 - delta
            if abs(delta) < tol * (1.0 + abs(yn1)):
                break
        y[k + 1] = yn1
    return t, y


def rk4(f, y0, t0, T, h):
    """Classical Runge-Kutta method. Order 4.

    Stability function R(z) = 1 + z + z^2/2 + z^3/6 + z^4/24.
    """
    n, t, y = _grid(t0, T, h)
    y[0] = y0
    for k in range(n):
        k1 = f(t[k], y[k])
        k2 = f(t[k] + h / 2, y[k] + h / 2 * k1)
        k3 = f(t[k] + h / 2, y[k] + h / 2 * k2)
        k4 = f(t[k] + h, y[k] + h * k3)
        y[k + 1] = y[k] + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return t, y


# ---------------------------------------------------------------------------
# Stability functions R(z), z = h * lambda (work for complex z)
# ---------------------------------------------------------------------------

def R_explicit_euler(z):
    return 1 + z


def R_implicit_euler(z):
    return 1 / (1 - z)


def R_rk4(z):
    return 1 + z + z**2 / 2 + z**3 / 6 + z**4 / 24


if __name__ == "__main__":
    # Sanity check on y' = -y, y(0) = 1 (exact solution exp(-t)).
    lam = -1.0
    f = lambda t, y: lam * y
    dfdy = lambda t, y: lam
    runs = {
        "explicit Euler": explicit_euler(f, 1.0, 0.0, 1.0, 0.01),
        "implicit Euler": implicit_euler(f, dfdy, 1.0, 0.0, 1.0, 0.01),
        "RK4": rk4(f, 1.0, 0.0, 1.0, 0.01),
    }
    for name, (t, y) in runs.items():
        print(f"{name:15s} error at T=1: {abs(y[-1] - np.exp(lam)):.2e}")
