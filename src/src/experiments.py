"""Experiment 1: step-size sweep on the Dahlquist test equation.

We solve y' = lambda * y, y(0) = 1, with lambda = -50. Explicit Euler is
absolutely stable only if |1 + h*lambda| <= 1, i.e. h <= 2/|lambda| = 0.04.
Implicit Euler is stable for every h > 0.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from methods import explicit_euler, implicit_euler, R_explicit_euler

FIG_DIR = Path(__file__).resolve().parent.parent / "figures"
FIG_DIR.mkdir(exist_ok=True)


def test_equation_sweep(lam=-50.0, T=1.2, hs=(0.01, 0.03, 0.04, 0.05)):
    f = lambda t, y: lam * y
    dfdy = lambda t, y: lam
    t_fine = np.linspace(0.0, T, 1000)

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    for ax, h in zip(axes.ravel(), hs):
        t, y_exp = explicit_euler(f, 1.0, 0.0, T, h)
        _, y_imp = implicit_euler(f, dfdy, 1.0, 0.0, T, h)

        ax.plot(t_fine, np.exp(lam * t_fine), "k-", lw=1, label="exact")
        ax.plot(t, y_exp, "o--", ms=4, label="explicit Euler")
        ax.plot(t, y_imp, "s--", ms=4, label="implicit Euler")

        z = h * lam
        ax.set_title(
            rf"$h={h}$,  $|R(h\lambda)|={abs(R_explicit_euler(z)):.2f}$  "
            rf"(max $|y|$ = {np.max(np.abs(y_exp)):.2g})",
            fontsize=10,
        )
        ax.set_ylim(-1.5, 1.5)
        ax.grid(alpha=0.3)

        print(f"h = {h:5.3f}  hλ = {z:6.2f}  |1+hλ| = {abs(1 + z):.2f}")

    for ax in axes[1]:
        ax.set_xlabel("t")
    axes[0, 0].legend()
    fig.suptitle(
        rf"Test equation $y'=\lambda y$, $\lambda={lam:g}$: "
        r"stability limit $h \leq 2/|\lambda| = 0.04$"
    )
    fig.tight_layout()
    out = FIG_DIR / "test_equation_h_sweep.png"
    fig.savefig(out, dpi=200)
    print(f"Saved {out}")


if __name__ == "__main__":
    test_equation_sweep()
