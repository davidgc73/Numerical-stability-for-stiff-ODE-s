# Numerical-stability-for-stiff-ODE-s
We study the numerical stability of one-step methods (explicit Euler, implicit Euler and Runge–Kutta) toghether with general linear multistep methods when applied to stiff problems. To this end, we analyze their behavior on the Dahlquist test equation y' = lambda * y, where Re(lambda) &lt; 0$

## Contents
- Derivation of the stability function and the region of absolute stability of each method
- Numerical experiments showing the stability restriction on the step size
- Comparison on a stiff problem

The full write-up is in [`paper/main.pdf`](paper/main.pdf).

## Results (highlights)
![Stability regions](figures/stability_regions.png)

Short caption/conclusion: explicit Euler needs h <= 2/|λ|; implicit Euler
is A-stable.

## Usage
    pip install -r requirements.txt
    python src/experiments.py

Figures are saved in `figures/`.

## Repository structure
- `src/methods.py`: implementations of the methods
- `src/experiments.py`: experiments and figure generation
- `paper/`: LaTeX source of the report

## References
- Hairer & Wanner, *Solving Ordinary Differential Equations II* (Springer)
- Dahlquist (1963), *A special stability problem for linear multistep methods*

## License
MIT
