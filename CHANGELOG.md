# Changelog

## 0.1.0 - 2026-10-04

First public release.

- **Library** (`engbayesopt`, 15 modules, NumPy only): kernels with analytic gradients, Gaussian-process
  regression with marginal-likelihood fitting by a self-contained L-BFGS, acquisition functions (EI with
  gradient, PI, LCB, Thompson, max-value entropy, knowledge gradient, q-EI, local penalisation), the BO loop
  with batches, noise and warm starts, baselines, constrained, multi-objective and multi-fidelity variants,
  a random-forest surrogate, diagnostics, benchmarks with catalogued minima, and the course's black boxes
  and data.
- **Course**: 20 executed notebooks with learning objectives, "Inside the algorithm" sections and
  exercises, and 20 notebooks of worked solutions (60 exercises), ending in a 40-run reactor project.
- **Validation**: 113 checks against scikit-learn, SciPy, finite differences, closed forms and the
  behaviour of the algorithms on benchmarks.
