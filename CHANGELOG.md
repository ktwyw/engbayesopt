# Changelog

## 1.0.0 - 2026-12-11

Flagship *Learning by Computing* open-textbook and pure-NumPy package release (`https://ktwyw.github.io/engbayesopt/`).

- **Mathematical & Numerical Core (`src/engbayesopt/`, pure NumPy + lazy `plotting`)**:
  - Upgraded `TwoFidelityGP` (`multifidelity.py`) to exact Kennedy & O'Hagan (2000) conditional Schur-complement co-kriging (`k_delta + rho^2 K_{L|L}`) with scale-matched Bayesian regularisation on $\rho$ and exact conditional cross-covariance in `cost_aware_step`, fixing non-nested high-fidelity variance collapse while reducing cleanly to Le Gratiet's recursion on nested noise-free designs.
  - Fixed `multiobjective.hypervolume_mc` to filter points outside the reference box and dominated points before forming the Monte Carlo bounding box, and upgraded `ehvi_mc` with target scale restoration (`scales`), exact 2-D sweep integration, and common-random-numbers 3-D+ evaluation.
  - Upgraded `forest.RandomForest` to SMAC's law-of-total-variance estimator (combining within-leaf variance and between-tree mean variance), preventing `n_trees=1` `NaN`s and variance underestimation.
  - Fixed batch local penalisation (`bayesopt.py`, `acquisition.py`) on real-valued LCB via a positive softplus shift and lower-bounded $m_{\min}$ so exclusion radii remain positive at promising pending points.
  - Added `acquisition.ucb_kappa` ($\kappa_t = \sqrt{\beta_t}$) alongside `ucb_beta`, smooth 4-term Mills'-ratio tail asymptotics in `max_value_entropy_lite`, standardized constraint unscaling (`con_scales`) and denoised feasible recommendations (`recommend_x`, `recommend_mean`) in `constraints.optimize_constrained`, warm-start `X0` support across `optimize_constrained`, `parego`, `ehvi_loop`, and `forest_bo`, active-bound projected-gradient KKT handling in `optim.lbfgs`, dynamically bracketed survival-function extreme-tail quantiles in `special.py`, 16-digit benchmark optima in `benchmarks.CATALOG`, bounded L-BFGS continuous refinement in `models.reactor_optimum`, and lazy-loaded `engbayesopt.plotting` (`josey2024` *Nature* palette).
- **40 Executed Notebooks & Jupyter Book 2 Website**:
  - Rebuilt all 20 chapters (`notebooks/00..19`) and 20 worked solutions (`solutions/00..19`) from canonical percent-format sources (`lessons/`, `solution_lessons/`) under the 6-part *Learning by Computing* blueprint with `$...$`/`$$...$$` LaTeX derivations, notation tables, from-scratch NumPy `Inside the Algorithm` verifications, self-verifying `assert` checks, `josey2024` 200-dpi figures in every chapter and solution, and warm-started CSV case studies (`materials_initial.csv`, `catalyst_pareto.csv`, `hyperparam_log.csv`, `reactor_initial.csv`).
  - Added Jupyter Book 2 configuration (`myst.yml`, `.github/workflows/book.yml`), `DATA_LICENSE.md` (`CC BY 4.0`), `docs/intro.md`, `docs/notation.md`, `docs/references.md`, LaTeX-typeset `docs/THEORY.md`, and 3-tier stratified `docs/VALIDATION.md` (`129 / 129` checks).

## 0.1.0 - 2026-10-04

Initial draft of `engbayesopt` (15 core modules, 20 course notebooks, 20 solution notebooks, and validation script).
