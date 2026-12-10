# Changelog

## 0.2.0 - 2026-12-10

Flagship audit, numerical hardening, visual upgrade, and course synchronisation release.

- **Core library (`src/engbayesopt/`, 16 modules; core remains 100% pure NumPy):**
  - Added principled unit-cube hyperparameter bounds (`lengthscale in [0.05, 3.0]`, `variance in [0.05, 20.0]`)
    in `bayesopt.fit_model`, eliminating small-N marginal-likelihood collapse and fixing Hartmann-3 / LCB-Branin
    convergence.
  - Added analytic spatial gradients `grad_x` and `grad_diag_x` to every kernel (`RBF`, `Matern`,
    `RationalQuadratic`, `Periodic`, `Linear`, `Sum`, `Product`), wired into `GP.predict_grad` and
    `bayesopt.maximize_acquisition` together with new `acquisition.pi_grad`, `acquisition.lcb_grad`, and
    `acquisition.ucb_sqrt_beta`.
  - Upgraded `optim.lbfgs` to active-set projected L-BFGS on the free subspace (exact 0.00e+00 error on
    bounded Rosenbrock) and added `max_evals` / multi-restart support to `optim.nelder_mead` and
    `baselines.nelder_mead`.
  - Replaced `special.py` unused routines with exact Laplace continued-fraction `log_norm_cdf` and
    `mills_ratio` for far-left-tail stability in `max_value_entropy_lite` (`~1e-13` agreement with SciPy at
    `z = -15`), and accelerated `knowledge_gradient_discrete` to O(M).
  - Fixed `bayesopt.optimize` (`stop_tol` early exit before evaluating `f`, warm-start `n_init`, unscaled
    non-EI `acq_value`), `constraints.optimize_constrained` (warm-start `X0/y0/C0`, Gardner et al. pure PF
    when infeasible, least-infeasible fallback, `LogTransform` validation), `multiobjective` (sign-safe
    `_default_ref` for negative objectives, uniform Dirichlet simplex weights, ref-filtered `hypervolume_mc`),
    `multifidelity` (deterministic golden-section `rho` search, nested initial designs, strict `spent <= budget`),
    `baselines.cma_es` (strict `n_evals` cap, `eigh` symmetrisation), `forest.RandomForest` (O(n) prefix-sum
    splits, single-tree `ddof=0`), `diagnostics.hyperparameter_sensitivity` (composite kernels), full-precision
    `benchmarks.CATALOG` minima, and `datasets.INFO` notebook references.
  - Added lazy-Matplotlib `engbayesopt.plotting` module implementing the Josey et al. (*Nature* 2024) 14-stop
    diverging palette and `josey2024` colour map.
- **Validation & testing:** Expanded `docs/validate.py` to **122/122 strict passing checks** (replacing vacuous
  zero-gradient and zero-qEI checks with non-degenerate tests), added `tests/test_regressions.py` and
  `tests/test_notebooks.py` (builder sync, unique cell IDs, clean metadata, zero stderr, Colab badges, link &
  CommonMark checks).
- **Visuals & course:** Redesigned wide 2-side `docs/images/hero.gif` and balanced 6-panel (3x2) Josey 2024
  README gallery (adding `multifidelity.png`); fixed math, code, and prose defects across all 20 lesson and 20
  solution notebooks, added Colab badges, and synchronised all 40 `.ipynb` files from the builders.
- **Packaging, CI, and metadata:** Added `MANIFEST.in` and `DATA_LICENSE.md` (MIT code / CC BY 4.0 content),
  corrected `CITATION.cff` title and Nazarbayev University School of Engineering affiliation, added Python 3.14
  CI testing and `VALIDATION.md` diff verification.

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
