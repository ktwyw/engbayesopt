<div align="center">

# engbayesopt — Bayesian Optimisation from Scratch

**A validated pure-NumPy library, black-box engineering problems, and a 20-notebook course with 60 worked solutions.**

[![tests](https://github.com/ktwyw/engbayesopt/actions/workflows/tests.yml/badge.svg)](https://github.com/ktwyw/engbayesopt/actions/workflows/tests.yml)
[![book](https://github.com/ktwyw/engbayesopt/actions/workflows/book.yml/badge.svg)](https://ktwyw.github.io/engbayesopt/)
[![validation](https://img.shields.io/badge/validation-122%2F122%20checks-brightgreen)](docs/VALIDATION.md)
[![executed notebooks](https://img.shields.io/badge/executed%20notebooks-40-orange)](notebooks/README.md)
[![python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-blue)](pyproject.toml)
[![code license](https://img.shields.io/badge/code-MIT-green)](LICENSE)
[![content license](https://img.shields.io/badge/text%20%26%20figures-CC%20BY%204.0-lightgrey)](DATA_LICENSE.md)
[![ORCID](https://img.shields.io/badge/ORCID-0000--0002--8488--9833-a6ce39)](https://orcid.org/0000-0002-8488-9833)

<img src="docs/images/hero.gif" width="840" alt="Bayesian optimisation in motion: GP posterior, 95% credible band, Expected Improvement, and simple regret dropping below random search on Forrester's 1-D benchmark">

*Bayesian optimisation in motion (Notebooks 00–05): starting from 4 evaluations on Forrester's 1-D benchmark,
a Matérn-5/2 GP surrogate and Expected Improvement explore uncertain gaps, lock onto the global well, and
drive simple regret down to 6.8 × 10⁻⁵ in 10 iterations — orders of magnitude below random search (`tools/make_images.py`).*

</div>

`engbayesopt` implements Bayesian optimisation in plain NumPy and teaches it through computation.
Gaussian-process regression with kernels that carry analytic hyperparameter *and* spatial gradients,
marginal likelihood maximised by a self-contained active-set projected L-BFGS; expected improvement,
probability of improvement, lower confidence bounds, Thompson sampling, max-value entropy search, and a
discrete knowledge gradient; the optimisation loop with batches, noise, unknown constraints learned by
trying, multiple objectives, two fidelities, and discrete or log-scaled inputs; strong baselines (random,
grid, Latin hypercube, restarted Nelder-Mead, CMA-ES) to beat; and the diagnostics — calibration,
hyperparameter drift, sensitivity, regret, and acquisition decay — that decide whether a recommendation
deserves belief. The core library depends on **NumPy only**; scikit-learn, SciPy, closed forms, and
benchmark campaigns validate every component.

```python
import numpy as np
from engbayesopt import bayesopt, benchmarks as bm

b = bm.CATALOG["branin"]
r = bayesopt.optimize(b["f"], b["bounds"], n_init=5, n_iter=25, rng=np.random.default_rng(0))
r["best_y"] - b["fmin"]                       # regret ~7e-3 after 30 evaluations; random search: ~1
rec = bayesopt.recommend(r)                   # point of lowest posterior mean, with its uncertainty
```

## Why engbayesopt?

- **Every component validated.** 122 automated checks in [`docs/VALIDATION.md`](docs/VALIDATION.md), rerun in CI
  with diff verification: kernels and GP posteriors against scikit-learn to `1e-10`–`1e-15`, analytic
  marginal-likelihood and spatial gradients against central differences to `1e-8`–`1e-9`, active-set bounded
  L-BFGS against SciPy L-BFGS-B to `0` (`< 1e-6`), far-left-tail normal log-CDF and Mills ratio to `1e-13`,
  expected improvement against quadrature, hypervolumes against exact geometry, and full loop convergence
  over seeds.
- **Nothing hidden.** Active-set L-BFGS, the Cholesky posterior, analytic spatial gradients, the EI/PI/LCB
  chain rules, Monte Carlo q-EI, and the autoregressive two-fidelity correlation parameter — each is a few
  dozen transparent lines the reader rebuilds in an "Inside the algorithm" cell and checks with `assert`
  against the library.
- **Black boxes with answers.** A noisy batch reactor (`models.reactor`), a materials synthesis with an
  unknown phase-purity boundary (`models.materials_*`), a two-objective catalyst (`models.catalyst`), and a
  neural-network hyperparameter log with diverged runs (`models.hyperparameter_loss`) — treated as black
  boxes until the final grading section reveals the truth.
- **Failures taught, not avoided.** Small-sample hyperparameter collapse, a noise estimate of zero from too
  few points, the winner's curse on the luckiest noisy draw, a smooth kernel explaining roughness as noise,
  unnormalised inputs, boundary optima, heavy-tailed outliers, and batches that crowd one peak.

## What's inside

| Module | Contents |
|---|---|
| `kernels` | RBF, Matérn 1/2, 3/2, 5/2, rational quadratic, periodic, linear; ARD; sums and products; analytic hyperparameter (`grads`) and spatial (`grad_x`) gradients; finite-difference checker |
| `gp` | Cholesky posterior, log marginal likelihood and gradient, multi-start projected L-BFGS fitting, prediction with/without noise and full covariance, analytic `predict_grad`, posterior sampling, closed-form LOO, constant mean |
| `optim` | Active-set projected L-BFGS with box bounds and backtracking line search, multi-start wrapper, bounded Nelder-Mead (`max_evals`), central finite differences |
| `special` | Dependency-free normal CDF (`math.erfc`), PDF, inverse CDF (Wichura AS 241), and Laplace continued-fraction `log_norm_cdf` / `mills_ratio` accurate to `~1e-13` in the far left tail |
| `acquisition` | EI (`ei_grad`), PI (`pi_grad`), LCB (`lcb_grad`, Srinivas `ucb_beta` / `ucb_sqrt_beta`), noisy-EI incumbent, Thompson sampling, max-value entropy (lite), O(M) discrete knowledge gradient, Monte Carlo q-EI, local penalisation |
| `bayesopt` | The BO loop: LHS initial design, standardised targets, principled unit-cube bounds (`fit_model`), analytic-gradient multi-start acquisition maximisation, batches, noisy mode, warm starts, `stop_tol`, posterior-mean recommendation |
| `baselines` | Random, grid, and Latin-hypercube search; single or multi-start restarted Nelder-Mead; compact CMA-ES with strict evaluation budgeting |
| `constraints` | Probability of feasibility, expected feasible improvement, constrained BO loop with warm starts and Gardner et al. (2014) pure-PF infeasible start, `LogTransform` |
| `multiobjective` | Pareto masks, exact 2-D and ref-filtered Monte Carlo hypervolume, EHVI by Monte Carlo, ParEGO with uniform Dirichlet weights and sign-safe reference points, ZDT1 |
| `multifidelity` | Two-fidelity autoregressive GP (`TwoFidelityGP`) with deterministic golden-section `rho` fitting, cost-aware acquisition, strictly budgeted nested-design loop |
| `forest` | O(n) prefix-sum bootstrapped regression trees (`RandomForest`) and forest-based BO (`forest_bo`) |
| `diagnostics` | Regret summaries over seeds, interval calibration and PIT, hyperparameter sensitivity (including composite kernels), acquisition convergence, lengthscale drift tables |
| `benchmarks` | Forrester (two fidelities), Branin, six-hump camel, Hartmann 3 and 6, Ackley, Rosenbrock, Levy, sphere; float64 catalogued minima; noisy and counted wrappers; unit-cube transforms |
| `models`, `datasets` | Course black boxes and four synthetic CSV datasets (`reactor_initial`, `materials_initial`, `catalyst_pareto`, `hyperparam_log`) |
| `plotting` | Optional lazy-Matplotlib module providing the Josey et al. (*Nature* 2024) 14-stop diverging `josey2024` colour map, categorical palette, and publication figure style (core remains pure NumPy) |

## Learn: the course

Twenty executed notebooks, each with learning objectives, an "Inside the algorithm" verification cell, and
three exercises (60 in total); every exercise has a worked solution in [`solutions/`](solutions/README.md).
Read all 40 executed notebooks directly on the [live Jupyter Book site](https://ktwyw.github.io/engbayesopt/)
or launch any notebook in Google Colab.

| # | Notebook | What it establishes | Solutions | Colab |
|---|---|---|:-:|:-:|
| 00 | [Why sequential design?](notebooks/00_why_sequential_design.ipynb) | expensive evaluations, fixed designs vs model-guided sequence, loop anatomy | [Sol 00](solutions/00_solutions.ipynb) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ktwyw/engbayesopt/blob/main/notebooks/00_why_sequential_design.ipynb) |
| 01 | [Gaussian processes from scratch](notebooks/01_gaussian_processes_from_scratch.ipynb) | prior draws, Cholesky posterior, scikit-learn check, observation noise, O(n³) cost | [Sol 01](solutions/01_solutions.ipynb) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ktwyw/engbayesopt/blob/main/notebooks/01_gaussian_processes_from_scratch.ipynb) |
| 02 | [Kernels](notebooks/02_kernels_and_what_they_assume.ipynb) | smoothness (Matérn vs RBF), lengthscale, ARD, composite kernels, gradient checks | [Sol 02](solutions/02_solutions.ipynb) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ktwyw/engbayesopt/blob/main/notebooks/02_kernels_and_what_they_assume.ipynb) |
| 03 | [Fitting hyperparameters](notebooks/03_fitting_hyperparameters.ipynb) | fit vs complexity terms in LML, analytic gradient, multi-start L-BFGS, local optima | [Sol 03](solutions/03_solutions.ipynb) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ktwyw/engbayesopt/blob/main/notebooks/03_fitting_hyperparameters.ipynb) |
| 04 | [Expected improvement](notebooks/04_expected_improvement.ipynb) | derivation, EI vs PI vs LCB, ξ and √β_t, analytic EI gradient, noisy incumbent | [Sol 04](solutions/04_solutions.ipynb) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ktwyw/engbayesopt/blob/main/notebooks/04_expected_improvement.ipynb) |
| 05 | [The loop in one dimension](notebooks/05_the_loop_in_one_dimension.ipynb) | six iterations watched, regret and max-EI curves, warm starts, stopping rules | [Sol 05](solutions/05_solutions.ipynb) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ktwyw/engbayesopt/blob/main/notebooks/05_the_loop_in_one_dimension.ipynb) |
| 06 | [Exploration vs exploitation](notebooks/06_exploration_versus_exploitation.ipynb) | policies over seeds on a trap function, schedules, smoothed-away narrow wells | [Sol 06](solutions/06_solutions.ipynb) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ktwyw/engbayesopt/blob/main/notebooks/06_exploration_versus_exploitation.ipynb) |
| 07 | [Noisy observations](notebooks/07_noisy_observations.ipynb) | winner's curse, posterior-mean recommendation, noise vs budget, replication | [Sol 07](solutions/07_solutions.ipynb) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ktwyw/engbayesopt/blob/main/notebooks/07_noisy_observations.ipynb) |
| 08 | [Higher dimensions and ARD](notebooks/08_higher_dimensions_and_ard.ipynb) | Hartmann-6 vs baselines, inert inputs with ARD, Ackley, budget per dimension | [Sol 08](solutions/08_solutions.ipynb) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ktwyw/engbayesopt/blob/main/notebooks/08_higher_dimensions_and_ard.ipynb) |
| 09 | [Optimising the acquisition](notebooks/09_optimising_the_acquisition.ipynb) | acquisition landscape, candidates vs grids vs analytic-gradient L-BFGS | [Sol 09](solutions/09_solutions.ipynb) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ktwyw/engbayesopt/blob/main/notebooks/09_optimising_the_acquisition.ipynb) |
| 10 | [Batches and parallelism](notebooks/10_batch_and_parallel_evaluations.ipynb) | greedy q-EI, Kriging believer, local penalisation, price of parallelism, asynchrony | [Sol 10](solutions/10_solutions.ipynb) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ktwyw/engbayesopt/blob/main/notebooks/10_batch_and_parallel_evaluations.ipynb) |
| 11 | [Unknown constraints](notebooks/11_unknown_constraints.ipynb) | constraint GPs, EFI, pure-PF infeasible starts, materials synthesis warm start | [Sol 11](solutions/11_solutions.ipynb) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ktwyw/engbayesopt/blob/main/notebooks/11_unknown_constraints.ipynb) |
| 12 | [Multi-objective](notebooks/12_multi_objective_optimisation.ipynb) | Pareto fronts, hypervolume, Monte Carlo EHVI, ParEGO, catalyst trade-off | [Sol 12](solutions/12_solutions.ipynb) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ktwyw/engbayesopt/blob/main/notebooks/12_multi_objective_optimisation.ipynb) |
| 13 | [Multi-fidelity](notebooks/13_multi_fidelity_optimisation.ipynb) | autoregressive GP, marginal-likelihood ρ, EI per unit cost, strict cost budget | [Sol 13](solutions/13_solutions.ipynb) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ktwyw/engbayesopt/blob/main/notebooks/13_multi_fidelity_optimisation.ipynb) |
| 14 | [Discrete and categorical inputs](notebooks/14_discrete_and_categorical_inputs.ipynb) | log transforms, integer rounding, one-hot ARD, random-forest surrogate, HPO log | [Sol 14](solutions/14_solutions.ipynb) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ktwyw/engbayesopt/blob/main/notebooks/14_discrete_and_categorical_inputs.ipynb) |
| 15 | [When BO fails](notebooks/15_when_bayesian_optimisation_fails.ipynb) | wrong kernel, scale mismatch, boundary optima, heavy-tailed outliers, checklist | [Sol 15](solutions/15_solutions.ipynb) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ktwyw/engbayesopt/blob/main/notebooks/15_when_bayesian_optimisation_fails.ipynb) |
| 16 | [BO vs designed experiments](notebooks/16_bayesian_optimisation_versus_designed_experiments.ipynb) | RSM vs BO on the same reactor and budget, Resolution IV fractional factorial start | [Sol 16](solutions/16_solutions.ipynb) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ktwyw/engbayesopt/blob/main/notebooks/16_bayesian_optimisation_versus_designed_experiments.ipynb) |
| 17 | [Diagnostics and reporting](notebooks/17_diagnostics_and_reporting.ipynb) | interval calibration, hyperparameter drift and sensitivity, LOO, report template | [Sol 17](solutions/17_solutions.ipynb) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ktwyw/engbayesopt/blob/main/notebooks/17_diagnostics_and_reporting.ipynb) |
| 18 | [Comparing optimisers fairly](notebooks/18_comparing_optimisers_fairly.ipynb) | benchmark protocol, matched budgets, medians & IQR over seeds, Mann-Whitney test | [Sol 18](solutions/18_solutions.ipynb) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ktwyw/engbayesopt/blob/main/notebooks/18_comparing_optimisers_fairly.ipynb) |
| 19 | [Project: the reactor in 40 runs](notebooks/19_project_optimising_the_reactor_with_40_runs.ipynb) | sequential, batch-of-4, and fixed-design strategies from logged data; graded report | [Sol 19](solutions/19_solutions.ipynb) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ktwyw/engbayesopt/blob/main/notebooks/19_project_optimising_the_reactor_with_40_runs.ipynb) |

The theory behind each method, with primary literature references, is in [`docs/THEORY.md`](docs/THEORY.md).

## Gallery

| | |
|:-:|:-:|
| <img src="docs/images/posterior.png" width="440"><br>A GP posterior, its 95% credible band, and four posterior draws | <img src="docs/images/acquisitions.png" width="440"><br>EI, PI, and −LCB compared on the same GP posterior |
| <img src="docs/images/regret.png" width="440"><br>BO (EI, ARD) against CMA-ES and random search on Hartmann-6 | <img src="docs/images/pareto.png" width="440"><br>Expected hypervolume improvement mapping the ZDT1 Pareto front |
| <img src="docs/images/batch.png" width="440"><br>Branin log₁₀ EI with a batch of four by local penalisation | <img src="docs/images/multifidelity.png" width="440"><br>Two-fidelity autoregressive GP vs high-fidelity-only GP on Forrester |

## Install

```bash
pip install "engbayesopt @ git+https://github.com/ktwyw/engbayesopt"
pip install "engbayesopt[notebooks] @ git+https://github.com/ktwyw/engbayesopt"     # with SciPy, Matplotlib, pandas, scikit-learn, JupyterLab
git clone https://github.com/ktwyw/engbayesopt && cd engbayesopt && pip install -e ".[dev]"   # development & test suite
pip install -e ".[book]" && jupyter-book build --html                                          # build the MyST HTML book locally
```

## Validation at a glance

| Reference | What is checked | Agreement |
|---|---|---|
| scikit-learn | kernel matrices (RBF, Matérn, rational quadratic, periodic, ARD), posterior mean and std, log marginal likelihood, fitted hyperparameters after multi-start optimisation | 10⁻⁷ to 10⁻¹⁵ |
| finite differences | every kernel hyperparameter gradient, LML gradient (kernel and noise), analytic `GP.predict_grad` across all 8 kernel families, non-degenerate EI/PI/LCB gradients | 10⁻⁸ or better |
| SciPy | unconstrained and box-constrained active-set L-BFGS, Nelder-Mead, far-left-tail `log_norm_cdf` and `mills_ratio`, catalogued minima, EI against quadrature, PI and feasibility | 10⁻⁶ to 10⁻¹³ |
| closed forms and theory | noise-free interpolation, return to prior far from data, LOO identity, posterior sampling, exact & MC hypervolume, Pareto masks, non-degenerate q-EI, ZDT1 front (`2/3`) | as stated |
| algorithm behaviour | EI-, LCB-, and PI-BO converge on Forrester, Branin, and Hartmann-3; BO beats random search by > 10× over seeds; batch, noisy, infeasible-start constrained, multi-objective (including negative objectives), and strictly budgeted two-fidelity loops converge; GP calibration | 122 / 122 pass |

## Companion projects

- **Design of Experiments:** [`engdoe`](https://github.com/ktwyw/engdoe) develops the response-surface methods
  that Notebook 16 compares directly against Bayesian optimisation on the same noisy reactor.
- **Symbolic & Scientific Computing Courses:** [`sympy-for-engineers`](https://github.com/ktwyw/sympy-for-engineers) ·
  [`from-formulas-to-programs`](https://github.com/ktwyw/from-formulas-to-programs)
- **Polymer Processing & Computational Rheology Books:**
  [`sheet-die-design`](https://github.com/ktwyw/sheet-die-design) ·
  [`melt-printing`](https://github.com/ktwyw/melt-printing) ·
  [`screw-extrusion`](https://github.com/ktwyw/screw-extrusion) ·
  [`computational-rheology-fundamentals`](https://github.com/ktwyw/computational-rheology-fundamentals) ·
  [`computational-rheology-applied`](https://github.com/ktwyw/computational-rheology-applied) ·
  [`computational-rheology-advanced`](https://github.com/ktwyw/computational-rheology-advanced)

## Author

Yanwei Wang · Department of Chemical and Materials Engineering, School of Engineering, Nazarbayev University
[yanwei.wang@nu.edu.kz](mailto:yanwei.wang@nu.edu.kz) · [NU Research Portal](https://research.nu.edu.kz/en/persons/yanwei-wang) · ORCID [0000-0002-8488-9833](https://orcid.org/0000-0002-8488-9833) · GitHub [@ktwyw](https://github.com/ktwyw)

## Citing

If you use `engbayesopt`, its course notebooks, or its benchmarks in teaching or research, please cite it
using [`CITATION.cff`](CITATION.cff):

```bibtex
@software{wang2026engbayesopt,
  author  = {Wang, Yanwei},
  title   = {{engbayesopt}: Bayesian Optimisation from Scratch in Python},
  version = {0.2.0},
  year    = {2026},
  url     = {https://github.com/ktwyw/engbayesopt}
}
```

## License

- **Code** (`src/engbayesopt/`, builders, tools, validation script, tests): MIT — see [LICENSE](LICENSE).
- **Text, figures, animations, notebook outputs, and synthetic course datasets** (`README.md`, `docs/`, `notebooks/`, `solutions/`, `src/engbayesopt/data/`): CC BY 4.0 — see [DATA_LICENSE.md](DATA_LICENSE.md).

Contributions welcome: see [CONTRIBUTING.md](CONTRIBUTING.md).
