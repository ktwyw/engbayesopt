<div align="center">

# engbayesopt

**Bayesian optimisation from scratch: a validated NumPy library, black-box course problems, and a 20-notebook course with worked solutions.**

[![tests](https://github.com/ktwyw/engbayesopt/actions/workflows/tests.yml/badge.svg)](https://github.com/ktwyw/engbayesopt/actions/workflows/tests.yml)
[![validation](https://img.shields.io/badge/validation-113%2F113%20checks-brightgreen)](docs/VALIDATION.md)
[![notebooks](https://img.shields.io/badge/notebooks-20%20%2B%2020%20solutions-orange)](notebooks)
[![python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)](pyproject.toml)
[![license](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![ORCID](https://img.shields.io/badge/ORCID-0000--0002--8488--9833-a6ce39)](https://orcid.org/0000-0002-8488-9833)

<img src="docs/images/hero.gif" width="560" alt="A Gaussian process posterior and expected improvement, iteration by iteration, finding the minimum of a one-dimensional function">

</div>

`engbayesopt` implements Bayesian optimisation in plain NumPy and teaches it through computation.
Gaussian-process regression with kernels that carry their own gradients and a marginal likelihood
maximised by a self-contained L-BFGS; expected improvement, probability of improvement, confidence bounds,
Thompson sampling, a max-value entropy search and a knowledge gradient; the loop with batches, noise,
constraints learned by trying, several objectives, two fidelities, and discrete or log-scaled inputs;
baselines (random, grid, Nelder-Mead, CMA-ES) to beat; and the diagnostics - calibration, hyperparameter
drift, regret and acquisition curves - that decide whether a recommendation deserves belief. The core
depends on NumPy only; scikit-learn, SciPy, closed forms and the behaviour of the algorithms on benchmarks
are used to check it.

```python
import numpy as np
from engbayesopt import bayesopt, benchmarks as bm

b = bm.CATALOG["branin"]
r = bayesopt.optimize(b["f"], b["bounds"], n_init=5, n_iter=25, rng=np.random.default_rng(0))
r["best_y"] - b["fmin"]                       # regret 4e-4 after 30 evaluations; random search: about 1
rec = bayesopt.recommend(r)                   # the point of lowest posterior mean, with its uncertainty
```

## Why engbayesopt?

- **Every component validated.** 113 checks in [`docs/VALIDATION.md`](docs/VALIDATION.md), rerun in CI: kernels
  and GP posteriors against scikit-learn to 1e-12, the marginal likelihood and its gradient against finite
  differences, the fitted hyperparameters against scikit-learn's optimiser to 1e-6 in the likelihood, expected
  improvement against numerical integration, hypervolumes against geometry, benchmark minima against the
  literature, and the loop's regret against random search over seeds.
- **Nothing hidden.** The L-BFGS, the Cholesky posterior, the EI gradient, the coordinate of every acquisition
  maximiser, the Monte Carlo q-EI, the two-fidelity model's correlation parameter - each is a few dozen lines
  the student rebuilds in an "Inside the algorithm" cell and checks against the library.
- **Black boxes with answers.** A noisy reactor with a run cost, a materials synthesis with an unknown
  decomposition boundary, a two-objective catalyst, and a hyperparameter surface that diverges - used as
  black boxes until the final section grades the answer against the truth.
- **Failures taught, not avoided.** An acquisition that cannot see a well narrower than the fitted
  lengthscale; a noise estimate of zero from too few points; the winner's curse on the best observation;
  a kernel that explains roughness as noise; inputs on the wrong scale; an optimum on the boundary; a
  batch that samples one peak four times; an incumbent rule that explores too much for the budget.

## What's inside

| Module | Contents |
|---|---|
| `kernels` | RBF, Matérn 1/2, 3/2, 5/2, rational quadratic, periodic, linear; ARD; sums and products; analytic gradients; a finite-difference checker |
| `gp` | Cholesky posterior, log marginal likelihood and gradient, multi-start L-BFGS fitting with bounds, prediction with or without noise and full covariance, posterior sampling, closed-form leave-one-out, constant mean |
| `optim` | L-BFGS with box bounds and a backtracking line search, multi-start, Nelder-Mead, finite differences |
| `acquisition` | EI with gradient, PI, LCB with the Srinivas β schedule, noisy-EI incumbent, Thompson sampling, max-value entropy (lite), discrete knowledge gradient, Monte Carlo q-EI, local penalisation with a Lipschitz estimate |
| `bayesopt` | the loop: LHS initial design, standardised targets, acquisition maximisation (candidates then L-BFGS), batches, noisy mode, warm starts from logged data, stopping on the acquisition, recommendation by posterior mean, regret |
| `baselines` | random, grid and Latin-hypercube search, Nelder-Mead, a compact CMA-ES |
| `constraints` | probability of feasibility, expected feasible improvement, a constrained loop, log transforms |
| `multiobjective` | Pareto masks, exact 2-D and Monte Carlo hypervolume, EHVI by Monte Carlo, ParEGO, ZDT1 |
| `multifidelity` | two-fidelity autoregressive GP with ρ by marginal likelihood, cost-aware acquisition, a budgeted two-fidelity loop |
| `forest` | a random-forest surrogate and BO with it |
| `diagnostics` | regret summaries over seeds, calibration of predictive intervals, hyperparameter sensitivity of the next point, convergence from the acquisition, hyperparameter tables |
| `benchmarks` | Forrester (two fidelities), Branin, six-hump camel, Hartmann 3 and 6, Ackley, Rosenbrock, Levy, sphere; catalogued minima; noisy and counted wrappers; unit-cube transforms |
| `models`, `datasets` | the course black boxes and four data files (reactor_initial, materials_initial, catalyst_pareto, hyperparam_log) |

## Learn: the course

Twenty executed notebooks, each with learning objectives, an "Inside the algorithm" cell that rebuilds a
method by hand and checks it against the library, and exercises with an "Implement it yourself" task; every
exercise has a worked solution in [`solutions/`](solutions). They open in Google Colab.

| # | Notebook | What it establishes |
|---|---|---|
| 00 | [Why sequential design?](notebooks/00_why_sequential_design.ipynb) | expensive evaluations, fixed designs vs a model-guided sequence, the loop's anatomy |
| 01 | [Gaussian processes from scratch](notebooks/01_gaussian_processes_from_scratch.ipynb) | prior draws, the Cholesky posterior, the noise term, cost |
| 02 | [Kernels](notebooks/02_kernels_and_what_they_assume.ipynb) | smoothness, lengthscale, ARD, composite kernels, gradient checks |
| 03 | [Fitting hyperparameters](notebooks/03_fitting_hyperparameters.ipynb) | the marginal likelihood's two terms, its gradient, multi-start L-BFGS, local optima, too few points |
| 04 | [Expected improvement](notebooks/04_expected_improvement.ipynb) | the derivation, EI vs PI vs LCB, ξ and β, the EI gradient, the incumbent under noise |
| 05 | [The loop in one dimension](notebooks/05_the_loop_in_one_dimension.ipynb) | six iterations watched, regret and acquisition curves, warm starts, stopping |
| 06 | [Exploration vs exploitation](notebooks/06_exploration_versus_exploitation.ipynb) | policies over seeds on a trap function, why no acquisition rescues a smoothed-away well |
| 07 | [Noisy observations](notebooks/07_noisy_observations.ipynb) | the winner's curse, posterior-mean recommendation, noise vs budget, replication |
| 08 | [Higher dimensions and ARD](notebooks/08_higher_dimensions_and_ard.ipynb) | Hartmann-6 vs baselines, inert inputs, Ackley, a budget per dimension |
| 09 | [Optimising the acquisition](notebooks/09_optimising_the_acquisition.ipynb) | the acquisition's shape, candidates vs grids vs L-BFGS, the cost to the outer loop |
| 10 | [Batches and parallelism](notebooks/10_batch_and_parallel_evaluations.ipynb) | q-EI, Kriging believer, local penalisation, the price of parallelism, asynchrony |
| 11 | [Unknown constraints](notebooks/11_unknown_constraints.ipynb) | constraint GPs, expected feasible improvement, no feasible point yet, the materials data |
| 12 | [Multi-objective](notebooks/12_multi_objective_optimisation.ipynb) | Pareto fronts, hypervolume, EHVI, ParEGO, the catalyst trade-off |
| 13 | [Multi-fidelity](notebooks/13_multi_fidelity_optimisation.ipynb) | the autoregressive model, ρ, EI per cost, a budgeted two-fidelity run |
| 14 | [Discrete and categorical inputs](notebooks/14_discrete_and_categorical_inputs.ipynb) | log transforms, rounding, one-hot blocks, the forest surrogate, the hyperparameter log |
| 15 | [When BO fails](notebooks/15_when_bayesian_optimisation_fails.ipynb) | wrong kernel, bad scaling, boundary optima, heavy tails, early overconfidence, a checklist |
| 16 | [BO vs designed experiments](notebooks/16_bayesian_optimisation_versus_designed_experiments.ipynb) | RSM and BO on the same reactor and budget, designed initial points, where the line falls |
| 17 | [Diagnostics and reporting](notebooks/17_diagnostics_and_reporting.ipynb) | calibration, hyperparameter drift and sensitivity, leave-one-out, a report template |
| 18 | [Comparing optimisers fairly](notebooks/18_comparing_optimisers_fairly.ipynb) | a protocol, matched budgets, medians and quartiles over seeds, a rank test |
| 19 | [Project: the reactor in 40 runs](notebooks/19_project_optimising_the_reactor_with_40_runs.ipynb) | sequential, batch and fixed-design strategies from logged data; a graded report |

The theory behind each method, with references, is in [`docs/THEORY.md`](docs/THEORY.md).

## Gallery

| | |
|:-:|:-:|
| <img src="docs/images/posterior.png" width="440"><br>A GP posterior, its band and three samples | <img src="docs/images/acquisitions.png" width="440"><br>EI, PI and LCB on the same posterior |
| <img src="docs/images/regret.png" width="440"><br>BO against random search and CMA-ES on Hartmann-6 | <img src="docs/images/pareto.png" width="440"><br>EHVI mapping the ZDT1 Pareto front |
| <img src="docs/images/batch.png" width="440"><br>A batch of four by local penalisation on the EI surface | |

## Install

```bash
pip install "engbayesopt @ git+https://github.com/ktwyw/engbayesopt"
pip install "engbayesopt[notebooks] @ git+https://github.com/ktwyw/engbayesopt"     # with SciPy, Matplotlib, pandas, JupyterLab
git clone https://github.com/ktwyw/engbayesopt && cd engbayesopt && pip install -e ".[dev]"   # development
```

## Validation at a glance

| Reference | What is checked | Agreement |
|---|---|---|
| scikit-learn | kernel matrices (RBF, Matérn, rational quadratic, periodic, ARD), posterior mean and std, log marginal likelihood, the fitted hyperparameters after multi-start optimisation | 10⁻⁶ to 10⁻¹² |
| finite differences | every kernel gradient, the marginal-likelihood gradient (kernel and noise), the EI gradient through the GP | 10⁻⁶ or better |
| SciPy | L-BFGS and Nelder-Mead against scipy.optimize, catalogued benchmark minima, EI against numerical integration, PI and feasibility against the normal cdf | 10⁻⁴ to 10⁻¹² |
| closed forms and theory | noise-free interpolation, return to the prior far from data, leave-one-out identity, posterior samples, hypervolumes, Pareto masks, q-EI of a single point, the ZDT1 front | as stated |
| algorithm behaviour | EI-, LCB- and PI-BO converge on Forrester, Branin and Hartmann-3; BO beats random search by an order of magnitude over seeds; batch, noisy, constrained, multi-objective and two-fidelity variants converge; calibration of a well-specified GP | as stated |

## Companion

The response-surface methods of [`engdoe`](https://github.com/ktwyw/engdoe) are where this course begins;
notebook 16 runs both on the same reactor, and uses `engdoe`-style designs as BO's initial points.

## Author

**Yanwei Wang** - personal open-source project.
[GitHub @ktwyw](https://github.com/ktwyw) · [ORCID 0000-0002-8488-9833](https://orcid.org/0000-0002-8488-9833) ·
wangyanwei@gmail.com

Also by the author: [engdoe](https://github.com/ktwyw/engdoe), [engregress](https://github.com/ktwyw/engregress), [engstoch](https://github.com/ktwyw/engstoch),
[englincontrol](https://github.com/ktwyw/englincontrol), [engnumeric](https://github.com/ktwyw/engnumeric), [engmolines](https://github.com/ktwyw/engmolines),
[engmath](https://github.com/ktwyw/engmath), [engstat](https://github.com/ktwyw/engstat), [fluidmech](https://github.com/ktwyw/fluidmech),
[engrheo](https://github.com/ktwyw/engrheo), [engthermo](https://github.com/ktwyw/engthermo), [engcolloid](https://github.com/ktwyw/engcolloid),
[engdiscrete](https://github.com/ktwyw/engdiscrete), [engreact](https://github.com/ktwyw/engreact), [engsep](https://github.com/ktwyw/engsep) and
[engbalance](https://github.com/ktwyw/engbalance).

## License

MIT - see [LICENSE](LICENSE). Contributions welcome: see [CONTRIBUTING.md](CONTRIBUTING.md).
