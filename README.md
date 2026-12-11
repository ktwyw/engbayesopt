<div align="center">

# Bayesian Optimization from Scratch in Python

**Learning by Computing — A Pure-NumPy Surrogate Optimization Library, 20 Executed Chapters, and 20 Worked-Solution Notebooks**

[![book](https://github.com/ktwyw/engbayesopt/actions/workflows/book.yml/badge.svg)](https://ktwyw.github.io/engbayesopt/)
[![tests](https://github.com/ktwyw/engbayesopt/actions/workflows/tests.yml/badge.svg)](https://github.com/ktwyw/engbayesopt/actions/workflows/tests.yml)
[![validation](https://img.shields.io/badge/validation-129%2F129%20checks-brightgreen)](docs/VALIDATION.md)
[![notebooks](https://img.shields.io/badge/notebooks-20%20chapters%20%2B%2020%20solutions-007ec6)](https://ktwyw.github.io/engbayesopt/)
[![python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)](pyproject.toml)
[![code license](https://img.shields.io/badge/code-MIT-green)](LICENSE)
[![content license](https://img.shields.io/badge/text%20%26%20figures-CC%20BY%204.0-lightgrey)](DATA_LICENSE.md)
[![ORCID](https://img.shields.io/badge/ORCID-0000--0002--8488--9833-a6ce39)](https://orcid.org/0000-0002-8488-9833)

<a href="https://ktwyw.github.io/engbayesopt/">
  <img src="docs/images/hero.gif" width="620" alt="Sequential Gaussian-process posterior mean, 95% credible band, and expected improvement locating the global minimum of Forrester's benchmark in 8 sequential evaluations">
</a>

**Read the interactive book:** [**https://ktwyw.github.io/engbayesopt/**](https://ktwyw.github.io/engbayesopt/)

</div>

`engbayesopt` implements **Bayesian optimization** from first principles in dependency-free NumPy (`dependencies = ["numpy>=1.24"]`) and teaches every algorithm by building and testing it in code:

- **Gaussian-process surrogates**: RBF, Matérn with $\nu \in \{1/2, 3/2, 5/2\}$, rational quadratic, periodic, linear, ARD, and sum/product kernels with analytic hyperparameter gradients; exact Cholesky conditioning; Type-II marginal-likelihood fitting via projected-gradient multi-start L-BFGS; and closed-form Leave-One-Out cross-validation.
- **Acquisition policies & parallel batches**: Closed-form Expected Improvement with analytic spatial gradient, Probability of Improvement, Srinivas GP-UCB with $\kappa_t = \sqrt{\beta_t}$, Thompson sampling, Max-Value Entropy Search with smooth Mills'-ratio tail asymptotics, discrete Knowledge Gradient, Monte Carlo $q\text{-EI}$, and Lipschitz Local Penalization.
- **Engineering extensions**: Unknown black-box inequality constraints via Expected Feasible Improvement (`constraints`), exact 2-D and Pareto-filtered Monte Carlo hypervolume with ParEGO and EHVI (`multiobjective`), Kennedy–O'Hagan conditional Schur-complement two-fidelity co-kriging (`multifidelity`), and SMAC law-of-total-variance Random-Forest surrogates (`forest`).
- **Diagnostics & honest benchmarking**: Predictive-interval calibration, standardized LOO residuals, hyperparameter sensitivity, Moré–Wild data profiles, rank statistics, and synthetic engineering black boxes with exact noise-free optima for grading.

## Quick Start

```python
import numpy as np
from engbayesopt import bayesopt, benchmarks as bm

b = bm.CATALOG["branin"]
r = bayesopt.optimize(b["f"], b["bounds"], n_init=5, n_iter=25, rng=np.random.default_rng(0))
print(f"{r['best_y'] - b['fmin']:.4f}")  # 0.0031 regret in 30 runs
rec = bayesopt.recommend(r)              # denoised posterior-mean minimizer
```

## Verification and Calibration at a Glance

<div align="center">
<a href="docs/VALIDATION.md">
  <img src="docs/images/checks_overview.png" width="680" alt="Machine-precision derivative and identity verification residuals alongside empirical Gaussian-process predictive interval calibration">
</a>
</div>

Every push runs **129 stratified checks** in [`docs/VALIDATION.md`](docs/VALIDATION.md):

| Verification Tier | Scope | Checks | Tolerance / Criterion |
|---|---|---:|---|
| **Tier&nbsp;1 — Exact Identities** | Analytic kernel, LML, and EI gradients vs central differences; closed-form EI quadrature; analytic LOO vs explicit $n-1$ refits; non-nested Schur-complement co-kriging variance collapse; exact 2-D hypervolume; SMAC total variance | `71/71` | $10^{-6}$ to $10^{-15}$ |
| **Tier&nbsp;2 — External Reference Solvers** | `scikit-learn` GP posteriors, covariances, and multi-start LML optima; `scipy.stats` extreme-tail quantiles for $\chi^2$, Student's $t$, $F$, and studentized range; `scipy.optimize` bounded L-BFGS-B optima | `29/29` | $10^{-4}$ to $10^{-12}$ |
| **Tier&nbsp;3 — Algorithmic & Statistical Behavior** | Multi-seed BO regret bounds vs random search and CMA-ES; noisy posterior-mean recommendation regret; Monte Carlo hypervolume and $q\text{-EI}$ consistency; empirical 90% GP interval coverage | `29/29` | Quantitative bounds |

## Gallery

Click any figure to open the corresponding chapter notebook:

| | |
|:-:|:-:|
| [<img src="docs/images/posterior.png" width="430" alt="GP prior and Cholesky posterior">](notebooks/01_gaussian_processes_from_scratch.ipynb)<br>**Ch 01 · GP Conditioning**: Prior draws vs Cholesky posterior mean, 95% band, and conditioned paths | [<img src="docs/images/acquisitions.png" width="430" alt="Expected Improvement, PI, and LCB">](notebooks/04_expected_improvement.ipynb)<br>**Ch 04–06 · Acquisition Policies**: Expected Improvement, Probability of Improvement, and GP-UCB with $\kappa_t = \sqrt{\beta_t}$ |
| [<img src="docs/images/regret.png" width="430" alt="Hartmann-6 regret and ARD">](notebooks/08_higher_dimensions_and_ard.ipynb)<br>**Ch 08 · Higher Dimensions & ARD**: Multi-seed simple regret and learned relevance $1/\ell_j$ on 6-D Hartmann-6 | [<img src="docs/images/batch.png" width="430" alt="Batch local penalization on Branin">](notebooks/10_batch_and_parallel_evaluations.ipynb)<br>**Ch 10 · Parallel Batch Design**: Unpenalized vs locally penalized $\log_{10}\mathrm{EI}$ selecting a batch $q = 4$ on Branin |
| [<img src="docs/images/constraints.png" width="430" alt="Constrained materials synthesis">](notebooks/11_unknown_constraints.ipynb)<br>**Ch 11 · Unknown Constraints**: Warm-started Expected Feasible Improvement on phase-pure materials synthesis | [<img src="docs/images/pareto.png" width="430" alt="Catalyst Pareto front and hypervolume">](notebooks/12_multi_objective_optimisation.ipynb)<br>**Ch 12 · Multi-Objective EHVI**: Expanding the 25-run logged catalyst Pareto front and dominated hypervolume |
| [<img src="docs/images/multifidelity.png" width="430" alt="Two-fidelity Kennedy-O'Hagan co-kriging">](notebooks/13_multi_fidelity_optimisation.ipynb)<br>**Ch 13 · Multi-Fidelity Co-Kriging**: High-only GP vs conditional Schur-complement co-kriging on non-nested data | [<img src="docs/images/reactor_capstone.png" width="430" alt="40-run batch reactor capstone">](notebooks/19_project_optimising_the_reactor_with_40_runs.ipynb)<br>**Ch 19 · 40-Run Reactor Capstone**: Warm-started noisy GP-BO vs random search graded against the noise-free optimum |

## Course Curriculum (20 Chapters + 20 Worked Solutions)

Every chapter follows a six-part *Learning by Computing* blueprint (*Learning Objectives*, *Physical Principles and Mathematical Formulation*, *Inside the Algorithm*, *Library Workflow and Publication Visuals*, *Summary and Self-Check Questions*, and *Exercises*) and runs standalone locally or via the one-click Google Colab index tables in [`notebooks/README.md`](notebooks/README.md) and [`solutions/README.md`](solutions/README.md).

| Ch | Chapter Notebook | Worked Solutions | Core Concepts & Engineering Case Study |
|:-:|---|:-:|---|
| **Part&nbsp;I** | **Probabilistic Surrogates & Gaussian Processes** | | |
| 00 | [Why Sequential Design?](notebooks/00_why_sequential_design.ipynb) | [Solutions&nbsp;00](solutions/00_solutions.ipynb) | Fixed grids and LHS vs surrogate-guided sequential sampling; simple regret |
| 01 | [Gaussian Processes from Scratch](notebooks/01_gaussian_processes_from_scratch.ipynb) | [Solutions&nbsp;01](solutions/01_solutions.ipynb) | Multivariate normal conditioning, Cholesky factorization, jitter, and $O(n^3)$ scaling |
| 02 | [Kernels and What They Assume](notebooks/02_kernels_and_what_they_assume.ipynb) | [Solutions&nbsp;02](solutions/02_solutions.ipynb) | RBF, Matérn $\nu \in \{1/2, 3/2, 5/2\}$, rational quadratic, periodic, linear, and sums/products |
| 03 | [Fitting Hyperparameters](notebooks/03_fitting_hyperparameters.ipynb) | [Solutions&nbsp;03](solutions/03_solutions.ipynb) | Log marginal likelihood data-fit vs complexity trade-off, analytic gradients, multi-start L-BFGS |
| **Part&nbsp;II** | **Acquisition Policies & The Sequential Loop** | | |
| 04 | [Expected Improvement](notebooks/04_expected_improvement.ipynb) | [Solutions&nbsp;04](solutions/04_solutions.ipynb) | Closed-form EI integral, analytic spatial gradient $\nabla \mathrm{EI}$, exploration parameter $\xi$ |
| 05 | [The Loop in One Dimension](notebooks/05_the_loop_in_one_dimension.ipynb) | [Solutions&nbsp;05](solutions/05_solutions.ipynb) | Unit-cube input scaling, target standardization, warm starts, and stopping diagnostics |
| 06 | [Exploration versus Exploitation](notebooks/06_exploration_versus_exploitation.ipynb) | [Solutions&nbsp;06](solutions/06_solutions.ipynb) | EI vs PI vs Srinivas GP-UCB comparing $\beta_t$ and $\kappa_t = \sqrt{\beta_t}$ vs Thompson sampling |
| 07 | [Noisy Observations](notebooks/07_noisy_observations.ipynb) | [Solutions&nbsp;07](solutions/07_solutions.ipynb) | Winner's curse on raw observations, denoised EI incumbent, posterior-mean recommendation, replication |
| **Part&nbsp;III** | **Scaling Up: Dimension, Inner Solvers & Parallelism** | | |
| 08 | [Higher Dimensions and ARD](notebooks/08_higher_dimensions_and_ard.ipynb) | [Solutions&nbsp;08](solutions/08_solutions.ipynb) | Distance concentration in $[0, 1]^d$, Automatic Relevance Determination, pruning inert axes |
| 09 | [Optimizing the Acquisition](notebooks/09_optimising_the_acquisition.ipynb) | [Solutions&nbsp;09](solutions/09_solutions.ipynb) | Multimodal EI plateaus, candidate screening + multi-start bounded L-BFGS, inner budget sensitivity |
| 10 | [Batch and Parallel Evaluations](notebooks/10_batch_and_parallel_evaluations.ipynb) | [Solutions&nbsp;10](solutions/10_solutions.ipynb) | Monte Carlo $q\text{-EI}$, Kriging Believer, Constant Liar, and Lipschitz Local Penalization |
| **Part&nbsp;IV** | **Engineering Extensions: Constraints, Pareto, Multi-Fidelity & Trees** | | |
| 11 | [Unknown Constraints](notebooks/11_unknown_constraints.ipynb) | [Solutions&nbsp;11](solutions/11_solutions.ipynb) | Constraint GPs, Expected Feasible Improvement, all-infeasible PoF search, warm-starting `materials_initial.csv` |
| 12 | [Multi-Objective Optimization](notebooks/12_multi_objective_optimisation.ipynb) | [Solutions&nbsp;12](solutions/12_solutions.ipynb) | Pareto dominance, exact 2-D and filtered MC hypervolume, ParEGO, EHVI on `catalyst_pareto.csv` |
| 13 | [Multi-Fidelity Optimization](notebooks/13_multi_fidelity_optimisation.ipynb) | [Solutions&nbsp;13](solutions/13_solutions.ipynb) | Kennedy–O'Hagan conditional Schur-complement co-kriging, variance-reduction cost-aware EI |
| 14 | [Discrete and Categorical Inputs](notebooks/14_discrete_and_categorical_inputs.ipynb) | [Solutions&nbsp;14](solutions/14_solutions.ipynb) | `LogTransform`, rounding traps, one-hot distances, SMAC Random-Forest BO on `hyperparam_log.csv` |
| **Part&nbsp;V** | **Failure Modes, DoE Comparison, Diagnostics & Capstone** | | |
| 15 | [When Bayesian Optimization Fails](notebooks/15_when_bayesian_optimisation_fails.ipynb) | [Solutions&nbsp;15](solutions/15_solutions.ipynb) | Needle-in-a-haystack spikes, step cliffs, $d \ge 20$ boundary concentration, heteroscedastic noise |
| 16 | [BO versus Designed Experiments](notebooks/16_bayesian_optimisation_versus_designed_experiments.ipynb) | [Solutions&nbsp;16](solutions/16_solutions.ipynb) | Full-box Central Composite Design & quadratic RSM vs GP-BO on quadratic and multimodal surfaces |
| 17 | [Diagnostics and Reporting](notebooks/17_diagnostics_and_reporting.ipynb) | [Solutions&nbsp;17](solutions/17_solutions.ipynb) | Fast analytic Leave-One-Out residuals, empirical interval coverage, lengthscale sensitivity |
| 18 | [Comparing Optimizers Fairly](notebooks/18_comparing_optimisers_fairly.ipynb) | [Solutions&nbsp;18](solutions/18_solutions.ipynb) | Paired seeds, Moré–Wild data profiles, Wilcoxon rank tests, Holm–Bonferroni correction |
| 19 | [Capstone: Batch Reactor in 40 Runs](notebooks/19_project_optimising_the_reactor_with_40_runs.ipynb) | [Solutions&nbsp;19](solutions/19_solutions.ipynb) | 12 logged LHS runs + 28 sequential runs on the noisy 4-D reactor graded against exact $y^{\ast} = 82.31\%$ |

Mathematical derivations and notation tables are collected in [`docs/THEORY.md`](docs/THEORY.md), [`docs/notation.md`](docs/notation.md), and [`docs/references.md`](docs/references.md).

## Package Architecture (`src/engbayesopt/`)

| Module | Responsibility |
|---|---|
| `kernels` | RBF, Matérn for $\nu \in \{1/2, 3/2, 5/2\}$, Rational Quadratic, Periodic, Linear, ARD, `Sum`, `Product`, analytic gradients |
| `gp` | Cholesky GP posterior, log marginal likelihood and analytic gradient, multi-start L-BFGS fitting, sampling, analytic LOO |
| `optim` | Projected-gradient bounded L-BFGS with Armijo backtracking, multi-start wrapper, Nelder–Mead, central differences |
| `acquisition` | EI + `ei_grad`, PI, LCB (`ucb_beta`, `ucb_kappa`), noisy incumbent, Thompson, MES-lite, discrete KG, MC $q\text{-EI}$, local penalizer |
| `bayesopt` | Sequential/batch BO loop, LHS/random designs, target standardization, inner optimizer, posterior-mean `recommend`, regret |
| `baselines` | Random, grid, and LHS search, bounded Nelder–Mead, compact diagonal/rank-update CMA-ES |
| `constraints` | `probability_feasible`, `joint_probability_feasible`, `expected_feasible_improvement`, `optimize_constrained`, `LogTransform` |
| `multiobjective` | `pareto_mask`, `hypervolume_2d`, filtered `hypervolume_mc`, `ehvi_mc`, `parego`, `zdt1` |
| `multifidelity` | Conditional Schur-complement `TwoFidelityGP`, `cost_aware_step`, budgeted `optimize_two_fidelity` |
| `forest` | Bootstrapped regression trees with SMAC law-of-total-variance predictive uncertainty and `forest_bo` |
| `diagnostics` | Multi-seed `regret_summary`, empirical interval `calibration`, `hyperparameter_sensitivity`, `lengthscale_table` |
| `benchmarks` | Forrester (2 fidelities), Branin, Six-Hump Camel, Hartmann 3/6, Ackley, Rosenbrock, Levy, Sphere; 16-digit optima |
| `models`, `datasets` | Synthetic 4-D reactor, constrained materials, 2-objective catalyst, hyperparameter surface, and 4 bundled CSV logs |
| `special` | Pure-NumPy AS 241 `norm_ppf`, incomplete gamma/beta, dynamically bracketed $\chi^2$, Student's $t$, $F$, and studentized-range quantiles |
| `plotting` | Lazy-loaded Matplotlib publication styling (`josey2024` 14-stop *Nature* palette, 4-spine boxed axes, inward ticks) |

## Installation

```bash
# Core pure-NumPy package only
pip install "engbayesopt @ git+https://github.com/ktwyw/engbayesopt.git"

# With Matplotlib, SciPy, pandas, and JupyterLab for running the 40 notebooks
pip install "engbayesopt[notebooks] @ git+https://github.com/ktwyw/engbayesopt.git"

# Editable development install + full verification suite
git clone https://github.com/ktwyw/engbayesopt.git
cd engbayesopt
pip install -e ".[dev,book]"
pytest -q
python docs/validate.py --strict
python tools/build_notebooks.py --check
```

## Companion Open Textbooks

- [`engdoe`](https://github.com/ktwyw/engdoe) — Classical Design of Experiments, factorial screening, Central Composite Designs, and Response Surface Methodology (contrasted directly with GP-BO in Chapter 16).
- [`computational-rheology-fundamentals`](https://github.com/ktwyw/computational-rheology-fundamentals), [`computational-rheology-applied`](https://github.com/ktwyw/computational-rheology-applied), and [`computational-rheology-advanced`](https://github.com/ktwyw/computational-rheology-advanced) — Three-volume Computational Rheology trilogy.
- [`polyphys`](https://github.com/ktwyw/polyphys) — Computational Polymer Physics in Python.
- [`molecular-simulations-1-foundations`](https://github.com/ktwyw/molecular-simulations-1-foundations) and [`computational-materials-science`](https://github.com/ktwyw/computational-materials-science) — Molecular Simulations and Multiscale Materials Modeling.
- [`sheet-die-design`](https://github.com/ktwyw/sheet-die-design) and [`melt-printing`](https://github.com/ktwyw/melt-printing) — Polymer Processing Engineering Case Studies.

## Author

Yanwei Wang · School of Engineering, Nazarbayev University, Astana, Kazakhstan · [NU Researcher Profile](https://research.nu.edu.kz/en/persons/yanwei-wang/) · [wangyanwei@gmail.com](mailto:wangyanwei@gmail.com) · ORCID [0000-0002-8488-9833](https://orcid.org/0000-0002-8488-9833) · [GitHub @ktwyw](https://github.com/ktwyw)

## Citing

If you use this book or its code in teaching or research, please cite it via [`CITATION.cff`](CITATION.cff) or:

```bibtex
@software{Wang2026engbayesopt,
  author  = {Wang, Yanwei},
  title   = {Bayesian Optimization from Scratch in Python --- Learning by Computing},
  year    = {2026},
  version = {1.1.0},
  url     = {https://github.com/ktwyw/engbayesopt}
}
```

## License

- **Code** (`src/engbayesopt/`, `tests/`, `tools/`, `lessons/`, `solution_lessons/`): MIT ([`LICENSE`](LICENSE))
- **Text, figures, notebook outputs, and synthetic course datasets** (`docs/`, `notebooks/`, `solutions/`, `src/engbayesopt/data/`): CC BY 4.0 ([`DATA_LICENSE.md`](DATA_LICENSE.md))
