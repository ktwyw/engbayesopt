"""engbayesopt: Bayesian optimisation from scratch.

kernels         RBF, Matérn, rational quadratic, periodic, linear; ARD; sums and products; analytic gradients
gp              Gaussian-process regression: Cholesky posterior, marginal likelihood and gradient, L-BFGS fitting,
                analytic spatial gradients, sampling, leave-one-out
optim           projected L-BFGS with bounds, multi-start, Nelder-Mead, finite differences
acquisition     EI/PI/LCB (with analytic gradients), Thompson sampling, max-value entropy (lite), knowledge
                gradient, q-EI, local penalisation
bayesopt        the BO loop: initial designs, standardised targets, acquisition maximisation, batches,
                recommendations, regret
baselines       random, grid, LHS, Nelder-Mead (with restarts), CMA-ES-lite
constraints     probability of feasibility, expected feasible improvement, constrained loop, log transforms
multiobjective  Pareto fronts, hypervolume (2-D exact, MC), EHVI by MC, ParEGO, ZDT1
multifidelity   two-fidelity autoregressive GP, cost-aware acquisition, a budgeted two-fidelity loop
diagnostics     regret summaries, calibration, hyperparameter sensitivity, convergence
forest          random-forest surrogate and BO with it
benchmarks      Branin, Forrester, Hartmann 3/6, Ackley, Rosenbrock, Levy, six-hump camel; noisy and counted wrappers
models          the course's black boxes (reactor, materials, catalyst, hyperparameters)
datasets        the course data files
special         normal distribution functions (cdf, pdf, ppf, log-cdf, Mills ratio)
plotting        optional Josey (Nature 2024) Matplotlib palette and figure style (lazy import)
"""

from . import (
    acquisition,
    baselines,
    bayesopt,
    benchmarks,
    constraints,
    datasets,
    diagnostics,
    forest,
    gp,
    kernels,
    models,
    multifidelity,
    multiobjective,
    optim,
    special,
)

__version__ = "0.2.0"
__all__ = [
    "__version__",
    "acquisition",
    "baselines",
    "bayesopt",
    "benchmarks",
    "constraints",
    "datasets",
    "diagnostics",
    "forest",
    "gp",
    "kernels",
    "models",
    "multifidelity",
    "multiobjective",
    "optim",
    "special",
]
