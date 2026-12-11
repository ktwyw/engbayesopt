"""engbayesopt: Bayesian optimization from scratch in pure NumPy.

kernels         RBF, Matern, rational quadratic, periodic, linear; ARD; sums and products; analytic gradients
gp              Gaussian-process regression: Cholesky posterior, marginal likelihood and gradient, L-BFGS fitting,
                sampling, leave-one-out
optim           L-BFGS with bounds, multi-start, Nelder-Mead, finite differences
acquisition     EI (with gradient), PI, LCB, Thompson sampling, max-value entropy (lite), knowledge gradient, q-EI,
                local penalization
bayesopt        the BO loop: initial designs, standardized targets, acquisition maximization, batches, recommendations,
                regret
baselines       random, grid, LHS, Nelder-Mead, CMA-ES-lite
constraints     probability of feasibility, expected feasible improvement, constrained loop, log transforms
multiobjective  Pareto fronts, hypervolume (2-D exact, MC), EHVI by exact 2-D sweep / MC, ParEGO, ZDT1
multifidelity   Kennedy-O'Hagan conditional two-fidelity co-kriging GP, cost-aware acquisition, budgeted loop
diagnostics     regret summaries, calibration, hyperparameter sensitivity, convergence
forest          SMAC-style random-forest surrogate (law of total variance) and BO with it
benchmarks      Branin, Forrester, Hartmann 3/6, Ackley, Rosenbrock, Levy, six-hump camel; noisy and counted wrappers
models          synthetic engineering response-surface black boxes (reactor, materials, catalyst, hyperparameters)
datasets        bundled course CSV logs
special         normal, t, F, chi-square, and studentized-range distribution functions
plotting        optional Matplotlib publication styling (Josey et al. 2024 palette; lazy-loaded)
"""

from __future__ import annotations

import importlib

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

__version__ = "1.0.0"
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
    "plotting",
    "special",
]


def __getattr__(name: str):
    if name == "plotting":
        mod = importlib.import_module(".plotting", __name__)
        globals()["plotting"] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
