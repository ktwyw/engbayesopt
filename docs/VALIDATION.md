# Validation Report

Generated automatically by `python docs/validate.py --strict` and executed in CI on every push.
Checks are stratified into three verification tiers:

- **Tier 1 — Exact Closed Forms & Mathematical Identities**: `71 / 71` pass (machine-precision analytic derivatives, closed-form integrals, leave-one-out identities, Schur-complement co-kriging variance collapse, and exact geometry).
- **Tier 2 — External Reference Implementations (SciPy & scikit-learn)**: `29 / 29` pass (`scikit-learn` Gaussian-process posteriors and marginal-likelihood optima; `scipy.stats` extreme-tail quantiles; `scipy.optimize` L-BFGS-B optima).
- **Tier 3 — Algorithmic Convergence & Statistical Calibration**: `29 / 29` pass (fixed-seed Bayesian optimization regret bounds, multi-seed comparisons against random search, Monte Carlo hypervolume / q-EI consistency, and empirical GP interval calibration).

**Total: 129 / 129 checks pass.**


## Tier 1 — Exact Closed Forms & Mathematical Identities

### Special functions & quantiles

| Check | Reference / Bound | `engbayesopt` | Target / Threshold | Result |
|---|---|---:|---:|:-:|
| standard normal CDF at 0 | exact symmetry | 0.5 | 0.5 | pass |
| Student-t heavy-tail Cauchy quantile (nu = 1, p = 1 - 1e-11) | exact cot(pi * 1e-11) | 3.183098598e+10 | 3.183098862e+10 | pass |

### Kernels

| Check | Reference / Bound | `engbayesopt` | Target / Threshold | Result |
|---|---|---:|---:|:-:|
| RBF: analytic gradient w.r.t. log hyperparameters | central differences | 1.776356839e-09 | 0 | pass |
| RBF with ARD: analytic gradient w.r.t. log hyperparameters | central differences | 1.424757059e-09 | 0 | pass |
| Matern 1/2: analytic gradient w.r.t. log hyperparameters | central differences | 6.061262048e-10 | 0 | pass |
| Matern 3/2 with ARD: analytic gradient w.r.t. log hyperparameters | central differences | 3.20828808e-09 | 0 | pass |
| Matern 5/2: analytic gradient w.r.t. log hyperparameters | central differences | 7.509501909e-10 | 0 | pass |
| rational quadratic: analytic gradient w.r.t. log hyperparameters | central differences | 5.828212635e-10 | 0 | pass |
| periodic: gradient | central differences | 3.240483437e-10 | 0 | pass |
| sum and product kernels: gradient | central differences | 4.549098823e-10 | 0 | pass |
| minimum eigenvalue across all Gram matrices (PSD >= -1e-10) | Mercer PSD theorem | 0.006074196255 | -1e-10 | pass |
| Matern 5/2 minus Matern 1/2 correlation at r = 0.5 l (> 0) | smoothness ordering | 0.2221184827 | 0.001 | pass |

### Gaussian-process regression

| Check | Reference / Bound | `engbayesopt` | Target / Threshold | Result |
|---|---|---:|---:|:-:|
| gradient of log marginal likelihood (kernel and noise) | central differences | 1.526255877e-08 | 0 | pass |
| noise-free GP interpolates training targets | exact posterior limit | 3.771258805e-09 | 0 | pass |
| noise-free GP collapses posterior std at training inputs | exact posterior limit | 1.00498915e-05 | 0 | pass |
| far from data posterior mean reverts to prior mean 0 | prior reversion | 3.209734887e-195 | 0 | pass |
| far from data posterior variance reverts to prior variance 1 | prior reversion | 1 | 1 | pass |
| analytic leave-one-out means match explicit n-1 refits | Rasmussen & Williams Eq. 5.12 | 9.103828802e-15 | 0 | pass |
| constant mean shift equivariance (+5.0) | translation invariance | 8.881784197e-16 | 0 | pass |

### Optimisers

| Check | Reference / Bound | `engbayesopt` | Target / Threshold | Result |
|---|---|---:|---:|:-:|
| Nelder-Mead minimises Rosenbrock to (1, 1) | exact optimum (1, 1) | 8.403233664e-11 | 0 | pass |
| central finite-difference gradient of quadratic x'x | analytic 2x | 2.79555934e-10 | 0 | pass |

### Acquisition functions

| Check | Reference / Bound | `engbayesopt` | Target / Threshold | Result |
|---|---|---:|---:|:-:|
| expected improvement closed form (mu=0.3, sd=0.8, best=0.5) | scipy.integrate.quad | 0.4290757586 | 0.4290757586 | pass |
| expected improvement closed form (mu=1.0, sd=0.2, best=0.0) | scipy.integrate.quad | 1.069233107e-08 | 1.068360897e-08 | pass |
| expected improvement closed form (mu=-1.0, sd=1.5, best=0.0) | scipy.integrate.quad | 1.226679471 | 1.226679471 | pass |
| EI at zero std equals max(best - mu, 0) | exact limit | 0.3 | 0.3 | pass |
| probability of improvement | scipy.stats.norm.cdf | 0.5987063257 | 0.5987063257 | pass |
| EI exploration monotonicity: EI(sd=1.0) - EI(sd=0.5) at mu=0.5, best=0 | dEI/dsigma = phi(z) > 0 | 0.1561388221 | 0.01 | pass |
| analytic EI gradient through GP posterior | central differences | 0 | 0 | pass |
| GP-UCB beta_t schedule (Srinivas et al. 2010) at t=10, d=2, delta=0.1 | exact formula | 16.19720552 | 16.19720552 | pass |
| GP-UCB kappa_t = sqrt(beta_t) std multiplier | Srinivas et al. (2010) Theorem 1 | 4.024575198 | 4.024575198 | pass |
| discrete knowledge gradient non-negativity | Jensen's inequality (>= 0) | 8.151268413e-14 | -1e-09 | pass |
| max-value entropy minimum score (>= 0) | non-negative mutual information | 0 | -1e-09 | pass |

### Benchmark functions

| Check | Reference / Bound | `engbayesopt` | Target / Threshold | Result |
|---|---|---:|---:|:-:|
| forrester: catalogued global minimum f(xmin) == fmin | 16-digit analytical / L-BFGS-B optimum | -6.020740056 | -6.020740056 | pass |
| branin: catalogued global minimum f(xmin) == fmin | 16-digit analytical / L-BFGS-B optimum | 0.3978873577 | 0.3978873577 | pass |
| six_hump_camel: catalogued global minimum f(xmin) == fmin | 16-digit analytical / L-BFGS-B optimum | -1.031628453 | -1.031628453 | pass |
| hartmann3: catalogued global minimum f(xmin) == fmin | 16-digit analytical / L-BFGS-B optimum | -3.862779787 | -3.862779787 | pass |
| hartmann6: catalogued global minimum f(xmin) == fmin | 16-digit analytical / L-BFGS-B optimum | -3.322368011 | -3.322368011 | pass |
| ackley5: catalogued global minimum f(xmin) == fmin | 16-digit analytical / L-BFGS-B optimum | 4.440892099e-16 | 0 | pass |
| rosenbrock4: catalogued global minimum f(xmin) == fmin | 16-digit analytical / L-BFGS-B optimum | 0 | 0 | pass |
| levy4: catalogued global minimum f(xmin) == fmin | 16-digit analytical / L-BFGS-B optimum | 1.499759783e-32 | 0 | pass |
| sphere3: catalogued global minimum f(xmin) == fmin | 16-digit analytical / L-BFGS-B optimum | 0 | 0 | pass |
| affine unit-cube transforms to_unit / from_unit are exact inverses | exact identity | 0 | 0 | pass |

### The Bayesian-optimisation loop

| Check | Reference / Bound | `engbayesopt` | Target / Threshold | Result |
|---|---|---:|---:|:-:|
| batch BO (q=3, 8 batches from 5 init) evaluation count | 5 + 8 * 3 = 29 | 29 | 29 | pass |
| Latin hypercube stratification defect across 9 strata in 3-D | exact LHS permutation | 0 | 0 | pass |
| maximum step change in simple regret (monotone non-increasing) | <= 0.0 | 0 | 0 | pass |

### Baselines

| Check | Reference / Bound | `engbayesopt` | Target / Threshold | Result |
|---|---|---:|---:|:-:|
| 10 x 10 grid search simple regret on Branin | <= 2.0 | 0.3908487264 | 2 | pass |
| best_so_far maximum forward step (monotone non-increasing) | <= 0.0 | 0 | 0 | pass |

### Constrained optimisation

| Check | Reference / Bound | `engbayesopt` | Target / Threshold | Result |
|---|---|---:|---:|:-:|
| probability of feasibility P(c <= 0) for N(-0.5, 1) | scipy.stats.norm.cdf(0.5) | 0.6914624613 | 0.6914624613 | pass |
| constrained Branin (x1^2 + x2^2 <= 50): constraint value at best_x | <= 0.0 | -34.94920051 | 1e-09 | pass |
| LogTransform maps geometric midpoint 10^-2.5 to 0.5 | exact log10 midpoint | 0.5 | 0.5 | pass |

### Multi-objective optimisation

| Check | Reference / Bound | `engbayesopt` | Target / Threshold | Result |
|---|---|---:|---:|:-:|
| Pareto non-dominated mask on 5-point test set | exact dominance definition | 0 | 0 | pass |
| exact 2-D hypervolume by staircase sweep | analytic rectangle sum | 9 | 9 | pass |
| hypervolume of ZDT1 analytical front f2 = 1 - sqrt(f1) at ref (1, 1) | exact integral 2/3 | 0.666414226 | 0.6666666667 | pass |
| augmented Chebyshev scalarisation with weights (1, 0), rho = 0 | exact projection | 0.3 | 0.3 | pass |

### Multi-fidelity co-kriging

| Check | Reference / Bound | `engbayesopt` | Target / Threshold | Result |
|---|---|---:|---:|:-:|
| non-nested noise-free TwoFidelityGP collapses std at all high-fidelity points | Kennedy & O'Hagan (2000) Schur complement | 1.013769704e-05 | 0 | pass |

### Diagnostics and the forest surrogate

| Check | Reference / Bound | `engbayesopt` | Target / Threshold | Result |
|---|---|---:|---:|:-:|
| regret_summary median curve maximum step (monotone non-increasing) | <= 0.0 | 0 | 0 | pass |
| hyperparameter sensitivity argmax count across 5 lengthscale multipliers | 5 multipliers | 5 | 5 | pass |
| single-tree (B=1) SMAC within-leaf predictive std minimum (> 0) | law of total variance | 0.008117779741 | 0.0001 | pass |

### Course black boxes and datasets

| Check | Reference / Bound | `engbayesopt` | Target / Threshold | Result |
|---|---|---:|---:|:-:|
| reactor noise-free yield at box centre (170, 60, 1.5, 250) | exact polynomial | 74 | 74 | pass |
| materials phase-purity constraint violation at (0.5, 0.9, 0.9, 0.5) | c(x) > 0 infeasible | 0.47 | 0.4 | pass |
| materials noise-free yield lower bound (>= 0) | [0, 1] range | 0.9490981952 | 0 | pass |
| materials noise-free yield upper bound (<= 1) | [0, 1] range | 0.9490981952 | 1 | pass |
| catalyst conversion trade-off: (-conv at x1=0.9) - (-conv at x1=0.1) | < 0 (higher conversion) | -0.4886772059 | -0.1 | pass |
| catalyst cost trade-off: (cost at x1=0.9) - (cost at x1=0.1) | > 0 (higher cost) | 0.48 | 0.1 | pass |
| hyperparameter loss divergence penalty at (lr=0.08, batch=32, dropout=0.3) | exact penalty 2.0 | 2 | 2 | pass |
| reactor_initial.csv row count | 12 LHS runs | 12 | 12 | pass |
| reactor_initial.csv out-of-bounds row count | all within REACTOR_BOUNDS | 0 | 0 | pass |
| materials_initial.csv feasibility-flag mismatches vs materials_feasible | exact match | 0 | 0 | pass |
| catalyst_pareto.csv initial Pareto front size (>= 3) | non-trivial front | 11 | 3 | pass |
| catalyst_pareto.csv initial Pareto front size (<= 12) | non-trivial front | 11 | 12 | pass |
| hyperparam_log.csv diverged-status mismatches vs val_loss >= 2.0 | exact match | 0 | 0 | pass |


## Tier 2 — External Reference Implementations (SciPy & scikit-learn)

### Special functions & quantiles

| Check | Reference / Bound | `engbayesopt` | Target / Threshold | Result |
|---|---|---:|---:|:-:|
| standard normal quantile AS 241 vs SciPy across [1e-12, 1 - 1e-12] | scipy.stats.norm.ppf | 8.881784197e-16 | 0 | pass |
| chi-square quantile (df = 4, p = 1 - 1e-10) | scipy.stats.chi2.ppf | 52.66796304 | 52.66796304 | pass |
| F-distribution quantile (d1 = 3, d2 = 5, p = 1 - 1e-9) | scipy.stats.f.ppf | 8817.937012 | 8817.937012 | pass |
| studentized range extreme quantile (k = 10, nu = 2, p = 0.999) | scipy.stats.studentized_range.ppf | 100.4983508 | 100.4983507 | pass |

### Kernels

| Check | Reference / Bound | `engbayesopt` | Target / Threshold | Result |
|---|---|---:|---:|:-:|
| RBF: covariance matrix | scikit-learn kernels | 2.109423747e-15 | 0 | pass |
| RBF with ARD: covariance matrix | scikit-learn kernels | 1.554312234e-15 | 0 | pass |
| Matern 1/2: covariance matrix | scikit-learn kernels | 1.110223025e-15 | 0 | pass |
| Matern 3/2 with ARD: covariance matrix | scikit-learn kernels | 2.442490654e-15 | 0 | pass |
| Matern 5/2: covariance matrix | scikit-learn kernels | 7.771561172e-16 | 0 | pass |
| rational quadratic: covariance matrix | scikit-learn kernels | 4.440892099e-16 | 0 | pass |
| periodic: covariance | scikit-learn ExpSineSquared | 7.771561172e-16 | 0 | pass |

### Gaussian-process regression

| Check | Reference / Bound | `engbayesopt` | Target / Threshold | Result |
|---|---|---:|---:|:-:|
| posterior mean (fixed hyperparameters) | scikit-learn GaussianProcessRegressor | 6.790301654e-10 | 0 | pass |
| posterior std (latent, without noise) | scikit-learn | 4.757942929e-10 | 0 | pass |
| posterior std (with observation noise) | scikit-learn | 4.190339187e-10 | 0 | pass |
| log marginal likelihood | scikit-learn | -2.183679087 | -2.183679095 | pass |
| fitted hyperparameters maximise marginal likelihood vs scikit-learn | scikit-learn n_restarts_optimizer=5 | -0.5385331757 | -0.5385331757 | pass |
| fitted ARD lengthscales vs scikit-learn | scikit-learn | 2.797502889e-07 | 0 | pass |

### Optimisers

| Check | Reference / Bound | `engbayesopt` | Target / Threshold | Result |
|---|---|---:|---:|:-:|
| L-BFGS minimises Rosenbrock from (-1.2, 1) | scipy.optimize.minimize L-BFGS-B | 2.629522485e-05 | 0 | pass |
| bounded L-BFGS matches SciPy L-BFGS-B at active bound x1 = 0.5 | scipy L-BFGS-B | 6.407851989e-07 | 0 | pass |

### Benchmark functions

| Check | Reference / Bound | `engbayesopt` | Target / Threshold | Result |
|---|---|---:|---:|:-:|
| forrester: SciPy L-BFGS-B from xmin finds no deeper minimum | stationarity | 0 | -1e-09 | pass |
| branin: SciPy L-BFGS-B from xmin finds no deeper minimum | stationarity | -2.220446049e-16 | -1e-09 | pass |
| six_hump_camel: SciPy L-BFGS-B from xmin finds no deeper minimum | stationarity | 0 | -1e-09 | pass |
| hartmann3: SciPy L-BFGS-B from xmin finds no deeper minimum | stationarity | 0 | -1e-09 | pass |
| hartmann6: SciPy L-BFGS-B from xmin finds no deeper minimum | stationarity | -1.776356839e-15 | -1e-09 | pass |
| ackley5: SciPy L-BFGS-B from xmin finds no deeper minimum | stationarity | 1.465494393e-14 | -1e-09 | pass |
| rosenbrock4: SciPy L-BFGS-B from xmin finds no deeper minimum | stationarity | 0 | -1e-09 | pass |
| levy4: SciPy L-BFGS-B from xmin finds no deeper minimum | stationarity | 1.499759783e-32 | -1e-09 | pass |
| sphere3: SciPy L-BFGS-B from xmin finds no deeper minimum | stationarity | 0 | -1e-09 | pass |

### Course black boxes and datasets

| Check | Reference / Bound | `engbayesopt` | Target / Threshold | Result |
|---|---|---:|---:|:-:|
| reactor_optimum continuous maximum matches SciPy L-BFGS-B | scipy L-BFGS-B | 82.30948905 | 82.30948905 | pass |


## Tier 3 — Algorithmic Convergence & Statistical Calibration

### Gaussian-process regression

| Check | Reference / Bound | `engbayesopt` | Target / Threshold | Result |
|---|---|---:|---:|:-:|
| posterior sample mean error (4000 draws) | Monte Carlo <= 0.02 | 0.001484352768 | 0.02 | pass |
| posterior sample std error (4000 draws) | Monte Carlo <= 0.02 | 0.002000266015 | 0.02 | pass |

### Acquisition functions

| Check | Reference / Bound | `engbayesopt` | Target / Threshold | Result |
|---|---|---:|---:|:-:|
| Thompson sampling mode index distance from posterior mean argmin | <= 3 grid cells | 0 | 3 | pass |
| Monte Carlo q-EI for q = 1 matches analytic EI | analytic EI | 0.09092079231 | 0.09116491332 | pass |
| submodularity lower bound: q-EI(q=2) / EI(q=1) >= 0.95 | monotonicity | 0.9966099976 | 0.95 | pass |
| submodularity upper bound: q-EI(q=2) <= 2 * EI(q=1) | subadditivity | 0.0906125706 | 0.1918415846 | pass |

### The Bayesian-optimisation loop

| Check | Reference / Bound | `engbayesopt` | Target / Threshold | Result |
|---|---|---:|---:|:-:|
| forrester: EI-BO simple regret after 30 evaluations | <= 0.1 | 8.17212964e-12 | 0.1 | pass |
| branin: EI-BO simple regret after 30 evaluations | <= 0.1 | 1.637871934e-05 | 0.1 | pass |
| hartmann3: EI-BO simple regret after 30 evaluations | <= 0.1 | 0.02050282914 | 0.1 | pass |
| Branin (30 evals): median BO regret / median random-search regret | <= 0.10 | 0.001055496785 | 0.1 | pass |
| Branin (30 evals): worst of 5 BO seeds minus best of 20 random searches | <= 0.05 | -0.0692835335 | 0.05 | pass |
| LCB-BO simple regret on Branin (30 evals) | <= 0.1 | 0.01865469338 | 0.1 | pass |
| PI-BO (xi=0.05) simple regret on Branin (30 evals) | <= 1.0 | 0.04082624903 | 1 | pass |
| batch BO (q=3, local penalisation) simple regret on Branin | <= 0.1 | 0.006303416551 | 0.1 | pass |
| noisy Branin (sd=2.0): true regret of posterior-mean recommendation | <= 1.0 | 0.175745071 | 1 | pass |
| in-sample RMSE of predict_original in physical units on Branin | <= 0.5 | 1.613777745e-06 | 0.5 | pass |

### Baselines

| Check | Reference / Bound | `engbayesopt` | Target / Threshold | Result |
|---|---|---:|---:|:-:|
| Nelder-Mead simple regret on Branin (60 evals) | <= 0.05 | 2.220805795e-07 | 0.05 | pass |
| CMA-ES-lite worst-of-3 regret on 3-D sphere (200 evals) | <= 0.05 | 5.011955057e-05 | 0.05 | pass |

### Constrained optimisation

| Check | Reference / Bound | `engbayesopt` | Target / Threshold | Result |
|---|---|---:|---:|:-:|
| constrained Branin: simple regret of feasible recommendation | <= 0.5 | 1.471046602e-06 | 0.5 | pass |

### Multi-objective optimisation

| Check | Reference / Bound | `engbayesopt` | Target / Threshold | Result |
|---|---|---:|---:|:-:|
| Monte Carlo hypervolume (with dominated & out-of-ref points) matches exact 2-D value | exact 2-D hypervolume | 9.0031725 | 9 | pass |
| ParEGO hypervolume gain on ZDT1 over 20 iterations | > 0.0 | 3.89780917 | 0.001 | pass |
| ParEGO non-dominated Pareto set cardinality on ZDT1 | >= 4 points | 8 | 4 | pass |

### Multi-fidelity co-kriging

| Check | Reference / Bound | `engbayesopt` | Target / Threshold | Result |
|---|---|---:|---:|:-:|
| two-fidelity co-kriging RMSE / high-only GP RMSE on Forrester | < 1.0 | 0.05134678423 | 0.75 | pass |
| cost-aware two-fidelity BO simple regret on Forrester (budget 70) | <= 0.05 | 0.0003600498615 | 0.05 | pass |
| number of fidelity levels queried by cost-aware acquisition | both low and high (2) | 2 | 2 | pass |

### Diagnostics and the forest surrogate

| Check | Reference / Bound | `engbayesopt` | Target / Threshold | Result |
|---|---|---:|---:|:-:|
| empirical coverage of nominal 90 % GP predictive intervals (400 test points) | nominal 0.90 | 0.9025 | 0.9 | pass |
| standardised residual standard deviation on 400 test points | nominal 1.00 | 0.9867905326 | 1 | pass |
| random-forest training R^2 | >= 0.90 | 0.9863011672 | 0.9 | pass |
| forest-BO Branin best_y / median random-search best_y (40 evals) | < 1.0 | 0.5325991725 | 0.95 | pass |
