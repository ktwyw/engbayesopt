# Theory notes

What each module rests on, what the validation suite checks, and where to read more.

## Gaussian processes (`kernels`, `gp`, `optim`)

A Gaussian process is a prior over functions whose finite-dimensional marginals are normal with covariance
k(x, x′). Conditioning on observations y = f(X) + ε with ε ~ N(0, σ²I) gives the posterior mean
k(x, X)(K + σ²I)⁻¹y and variance k(x, x) − k(x, X)(K + σ²I)⁻¹k(X, x), computed through the Cholesky factor of
K + σ²I. The kernel encodes the prior: the Matérn family's ν sets differentiability (1/2 rough, 5/2 the usual
default, ∞ the squared exponential), the lengthscale the distance over which the function changes, the
variance its amplitude; one lengthscale per input (automatic relevance determination) lets the data switch
off inert inputs. Hyperparameters are chosen by maximising the log marginal likelihood
−½ y′K⁻¹y − ½ log|K| − (n/2) log 2π, whose two terms trade fit against complexity; its gradient
½ tr((αα′ − K⁻¹) ∂K/∂θ) with α = K⁻¹y costs no more than the likelihood itself, and the surface has local
optima (an interpolating ridge at short lengthscales and zero noise), hence multi-start active-set projected
L-BFGS with principled unit-cube bounds (`bayesopt.fit_model`). Every kernel also exposes analytic spatial
gradients `grad_x`, giving exact posterior mean and standard-deviation gradients in `GP.predict_grad`.
Leave-one-out predictions follow in closed form from K⁻¹. *Rasmussen & Williams, Gaussian Processes for
Machine Learning (2006), chapters 2, 4, 5; Nocedal & Wright, Numerical Optimization, chapter 7 for L-BFGS.*

## Acquisition functions (`acquisition`, `bayesopt`)

Given the posterior N(μ(x), σ²(x)) and an incumbent f*, expected improvement
EI = (f* − μ)Φ(z) + σφ(z), z = (f* − μ)/σ, is the expectation of max(f* − f(x), 0); probability of improvement
is Φ(z); the lower confidence bound μ − √β_t σ has regret guarantees when β_t grows like log t (so the
multiplier √β_t on σ grows like √(log t); Srinivas et al. 2010). Analytic gradients of EI (−Φ(z)∇μ + φ(z)∇σ),
PI, and LCB combined with analytic GP spatial gradients let the acquisition be maximised by multi-start
projected L-BFGS from the best of a random candidate set, keeping the inner problem tractable beyond two
dimensions. Under noise the incumbent should be the smallest posterior mean at the observed points rather than
the smallest observation (the winner's curse), and the final recommendation the point of smallest posterior
mean. Thompson sampling evaluates the minimiser of a posterior draw; max-value entropy search (Wang & Jegelka
2017) scores points by information about the optimal value (using Laplace's continued fraction in the far left
tail for exact Mills-ratio cancellation); the knowledge gradient (Frazier et al. 2009) by the expected
reduction of the minimum posterior mean. Batches use Monte Carlo q-EI (Ginsbourger et al. 2010), the Kriging
believer, or local penalisation with a Lipschitz estimate (González et al. 2016).
*Jones, Schonlau & Welch (1998); Shahriari et al., "Taking the human out of the loop" (2016); Frazier, "A
tutorial on Bayesian optimization" (2018); Garnett, Bayesian Optimization (2023).*

## Extensions (`constraints`, `multiobjective`, `multifidelity`, `forest`)

Unknown constraints c_j(x) ≤ 0 get their own GPs and the acquisition becomes EI times the product of
feasibility probabilities Φ(−μ_j/σ_j), falling back to pure probability of feasibility before any feasible
point has been observed (Gardner et al. 2014). With several objectives the goal is the Pareto front; the
hypervolume dominated up to a reference point measures progress, and expected hypervolume improvement
(Emmerich et al. 2006) is estimated here by Monte Carlo, while ParEGO (Knowles 2006) scalarises with uniform
Dirichlet random augmented-Tchebycheff weights and runs single-objective EI. Two fidelities are linked by the
autoregressive model f_high = ρ f_low + δ (Kennedy & O'Hagan 2000), fitted recursively on nested designs
(Le Gratiet 2013) with ρ by deterministic maximum marginal likelihood of the discrepancy, and the fidelity is
chosen by expected improvement per unit cost (with the cheap source discounted by the fraction of
high-fidelity variance it would remove) strictly within the cost budget. Random-forest surrogates (Hutter et
al. 2011, SMAC) replace the GP when inputs are categorical or conditional; their between-tree spread stands in
for the posterior variance and collapses far from the data. *Forrester, Sóbester & Keane, Engineering Design
via Surrogate Modelling (2008); Garnett (2023), chapters 7 and 11.*

## Baselines, diagnostics and benchmarking (`baselines`, `diagnostics`, `benchmarks`)

Random search, grids and Latin hypercubes are the fixed-design baselines; Nelder-Mead (single or restarted)
and CMA-ES (Hansen 2016) the local and evolutionary ones, built for hundreds of evaluations. A surrogate's
uncertainty is checked by calibration (coverage of central predictive intervals, the standard deviation of
standardised residuals), its fit by the drift of hyperparameters as data accumulate and by the sensitivity of
the next point to them, and a run's progress by simple regret (which needs the truth) or the decay of the
maximum acquisition (which does not). Comparisons are reported over seeds with medians and quartiles at
matched budgets; the catalogued minima of Branin, Hartmann, Ackley, Levy, Rosenbrock and the six-hump camel
are from the Virtual Library of Simulation Experiments (Surjanovic & Bingham). *Hansen, "The CMA evolution
strategy: a tutorial" (2016); Gneiting, Balabdaoui & Raftery (2007) on calibration.*
