# Bayesian Optimization from Scratch in Python

**Learning by Computing — 20 Executed Chapters, 20 Worked-Solution Notebooks, and a Pure-NumPy Surrogate Optimization Library**

*Yanwei Wang — School of Engineering, Nazarbayev University, Astana, Kazakhstan*

```{image} images/hero.gif
:alt: Sequential Gaussian-process posterior mean, 95% credible band, and expected improvement locating the global minimum of Forrester's benchmark in 8 sequential steps
:width: 620px
:align: center
```

When evaluating an engineering objective requires a batch-reactor synthesis, a finite-element flow solve, or a long molecular simulation, optimization is no longer an inner loop that can query millions of gradients. Instead, each measurement is a scarce budget decision: given $n$ noisy or noise-free observations collected so far, where should experiment $n + 1$ be placed?

This open computational textbook develops **Bayesian optimization** from first principles in transparent, dependency-minimal NumPy (`engbayesopt`) and tests every derivation immediately in executable code:

1. **Probabilistic Surrogates (Part I, Chapters 00–03)**: Why fixed designs under-resolve narrow optima; exact Gaussian-process conditioning via Cholesky factorization; stationary and non-stationary covariance kernels with analytic hyperparameter gradients; and Type-II maximum marginal likelihood estimation via multi-start bounded L-BFGS.
2. **Acquisition Policies & Observation Noise (Part II, Chapters 04–07)**: Closed-form Expected Improvement and its analytic gradient; the complete sequential loop with unit-cube scaling and target standardization; Probability of Improvement, GP-UCB with $\kappa_t = \sqrt{\beta_t}$, and Thompson sampling; and overcoming the noisy "winner's curse" via denoised incumbents and posterior-mean recommendations.
3. **Scaling Up (Part III, Chapters 08–10)**: Distance concentration and Automatic Relevance Determination (ARD) in moderate dimension; inner acquisition maximization across flat plateaus; and parallel batch design via Monte Carlo $q$-EI, Kriging Believer, and Lipschitz local penalization.
4. **Engineering Extensions (Part IV, Chapters 11–14)**: Unknown black-box inequality constraints via Expected Feasible Improvement; Pareto hypervolume, ParEGO, and Expected Hypervolume Improvement; Kennedy–O'Hagan conditional Schur-complement two-fidelity co-kriging; and log-warped, discrete, or categorical spaces with SMAC's law-of-total-variance random-forest surrogate.
5. **Failure Modes, DoE Comparison, Diagnostics & Capstone (Part V, Chapters 15–19)**: Structural failure regimes of stationary GP-BO; an un-handicapped comparison with classical Central Composite Design and quadratic Response Surface Methodology; fast analytic Leave-One-Out cross-validation and interval calibration; fair multi-seed data profiles and rank tests; and a 40-run noisy batch-reactor optimization capstone.

## Pedagogical Design

Every chapter follows a consistent six-part structure:

- **1. Learning Objectives and Engineering Context**: Concrete experimental budget and physical motivation.
- **2. Physical Principles and Mathematical Formulation**: Complete `$...$` / `$$...$$` derivations and a symbol-and-units table.
- **3. Inside the Algorithm**: Minimal NumPy implementation built and checked with `assert` statements *before* calling `engbayesopt`, alongside explicit numerical stability watch-outs.
- **4. Library Workflow and Publication Visuals**: Clean `engbayesopt` workflows with 200-dpi publication figures and a *How to Read the Figure* guide.
- **5. Summary and Self-Check Questions**: Distilled conceptual checks.
- **6. Exercises & Worked Solutions**: Three quantitative exercises per chapter (`60` total), each paired with a complete executed notebook under **Worked Solutions**.

## Verification & Reproducibility

The core `engbayesopt` library depends on **NumPy only** (`dependencies = ["numpy>=1.24"]`). In [`docs/VALIDATION.md`](VALIDATION.md), **129 automated checks** verify the package across three tiers:

- **Tier 1 (Exact Identities)**: Analytic kernel, marginal-likelihood, and EI gradients against central differences; closed-form quadrature; analytic Leave-One-Out equivalence; non-nested Schur-complement co-kriging variance collapse; and exact 2-D hypervolume geometry.
- **Tier 2 (External Solvers)**: `scikit-learn` GP posteriors and marginal-likelihood optima; `scipy.stats` extreme-tail distribution quantiles; and `scipy.optimize` bounded L-BFGS-B solutions.
- **Tier 3 (Statistical & Algorithmic Behavior)**: Multi-seed regret bounds, Monte Carlo hypervolume and $q$-EI consistency, and empirical predictive-interval coverage.

## Companion Open Textbooks

- [**Design of Experiments & Response Surface Methodology (`engdoe`)**](https://github.com/ktwyw/engdoe) — Factorial screening, Central Composite Designs, and ANOVA foundations contrasted directly in Chapter 16.
- [**Computational Rheology Trilogy (`fundamentals`, `applied`, `advanced`)**](https://github.com/ktwyw/computational-rheology-fundamentals) — Continuum mechanics, viscometric data fitting, and spectral/finite-element viscoelastic CFD.
- [**Computational Polymer Physics (`polyphys`)**](https://github.com/ktwyw/polyphys) — Chain statistics, Flory–Huggins phase equilibria, rubber networks, and reptation dynamics.
- [**Molecular Simulations I: Foundations (`molecular-simulations-1-foundations`)**](https://github.com/ktwyw/molecular-simulations-1-foundations) — Statistical mechanics, Monte Carlo, and Molecular Dynamics from scratch.
- [**Computational Materials Science (`computational-materials-science`)**](https://github.com/ktwyw/computational-materials-science) — Phase-field kinetics, crystal defects, and multiscale materials modeling.
