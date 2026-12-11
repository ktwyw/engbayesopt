# Notation and Mathematical Conventions

Throughout the 20 chapters, worked solutions, and source modules, all optimization problems are posed in **minimization** form unless an engineering yield is explicitly negated via $f(\mathbf{x}) = -\text{yield}(\mathbf{x})$. Vectors are denoted in bold lowercase such as $\mathbf{x} \in \mathbb{R}^d$, matrices in bold uppercase such as $\mathbf{K} \in \mathbb{R}^{n \times n}$, and unit-cube rescaled coordinates by $\mathbf{u} \in [0, 1]^d$.

## Spaces, Coordinates, and Observations

| Symbol | Dimension / Domain | Meaning |
|---|---|---|
| $\mathcal{X} = \prod_{j=1}^d [a_j, b_j]$ | $\subset \mathbb{R}^d$ | Bounded physical design box (`bounds`) |
| $\mathbf{x} = (x_1, \dots, x_d)^{\top}$ | $\mathbb{R}^d$ | Design vector in original physical units |
| $\mathbf{u} = (u_1, \dots, u_d)^{\top}$ | $[0, 1]^d$ | Affine unit-cube coordinate, $u_j = (x_j - a_j)/(b_j - a_j)$ |
| $f(\mathbf{x})$ | $\mathbb{R}$ | Latent noise-free objective function to minimize |
| $f^{\ast} = \min_{\mathbf{x} \in \mathcal{X}} f(\mathbf{x})$ | $\mathbb{R}$ | Global minimum objective value on $\mathcal{X}$ |
| $\mathbf{x}^{\ast}$ | $\mathcal{X}$ | Global minimizer satisfying $f(\mathbf{x}^{\ast}) = f^{\ast}$ |
| $y_i = f(\mathbf{x}_i) + \varepsilon_i$ | $\mathbb{R}$ | Observed target with zero-mean Gaussian noise $\varepsilon_i \sim \mathcal{N}(0, \sigma_n^2)$ |
| $\tilde{y}_i = (y_i - \mu_y)/s_y$ | dimensionless | Standardized target passed to the internal surrogate (`gp.standardize_y`) |

## Gaussian-Process Surrogates (`kernels`, `gp`)

| Symbol | Formula / Domain | Meaning |
|---|---|---|
| $k(\mathbf{x}, \mathbf{x}')$ | $\mathcal{X} \times \mathcal{X} \to \mathbb{R}$ | Positive semi-definite covariance kernel |
| $\sigma_f^2$ | $(0, \infty)$ | Kernel signal variance (`variance`) |
| $\ell$ or $\boldsymbol{\ell} = (\ell_1, \dots, \ell_d)$ | $(0, \infty)^d$ | Isotropic or ARD correlation lengthscales (`lengthscale`) |
| $\nu$ | $\{1/2, 3/2, 5/2\}$ | Matérn smoothness parameter controlling sample differentiability |
| $\sigma_n^2$ | $[10^{-10}, \infty)$ | Homoscedastic observation noise variance (`GP.noise`) |
| $\mathbf{K}_y = \mathbf{K} + (\sigma_n^2 + \varepsilon_{\text{jit}})\mathbf{I}$ | $\mathbb{R}^{n \times n}$ | Regularized training covariance matrix with $\varepsilon_{\text{jit}} = 10^{-12}$ |
| $\mathbf{L}$ | $\mathbb{R}^{n \times n}$ | Lower-triangular Cholesky factor satisfying $\mathbf{K}_y = \mathbf{L}\mathbf{L}^{\top}$ |
| $\boldsymbol{\alpha} = \mathbf{K}_y^{-1}(\mathbf{y} - m_0 \mathbf{1})$ | $\mathbb{R}^n$ | Dual weight vector solved via $\mathbf{L}$ and $\mathbf{L}^{\top}$ |
| $\mu(\mathbf{x}), \sigma^2(\mathbf{x})$ | $\mathbb{R}, [0, \infty)$ | Posterior predictive mean and latent variance at query $\mathbf{x}$ |
| $\log p(\mathbf{y} \mid \mathbf{X}, \boldsymbol{\theta})$ | $\mathbb{R}$ | Log marginal likelihood (Type-II maximum likelihood objective) |

## Acquisition Functions and Regret (`acquisition`, `bayesopt`, `diagnostics`)

| Symbol | Definition | Meaning |
|---|---|---|
| $\phi(z), \Phi(z)$ | $\frac{1}{\sqrt{2\pi}}e^{-z^2/2}$, $\int_{-\infty}^z \phi(t) \mathrm{d}t$ | Standard normal density and cumulative distribution (`special`) |
| $f_{\min}$ | $\min_{1 \le i \le n} y_i$ or $\min_{1 \le i \le n} \mu(\mathbf{x}_i)$ | Current incumbent (raw best under noise-free, denoised under `noisy=True`) |
| $z(\mathbf{x})$ | $(f_{\min} - \xi - \mu(\mathbf{x})) / \sigma(\mathbf{x})$ | Standardized improvement score with optional exploration offset $\xi \ge 0$ |
| $\operatorname{EI}(\mathbf{x})$ | $(f_{\min} - \xi - \mu(\mathbf{x}))\Phi(z) + \sigma(\mathbf{x})\phi(z)$ | Analytical Expected Improvement |
| $\operatorname{PI}(\mathbf{x})$ | $\Phi(z(\mathbf{x}))$ | Probability of Improvement |
| $\beta_t, \kappa_t$ | $\beta_t = 2\ln(\lvert\mathcal{D}\rvert t^2 \pi^2 / (6\delta))$, $\kappa_t = \sqrt{\beta_t}$ | Srinivas et al. (2010) variance factor (`ucb_beta`) and $\sigma$-multiplier (`ucb_kappa`) |
| $\operatorname{LCB}(\mathbf{x})$ | $\mu(\mathbf{x}) - \kappa_t \sigma(\mathbf{x})$ | Lower Confidence Bound; `maximize_acquisition` maximizes $-\operatorname{LCB}$ |
| $r_t$ | $\min_{1 \le s \le t} f(\mathbf{x}_s) - f^{\ast}$ | Noise-free simple regret after $t$ evaluations |
| $R_T$ | $\sum_{t=1}^T (f(\mathbf{x}_t) - f^{\ast})$ | Cumulative regret over horizon $T$ |

## Extensions (`constraints`, `multiobjective`, `multifidelity`, `forest`)

| Symbol | Definition | Meaning |
|---|---|---|
| $c_j(\mathbf{x}) \le 0$ | $j = 1, \dots, m$ | Black-box inequality constraint (feasible when non-positive) |
| $\operatorname{PoF}(\mathbf{x})$ | $\prod_{j=1}^m \Phi(-\mu_{c_j}(\mathbf{x})/\sigma_{c_j}(\mathbf{x}))$ | Joint probability of feasibility under independent constraint GPs |
| $\operatorname{EFI}(\mathbf{x})$ | $\operatorname{EI}(\mathbf{x}; f_{\min}^{\text{feas}})\operatorname{PoF}(\mathbf{x})$ | Expected Feasible Improvement (Gardner et al. 2014; Gelbart et al. 2014) |
| $\operatorname{HV}(\mathcal{P}; \mathbf{r})$ | $\operatorname{Leb}\left(\bigcup_{\mathbf{y} \in \mathcal{P}} [\mathbf{y}, \mathbf{r}]\right)$ | Dominated hypervolume of Pareto front $\mathcal{P}$ bounded by reference point $\mathbf{r}$ |
| $\rho, \delta(\mathbf{x})$ | $f_H(\mathbf{x}) = \rho f_L(\mathbf{x}) + \delta(\mathbf{x})$ | Kennedy–O'Hagan autoregressive scaling factor and discrepancy GP |
| $k_{\text{eff}}(\mathbf{x}, \mathbf{x}')$ | $k_\delta(\mathbf{x}, \mathbf{x}') + \rho^2 k_{L \mid L}(\mathbf{x}, \mathbf{x}')$ | Conditional high-fidelity covariance kernel given low-fidelity data $\mathbf{y}_L$ |
| $\sigma_{\text{RF}}^2(\mathbf{x})$ | $\frac{1}{B}\sum_{b=1}^B (\mu_b^2 + \sigma_b^2) - \mu^2$ | SMAC random-forest law-of-total-variance predictive uncertainty |
