# Mathematical Theory Notes

This reference summarizes the exact mathematical formulations implemented across `src/engbayesopt/` and verified by `python docs/validate.py --strict`.

## 1. Gaussian-Process Regression (`kernels`, `gp`, `optim`)

A Gaussian process $f \sim \mathcal{GP}(m_0, k)$ places a prior over functions $f : \mathcal{X} \to \mathbb{R}$ such that any finite collection of evaluations $\mathbf{f} = (f(\mathbf{x}_1), \dots, f(\mathbf{x}_n))^{\top}$ follows a multivariate normal distribution $\mathcal{N}(m_0 \mathbf{1}, \mathbf{K})$ with Gram matrix $K_{ij} = k(\mathbf{x}_i, \mathbf{x}_j)$.

Given noisy observations $\mathbf{y} = \mathbf{f} + \boldsymbol{\varepsilon}$ with $\boldsymbol{\varepsilon} \sim \mathcal{N}(\mathbf{0}, \sigma_n^2 \mathbf{I})$, let $\mathbf{r} = \mathbf{y} - m_0 \mathbf{1}$ and factor the regularized covariance matrix via Cholesky decomposition:

$$
\mathbf{K}_y = \mathbf{K} + (\sigma_n^2 + \varepsilon_{\text{jit}})\mathbf{I} = \mathbf{L}\mathbf{L}^{\top}, \qquad \boldsymbol{\alpha} = \mathbf{L}^{-\top}\mathbf{L}^{-1}\mathbf{r}.
$$

At any batch of test inputs $\mathbf{X}_{\ast}$ with cross-covariance $\mathbf{K}_{\ast} = k(\mathbf{X}, \mathbf{X}_{\ast})$ and $\mathbf{V} = \mathbf{L}^{-1}\mathbf{K}_{\ast}$, the exact conditional posterior is Gaussian with mean and latent covariance

$$
\boldsymbol{\mu}(\mathbf{X}_{\ast}) = m_0 \mathbf{1} + \mathbf{K}_{\ast}^{\top}\boldsymbol{\alpha}, \qquad \boldsymbol{\Sigma}(\mathbf{X}_{\ast}) = k(\mathbf{X}_{\ast}, \mathbf{X}_{\ast}) - \mathbf{V}^{\top}\mathbf{V}.
$$

### Kernel Smoothness and Automatic Relevance Determination (ARD)

Using scaled Euclidean distance $r(\mathbf{x}, \mathbf{x}') = \sqrt{\sum_{j=1}^d (x_j - x_j')^2 / \ell_j^2}$, the Matérn family governs mean-square sample-path differentiability (`kernels.Matern`):

$$
k_{1/2}(r) = \sigma_f^2 \exp(-r), \qquad
k_{3/2}(r) = \sigma_f^2 (1 + \sqrt{3} r)\exp(-\sqrt{3} r), \qquad
k_{5/2}(r) = \sigma_f^2 \left(1 + \sqrt{5} r + \frac{5}{3}r^2\right)\exp(-\sqrt{5} r),
$$

converging as $\nu \to \infty$ to the infinitely differentiable squared-exponential (RBF) kernel $k_{\infty}(r) = \sigma_f^2 \exp(-r^2/2)$. Assigning one lengthscale $\ell_j$ per coordinate allows marginal-likelihood maximization to suppress irrelevant dimensions via $\ell_j \gg 1$.

### Log Marginal Likelihood and Analytic Gradient

Hyperparameters $\boldsymbol{\theta} = (\log \boldsymbol{\ell}, \log \sigma_f^2, \log \sigma_n^2)$ are estimated by maximizing the log marginal likelihood

$$
\log p(\mathbf{y} \mid \mathbf{X}, \boldsymbol{\theta}) = -\frac{1}{2}\mathbf{r}^{\top}\boldsymbol{\alpha} - \sum_{i=1}^n \log L_{ii} - \frac{n}{2}\log(2\pi),
$$

whose analytic derivative with respect to each log-parameter $\eta_j$ requires only $\mathbf{W} = \boldsymbol{\alpha}\boldsymbol{\alpha}^{\top} - \mathbf{K}_y^{-1}$:

$$
\frac{\partial \log p(\mathbf{y} \mid \mathbf{X}, \boldsymbol{\theta})}{\partial \eta_j} = \frac{1}{2}\operatorname{tr}\left(\mathbf{W}\frac{\partial \mathbf{K}_y}{\partial \eta_j}\right) = \frac{1}{2}\sum_{p,q=1}^n W_{pq}\frac{\partial (\mathbf{K}_y)_{pq}}{\partial \eta_j}.
$$

Because $\log p(\mathbf{y} \mid \mathbf{X}, \boldsymbol{\theta})$ can exhibit both a smooth signal mode and a short-lengthscale white-noise plateau, `GP.optimize_hyperparameters` runs multi-start projected-gradient L-BFGS (`optim.lbfgs`). Holding hyperparameters and $m_0$ fixed, exact Leave-One-Out predictive moments follow in $O(n^3)$ without refitting (`GP.loo`, Rasmussen & Williams 2006, Eq. 5.12):

$$
\mu_{-i} = y_i - \frac{\alpha_i}{[\mathbf{K}_y^{-1}]_{ii}}, \qquad \sigma_{-i}^2 = \frac{1}{[\mathbf{K}_y^{-1}]_{ii}}.
$$

## 2. Acquisition Policies and Batch Design (`acquisition`, `bayesopt`)

Given predictive normal marginals $f(\mathbf{x}) \mid \mathcal{D}_n \sim \mathcal{N}(\mu(\mathbf{x}), \sigma^2(\mathbf{x}))$ and incumbent $f_{\min}$:

- **Expected Improvement (Jones, Schonlau & Welch 1998)**:
  $$
  \operatorname{EI}(\mathbf{x}) = \mathbb{E}\left[\max(f_{\min} - \xi - f(\mathbf{x}), 0)\right] = (f_{\min} - \xi - \mu(\mathbf{x}))\Phi(z) + \sigma(\mathbf{x})\phi(z), \qquad z = \frac{f_{\min} - \xi - \mu(\mathbf{x})}{\sigma(\mathbf{x})},
  $$
  with exact spatial gradient $\nabla \operatorname{EI}(\mathbf{x}) = -\Phi(z)\nabla\mu(\mathbf{x}) + \phi(z)\nabla\sigma(\mathbf{x})$ because the implicit $\nabla z$ terms cancel via $(f_{\min} - \xi - \mu)\phi(z) - \sigma z \phi(z) = 0$.
- **Lower Confidence Bound (Srinivas et al. 2010)**:
  $$
  \operatorname{LCB}_t(\mathbf{x}) = \mu(\mathbf{x}) - \kappa_t \sigma(\mathbf{x}), \qquad \kappa_t = \sqrt{\beta_t}, \qquad \beta_t = 2\ln\left(\frac{\lvert\mathcal{D}\rvert t^2 \pi^2}{6\delta}\right).
  $$
  In `engbayesopt.acquisition`, `ucb_beta` returns $\beta_t$ and `ucb_kappa` returns $\kappa_t = \sqrt{\beta_t}$.
- **Max-Value Entropy Search (Wang & Jegelka 2017)**: Approximating $f^{\ast}$ via posterior minimum draws $\{y_s^{\ast}\}_{s=1}^S$ and $\gamma_s(\mathbf{x}) = (\mu(\mathbf{x}) - y_s^{\ast})/\sigma(\mathbf{x})$,
  $$
  \alpha_{\text{MES}}(\mathbf{x}) = \frac{1}{S}\sum_{s=1}^S \left[\frac{\gamma_s \phi(\gamma_s)}{2\Phi(\gamma_s)} - \ln \Phi(\gamma_s)\right],
  $$
  evaluated via a smooth five-term Mills'-ratio asymptotic expansion $\ln(-\gamma_s) + \frac{1}{2}\ln(2\pi) - \frac{1}{2} + 2\gamma_s^{-2} - \frac{15}{2}\gamma_s^{-4} + \frac{148}{3}\gamma_s^{-6}$ for $\gamma_s < -15$ to prevent floating-point underflow in $\Phi(\gamma_s)$ while preserving $C^1$ continuity across the splice.
- **Local Penalization for Parallel Batches (González et al. 2016)**: Given Lipschitz constant $L = \max_{\mathbf{x}} \lVert \nabla \mu(\mathbf{x}) \rVert_2$ and strict lower bound $m_{\min} < \min_j \mu(\mathbf{x}_j)$, pending batch selections $\{\mathbf{x}_j\}_{j=1}^{k-1}$ multiply positive acquisition scores (using $\ln(1 + e^{\alpha})$ softplus for real-valued $-\operatorname{LCB}$ scores) by
  $$
  \varphi(\mathbf{x}; \mathbf{x}_j) = \Phi\left(\frac{L\lVert \mathbf{x} - \mathbf{x}_j \rVert_2 - (\mu(\mathbf{x}_j) - m_{\min})}{\sigma(\mathbf{x}_j)}\right).
  $$

## 3. Constraints, Multi-Objective, Multi-Fidelity, and Forests

- **Unknown Inequality Constraints (`constraints`)**: Modeling each black-box constraint $c_j(\mathbf{x}) \le 0$ with an independent standardized GP $(\tilde{\mu}_{c_j}, \tilde{\sigma}_{c_j})$ and restoring physical units $(\mu_{c_j}, \sigma_{c_j}) = (m_{c_j} + s_{c_j}\tilde{\mu}_{c_j}, s_{c_j}\tilde{\sigma}_{c_j})$, Expected Feasible Improvement is
  $$
  \operatorname{EFI}(\mathbf{x}) = \operatorname{EI}(\mathbf{x}; f_{\min}^{\text{feas}})\prod_{j=1}^m \Phi\left(-\frac{\mu_{c_j}(\mathbf{x})}{\sigma_{c_j}(\mathbf{x})}\right),
  $$
  falling back to pure joint feasibility $\prod_j \Phi(-\mu_{c_j}/\sigma_{c_j})$ until the first feasible point is discovered.
- **Multi-Objective Pareto Search (`multiobjective`)**: Progress of a non-dominated set $\mathcal{P} \subset \{\mathbf{y} : \mathbf{y} < \mathbf{r}\}$ is measured by dominated hypervolume $\operatorname{HV}(\mathcal{P}; \mathbf{r})$ (computed exactly in $O(\lvert\mathcal{P}\rvert \log \lvert\mathcal{P}\rvert)$ in 2-D and by Pareto-filtered Monte Carlo in $m \ge 3$ objectives) and optimized via Expected Hypervolume Improvement (`ehvi_mc`) or ParEGO augmented Chebyshev scalarization $s_{\mathbf{w}}(\tilde{\mathbf{y}}) = \max_j w_j \tilde{y}_j + \rho_{\text{aug}}\sum_j w_j \tilde{y}_j$ with uniform $\operatorname{Dirichlet}(\mathbf{1})$ simplex weights.
- **Conditional Two-Fidelity Co-Kriging (`multifidelity`)**: Under Kennedy & O'Hagan's (2000) autoregressive model $f_H(\mathbf{x}) = \rho f_L(\mathbf{x}) + \delta(\mathbf{x})$ with $\delta \perp f_L$, conditioning $f_H$ on arbitrary (possibly non-nested) low-fidelity observations $\mathbf{y}_L$ yields the exact Schur-complement prior for high-fidelity conditioning:
  $$
  f_H \mid \mathbf{y}_L \sim \mathcal{GP}\left(\rho \mu_{L \mid L}(\cdot) + m_\delta, \quad k_\delta(\cdot, \cdot) + \rho^2 k_{L \mid L}(\cdot, \cdot)\right),
  $$
  which collapses to Le Gratiet's (2013) decoupled variance formula $k_\delta$ at $\mathbf{X}_H$ only when $\mathbf{X}_H \subset \mathbf{X}_L$ is observed without noise so that $k_{L \mid L}(\mathbf{X}_H, \mathbf{X}_H) = \mathbf{0}$, while preserving exact high-fidelity variance collapse on general non-nested designs. Low-fidelity candidates are scored per unit cost by discounting $\operatorname{EI}_H(\mathbf{x})$ by the squared conditional correlation $\operatorname{Cov}(f_H(\mathbf{x}), y_L(\mathbf{x}) \mid \mathcal{D})^2 / [\operatorname{Var}(y_L(\mathbf{x}) \mid \mathcal{D})\operatorname{Var}(f_H(\mathbf{x}) \mid \mathcal{D})]$.
- **Random-Forest Law of Total Variance (`forest`)**: Following SMAC (Hutter, Hoos & Leyton-Brown 2011), each regression tree $b \in \{1, \dots, B\}$ stores both leaf mean $\mu_b(\mathbf{x})$ and empirical within-leaf variance $\sigma_b^2(\mathbf{x})$, yielding total predictive variance
  $$
  \sigma_{\text{RF}}^2(\mathbf{x}) = \frac{1}{B}\sum_{b=1}^B \left(\mu_b(\mathbf{x})^2 + \sigma_b^2(\mathbf{x})\right) - \left(\frac{1}{B}\sum_{b=1}^B \mu_b(\mathbf{x})\right)^2.
  $$
