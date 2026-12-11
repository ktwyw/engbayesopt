# %% [markdown]
# # 03 · Fitting Hyperparameters: Marginal Likelihood, Occam's Razor, and Failure Modes
#
# In practice, neither the correlation lengthscales $\boldsymbol{\ell}$, nor the signal amplitude $\sigma_f^2$, nor the measurement noise variance $\sigma_n^2$ is known prior to running experiments. Empirical Bayes (Type-II maximum likelihood) estimates them directly from observed data by integrating out the infinite-dimensional latent function $f$ and maximizing the marginal density $p(\mathbf{y} \mid \mathbf{X}, \boldsymbol{\theta})$. This chapter derives the Gaussian log marginal likelihood and its trace gradient, demonstrates its built-in trade-off between data fit and model complexity, diagnoses mean-function misspecification on uncentered targets, and exposes multimodality and small-sample fragility.
#
# **Prerequisites:** [Chapters 01](01_gaussian_processes_from_scratch.ipynb) and [02](02_kernels_and_what_they_assume.ipynb); matrix calculus ( $\partial \log\det \mathbf{K}$, $\partial \mathbf{K}^{-1}$ ).  
# **Estimated time:** 60 minutes.

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
#
# 1. **Decompose** the Gaussian log marginal likelihood into its quadratic data-fit reward, log-determinant complexity penalty, and normalization constant, explaining how it selects hyperparameters without cross-validation splits.
# 2. **Derive and implement** the exact trace gradient $\partial \log p / \partial \log \theta_j$ via Cholesky factors in NumPy, matching `engbayesopt.gp.GP.lml_and_grad` to $< 10^{-11}$ and central finite differences to $< 10^{-7}$.
# 3. **Diagnose** prior-mean misspecification (`mean="zero"` vs. `mean="constant"`) on non-zero engineering baselines ( $y + 20$ ), explaining why an uncentered zero-mean GP artificially inflates $\sigma_f^2$ and degrades log marginal likelihood.
# 4. **Identify and mitigate** hyperparameter optimization pitfalls—multimodal white-noise vs. smooth local optima (addressed by multi-start L-BFGS) and flat small-sample likelihood surfaces ( $n \le 8$ ).
#
# ### Engineering Context
#
# Cross-validation is luxury-priced during early Bayesian optimization when only $n = 6$ to $15$ reactor or simulation runs exist: holding out validation folds starves an already tiny surrogate. Marginal likelihood estimation uses all $n$ observations simultaneously and infers observation noise $\sigma_n^2$ even without experimental replicates by separating variation coherent at scale $\ell$ from incoherent point-to-point scatter.

# %% [markdown]
# ## 2. Physical Principles and Mathematical Formulation
#
# Under the Gaussian process model $\mathbf{y} = m_0\mathbf{1}_n + \mathbf{f} + \boldsymbol{\varepsilon}$ with prior $\mathbf{f} \mid \mathbf{X}, \boldsymbol{\theta} \sim \mathcal{N}(\mathbf{0}, \mathbf{K}_{\boldsymbol{\theta}})$ and independent noise $\boldsymbol{\varepsilon} \sim \mathcal{N}(\mathbf{0}, \sigma_n^2 \mathbf{I}_n)$, marginalizing out the latent vector $\mathbf{f} \in \mathbb{R}^n$ is exact because the sum of independent Gaussians is Gaussian:
#
# $$
# p(\mathbf{y} \mid \mathbf{X}, \boldsymbol{\theta}) = \int_{\mathbb{R}^n} p(\mathbf{y} \mid \mathbf{f}, \sigma_n^2) p(\mathbf{f} \mid \mathbf{X}, \boldsymbol{\theta}) \mathrm{d}\mathbf{f} = \mathcal{N}\left(\mathbf{y} \mid m_0\mathbf{1}_n, \mathbf{K}_y\right),
# $$
#
# where $\mathbf{K}_y = \mathbf{K}_{\boldsymbol{\theta}} + (\sigma_n^2 + \eta)\mathbf{I}_n = \mathbf{L}\mathbf{L}^{\top}$ and $\mathbf{r} = \mathbf{y} - m_0\mathbf{1}_n$. Using $\log\det \mathbf{K}_y = \log(\det \mathbf{L})^2 = 2 \sum_{i=1}^n \log L_{ii}$, the **log marginal likelihood** (LML) takes the three-term form (Rasmussen and Williams 2006, Eq. 5.8):
#
# $$
# \log p(\mathbf{y} \mid \mathbf{X}, \boldsymbol{\theta}) = \underbrace{-\frac{1}{2} \mathbf{r}^{\top}\mathbf{K}_y^{-1}\mathbf{r}}_{\text{data-fit term}} \underbrace{- \sum_{i=1}^n \log L_{ii}}_{\text{complexity penalty}} \underbrace{- \frac{n}{2}\log(2\pi)}_{\text{normalization}}.
# $$
#
# - **Data-fit term** ${-\frac{1}{2}\mathbf{r}^{\top}\boldsymbol{\alpha}}$ (with $\boldsymbol{\alpha} = \mathbf{K}_y^{-1}\mathbf{r}$ ): measures Mahalanobis residual error; shrinking $\ell$ or $\sigma_n^2$ increases flexibility and generally makes this term less negative.
# - **Complexity penalty** ${-\frac{1}{2}\log\det \mathbf{K}_y = -\sum_{i=1}^n \log L_{ii}}$: equals minus the logarithmic volume of the prior predictive ellipsoid; overly flexible short-lengthscale kernels spread probability mass across vast function spaces and pay a steep determinant penalty (**Bayesian Occam's razor**).
#
# ### Analytic Gradient with Respect to Log-Hyperparameters
#
# Using the matrix identities $\frac{\partial \mathbf{K}_y^{-1}}{\partial \psi_j} = -\mathbf{K}_y^{-1} \frac{\partial \mathbf{K}_y}{\partial \psi_j} \mathbf{K}_y^{-1}$ and $\frac{\partial \log\det \mathbf{K}_y}{\partial \psi_j} = \operatorname{tr}\left(\mathbf{K}_y^{-1} \frac{\partial \mathbf{K}_y}{\partial \psi_j}\right)$ for $\psi_j = \log \theta_j$, differentiation yields
#
# $$
# \frac{\partial \log p(\mathbf{y} \mid \mathbf{X}, \boldsymbol{\theta})}{\partial \log \theta_j} = \frac{1}{2} \mathbf{r}^{\top}\mathbf{K}_y^{-1} \frac{\partial \mathbf{K}_y}{\partial \log \theta_j} \mathbf{K}_y^{-1}\mathbf{r} - \frac{1}{2}\operatorname{tr}\left(\mathbf{K}_y^{-1} \frac{\partial \mathbf{K}_y}{\partial \log \theta_j}\right) = \frac{1}{2}\operatorname{tr}\left[\left(\boldsymbol{\alpha}\boldsymbol{\alpha}^{\top} - \mathbf{K}_y^{-1}\right)\frac{\partial \mathbf{K}_y}{\partial \log \theta_j}\right].
# $$
#
# Defining the symmetric weight matrix $\mathbf{W} = \boldsymbol{\alpha}\boldsymbol{\alpha}^{\top} - \mathbf{K}_y^{-1}$, each partial derivative reduces to an $\mathcal{O}(n^2)$ Frobenius inner product $\frac{1}{2}\sum_{p,q} W_{pq} (\partial K_{y,pq}/\partial \log \theta_j)$ once $\mathbf{K}_y^{-1} = \mathbf{L}^{-\top}\mathbf{L}^{-1}$ has been solved from the Cholesky factor. For the log noise variance $\log \sigma_n^2$, $\partial \mathbf{K}_y / \partial \log \sigma_n^2 = \sigma_n^2 \mathbf{I}_n$, giving $\frac{1}{2}\sigma_n^2 \operatorname{tr}(\mathbf{W})$.
#
# | Symbol | Meaning | Dimensions / Units |
# | :--- | :--- | :--- |
# | $\boldsymbol{\theta}, \boldsymbol{\psi}$ | Positive hyperparameter vector and log-vector $\psi_j = \log \theta_j$ | Mixed / dimensionless log-scale |
# | $\mathbf{r}$ | Centered target vector $\mathbf{y} - m_0 \mathbf{1}_n$ | Objective units |
# | $\mathbf{K}_y, \mathbf{L}$ | Regularized covariance matrix ( $n \times n$ ) and Cholesky factor $\mathbf{L}\mathbf{L}^{\top} = \mathbf{K}_y$ | Squared / linear objective units |
# | $\boldsymbol{\alpha}$ | Dual residual vector $\mathbf{K}_y^{-1}\mathbf{r}$ | Inverse objective units |
# | $\mathbf{W}$ | Gradient sensitivity matrix $\boldsymbol{\alpha}\boldsymbol{\alpha}^{\top} - \mathbf{K}_y^{-1}$ | Inverse squared objective units |
# | $\log p(\mathbf{y} \mid \mathbf{X}, \boldsymbol{\theta})$ | Gaussian log marginal likelihood | Nats (dimensionless log-density) |

# %%
from engbayesopt import gp
from engbayesopt import kernels as kn
from engbayesopt import optim

# %% [markdown]
# ## 3. Inside the Algorithm: Step-by-Step Verification and Numerical Watch-Outs
#
# We first implement `neg_lml_and_grad_np` from scratch in NumPy for an isotropic 1-D RBF kernel and verify both the scalar objective and all three log-parameter derivatives ( $\log \ell$, $\log \sigma_f^2$, $\log \sigma_n^2$ ) against `gp.GP.lml_and_grad` and central finite differences. Second, we quantify the critical difference between `mean="zero"` and `mean="constant"` when engineering responses carry a non-zero baseline offset ( $y + 20$ ).

# %%
def neg_lml_and_grad_np(log_params: np.ndarray, X: np.ndarray, y: np.ndarray, m0: float = 0.0) -> tuple[float, np.ndarray]:
    """From-scratch negative log marginal likelihood and gradient for 1-D RBF + Gaussian noise."""
    ell, sf2, sn2 = float(np.exp(log_params[0])), float(np.exp(log_params[1])), float(np.exp(log_params[2]))
    n = len(y)
    r2 = ((X[:, 0:1] - X[:, 0:1].T) / ell) ** 2
    K = sf2 * np.exp(-0.5 * r2)
    K_y = K + (sn2 + 1e-12) * np.eye(n)
    L = np.linalg.cholesky(K_y)
    res = y - m0
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, res))

    fit_term = -0.5 * float(res @ alpha)
    complexity_term = -float(np.sum(np.log(np.diag(L))))
    norm_term = -0.5 * n * math.log(2.0 * math.pi)
    lml = fit_term + complexity_term + norm_term

    K_inv = np.linalg.solve(L.T, np.linalg.solve(L, np.eye(n)))
    W = np.outer(alpha, alpha) - K_inv
    d_lml_dlog_ell = 0.5 * float(np.sum(W * (K * r2)))
    d_lml_dlog_sf2 = 0.5 * float(np.sum(W * K))
    d_lml_dlog_sn2 = 0.5 * float(np.trace(W)) * sn2
    return -lml, -np.array([d_lml_dlog_ell, d_lml_dlog_sf2, d_lml_dlog_sn2])


rng0 = R(0)
X20 = rng0.random((20, 1))
y20 = np.sin(2.0 * np.pi * X20[:, 0]) + 0.20 * rng0.normal(size=20)

p_init = np.array([math.log(0.30), math.log(1.0), math.log(0.04)])
nlml_np, grad_np = neg_lml_and_grad_np(p_init, X20, y20, m0=0.0)

gp_probe = gp.GP(kn.RBF(0.30, 1.0), noise=0.04, mean="zero").fit(X20, y20, optimize=False)
nlml_lib, grad_lib = gp_probe.lml_and_grad(p_init)
grad_fd = optim.finite_difference_grad(lambda q: neg_lml_and_grad_np(q, X20, y20, m0=0.0)[0], p_init)

err_val = abs(nlml_np - nlml_lib)
err_grad_lib = float(np.max(np.abs(grad_np - grad_lib)))
err_grad_fd = float(np.max(np.abs(grad_np - grad_fd)))

assert err_val < 1e-12, f"Negative LML mismatch vs library: {err_val}"
assert err_grad_lib < 1e-11, f"Analytic gradient mismatch vs library: {err_grad_lib}"
assert err_grad_fd < 1e-7, f"Analytic gradient mismatch vs finite differences: {err_grad_fd}"

print(f"Analytic grad d(-log p)/d[log ell, log sf2, log sn2]: {grad_np.round(6)}")
print(f"Central finite-difference gradient                  : {grad_fd.round(6)}")
print(f"Max discrepancy vs library = {err_grad_lib:.2e}; vs finite differences = {err_grad_fd:.2e}\n")

# Compare mean="zero" vs mean="constant" on unshifted (y20) and baseline-shifted (y20 + 20.0) targets
mean_rows = []
models_shift = {}
for shift in (0.0, 20.0):
    y_cur = y20 + shift
    for mode in ("zero", "constant"):
        m_cur = gp.GP(kn.RBF(0.30, 1.0), noise=0.04, mean=mode).fit(X20, y_cur, n_starts=6, rng=R(1))
        h_cur = m_cur.hyperparameters()
        lml_cur = m_cur.log_marginal_likelihood()
        mean_rows.append((shift, mode, h_cur["mean"], h_cur["lengthscale"], h_cur["variance"], h_cur["noise"], lml_cur))
        models_shift[(shift, mode)] = m_cur

table(
    mean_rows,
    ["Target shift", "Mean mode", "m0", "Lengthscale", "Signal var sf2", "Noise var sn2", "Log marg. lik."],
    fmt="%.4f",
)

lml_z0 = models_shift[(0.0, "zero")].log_marginal_likelihood()
lml_c0 = models_shift[(0.0, "constant")].log_marginal_likelihood()
lml_z20 = models_shift[(20.0, "zero")].log_marginal_likelihood()
lml_c20 = models_shift[(20.0, "constant")].log_marginal_likelihood()
sf2_z20 = models_shift[(20.0, "zero")].hyperparameters()["variance"]
sf2_c20 = models_shift[(20.0, "constant")].hyperparameters()["variance"]

assert abs(lml_c0 - lml_c20) < 1e-9, f"mean='constant' LML must be strictly shift-invariant: {lml_c0} vs {lml_c20}"
assert lml_z0 > lml_c0 > 0.0, "On near-centered data, both LMLs are positive with zero-mean slightly higher (+1.9649 > +1.8980)"
assert lml_z20 < -7.0 < lml_c20, f"On shifted y + 20, zero-mean LML ({lml_z20}) must drop far below constant-mean ({lml_c20})"
assert sf2_z20 > 200.0 * sf2_c20, f"Uncentered zero-mean GP should severely inflate sf2: {sf2_z20} vs {sf2_c20}"

# %% [markdown]
# Inspect the four rows of the table carefully:
#
# - **Near-centered target (`shift = 0.0`):** Because $\sin(2\pi x)$ has true mean zero and sample average $\bar{y} = -0.2024$, both specifications perform almost identically with positive log marginal likelihoods: `mean="zero"` attains $+1.9649$ ( $\sigma_f^2 = 0.8434$, $\ell = 0.2505$ ) while `mean="constant"` attains $+1.8980$ ( $\sigma_f^2 = 0.8844$, $\ell = 0.2536$ ).
# - **Shifted baseline (`shift = 20.0`, e.g., reactor yield around $20\%$ or temperature in $^{\circ}\mathrm{C}$ ):** With `mean="constant"`, subtracting $m_0 = \bar{y} = 19.7976$ leaves $\mathbf{r} = \mathbf{y} - \bar{y}\mathbf{1}_n$ completely invariant, so $\ell = 0.2536$, $\sigma_f^2 = 0.8844$, $\sigma_n^2 = 0.0139$, and $\log p = +1.8980$ remain unchanged to nine decimal places. With `mean="zero"`, however, the GP must explain a $+20$ offset as a single draw from a zero-mean Gaussian: it inflates the prior signal variance nearly three hundredfold to $\sigma_f^2 = 246.28$, stretches the lengthscale to $\ell = 0.6252$, and drops the log marginal likelihood by $9.37$ nats down to $\log p = -7.4679$. This is why `gp.GP` defaults to `mean="constant"` and `bo.fit_model` additionally standardizes $\mathbf{y}$.
#
# ### Numerical Watch-Outs
#
# 1. **Multimodal LML landscapes:** Noisy datasets frequently induce at least two competing basins in $(\log \ell, \log \sigma_n^2)$: (i) a **short-lengthscale / low-noise** (or boundary white-noise) mode that treats fluctuations as uncorrelated draws, and (ii) a **longer-lengthscale / moderate-noise** mode that captures smooth structure. A single local L-BFGS run can get trapped in whichever basin contains its starting guess; multi-start optimization (`n_starts >= 5`) is mandatory.
# 2. **Flat likelihoods at small $n$:** With $n = 4$ to $8$ points (the opening rounds of Bayesian optimization), the LML plateau spans orders of magnitude in $\ell$ and $\sigma_n^2$. `GP.optimize_hyperparameters` therefore imposes box bounds $\log \ell, \log \sigma_f^2 \in [-6, 6]$ and $\log \sigma_n^2 \ge \log \sigma_{\mathrm{floor}}$ to prevent runaway parameter drift.
# 3. **Cost of forming $\mathbf{W}$:** Computing $\mathbf{K}_y^{-1}$ from $\mathbf{L}$ takes $\mathcal{O}(n^3)$ once per likelihood evaluation, after which *every* hyperparameter derivative $\frac{1}{2}\sum_{p,q} W_{pq} G_{pq}^{(j)}$ costs only $\mathcal{O}(n^2)$ — avoiding $p \times \mathcal{O}(n^3)$ matrix products $\mathbf{W}\mathbf{G}^{(j)}$ in high-dimensional ARD models.

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# We now cross-verify `gp.GP.fit` against `scikit-learn`'s `GaussianProcessRegressor` on the 20-point noisy sinusoid, tabulate small-sample hyperparameter convergence across $n \in \{4, 8, 15, 30, 60\}$ (`Tier 2` synthetic parameter recovery), and generate a two-panel figure illustrating (a) the exact Occam decomposition across lengthscale $\ell$ and (b) posterior variance distortion when `mean="zero"` is fitted to the shifted baseline $y + 20$.

# %%
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel
from sklearn.gaussian_process.kernels import RBF as SklearnRBF
from sklearn.gaussian_process.kernels import WhiteKernel

gp_fitted = models_shift[(0.0, "zero")]
sk_fitted = GaussianProcessRegressor(
    kernel=ConstantKernel(1.0, (1e-3, 1e3)) * SklearnRBF(0.30, (1e-3, 1e3)) + WhiteKernel(0.04, (1e-10, 1e1)),
    n_restarts_optimizer=6,
    random_state=0,
).fit(X20, y20)

lml_diff_sk = abs(gp_fitted.log_marginal_likelihood() - float(sk_fitted.log_marginal_likelihood_value_))
assert lml_diff_sk < 1e-4, f"Maximized LML mismatch vs scikit-learn: {lml_diff_sk}"
print(f"engbayesopt LML = {gp_fitted.log_marginal_likelihood():.5f} vs scikit-learn LML = {sk_fitted.log_marginal_likelihood_value_:.5f}\n")

# Small-sample hyperparameter variability across n = 4..60
sample_size_rows = []
for n_sub in (4, 8, 15, 30, 60):
    rng_n = R(10 + n_sub)
    Xn = rng_n.random((n_sub, 1))
    yn = np.sin(2.0 * np.pi * Xn[:, 0]) + 0.20 * rng_n.normal(size=n_sub)
    mn = gp.GP(kn.RBF(0.30, 1.0), noise=0.04, mean="zero").fit(Xn, yn, n_starts=6, rng=rng_n)
    hn = mn.hyperparameters()
    sample_size_rows.append((n_sub, hn["lengthscale"], hn["variance"], hn["noise"], mn.log_marginal_likelihood() / n_sub))

table(sample_size_rows, ["Sample size n", "Fitted ell", "Fitted sf2", "Fitted sn2 (true 0.04)", "LML / n"], fmt="%.4f")

# %%
# Figure 1: (a) Occam decomposition of LML vs lengthscale; (b) mean="constant" vs mean="zero" on shifted y + 20
ell_sweep = np.logspace(-2.0, 0.5, 90)
fit_curve, cplx_curve, lml_curve = [], [], []
norm_const = -0.5 * len(y20) * math.log(2.0 * math.pi)
for ell_val in ell_sweep:
    K_tmp = kn.RBF(ell_val, 1.0)(X20, X20) + 0.04 * np.eye(len(y20))
    L_tmp = np.linalg.cholesky(K_tmp)
    alpha_tmp = np.linalg.solve(L_tmp.T, np.linalg.solve(L_tmp, y20))
    fit_curve.append(-0.5 * float(y20 @ alpha_tmp))
    cplx_curve.append(-float(np.sum(np.log(np.diag(L_tmp)))))
    lml_curve.append(fit_curve[-1] + cplx_curve[-1] + norm_const)

ell_opt_slice = float(ell_sweep[int(np.argmax(lml_curve))])
xx_ext = np.linspace(-0.25, 1.25, 300)[:, None]
pred_c20 = models_shift[(20.0, "constant")].predict(xx_ext)
pred_z20 = models_shift[(20.0, "zero")].predict(xx_ext)

fig, (ax1, ax2) = figure(1, 2, width=6.8, height=3.0)

ax1.semilogx(ell_sweep, fit_curve, "--", color=COLORS["cerulean"], lw=1.5, label=r"Data fit $-\frac{1}{2}\mathbf{r}^{\top}\mathbf{K}_y^{-1}\mathbf{r}$")
ax1.semilogx(ell_sweep, cplx_curve, "-.", color=COLORS["coral"], lw=1.5, label=r"Complexity $-\sum_i \log L_{ii}$")
ax1.semilogx(ell_sweep, lml_curve, "-", color=COLORS["indigo"], lw=2.0, label=r"Total $\log p(\mathbf{y}\mid\mathbf{X},\boldsymbol{\theta})$")
ax1.axvline(ell_opt_slice, ls=":", color=COLORS["crimson"], lw=1.1)
ax1.set_xlabel(r"Lengthscale $\ell$ (-)")
ax1.set_ylabel("Log-likelihood contribution (nats)")
ax1.set_xlim(ell_sweep[0], ell_sweep[-1])
ax1.set_ylim(-26.0, 40.0)
ax1.legend(loc="upper left", fontsize=7.1)
panel_label(ax1, "(a)", x=0.88, y=0.93)

ax2.fill_between(
    xx_ext[:, 0],
    pred_z20["mean"] - 2.0 * pred_z20["std"],
    pred_z20["mean"] + 2.0 * pred_z20["std"],
    color=COLORS["peach"],
    alpha=0.80,
    label=r"Zero-mean $\pm 2\sigma$ ($\sigma_f^2 = 246$)",
)
ax2.plot(xx_ext[:, 0], pred_z20["mean"], "--", color=COLORS["crimson"], lw=1.4, label="Zero-mean posterior")
ax2.fill_between(
    xx_ext[:, 0],
    pred_c20["mean"] - 2.0 * pred_c20["std"],
    pred_c20["mean"] + 2.0 * pred_c20["std"],
    color=COLORS["ice"],
    alpha=0.95,
    label=r"Constant-mean $\pm 2\sigma$ ($\sigma_f^2 = 0.88$)",
)
ax2.plot(xx_ext[:, 0], pred_c20["mean"], "-", color=COLORS["cobalt"], lw=1.7, label="Constant-mean posterior")
ax2.scatter(X20[:, 0], y20 + 20.0, color="#111111", s=16, zorder=5)
ax2.set_xlabel(r"Input coordinate $x$ (-)")
ax2.set_ylabel(r"Shifted response $y + 20$ (-)")
ax2.set_xlim(-0.25, 1.25)
ax2.set_ylim(9.0, 28.0)
ax2.legend(loc="lower center", fontsize=7.1)
panel_label(ax2, "(b)")

show_figure(fig, "ch03_lml_decomposition")

# %% [markdown]
# ### How to Read Figure 1
#
# - **Figure 1(a) — Built-in Occam trade-off:** Holding $\sigma_f^2 = 1.0$ and $\sigma_n^2 = 0.04$ fixed on the 20-point dataset, shortening $\ell$ toward $10^{-2}$ keeps the cerulean data-fit term modest near ${-5}$ while depressing the coral complexity contribution ${-\sum_i \log L_{ii}}$ down toward $+4$ (larger prior covariance volume $\det \mathbf{K}_y$ ); conversely, lengthening $\ell > 0.5$ rewards simplicity by driving ${-\sum_i \log L_{ii}}$ above $+24$ ( $\det \mathbf{K}_y$ shrinks as rows become collinear) but triggers a steep quadratic data-fit collapse because overly stiff functions cannot bend through a full sine period. Their sum peaks cleanly at $\ell \approx 0.244$ (vertical crimson dotted line).
# - **Figure 1(b) — Baseline-shift distortion under `mean="zero"`:** Inside the densely sampled interval $[0.05, 0.95]$, both models track the shifted data points ( $y + 20$ ). The moment predictions step toward the edges $x \in [-0.25, 0]$ or $[1.0, 1.25]$, the zero-mean GP pulls its mean violently downward toward $0$ and balloons its $\pm 2\sigma$ band (peach shading) because its fitted prior amplitude was forced up to $\sigma_f = \sqrt{246.3} \approx 15.7$. Centering via `mean="constant"` (cobalt curve and pale-ice band) preserves calibrated uncertainty $\sigma_f \approx 0.94$.

# %% [markdown]
# ## 5. Summary and Self-Check Questions
#
# ### Key Takeaways
#
# - **Marginal likelihood balances fit against covariance volume:** ${-\frac{1}{2}\mathbf{r}^{\top}\mathbf{K}_y^{-1}\mathbf{r}}$ rewards fidelity while ${-\sum_i \log L_{ii}}$ penalizes excess prior flexibility, estimating $(\boldsymbol{\ell}, \sigma_f^2, \sigma_n^2)$ directly from training data without held-out folds.
# - **Analytic trace gradients enable quasi-Newton fitting:** Once $\mathbf{K}_y = \mathbf{L}\mathbf{L}^{\top}$ is factored, $\mathbf{W} = \boldsymbol{\alpha}\boldsymbol{\alpha}^{\top} - \mathbf{K}_y^{-1}$ yields all log-parameter gradients in $\mathcal{O}(n^2)$ operations per parameter.
# - **Always center or standardize engineering targets:** Fitting `mean="zero"` to uncentered responses inflates $\sigma_f^2$, distorts $\ell$, and corrupts exploration bands near domain boundaries.
#
# ### Self-Check Questions
#
# 1. **Question:** How can the marginal likelihood estimate $\sigma_n^2 \approx 0.04$ on 20 distinct $x_i$ values when no input location was ever replicated twice?  
#    **Answer:** Under a smooth kernel like RBF or Matérn $5/2$, nearby observations separated by $\Delta x \ll \ell$ must vary coherently; point-to-point fluctuations shorter than $\ell$ would require a prohibitively large ${-\frac{1}{2}\log\det \mathbf{K}_y}$ penalty to interpolate, so the likelihood attributes that high-frequency residual energy to $\sigma_n^2 \mathbf{I}_n$.
#
# 2. **Question:** Looking at $\partial \log p / \partial \theta_j = \frac{1}{2}\operatorname{tr}[(\boldsymbol{\alpha}\boldsymbol{\alpha}^{\top} - \mathbf{K}_y^{-1})\partial \mathbf{K}_y / \partial \theta_j]$, what expectation condition holds at a stationary point in expectation over $\mathbf{y} \sim \mathcal{N}(m_0\mathbf{1}, \mathbf{K}_y)$?  
#    **Answer:** Since $\boldsymbol{\alpha} = \mathbf{K}_y^{-1}\mathbf{r}$ with $\mathbb{E}[\mathbf{r}\mathbf{r}^{\top}] = \mathbf{K}_y$, we have $\mathbb{E}[\boldsymbol{\alpha}\boldsymbol{\alpha}^{\top}] = \mathbf{K}_y^{-1}\mathbf{K}_y\mathbf{K}_y^{-1} = \mathbf{K}_y^{-1}$, so $\mathbb{E}[\mathbf{W}] = \mathbf{0}$: the gradient vanishes in expectation at the true generating covariance matrix.
#
# 3. **Question:** Why are hyperparameter estimates erratic at $n = 4$ or $n = 8$ in the small-sample convergence table?  
#    **Answer:** Four random points across $[0, 1]$ barely sample Nyquist-scale curvature of $\sin(2\pi x)$ and cannot separate three variance/scale degrees of freedom ( $\ell, \sigma_f^2, \sigma_n^2$ ), leaving a broad, nearly flat likelihood ridge until $n \gtrsim 15$.

# %% [markdown]
# ## 6. Exercises
#
# 1. **Two-dimensional LML contour landscape and forced noise-free interpolation:** Evaluate $\log p(\mathbf{y} \mid \mathbf{X}, \boldsymbol{\theta})$ over a $60 \times 60$ grid of $(\log_{10}\ell, \log_{10}\sigma_n^2) \in [-2, 0.5] \times [-4.5, 0]$ for the 20-point dataset `X20, y20` of this chapter (holding $\sigma_f^2 = 1.0$ ), locate the interior maximum, and then refit the GP with `noise=1e-6, fit_noise=False` to quantify how forcing zero-noise interpolation alters the fitted lengthscale and posterior roughness.
# 2. **Escaping the short-lengthscale white-noise local optimum via multi-start L-BFGS:** On 20 noisy sinusoidal observations generated with `R(1)` and `R(2)` ( $y = \sin(2\pi x) + 0.2\varepsilon$ ), initialize an RBF GP at a poor short-lengthscale, tiny-noise starting guess ( $\ell_0 = 0.01$, $\sigma_{f,0}^2 = 0.50$, $\sigma_{n,0}^2 = 10^{-5}$, `mean="zero"`). Compare single-start fitting (`n_starts=1`) against multi-start fitting (`n_starts=8`, `rng=R(4)`), explain physically why `n_starts=1` becomes trapped in a degenerate uncorrelated-draws local optimum while `n_starts=8` recovers the smooth signal and noise variance, and plot both the 2-D LML contour trajectory and resulting posteriors.
# 3. **First-order gradient ascent vs. quasi-Newton L-BFGS on log-hyperparameters:** Implement fixed-step gradient ascent on $\log p(\mathbf{y} \mid \mathbf{X}, \boldsymbol{\theta})$ in pure Python/NumPy starting from $[\log(0.5), \log(1.0), \log(0.01)]^{\top}$ on `X20, y20`, and compare iteration count, final gradient norm, and maximized LML against `optim.lbfgs`.
#
# [Worked Solutions](../solutions/03_solutions.ipynb)
