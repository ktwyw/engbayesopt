# %% [markdown]
# # 01 · Gaussian Processes from Scratch: Prior, Conditioning, and Cholesky Algebra
#
# A Gaussian process replaces a parametric curve family with a probability distribution directly over functions: any finite collection of function evaluations follows a joint multivariate normal distribution whose covariance matrix is determined by a kernel. Conditioning that prior on observed experimental data reduces entirely to stable numerical linear algebra—one Cholesky factorization and triangular back-substitutions—producing an exact predictive mean and calibrated uncertainty band everywhere in the design domain.
#
# **Prerequisites:** [Chapter 00](00_why_sequential_design.ipynb); positive-definite matrices and conditional Gaussian distributions.  
# **Estimated time:** 60 minutes.

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
#
# 1. **Define** a Gaussian process prior $f \sim \mathcal{GP}(m_0, k)$ and draw smooth or rough sample paths by factoring a kernel Gram matrix.
# 2. **Derive and implement** the exact Cholesky posterior equations for predictive mean, pointwise variance, and full covariance in NumPy without explicit matrix inversion, matching `engbayesopt.gp.GP.predict` to within $10^{-10}$.
# 3. **Distinguish** latent function uncertainty $\sigma^2(x_{\ast})$ from noisy observation uncertainty $\sigma^2(x_{\ast}) + \sigma_n^2$, and cross-check both against `scikit-learn`.
# 4. **Analyze** how the observation noise variance $\sigma_n^2$, diagonal numerical jitter $\eta = 10^{-12}$, and $\mathcal{O}(n^3)$ factorization cost govern stability and scalability in Bayesian optimization.
#
# ### Engineering Context
#
# Surrogate-assisted optimization depends critically on *where* the model knows little, not only on what value it predicts. Polynomial response surfaces extrapolate wildly near box boundaries without signaling ignorance, whereas a Gaussian process anchors its variance to $\sigma_n^2$ near measured operating points and relaxes smoothly back toward the prior variance $\sigma_f^2$ in unexplored gaps. Understanding how Cholesky conditioning produces both numbers explains why GPs remain the workhorse surrogate for small-to-moderate experimental budgets ( $n \lesssim 10^3$ ).

# %% [markdown]
# ## 2. Physical Principles and Mathematical Formulation
#
# A random function $f : \mathcal{X} \to \mathbb{R}$ is a **Gaussian process**, written $f \sim \mathcal{GP}(m_0, k)$, if for every finite set of inputs $\mathbf{X} = [\mathbf{x}_1, \dots, \mathbf{x}_n]^{\top} \in \mathbb{R}^{n \times d}$, the latent vector $\mathbf{f} = [f(\mathbf{x}_1), \dots, f(\mathbf{x}_n)]^{\top}$ is multivariate normal with constant prior mean $m_0 \in \mathbb{R}$ and symmetric positive-semidefinite Gram matrix $K_{ij} = k(\mathbf{x}_i, \mathbf{x}_j)$.
#
# Under additive independent Gaussian measurement noise $\varepsilon_i \sim \mathcal{N}(0, \sigma_n^2)$, observations satisfy $y_i = f(\mathbf{x}_i) + \varepsilon_i$. For any set of $n_{\ast}$ test locations $\mathbf{X}_{\ast} \in \mathbb{R}^{n_{\ast} \times d}$ with latent values $\mathbf{f}_{\ast}$, the joint prior distribution of noisy training targets and latent test values is
#
# $$
# \begin{bmatrix} \mathbf{y} \\ \mathbf{f}_{\ast} \end{bmatrix} \sim \mathcal{N}\left(
# \begin{bmatrix} m_0 \mathbf{1}_n \\ m_0 \mathbf{1}_{n_{\ast}} \end{bmatrix},
# \begin{bmatrix} \mathbf{K}_y & \mathbf{K}_{\ast} \\ \mathbf{K}_{\ast}^{\top} & \mathbf{K}_{\ast\ast} \end{bmatrix}
# \right), \qquad \mathbf{K}_y = \mathbf{K} + (\sigma_n^2 + \eta)\mathbf{I}_n,
# $$
#
# where $\mathbf{K}_{\ast} = k(\mathbf{X}, \mathbf{X}_{\ast}) \in \mathbb{R}^{n \times n_{\ast}}$, $\mathbf{K}_{\ast\ast} = k(\mathbf{X}_{\ast}, \mathbf{X}_{\ast}) \in \mathbb{R}^{n_{\ast} \times n_{\ast}}$, and $\eta = 10^{-12}$ is a small positive numerical jitter added to guarantee strict positive definiteness in floating-point arithmetic.
#
# ### Exact Gaussian Conditioning via Cholesky Factorization
#
# Applying the block-Gaussian conditioning identity (Rasmussen and Williams 2006, Algorithm 2.1), we factor the symmetric positive-definite noisy covariance matrix once as
#
# $$
# \mathbf{K}_y = \mathbf{L}\mathbf{L}^{\top},
# $$
#
# where $\mathbf{L} \in \mathbb{R}^{n \times n}$ is lower triangular with strictly positive diagonal entries $L_{ii} > 0$. Defining the centered residual $\mathbf{r} = \mathbf{y} - m_0 \mathbf{1}_n$, the dual weight vector $\boldsymbol{\alpha} = \mathbf{K}_y^{-1}\mathbf{r}$ is obtained by two $\mathcal{O}(n^2)$ triangular solves ( $\mathbf{L}\mathbf{u} = \mathbf{r}$ followed by $\mathbf{L}^{\top}\boldsymbol{\alpha} = \mathbf{u}$ ):
#
# $$
# \boldsymbol{\alpha} = \mathbf{L}^{-\top}\mathbf{L}^{-1}(\mathbf{y} - m_0 \mathbf{1}_n), \qquad \boldsymbol{\mu}_{\ast} = m_0 \mathbf{1}_{n_{\ast}} + \mathbf{K}_{\ast}^{\top}\boldsymbol{\alpha}.
# $$
#
# Similarly, solving a single lower-triangular system $\mathbf{L}\mathbf{V} = \mathbf{K}_{\ast}$ for $\mathbf{V} = \mathbf{L}^{-1}\mathbf{K}_{\ast} \in \mathbb{R}^{n \times n_{\ast}}$ yields the full posterior covariance matrix and its diagonal variance without forming $\mathbf{K}_y^{-1}$ or $\mathbf{K}_{\ast\ast}$ unnecessarily:
#
# $$
# \boldsymbol{\Sigma}_{\ast} = \mathbf{K}_{\ast\ast} - \mathbf{V}^{\top}\mathbf{V}, \qquad \sigma^2(\mathbf{x}_{\ast}) = \operatorname{diag}(\boldsymbol{\Sigma}_{\ast}) = \operatorname{diag}(\mathbf{K}_{\ast\ast}) - \sum_{i=1}^n V_{i\ast}^2.
# $$
#
# Predicting a future *noisy measurement* $y_{\ast} = f(\mathbf{x}_{\ast}) + \varepsilon_{\ast}$ leaves the predictive mean unchanged while adding $\sigma_n^2$ to the diagonal variance: $\sigma_y^2(\mathbf{x}_{\ast}) = \sigma^2(\mathbf{x}_{\ast}) + \sigma_n^2$.
#
# | Symbol | Meaning | Dimensions / Units |
# | :--- | :--- | :--- |
# | $\mathbf{X}, \mathbf{X}_{\ast}$ | Training input matrix ( $n \times d$ ) and test input matrix ( $n_{\ast} \times d$ ) | Input units |
# | $\mathbf{y}, \mathbf{r}$ | Observed target vector and centered residual $\mathbf{y} - m_0\mathbf{1}_n$ | Objective units |
# | $m_0$ | Constant prior mean scalar ( $0$ or plug-in sample mean $\bar{y}$ ) | Objective units |
# | $\sigma_n^2, \eta$ | Observation noise variance and numerical diagonal jitter ( $10^{-12}$ ) | Squared objective units |
# | $\mathbf{K}, \mathbf{K}_y$ | Latent training Gram matrix ( $n \times n$ ) and regularized matrix $\mathbf{K} + (\sigma_n^2 + \eta)\mathbf{I}_n$ | Squared objective units |
# | $\mathbf{L}$ | Lower-triangular Cholesky factor satisfying $\mathbf{L}\mathbf{L}^{\top} = \mathbf{K}_y$ | Objective units |
# | $\boldsymbol{\alpha}$ | Dual weight vector $\mathbf{K}_y^{-1}(\mathbf{y} - m_0\mathbf{1}_n)$ | Inverse objective units |
# | $\mathbf{V}$ | Whitened cross-covariance $\mathbf{L}^{-1}\mathbf{K}_{\ast}$ ( $n \times n_{\ast}$ ) | Objective units |
# | $\boldsymbol{\mu}_{\ast}, \boldsymbol{\Sigma}_{\ast}$ | Posterior latent predictive mean ( $n_{\ast}$ ) and covariance ( $n_{\ast} \times n_{\ast}$ ) | Objective / squared units |

# %%
import time
from engbayesopt import gp
from engbayesopt import kernels as kn

# %% [markdown]
# ## 3. Inside the Algorithm: Step-by-Step Verification and Numerical Watch-Outs
#
# We first implement the complete 10-line Cholesky GP posterior in pure NumPy and verify every output—mean, pointwise latent variance, noisy observation variance, and full covariance—against `engbayesopt.gp.GP.predict` to machine precision ( $< 10^{-10}$ ). We then demonstrate concretely why `np.linalg.inv` is avoided and why the $10^{-12}$ diagonal jitter prevents Cholesky breakdown on nearly collinear inputs.

# %%
def cholesky_gp_posterior(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    kernel_fn,
    noise: float = 1e-6,
    m0: float = 0.0,
    jitter: float = 1e-12,
) -> dict:
    """Ten-line Gaussian process posterior via Cholesky factorization and triangular solves."""
    K_y = kernel_fn(X_train, X_train) + (noise + jitter) * np.eye(len(X_train))
    L = np.linalg.cholesky(K_y)
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, y_train - m0))
    K_s = kernel_fn(X_train, X_test)
    mean = m0 + K_s.T @ alpha
    V = np.linalg.solve(L, K_s)
    cov = kernel_fn(X_test, X_test) - V.T @ V
    var = np.maximum(np.diag(kernel_fn(X_test, X_test)) - np.sum(V * V, axis=0), 0.0)
    return {"L": L, "alpha": alpha, "mean": mean, "var": var, "cov": cov}


X_tr = np.array([[0.10], [0.35], [0.60], [0.90]])
y_tr = np.sin(2.0 * np.pi * X_tr[:, 0]) + 0.5 * X_tr[:, 0]
xx_grid = np.linspace(0.0, 1.0, 200)[:, None]

rbf_k = kn.RBF(lengthscale=0.25, variance=1.0)
noise_val = 1e-6
manual_post = cholesky_gp_posterior(X_tr, y_tr, xx_grid, rbf_k, noise=noise_val, m0=0.0)

lib_gp = gp.GP(rbf_k, noise=noise_val, mean="zero", fit_noise=False).fit(X_tr, y_tr, optimize=False)
lib_pred = lib_gp.predict(xx_grid, full_cov=True)
lib_noisy = lib_gp.predict(xx_grid, include_noise=True)

err_factor = float(np.max(np.abs(manual_post["L"] @ manual_post["L"].T - (rbf_k(X_tr, X_tr) + (noise_val + 1e-12) * np.eye(4)))))
err_mean = float(np.max(np.abs(manual_post["mean"] - lib_pred["mean"])))
err_var = float(np.max(np.abs(manual_post["var"] - lib_pred["var"])))
err_cov = float(np.max(np.abs(manual_post["cov"] - lib_pred["cov"])))
err_noisy_std = float(np.max(np.abs(np.sqrt(manual_post["var"] + noise_val) - lib_noisy["std"])))

assert err_factor < 1e-14, f"Cholesky reconstruction error too large: {err_factor}"
assert err_mean < 1e-10, f"Mean discrepancy exceeds 1e-10: {err_mean}"
assert err_var < 1e-10, f"Variance discrepancy exceeds 1e-10: {err_var}"
assert err_cov < 1e-10, f"Full covariance discrepancy exceeds 1e-10: {err_cov}"
assert err_noisy_std < 1e-10, f"Noisy predictive std discrepancy exceeds 1e-10: {err_noisy_std}"

# Demonstrate why jitter = 1e-12 prevents round-off failure on tightly clustered noiseless points
X_cluster = np.linspace(0.45, 0.451, 14)[:, None]
K_raw = kn.RBF(0.50)(X_cluster, X_cluster)
min_eig_raw = float(np.min(np.linalg.eigvalsh(K_raw)))
L_jittered = np.linalg.cholesky(K_raw + 1e-12 * np.eye(len(X_cluster)))
cond_jittered = float(np.linalg.cond(K_raw + 1e-12 * np.eye(len(X_cluster))))

assert min_eig_raw < 1e-15, "Clustered RBF Gram matrix should exhibit near-zero/negative floating-point eigenvalues"
assert np.all(np.diag(L_jittered) > 0.0), "Jittered Cholesky diagonal must be strictly positive"

print(f"Cholesky vs GP.predict max errors: mean={err_mean:.2e}, var={err_var:.2e}, cov={err_cov:.2e}")
print(f"Clustered 14-pt RBF matrix: min raw eigenvalue = {min_eig_raw:.2e}; cond with 1e-12 jitter = {cond_jittered:.2e}")

# %% [markdown]
# ### Numerical Watch-Outs
#
# 1. **Never form `np.linalg.inv(K_y)` explicitly:** Explicit inversion requires roughly $3\times$ as many floating-point operations as Cholesky factorization ( $\frac{1}{3}n^3$ flops), destroys exact symmetry under round-off, and amplifies backward error when $\kappa(\mathbf{K}_y)$ approaches $10^{10}$ to $10^{12}$ late in a Bayesian optimization run where iterates cluster around $x^{\ast}$. Moreover, writing $\sigma^2(\mathbf{x}_{\ast}) = k(\mathbf{x}_{\ast}, \mathbf{x}_{\ast}) - \sum_i V_{i\ast}^2$ guarantees structurally that the subtracted quadratic form $\lVert \mathbf{v}_{\ast} \rVert_2^2$ is non-negative.
# 2. **Role of diagonal jitter $\eta = 10^{-12}$:** Smooth infinitely differentiable kernels like RBF produce exponentially decaying eigenvalues when points lie within $10^{-3}\ell$ of one another. In IEEE-754 double precision ( $\epsilon_{\mathrm{mach}} \approx 2.2 \times 10^{-16}$ ), tiny positive eigenvalues round to ${-10^{-17}}$, raising `LinAlgError` in `np.linalg.cholesky`. Adding $\eta = 10^{-12}$ shifts the spectrum above floating-point noise without noticeably perturbing function values.
# 3. **Latent vs. observation standard deviation:** External packages differ in default convention: `engbayesopt.gp.GP.predict(X_new, include_noise=False)` returns the uncertainty $\sigma(\mathbf{x}_{\ast})$ of the *latent underlying response* $f(\mathbf{x}_{\ast})$ (which acquisition functions require), whereas `scikit-learn`'s `predict(X_new, return_std=True)` includes the additive white-noise variance $\sigma_n^2$, matching `include_noise=True`.

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# We now verify `engbayesopt.gp.GP` against `scikit-learn`'s reference `GaussianProcessRegressor`, measure empirical $\mathcal{O}(n^3)$ factorization timings across $n \in \{50, 200, 600\}$, and generate two two-panel diagnostic figures showing (i) the transition from prior sample paths to the conditioned posterior, and (ii) how the noise hyperparameter $\sigma_n^2$ controls interpolation versus smoothing on noisy data (`Tier 1` exact linear-algebraic verification and `Tier 2` synthetic noisy signal smoothing).

# %%
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF as SklearnRBF
from sklearn.gaussian_process.kernels import WhiteKernel

sk_gp = GaussianProcessRegressor(
    kernel=SklearnRBF(length_scale=0.25) + WhiteKernel(noise_level=noise_val),
    alpha=1e-12,
    optimizer=None,
).fit(X_tr, y_tr)
sk_mean, sk_std = sk_gp.predict(xx_grid, return_std=True)

sk_mean_diff = float(np.max(np.abs(sk_mean - lib_pred["mean"])))
sk_std_diff = float(np.max(np.abs(sk_std - lib_noisy["std"])))

assert sk_mean_diff < 1e-9, f"Mismatch vs scikit-learn mean: {sk_mean_diff}"
assert sk_std_diff < 1e-9, f"Mismatch vs scikit-learn noisy std: {sk_std_diff}"

# Warm up BLAS Cholesky and triangular-solve kernels at max benchmark size so cold allocation does not inflate timings
X_warm = R(99).random((600, 2))
L_warm = np.linalg.cholesky(kn.RBF([0.3, 0.3])(X_warm, X_warm) + 1e-4 * np.eye(len(X_warm)))
_ = np.linalg.solve(L_warm.T, np.linalg.solve(L_warm, X_warm[:, 0]))

timing_rows = []
for n_pts in (50, 200, 600):
    X_bench = R(3).random((n_pts, 2))
    y_bench = np.sin(3.0 * X_bench[:, 0]) + X_bench[:, 1]
    runs_ms = []
    for _ in range(3):
        t0 = time.perf_counter()
        gp.GP(kn.RBF([0.3, 0.3]), noise=1e-4, fit_noise=False).fit(X_bench, y_bench, optimize=False).predict(X_bench[:10])
        runs_ms.append(1e3 * (time.perf_counter() - t0))
    timing_rows.append((n_pts, n_pts * n_pts * 8 / 1024.0, float(np.median(runs_ms))))

print(f"Agreement with scikit-learn: max |mean diff| = {sk_mean_diff:.2e}, max |std diff| = {sk_std_diff:.2e}")
table(timing_rows, ["Training size n", "Gram matrix memory (KiB)", "Cholesky fit + predict (ms)"], fmt="%.3f")

# %%
# Figure 1: Prior sample paths vs. conditioned posterior mean, 95% band, and posterior draws
prior_gp = gp.GP(rbf_k, noise=noise_val, mean="zero", fit_noise=False)
prior_draws = prior_gp.sample(xx_grid, n=4, rng=R(0))
post_draws = lib_gp.sample(xx_grid, n=4, rng=R(1))
line_cols = palette(4)

fig, (ax1, ax2) = figure(1, 2, width=6.8, height=2.9, sharey=True)

ax1.fill_between(xx_grid[:, 0], -2.0, 2.0, color=COLORS["ice"], alpha=0.85, label=r"Prior $\pm 2\sigma_f$ band")
ax1.axhline(0.0, ls="--", color="#555555", lw=1.0, label=r"Prior mean $m_0 = 0$")
for idx, curve in enumerate(prior_draws):
    ax1.plot(xx_grid[:, 0], curve, color=line_cols[idx], lw=1.3)
ax1.set_xlabel(r"Input $x$ (-)")
ax1.set_ylabel(r"Latent response $f(x)$ (-)")
ax1.set_xlim(0.0, 1.0)
ax1.set_ylim(-2.8, 2.8)
ax1.legend(loc="lower left", fontsize=7.8)
panel_label(ax1, "(a)")

ax2.fill_between(
    xx_grid[:, 0],
    lib_pred["mean"] - 2.0 * lib_pred["std"],
    lib_pred["mean"] + 2.0 * lib_pred["std"],
    color=COLORS["ice"],
    alpha=0.95,
    label=r"Posterior $\pm 2\sigma(x)$",
)
for idx, curve in enumerate(post_draws):
    ax2.plot(xx_grid[:, 0], curve, color=line_cols[idx], lw=1.0, alpha=0.8)
ax2.plot(xx_grid[:, 0], lib_pred["mean"], color=COLORS["cobalt"], lw=1.9, label=r"Posterior mean $\mu(x)$")
ax2.scatter(X_tr[:, 0], y_tr, color="#111111", s=34, zorder=5, label="4 observations")
ax2.set_xlabel(r"Input $x$ (-)")
ax2.set_ylabel(r"Latent response $f(x)$ (-)")
ax2.set_xlim(0.0, 1.0)
ax2.legend(loc="lower left", fontsize=7.8)
panel_label(ax2, "(b)")

show_figure(fig, "ch01_prior_to_posterior")

# %%
# Figure 2: Role of observation noise variance (under-regularized vs. true noise vs. over-smoothed)
rng_noisy = R(2)
X_noisy = np.sort(rng_noisy.uniform(0.0, 1.0, 25))[:, None]
y_noisy = np.sin(2.0 * np.pi * X_noisy[:, 0]) + 0.30 * rng_noisy.normal(size=25)
y_clean = np.sin(2.0 * np.pi * xx_grid[:, 0])

gp_low_nz = gp.GP(kn.RBF(0.20), noise=1e-6, mean="zero", fit_noise=False).fit(X_noisy, y_noisy, optimize=False)
gp_true_nz = gp.GP(kn.RBF(0.20), noise=0.09, mean="zero", fit_noise=False).fit(X_noisy, y_noisy, optimize=False)
gp_high_nz = gp.GP(kn.RBF(0.20), noise=0.60, mean="zero", fit_noise=False).fit(X_noisy, y_noisy, optimize=False)

p_low = gp_low_nz.predict(xx_grid)
p_true = gp_true_nz.predict(xx_grid)
p_high = gp_high_nz.predict(xx_grid)

rmse_low = float(np.sqrt(np.mean((p_low["mean"] - y_clean) ** 2)))
rmse_true = float(np.sqrt(np.mean((p_true["mean"] - y_clean) ** 2)))
assert rmse_true < rmse_low, f"Matched noise RMSE ({rmse_true}) should beat near-zero noise interpolation ({rmse_low})"

fig, (ax1, ax2) = figure(1, 2, width=6.8, height=2.9, sharey=True)

ax1.plot(xx_grid[:, 0], y_clean, "--", color="#444444", lw=1.1, label=r"True $\sin(2\pi x)$")
ax1.fill_between(
    xx_grid[:, 0],
    p_low["mean"] - 2.0 * p_low["std"],
    p_low["mean"] + 2.0 * p_low["std"],
    color=COLORS["peach"],
    alpha=0.9,
)
ax1.plot(xx_grid[:, 0], p_low["mean"], color=COLORS["crimson"], lw=1.6, label=r"$\sigma_n^2 = 10^{-6}$ (interpolating)")
ax1.scatter(X_noisy[:, 0], y_noisy, color="#222222", s=16, zorder=4, label="25 noisy points")
ax1.set_xlabel(r"Input $x$ (-)")
ax1.set_ylabel(r"Response $y$ (-)")
ax1.set_xlim(0.0, 1.0)
ax1.set_ylim(-2.8, 2.8)
ax1.legend(loc="lower left", fontsize=7.6)
panel_label(ax1, "(a)")

ax2.plot(xx_grid[:, 0], y_clean, "--", color="#444444", lw=1.1, label=r"True $\sin(2\pi x)$")
ax2.fill_between(
    xx_grid[:, 0],
    p_true["mean"] - 2.0 * p_true["std"],
    p_true["mean"] + 2.0 * p_true["std"],
    color=COLORS["ice"],
    alpha=0.95,
    label=r"$\pm 2\sigma(x)$ at $\sigma_n^2 = 0.09$",
)
ax2.plot(xx_grid[:, 0], p_true["mean"], color=COLORS["cobalt"], lw=1.8, label=r"$\sigma_n^2 = 0.09$ (matched)")
ax2.plot(xx_grid[:, 0], p_high["mean"], "-.", color=COLORS["plum"], lw=1.4, label=r"$\sigma_n^2 = 0.60$ (over-smoothed)")
ax2.scatter(X_noisy[:, 0], y_noisy, color="#222222", s=16, zorder=4)
ax2.set_xlabel(r"Input $x$ (-)")
ax2.set_ylabel(r"Response $y$ (-)")
ax2.set_xlim(0.0, 1.0)
ax2.legend(loc="lower left", fontsize=7.4)
panel_label(ax2, "(b)")

show_figure(fig, "ch01_noise_regularization")

# %% [markdown]
# ### How to Read Figures 1 and 2
#
# - **Figure 1(a)–(b) — Conditioning as function filtering:** Panel (a) shows four independent prior draws from $\mathcal{GP}(0, k_{\mathrm{RBF}})$ wandering across the $\pm 2\sigma_f = \pm 2$ prior envelope. In panel (b), conditioning on four noise-free points ( $\sigma_n^2 = 10^{-6}$ ) collapses the uncertainty band to nodes at the measurements while allowing posterior sample paths to fluctuate freely across the wider inter-point intervals.
# - **Figure 2(a)–(b) — Regularization by $\sigma_n^2$:** The 25 synthetic data points were generated from $\sin(2\pi x) + \varepsilon$ with true noise variance $\sigma_n^2 = 0.30^2 = 0.09$. Forcing $\sigma_n^2 = 10^{-6}$ in panel (a) compels the GP to chase individual noise spikes, producing oscillatory overshoot. Setting $\sigma_n^2 = 0.09$ in panel (b) recovers the underlying sinusoid smoothly with a calibrated latent credible ribbon, whereas $\sigma_n^2 = 0.60$ underfits the amplitude by attributing true signal curvature to measurement noise.

# %% [markdown]
# ## 5. Summary and Self-Check Questions
#
# ### Key Takeaways
#
# - **Conditioning is Cholesky linear algebra:** Factoring $\mathbf{K}_y = \mathbf{L}\mathbf{L}^{\top}$ once reduces posterior prediction at arbitrary test sites to triangular solves ( $\boldsymbol{\alpha} = \mathbf{L}^{-\top}\mathbf{L}^{-1}\mathbf{r}$ and $\mathbf{L}\mathbf{V} = \mathbf{K}_{\ast}$ ), avoiding `np.linalg.inv` and preserving positive semidefiniteness.
# - **Variance depends on geometry, not directly on $\mathbf{y}$:** For fixed kernel hyperparameters $(\ell, \sigma_f^2, \sigma_n^2)$, the posterior variance $\sigma^2(\mathbf{x}_{\ast}) = k(\mathbf{x}_{\ast}, \mathbf{x}_{\ast}) - \lVert \mathbf{L}^{-1}\mathbf{k}_{\ast} \rVert_2^2$ depends solely on the input locations $\mathbf{X}$, though $\mathbf{y}$ enters indirectly once hyperparameters are fitted in Chapter 03.
# - **Cubic scaling fits expensive-experiment budgets:** The $\mathcal{O}(n^3)$ Cholesky solve takes single-digit milliseconds at $n = 200$ and under $0.1\ \mathrm{s}$ at $n = 600$, making GP refits negligible next to minutes-to-hours physical or CFD experiments.
#
# ### Self-Check Questions
#
# 1. **Question:** For fixed hyperparameters, what do $\mu(\mathbf{x}_{\ast})$ and $\sigma^2(\mathbf{x}_{\ast})$ converge to when a test point $\mathbf{x}_{\ast}$ moves many lengthscales away from every training point ( $\lVert \mathbf{x}_{\ast} - \mathbf{x}_i \rVert \gg \ell$ )?  
#    **Answer:** For a stationary decaying kernel, $\mathbf{k}_{\ast} \to \mathbf{0}$, so $\mu(\mathbf{x}_{\ast}) \to m_0$ (the prior mean) and $\sigma^2(\mathbf{x}_{\ast}) \to k(\mathbf{x}_{\ast}, \mathbf{x}_{\ast}) = \sigma_f^2$ (the full prior variance).
#
# 2. **Question:** Why does `GP.predict(X_new, full_cov=False)` compute `k.diag(X_new) - np.sum(V * V, axis=0)` instead of taking `np.diag(k(X_new, X_new) - V.T @ V)`?  
#    **Answer:** Forming the full $n_{\ast} \times n_{\ast}$ matrix $\mathbf{K}_{\ast\ast} - \mathbf{V}^{\top}\mathbf{V}$ costs $\mathcal{O}(n n_{\ast}^2)$ time and $\mathcal{O}(n_{\ast}^2)$ memory, whereas summing column squares of $\mathbf{V}$ costs only $\mathcal{O}(n n_{\ast})$ time and $\mathcal{O}(n_{\ast})$ memory—essential when evaluating acquisition functions across thousands of candidate points.
#
# 3. **Question:** When drawing smooth sample paths via `GP.sample`, why is full posterior covariance (`full_cov=True`) required instead of drawing independent normals $\mathcal{N}(\mu(x_j), \sigma^2(x_j))$ at each grid point?  
#    **Answer:** Independent pointwise normal draws ignore spatial cross-correlations $\Sigma_{jk}$ between neighboring grid nodes, producing discontinuous white-noise scatter rather than smooth continuous functions consistent with the kernel.

# %% [markdown]
# ## 6. Exercises
#
# 1. **Pure-exploration variance reduction:** Fit an RBF GP ( $\ell = 0.20, \sigma_f^2 = 1.0, \sigma_n^2 = 10^{-6}$, `mean="zero"`, `optimize=False`) to 10 uniform random points of $\sin(2\pi x)$ on $[0, 1]$ drawn with `R(0)`. Locate the maximizer $x_{\max} = \arg\max_{x \in [0, 1]} \sigma^2(x)$ on a 500-point grid, verify how $x_{\max}$ relates to the sorted inter-point gaps and domain boundaries, add $(x_{\max}, \sin(2\pi x_{\max}))$ to the training set, and quantify the reduction in $\max_x \sigma^2(x)$.
# 2. **Monte Carlo verification of full posterior covariance:** Fit an RBF GP ( $\ell = 0.25, \sigma_f^2 = 1.0, \sigma_n^2 = 10^{-6}$, `mean="zero"`, `optimize=False`) to the four points $X = [[0.10], [0.35], [0.60], [0.90]]^{\top}$ with targets $\mathbf{y} = [0.5, 0.9, -0.6, -0.1]^{\top}$. Evaluate the exact $50 \times 50$ posterior covariance matrix $\boldsymbol{\Sigma}_{\ast}$ on `np.linspace(0, 1, 50)[:, None]`, draw $M \in \{250, 1000, 4000\}$ sample paths via `m.sample`, and verify that $\lVert \widehat{\boldsymbol{\Sigma}}_M - \boldsymbol{\Sigma}_{\ast} \rVert_{\infty}$ decays at the expected $\mathcal{O}(M^{-1/2})$ Monte Carlo rate.
# 3. **Implement Cholesky prediction with non-zero mean and noisy observations:** Write a standalone function `predict_from_cholesky(X_train, y_train, X_test, kernel, noise=1e-6, mean_mode="constant", include_noise=False, full_cov=False)` using only `np.linalg.cholesky` and `np.linalg.solve` (including the $10^{-12}$ jitter and plug-in constant mean $m_0 = \bar{y}$ ). Verify that its mean, latent variance, noisy variance, and full covariance match `gp.GP(kernel, noise=noise, mean="constant", fit_noise=False).fit(X_train, y_train, optimize=False).predict(...)` to within $10^{-10}$ on 200 test points.
#
# [Worked Solutions](../solutions/01_solutions.ipynb)
