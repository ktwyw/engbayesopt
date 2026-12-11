# %% [markdown]
# # 15 — When Bayesian Optimisation Fails
#
# ## 1. Learning Objectives and Engineering Context
#
# Standard Gaussian-process Bayesian optimisation (GP-BO) owes its sample efficiency to an explicit set of structural priors: a continuous response whose variation scale $\ell$ is comparable to sample spacing, an effective dimension small enough that Euclidean distances discriminate nearby operating states, well-normalised input coordinates, and homoscedastic Gaussian observation noise. When a physical reactor, separation column, CFD mesh study, or materials screen violates one of those priors, the outer loop does not raise a numerical exception; instead, it quietly degenerates into blind space-filling, boundary pinning, or noise-chasing mirages.
#
# **Learning objectives**
#
# - **Conceptual:** Diagnose four structural failure modes of stationary homoscedastic GP-BO — narrow needle-in-a-haystack basins, discontinuous regime cliffs, high-dimensional boundary concentration for $d \ge 20$, and input-dependent heteroscedastic or heavy-tailed observation noise — together with raw-coordinate scale anisotropy.
# - **Algorithmic:** Reconstruct from scratch in NumPy how sparse sampling on a narrow well collapses posterior signal, how Euclidean distance concentration in $[0, 1]^d$ pushes posterior variance to the prior variance everywhere while slightly favouring hypercube vertices, and how mechanical post-run diagnostics detect failure signatures automatically.
# - **Verification:** Quantify GP-BO simple regret against evolutionary (`CMA-ES`), simplex (`Nelder-Mead`), and random baselines from $d = 2$ to $d = 20$, and verify denoised posterior-mean recommendation against naive best-observation selection under heteroscedastic noise.
#
# **Prerequisites:** Chapters 01–08 (GP posteriors, stationary kernels, marginal likelihood fitting, expected improvement, noisy observations, and ARD). **Estimated study time:** 60 min.

# %%
from engbayesopt import (
    acquisition as acq,
    baselines,
    bayesopt as bo,
    benchmarks as bm,
    diagnostics as dg,
    gp,
    kernels as kn,
    optim,
)

# %% [markdown]
# ## 2. Physical Principles and Mathematical Formulation
#
# ### Structural Assumptions of Stationary Homoscedastic GP-BO
#
# In canonical GP-BO over a bounded engineering operating window $\mathcal{X} = \prod_{j=1}^d [a_j, b_j]$ mapped affinely to the unit hypercube $\mathbf{u} \in [0, 1]^d$, we place a stationary Gaussian-process prior on the latent objective and assume independent identically distributed Gaussian measurement errors:
#
# $$f \sim \mathcal{GP}\bigl(m_0, k(\mathbf{u}, \mathbf{u}')\bigr), \qquad y_i = f(\mathbf{u}_i) + \varepsilon_i, \qquad \varepsilon_i \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, \sigma_\varepsilon^2)$$
#
# where the covariance kernel $k(\mathbf{u}, \mathbf{u}') = \sigma_f^2 \kappa(r)$ depends only on the ARD-scaled Euclidean distance
#
# $$r(\mathbf{u}, \mathbf{u}') = \left(\sum_{j=1}^d \frac{(u_j - u_j')^2}{\ell_j^2}\right)^{1/2}$$
#
# Conditioning on $N$ observations $(\mathbf{U}, \mathbf{y})$ with noisy Gram matrix $\mathbf{K}_y = \mathbf{K}(\mathbf{U}, \mathbf{U}) + \sigma_\varepsilon^2 \mathbf{I}_N$ gives posterior mean and latent variance
#
# $$\mu_N(\mathbf{u}) = m_0 + \mathbf{k}(\mathbf{u})^{\top}\mathbf{K}_y^{-1}(\mathbf{y} - m_0 \mathbf{1}), \qquad \sigma_N^2(\mathbf{u}) = \sigma_f^2 - \mathbf{k}(\mathbf{u})^{\top}\mathbf{K}_y^{-1}\mathbf{k}(\mathbf{u})$$
#
# Breaking any link in this chain produces one of four characteristic failure regimes:
#
# 1. **Needle-in-a-haystack narrow feature with $w \ll N^{-1/d}$:** Consider an isolated Gaussian reaction or resonance peak of width $w$ embedded in a flat baseline,
#
#    $$f_{\text{needle}}(\mathbf{u}) = -\exp\left(-\frac{\lVert \mathbf{u} - \mathbf{u}^{\ast} \rVert_2^2}{2 w^2}\right)$$
#
#    An $N$-point space-filling design has characteristic inter-point spacing $h \sim N^{-1/d}$. Whenever $w \ll N^{-1/d}$, every design point falls several widths away from $\mathbf{u}^{\ast}$ and returns $y_i \approx 0$. Maximum marginal likelihood explains a constant vector of zeros with vanishing signal amplitude or very long lengthscale, producing $\mu_N(\mathbf{u}) \approx 0$ across the domain. Expected improvement reduces to pure gap-filling uncertainty $\sigma_N(\mathbf{u})$, giving GP-BO no directional advantage over uniform random or quasi-random sampling until an evaluation lands within $\lVert \mathbf{u} - \mathbf{u}^{\ast} \rVert_2 \lesssim 2w$ by chance.
#
# 2. **Discontinuous regime cliffs (phase transitions, catalyst coking, solver divergence):** Across a step discontinuity $f(u) = \Delta \mathbb{I}(u \ge u_c) + g(u)$ with jump magnitude $\Delta \ne 0$, a stationary $C^\infty$ RBF kernel cannot accommodate a finite jump over a vanishing interval without globally collapsing $\ell \to 0$. Under marginal-likelihood optimisation, the GP compromises either by inflating the global observation noise variance $\hat{\sigma}_\varepsilon^2$ — degrading predictive precision far from the cliff — or by inducing oscillatory overshoot adjacent to $u_c$. Even a rough Matérn $\nu = 1/2$ kernel remains mean-square continuous and smears the step over its global correlation scale $\hat{\ell}$.
#
# 3. **High-dimensional boundary concentration for $d \ge 20$:** For two independent uniform points $\mathbf{u}, \mathbf{u}' \sim \operatorname{Uniform}([0, 1]^d)$, each coordinate difference satisfies $\mathbb{E}[(u_j - u_j')^2] = 1/6$, so expected squared Euclidean distance grows linearly with dimension:
#
#    $$\mathbb{E}\bigl[\lVert \mathbf{u} - \mathbf{u}' \rVert_2^2\bigr] = \frac{d}{6}$$
#
#    For moderate budgets $N \ll 2^d$ and per-coordinate lengthscales $\ell_j \sim \mathcal{O}(1)$, $\min_{1 \le i \le N} r(\mathbf{u}, \mathbf{u}_i) \gg 1$ for almost all test points, forcing $\mathbf{k}(\mathbf{u}) \to \mathbf{0}$, $\mu_N(\mathbf{u}) \to m_0$, and $\sigma_N^2(\mathbf{u}) \to \sigma_f^2$. Crucially, a hypercube corner $\mathbf{v} \in \{0, 1\}^d$ lies at expected squared distance $\mathbb{E}[\lVert \mathbf{v} - \mathbf{u}_i \rVert_2^2] = d/3$, which is twice the centre distance of $d/12$. Thus $\sigma_N(\mathbf{u})$ achieves its slight global maxima on the $2^d$ boundary vertices, and gradient-based EI or LCB maximisers spend nearly the entire budget pinned to domain faces and corners.
#
# 4. **Input-dependent heteroscedastic noise $\sigma_\varepsilon(\mathbf{u})$:** When experimental variance depends on operating state,
#
#    $$y(\mathbf{u}) = f(\mathbf{u}) + \sigma_\varepsilon(\mathbf{u}) \eta, \qquad \eta \sim \mathcal{N}(0, 1)$$
#
#    a homoscedastic GP fits a single spatially uniform compromise $\hat{\sigma}_\varepsilon^2$. Where $\sigma_\varepsilon(\mathbf{u}) > \hat{\sigma}_\varepsilon$, random downward fluctuations are under-regularised and misinterpreted as genuine narrow wells; under naive incumbent selection $f_{\text{best}} = \min_i y_i$, the acquisition locks onto high-variance regions rather than true low-mean optima.
#
# ### Notation Table
#
# | Symbol | Meaning | Units / Domain |
# |---|---|---|
# | $\mathbf{u}, \mathbf{x}$ | Unit-cube coordinate and physical operating vector | $[-], \mathcal{X} \subset \mathbb{R}^d$ |
# | $d, N, B$ | Ambient input dimension, current sample count, total evaluation budget | $[-]$ |
# | $w, h$ | Localized optimum half-width and characteristic sample spacing $N^{-1/d}$ | $[-]$ |
# | $\ell_j, \sigma_f^2$ | Kernel lengthscale along axis $j$ and prior signal variance | $[-], \text{objective}^2$ |
# | $\sigma_\varepsilon^2, \sigma_\varepsilon(\mathbf{u})$ | Homoscedastic and state-dependent observation noise variance / SD | $\text{objective}^2, \text{objective}$ |
# | $\mu_N(\mathbf{u}), \sigma_N^2(\mathbf{u})$ | GP posterior latent mean and variance given $N$ observations | $\text{objective}, \text{objective}^2$ |
# | $r_t = \min_{k \le t} f(\mathbf{x}_k) - f^{\ast}$ | True noise-free simple regret after $t$ evaluations | $\text{objective}$ |

# %% [markdown]
# ## 3. Inside the Algorithm: Step-by-Step Verification and Numerical Watch-Outs
#
# Before calling `bo.optimize`, we build three diagnostic computations directly from Cholesky linear algebra in NumPy:
#
# 1. **Needle collapse:** An exact Cholesky GP posterior on $N_0 = 8$ equispaced observations of $f_{\text{needle}}(u)$ with width $w = 0.015$ centered at $u^{\ast} = 0.643$, midway between adjacent grid points and nearly five standard deviations from every sample.
# 2. **High-dimensional variance and boundary saturation:** Direct evaluation of $\sigma_N^2(\mathbf{u}) / \sigma_f^2$ across $d \in \{2, 5, 10, 20\}$ for $N = 30$ Latin-hypercube samples with per-axis lengthscale $\ell = 0.30$ (the `bo.fit_model` default), comparing interior points $\mathbf{u} \in [0.25, 0.75]^d$ against hypercube corners $\mathbf{v} \in \{0, 1\}^d$.
# 3. **Automated failure-signature audit:** A five-rule post-run inspector checking lengthscale saturation, vanishing noise floor, small initial design, and boundary pinning.

# %%
def f_needle_1d(u, u_star: float = 0.643, w: float = 0.015) -> float:
    """Narrow Gaussian well of width w on [0, 1] with global minimum -1 at u_star."""
    u_val = float(np.asarray(u, float).ravel()[0])
    return float(-math.exp(-0.5 * ((u_val - u_star) / w) ** 2))


def manual_cholesky_gp_1d(u_train, y_train, u_grid, ell: float = 0.25, sf2: float = 1.0, sn2: float = 1e-6):
    """Minimal NumPy Cholesky GP posterior with constant plug-in mean."""
    m0 = float(np.mean(y_train))
    d_tt = ((u_train[:, None] - u_train[None, :]) / ell) ** 2
    K_y = sf2 * np.exp(-0.5 * d_tt) + sn2 * np.eye(len(u_train))
    L = np.linalg.cholesky(K_y)
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, y_train - m0))
    d_tg = ((u_train[:, None] - u_grid[None, :]) / ell) ** 2
    K_s = sf2 * np.exp(-0.5 * d_tg)
    mu = m0 + K_s.T @ alpha
    v = np.linalg.solve(L, K_s)
    var = np.maximum(sf2 - np.sum(v * v, axis=0), 0.0)
    return mu, np.sqrt(var)


u_obs_needle = np.linspace(0.0, 1.0, 8)
y_obs_needle = np.array([f_needle_1d(u) for u in u_obs_needle])
u_dense = np.linspace(0.0, 1.0, 601)
mu_manual, sd_manual = manual_cholesky_gp_1d(u_obs_needle, y_obs_needle, u_dense, ell=0.25, sf2=1.0, sn2=1e-6)

m_lib_check = gp.GP(kn.RBF(0.25, 1.0), noise=1e-6, mean="constant", fit_noise=False).fit(
    u_obs_needle[:, None], y_obs_needle, optimize=False
)
p_lib_check = m_lib_check.predict(u_dense[:, None])

assert np.max(np.abs(y_obs_needle)) < 1e-4, "Every 8-point sample misses the w=0.015 needle"
assert np.allclose(mu_manual, p_lib_check["mean"], atol=1e-10)
assert np.allclose(sd_manual, p_lib_check["std"], atol=1e-10)
assert np.max(np.abs(mu_manual)) < 1e-4, "Posterior mean collapses to flat zero across the entire interval"

# High-dimensional posterior variance saturation: interior vs hypercube corners
hd_rows = []
for d_val in (2, 5, 10, 20):
    rng_hd = R(42 + d_val)
    U_lhs = bo.initial_design(30, d_val, rng_hd)
    k_iso = kn.RBF(np.full(d_val, 0.30), 1.0)
    L_hd = np.linalg.cholesky(k_iso(U_lhs, U_lhs) + 1e-5 * np.eye(30))
    U_interior = 0.25 + 0.5 * rng_hd.random((300, d_val))
    U_corners = rng_hd.integers(0, 2, size=(300, d_val)).astype(float)
    v_int = np.linalg.solve(L_hd, k_iso(U_lhs, U_interior))
    v_cor = np.linalg.solve(L_hd, k_iso(U_lhs, U_corners))
    med_var_int = float(np.median(1.0 - np.sum(v_int * v_int, axis=0)))
    med_var_cor = float(np.median(1.0 - np.sum(v_cor * v_cor, axis=0)))
    min_dist_int = float(np.median(np.sqrt(kn.sqdist(U_interior, U_lhs, 1.0).min(axis=1))))
    hd_rows.append((d_val, min_dist_int, med_var_int, med_var_cor))

table(
    hd_rows,
    ["dimension d", "median nearest-sample dist", "interior var ratio", "corner var ratio"],
    "%.5f",
)
assert hd_rows[0][2] < 0.35, "In 2-D, 30 points strongly reduce interior posterior variance"
assert hd_rows[-1][2] > 0.995, "In 20-D, interior variance saturates above 99.5% of prior variance"
assert hd_rows[-1][3] >= hd_rows[-1][2], "Corners retain at least as much variance as interior points"

# %% [markdown]
# At $d = 2$, $N = 30$ Latin-hypercube points reduce the median interior posterior variance to `0.00008` of the prior variance because nearest neighbours sit within `0.07926` unit-cube units. By $d = 20$, the median Euclidean distance to the *closest* training observation reaches `1.10067`, driving $\exp(-r^2/2)$ near zero: interior variance saturates at `1.00000` of the prior variance alongside corner vertices at `1.00000`.
#
# ### Numerical Watch-Outs
#
# 1. **Raw-coordinate scale anisotropy:** Fitting an isotropic kernel $k(\lVert \mathbf{x} - \mathbf{x}' \rVert_2 / \ell)$ directly to unnormalised engineering units — for example catalyst mole fraction in $[0, 1]$ alongside pressure in $[0, 1000]\text{ kPa}$ — makes a 1-unit change along axis 1 numerically invisible compared with axis 2. Always map bounds affinely to $[0, 1]^d$ (`bm.to_unit`) and pair with ARD lengthscales.
# 2. **Boundary pinning from two opposite causes:** A recommended point on a face of $[0, 1]^d$ in low dimensions such as $d \le 5$ usually signals that the physical optimum lies outside the chosen operating window and the search box should be widened. In high dimensions such as $d \ge 15$, boundary pinning is instead an artefact of posterior-variance repulsion toward vertices.
# 3. **Homoscedastic noise inflation across discontinuities:** When `GP.fit` reports a large noise variance on a deterministic simulator, inspect the response for solver crashes, regime jumps, or non-smooth kinks before trusting predictive intervals.
# 4. **Winner's curse under heteroscedastic or heavy-tailed errors:** Never report `best_x` (the raw minimum observed value $y_i$ among noisy trials) when measurement noise varies across $\mathcal{X}$; use the denoised posterior-mean minimiser `bo.recommend(result)` and replicate the final operating state experimentally.

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# We now use `engbayesopt` to examine all four structural failure modes quantitatively:
#
# - **Mode 1 & Mode 2 (`ch15_needle_and_cliff`):** Fitting `bo.fit_model` to the $w = 0.015$ needle function and comparing stationary `kn.RBF` against rough `kn.Matern(..., nu=0.5)` across a deterministic regime step cliff at $u_c = 0.52$.
# - **Mode 3 (`ch15_high_dim_regret`):** Scaling a smooth multimodal bowl
#
#   $$f_d(\mathbf{x}) = \frac{1}{d}\sum_{j=1}^d \Bigl[(x_j - 0.35)^2 + 0.15\bigl(1 - \cos(2\pi(x_j - 0.35))\bigr)\Bigr], \qquad \mathbf{x} \in [-1, 1]^d$$
#
#   with exact global minimum $f_d^{\ast} = 0$ at $\mathbf{x}^{\ast} = (0.35, \dots, 0.35)$ from $d = 2$ to $d = 20$ under a fixed budget $B = 36$ across five seeds, comparing GP-BO against `baselines.cma_es`, `baselines.nelder_mead`, and `baselines.random_search`, while recording the fraction of sequential GP-BO queries pinned near the hypercube boundary where $\max_j \lvert u_j - 0.5 \rvert > 0.48$.
# - **Mode 4 (Heteroscedastic noise table):** Comparing 24-evaluation single-shot homoscedastic GP-BO against a matched-budget `8 x 3 = 24`-evaluation replicated variance-penalised GP-BO on $f_{\text{quiet}}(u) = 2.5(u - 0.22)^2$ when an unstable operating regime for $u \ge 0.55$ injects $\sigma_\varepsilon(u) = 2.2$ versus $\sigma_\varepsilon(u) = 0.01$ for $u < 0.55$.

# %%
def f_cliff_1d(u) -> float:
    """Deterministic step-cliff objective modelling a sudden phase or regime transition at u_c = 0.52."""
    uv = float(np.asarray(u, float).ravel()[0])
    if uv < 0.52:
        return -1.1 + 0.25 * math.sin(6.0 * uv)
    return 1.1 + 0.30 * (uv - 0.52)


# Fit needle and cliff surrogates
m_needle, mu_n, sd_n = bo.fit_model(u_obs_needle[:, None], y_obs_needle, kernel=kn.Matern(0.2, 1.0, 2.5), rng=R(0))
p_needle = m_needle.predict(u_dense[:, None])
mean_needle = mu_n + sd_n * p_needle["mean"]
std_needle = sd_n * p_needle["std"]
ei_needle = acq.expected_improvement(mean_needle, std_needle, float(np.min(y_obs_needle)))

u_obs_cliff = np.linspace(0.04, 0.96, 14)
y_obs_cliff = np.array([f_cliff_1d(u) for u in u_obs_cliff])
m_rbf_cliff, mu_c, sd_c = bo.fit_model(u_obs_cliff[:, None], y_obs_cliff, kernel=kn.RBF(0.2, 1.0), rng=R(1))
m_mat_cliff, _, _ = bo.fit_model(u_obs_cliff[:, None], y_obs_cliff, kernel=kn.Matern(0.2, 1.0, 0.5), rng=R(1))
p_rbf_c = m_rbf_cliff.predict(u_dense[:, None], include_noise=True)
p_mat_c = m_mat_cliff.predict(u_dense[:, None], include_noise=True)

rbf_noise_cliff = m_rbf_cliff.hyperparameters()["noise"] * (sd_c**2)
mat_noise_cliff = m_mat_cliff.hyperparameters()["noise"] * (sd_c**2)
print(
    f"Deterministic cliff fitted noise variance: RBF = {rbf_noise_cliff:.4f}, "
    f"Matern 1/2 = {mat_noise_cliff:.6f}"
)
assert rbf_noise_cliff > 0.02, "Stationary RBF absorbs deterministic cliff jump as artificial global noise"

fig, axes = figure(1, 2, width=10.2, height=3.6)
y_true_needle = np.array([f_needle_1d(u) for u in u_dense])
axes[0].plot(u_dense, y_true_needle, "--", color="#444444", lw=1.3, label="True objective $f_{\\mathrm{needle}}(u)$")
axes[0].plot(u_dense, mean_needle, color=COLORS["cobalt"], lw=1.8, label="GP posterior mean")
axes[0].fill_between(
    u_dense,
    mean_needle - 2.0 * std_needle,
    mean_needle + 2.0 * std_needle,
    color=COLORS["ice"],
    alpha=0.9,
    label="GP $\\pm 2\\sigma_N$ band",
)
ei_scaled = -0.95 + 0.35 * (ei_needle / max(float(np.max(ei_needle)), 1e-12))
axes[0].plot(u_dense, ei_scaled, color=COLORS["crimson"], lw=1.4, label="Scaled EI profile (offset)")
axes[0].scatter(u_obs_needle, y_obs_needle, color="black", s=22, zorder=4, label="8 initial samples")
axes[0].set_xlim(0.0, 1.0)
axes[0].set_ylim(-1.12, 0.38)
axes[0].set_xlabel("Normalised input $u$ [-]")
axes[0].set_ylabel("Objective value $f(u)$ [-]")
axes[0].legend(loc="lower left", fontsize=7.8)
panel_label(axes[0], "(a)", x=0.03, y=0.95)

y_true_cliff = np.array([f_cliff_1d(u) for u in u_dense])
mean_rbf_c = mu_c + sd_c * p_rbf_c["mean"]
std_rbf_c = sd_c * p_rbf_c["std"]
mean_mat_c = mu_c + sd_c * p_mat_c["mean"]
axes[1].plot(u_dense, y_true_cliff, "--", color="#444444", lw=1.3, label="True step cliff")
axes[1].plot(u_dense, mean_rbf_c, color=COLORS["crimson"], lw=1.7, label="RBF posterior mean")
axes[1].fill_between(
    u_dense,
    mean_rbf_c - 2.0 * std_rbf_c,
    mean_rbf_c + 2.0 * std_rbf_c,
    color=COLORS["peach"],
    alpha=0.75,
    label="RBF $\\pm 2\\sigma_{\\mathrm{pred}}$",
)
axes[1].plot(u_dense, mean_mat_c, color=COLORS["cobalt"], lw=1.6, label="Matérn $\\nu = 1/2$ mean")
axes[1].scatter(u_obs_cliff, y_obs_cliff, color="black", s=22, zorder=4)
axes[1].set_xlim(0.0, 1.0)
axes[1].set_ylim(-2.15, 2.35)
axes[1].set_xlabel("Normalised input $u$ [-]")
axes[1].set_ylabel("Objective value $f(u)$ [-]")
axes[1].legend(loc="upper left", fontsize=7.8)
panel_label(axes[1], "(b)", x=0.90, y=0.14)

show_figure(fig, "ch15_needle_and_cliff")

# %%
def bowl_multimodal_d(x) -> float:
    """Separable shifted bowl with cosine ripples on [-1, 1]^d; global minimum 0 at x_j = 0.35."""
    xv = np.asarray(x, float)
    z = xv - 0.35
    return float(np.mean(z * z + 0.15 * (1.0 - np.cos(2.0 * math.pi * z))))


def fast_gp_bo_scaling(f_obj, bounds, n_init: int, n_iter: int, rng) -> dict:
    """GP-BO scaling loop using bo.fit_model and 10-step projected L-BFGS EI maximisation."""
    d_dim = len(bounds)
    U = bo.initial_design(n_init, d_dim, rng)
    y = np.array([f_obj(bm.from_unit(u, bounds)) for u in U], float)
    k_iso = kn.Matern(0.8, 1.0, 2.5)
    model = None
    for it in range(n_iter):
        if model is None or it % 6 == 0:
            model, mu_y, sd_y = bo.fit_model(U, y, kernel=k_iso, rng=rng, n_starts=2)
        else:
            ys, mu_y, sd_y = gp.standardize_y(y)
            model.fit(U, ys, optimize=False)
        best_s = float(np.min((y - mu_y) / sd_y))
        cand = rng.random((2000, d_dim))
        p_c = model.predict(cand)
        u0 = cand[int(np.argmax(acq.expected_improvement(p_c["mean"], p_c["std"], best_s)))]

        def neg_ei(u_vec):
            pr = model.predict(u_vec[None, :])
            return -float(acq.expected_improvement(pr["mean"], pr["std"], best_s)[0])

        u_next = optim.lbfgs(
            lambda u_v: (neg_ei(u_v), optim.finite_difference_grad(neg_ei, u_v, 1e-5)),
            u0,
            [(0.0, 1.0)] * d_dim,
            max_iter=10,
        )["x"]
        U = np.vstack([U, u_next])
        y = np.r_[y, f_obj(bm.from_unit(u_next, bounds))]
    return {"U": U, "y": y, "best_y": float(np.min(y)), "n_init": n_init, "model": model}


dims_grid = (2, 4, 8, 14, 20)
budget_hd = 36
n_seeds_hd = 4
reg_summary = {m: [] for m in ("GP-BO", "CMA-ES", "Nelder-Mead", "Random")}
reg_iqr = {m: [] for m in ("GP-BO", "CMA-ES", "Nelder-Mead", "Random")}
boundary_fracs = []
interior_vars = []

scale_table_rows = []
for d_dim in dims_grid:
    bnds_d = [(-1.0, 1.0)] * d_dim
    n0_d = min(2 * d_dim, 10)
    bo_vals, cma_vals, nm_vals, rnd_vals, b_frac, i_var = [], [], [], [], [], []
    for s in range(n_seeds_hd):
        r_bo = fast_gp_bo_scaling(bowl_multimodal_d, bnds_d, n0_d, budget_hd - n0_d, R(100 + s))
        bo_vals.append(r_bo["best_y"])
        u_seq = r_bo["U"][n0_d:]
        b_frac.append(float(np.mean(np.max(np.abs(u_seq - 0.5), axis=1) > 0.48)))
        u_probe = 0.25 + 0.5 * R(900 + s).random((150, d_dim))
        k_cov_audit = kn.RBF(np.full(d_dim, 0.35), 1.0)
        L_cov = np.linalg.cholesky(k_cov_audit(r_bo["U"], r_bo["U"]) + 1e-5 * np.eye(len(r_bo["U"])))
        v_cov = np.linalg.solve(L_cov, k_cov_audit(r_bo["U"], u_probe))
        i_var.append(float(np.median(1.0 - np.sum(v_cov * v_cov, axis=0))))

        cma_vals.append(baselines.cma_es(bowl_multimodal_d, bnds_d, budget_hd, R(100 + s), sigma0=0.35)["best_y"])
        nm_vals.append(baselines.nelder_mead(bowl_multimodal_d, bnds_d, rng=R(100 + s), max_evals=budget_hd)["best_y"])
        rnd_vals.append(baselines.random_search(bowl_multimodal_d, bnds_d, budget_hd, R(100 + s))["best_y"])

    for name, arr in (("GP-BO", bo_vals), ("CMA-ES", cma_vals), ("Nelder-Mead", nm_vals), ("Random", rnd_vals)):
        reg_summary[name].append(float(np.median(arr)))
        reg_iqr[name].append((float(np.quantile(arr, 0.25)), float(np.quantile(arr, 0.75))))
    boundary_fracs.append(float(np.median(b_frac)))
    interior_vars.append(float(np.median(i_var)))
    scale_table_rows.append(
        (
            d_dim,
            reg_summary["GP-BO"][-1],
            reg_summary["CMA-ES"][-1],
            reg_summary["Nelder-Mead"][-1],
            reg_summary["Random"][-1],
            boundary_fracs[-1],
        )
    )

table(
    scale_table_rows,
    ["d", "GP-BO regret", "CMA-ES regret", "Nelder-Mead regret", "Random regret", "BO boundary frac"],
    "%.4f",
)
assert reg_summary["GP-BO"][0] < reg_summary["Random"][0] * 0.25, "GP-BO dominates random search at d=2"
assert boundary_fracs[-1] > 0.50 and boundary_fracs[-1] > boundary_fracs[0] + 0.20, "At d=20, sequential EI pins over half of queries to hypercube faces"
assert interior_vars[-1] > interior_vars[0] + 0.40, "Interior posterior variance saturates toward prior variance at d=20"

# Mode 4: Heteroscedastic noise mistaken for signal by a homoscedastic GP (matched 24-eval budget)
def f_quiet_well(x) -> float:
    uv = float(np.asarray(x, float).ravel()[0])
    return 2.5 * ((uv - 0.22) ** 2)


hom_het_reg, rep_het_reg = [], []
for s in range(6):
    g_hom = R(100 + s)

    def f_het_single(x, _g=g_hom):
        uv = float(np.asarray(x, float).ravel()[0])
        sd_u = 0.01 if uv < 0.55 else 2.20
        return f_quiet_well(uv) + sd_u * _g.normal()

    r_hom = bo.optimize(f_het_single, [(0.0, 1.0)], n_init=6, n_iter=18, rng=R(s), noisy=False)
    hom_het_reg.append(f_quiet_well(r_hom["best_x"]))

    g_rep = R(100 + s)

    def f_het_rep3(x, _g=g_rep):
        uv = float(np.asarray(x, float).ravel()[0])
        sd_u = 0.01 if uv < 0.55 else 2.20
        draws = [f_quiet_well(uv) + sd_u * _g.normal() for _ in range(3)]
        return float(np.mean(draws) + 0.5 * np.std(draws))

    r_rep = bo.optimize(f_het_rep3, [(0.0, 1.0)], n_init=4, n_iter=4, rng=R(s), noisy=True)
    rep_het_reg.append(f_quiet_well(bo.recommend(r_rep)["x"]))

print(
    f"Heteroscedastic regime (24 total evals, 6 seeds): single-shot homoscedastic median true regret = {np.median(hom_het_reg):.4f}, "
    f"matched 8x3 replicated variance-penalised median true regret = {np.median(rep_het_reg):.4f}"
)
assert np.median(rep_het_reg) < 0.05 * np.median(hom_het_reg), "Matched-budget replication defeats heteroscedastic mirages"

fig, axes = figure(1, 2, width=10.2, height=3.6)
cols_4 = palette(4)
markers_4 = ("o", "s", "^", "D")
for (name, col), mk in zip(zip(("GP-BO", "CMA-ES", "Nelder-Mead", "Random"), cols_4), markers_4):
    meds = np.array(reg_summary[name])
    q25 = np.array([q[0] for q in reg_iqr[name]])
    q75 = np.array([q[1] for q in reg_iqr[name]])
    axes[0].semilogy(dims_grid, meds, marker=mk, color=col, lw=1.7, label=name)
    if name in ("GP-BO", "CMA-ES"):
        axes[0].fill_between(dims_grid, np.maximum(q25, 1e-5), q75, color=col, alpha=0.14)
axes[0].set_xticks(dims_grid)
axes[0].set_xlabel("Input dimension $d$ [-]")
axes[0].set_ylabel("Median simple regret (36 evals) [-]")
axes[0].legend(loc="lower right", fontsize=8.0)
panel_label(axes[0], "(a)", x=0.03, y=0.95)

axes[1].plot(
    dims_grid,
    boundary_fracs,
    "o-",
    color=COLORS["crimson"],
    lw=1.8,
    label="Boundary-pinned BO query fraction",
)
axes[1].plot(
    dims_grid,
    interior_vars,
    "s--",
    color=COLORS["cobalt"],
    lw=1.7,
    label="Median interior variance ratio $\\sigma_N^2 / \\sigma_f^2$",
)
axes[1].set_xticks(dims_grid)
axes[1].set_ylim(-0.04, 1.08)
axes[1].set_xlabel("Input dimension $d$ [-]")
axes[1].set_ylabel("Dimensionless diagnostic ratio [-]")
axes[1].legend(loc="lower right", fontsize=8.0)
panel_label(axes[1], "(b)", x=0.03, y=0.95)

show_figure(fig, "ch15_high_dim_regret")

# %% [markdown]
# ### How to Read Figures 1 and 2
#
# - **Figure 1 (`ch15_needle_and_cliff`):** In panel **(a)**, eight equispaced initial evaluations (black dots) straddle the narrow Gaussian well of width $w = 0.015$ (dashed grey curve) without intersecting its support; the fitted Matérn $5/2$ posterior mean (cobalt curve) and $\pm 2\sigma_N$ envelope (pale ice band) collapse onto $f = 0$, while the scaled expected-improvement profile (crimson curve) merely peaks at every inter-sample midpoint. In panel **(b)**, the deterministic step discontinuity at $u_c = 0.52$ forces the $C^\infty$ RBF surrogate (crimson curve and peach predictive band) to absorb the cliff as spurious global observation noise (`0.1183` variance versus `0.000000` for Matérn $\nu = 1/2$ smoothing), widening uncertainty across smooth sub-domains, whereas the rougher Matérn $\nu = 1/2$ mean (cobalt curve) localises the transition without global oscillation.
# - **Figure 2 (`ch15_high_dim_regret`):** Panel **(a)** plots four-seed median simple regret (with interquartile bands for GP-BO and CMA-ES) after a fixed budget of 36 evaluations on $f_d(\mathbf{x})$ as ambient dimension increases from $d = 2$ to $d = 20$. GP-BO achieves `0.0000` median regret at $d = 2$ and `0.0019` at $d = 4$ (far below Random Search at `0.0590` and `0.1891`), but degrades to `0.1142` at $d = 14$ and `0.1947` at $d = 20$. Panel **(b)** reveals the underlying geometric mechanism: as $d$ grows, the fixed-scale median interior posterior-variance ratio $\sigma_N^2 / \sigma_f^2$ (cobalt dashed squares) saturates toward `1.0` and the fraction of sequential EI queries landing on hypercube faces with $\max_j \lvert u_j - 0.5 \rvert > 0.48$ (crimson circles) climbs from `0.3125` in 2-D to `0.6923` at $d = 14$ and `0.6346` at $d = 20$. Likewise, in the 24-evaluation heteroscedastic experiment, matched `8 x 3` local replication cuts median true regret from `0.4984` to `0.0005`.

# %% [markdown]
# ## 5. Summary and Self-Check Questions
#
# **Key takeaways**
#
# 1. GP-BO cannot discover features narrower than the characteristic sample spacing $h \sim N^{-1/d}$ unless prior physical knowledge restricts the search window around the active regime.
# 2. Stationary smooth kernels misinterpret deterministic cliffs and kinks as global observation noise; inspect unusually large fitted noise variances on deterministic simulations for regime jumps or diverging runs.
# 3. Above $d \approx 15$ without low effective dimensionality or trust-region localisation, Euclidean distance concentration drives $\sigma_N^2(\mathbf{u}) \to \sigma_f^2$ across the interior and pushes standard acquisitions onto domain boundaries.
# 4. Under heteroscedastic or heavy-tailed noise, naive best-observation incumbents stall on high-variance mirages; denoised recommendation via `bo.recommend` and experimental replication protect the final decision.
#
# **Self-check questions**
#
# - **Q1.** A deterministic CFD drag simulation returns zero solver failures, yet `bo.fit_model` reports a standardised noise variance $\hat{\sigma}_\varepsilon^2 = 0.22$. What physical or numerical landscape feature is the surrogate compensating for?
#   - *Answer:* Rapid non-smooth variation on a scale shorter than inter-sample spacing — such as shock formation, flow-separation switching, or mesh-discretisation jitter — which a smooth stationary kernel absorbs into the nugget term to avoid an extreme complexity penalty $\frac{1}{2}\log\det \mathbf{K}_y$.
# - **Q2.** How do you distinguish a genuine boundary optimum in $d = 3$ from pathological boundary pinning in $d = 20$?
#   - *Answer:* In $d = 3$, interior variance is well below $\sigma_f^2$ and sequential queries converge consistently onto a single low-mean boundary neighbourhood where $\nabla \mu_N$ points outward; in $d = 20$, $\sigma_N^2 / \sigma_f^2 \approx 1$ across the interior and queries scatter across many distant vertices with little reduction in objective values.
# - **Q3.** Why does rescaling one factor from $[0, 1]$ to $[0, 1000]$ cripple raw-coordinate isotropic GP-BO even though Euclidean geometry is topologically unchanged?
#   - *Answer:* A single scalar lengthscale $\ell$ couples both axes in $r^2 = (\Delta x_1^2 + \Delta x_2^2)/\ell^2$; fitting $\ell \sim 200$ to resolve $x_2$ makes $\Delta x_1 / \ell \le 0.005$, rendering the surrogate constant along $x_1$.

# %% [markdown]
# ## 6. Exercises
#
# Complete worked solutions with quantitative verification assertions and publication figures are available in [Worked Solutions](../solutions/15_solutions.ipynb).
#
# 1. **Coordinate-scale anisotropy versus unit-cube normalisation and ARD:** Define the rescaled Branin objective $g(x_1, x_2) = f_{\text{Branin}}(-5 + 15 x_1, 15 x_2 / 1000)$ on $[0, 1] \times [0, 1000]$ with budget $B = 30$ (5 initial + 25 sequential evaluations) over five seeds (`0..4`). Compare (a) raw-coordinate GP-BO with an isotropic Matérn $5/2$ kernel, (b) raw-coordinate GP-BO with a 2-D ARD Matérn $5/2$ kernel (`bounds=[(-8, 10), (-8, 10), (-6, 6), (-23, 2)]`), and (c) unit-cube normalised `bo.optimize`. Report median and worst simple regret and verify that unit-cube normalisation lowers median simple regret by more than an order of magnitude relative to raw isotropic GP-BO.
# 2. **Heteroscedastic and heavy-tailed noise mitigation under matched budgets:** On the 2-D bowl $f_{\text{bowl}}(\mathbf{u}) = 3.0\bigl((u_1 - 0.25)^2 + (u_2 - 0.25)^2\bigr)$ on $[0, 1]^2$ corrupted by heteroscedastic Student-$t_3$ noise $\sigma_\varepsilon(\mathbf{u}) = 0.02$ for $u_1 < 0.55$ and $2.40$ for $u_1 \ge 0.55$, compare across six seeds (`0..5`) at a matched total budget of $B = 36$ oracle calls: (a) 36 single-shot homoscedastic BO evaluations (`noisy=False`, reporting `best_x`), (b) 36 single-shot noisy-EI evaluations reporting `bo.recommend`, and (c) 12 replicated operating states (`3` replicates per state = `36` total oracle calls) optimising the risk-adjusted sample objective $\bar{y}_i + 0.5 s_i$.
# 3. **Mitigating high-dimensional boundary collapse via elementary-effects screening (`d = 20`, active `d_e = 2`):** Embed 2-D Branin on the first two coordinates of $[0, 1]^{20}$ (with $u_3, \dots, u_{20}$ completely inert) under a fixed budget $B = 40$ across four seeds (`0..3`). Compare (a) isotropic 20-D GP-BO, (b) 20-D Random Search, and (c) a two-stage Morris elementary-effects screened GP-BO that spends $1 + 20 = 21$ evaluations on one baseline point plus 20 one-at-a-time coordinate perturbations $\Delta = 0.25$ to identify the active coordinates, then spends the remaining $19$ evaluations on GP-BO in the active subspace. Plot all three mitigation studies in a two-panel figure `sol15_mitigations`.
