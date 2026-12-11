# %% [markdown]
# # 00 · Why Sequential Design? Expensive Evaluations and the Value of a Surrogate
#
# When a single evaluation of an engineering objective requires a day in a catalytic pilot reactor, an overnight computational fluid dynamics solve, or a destructive mechanical test, the central design question is not which asymptotic optimizer converges fastest after ten thousand function calls. The practical question is which *single next experiment* extracts the greatest expected progress from every observation collected so far. This opening chapter formulates black-box optimization under a strict evaluation budget, contrasts non-adaptive space-filling designs against sequential surrogate-guided decisions on Forrester's benchmark function, and introduces the Bayesian optimization loop developed throughout the course.
#
# **Prerequisites:** Introductory probability (normal distributions, expectations) and matrix algebra.  
# **Estimated time:** 45 minutes.

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
#
# 1. **Formulate** budget-constrained black-box minimization in terms of simple regret $r_t$ and explain why fixed space-filling grids suffer from $\mathcal{O}(T^{-2/d})$ scaling as dimension $d$ grows.
# 2. **Construct** a one-step sequential decision from scratch in NumPy by conditioning a Gaussian process surrogate on four initial experiments and evaluating closed-form Expected Improvement.
# 3. **Compare** deterministic grid search, Latin hypercube sampling, uniform random search, and Bayesian optimization (`engbayesopt.bayesopt.optimize`) across matched evaluation budgets and multiple random seeds.
# 4. **Interpret** posterior uncertainty bands and acquisition landscapes to diagnose how sequential sampling balances local exploitation against global exploration.
#
# ### Engineering Context
#
# Consider tuning operating conditions—temperature, residence time, catalyst loading—to minimize byproduct loss or maximize yield when the budget is capped at $T = 12$ experimental runs. Placing all twelve runs in advance treats the sixth through twelfth experiments as if the first five had returned no data at all. Sequential experimental design instead updates a calibrated probabilistic model after every run so that barren plateaus are abandoned early and measurement effort concentrates inside promising basins.

# %% [markdown]
# ## 2. Physical Principles and Mathematical Formulation
#
# Let $f : \mathcal{X} \to \mathbb{R}$ denote an expensive continuous response defined over a bounded design box $\mathcal{X} = \prod_{j=1}^d [a_j, b_j]$ of dimension $d$, with global minimizer and minimum
#
# $$
# x^{\ast} \in \arg\min_{x \in \mathcal{X}} f(x), \qquad f^{\ast} = f(x^{\ast}).
# $$
#
# After $t$ sequential evaluations $\mathcal{D}_t = \{(x_s, y_s)\}_{s=1}^t$ (noise-free $y_s = f(x_s)$ in this opening study), the performance of the best design discovered so far is measured by the **simple regret**:
#
# $$
# r_t = \min_{1 \le s \le t} f(x_s) - f^{\ast} \ge 0.
# $$
#
# ### Non-Adaptive Space-Filling Bounds vs. Sequential Surrogate Sampling
#
# A non-adaptive design fixes all $T$ query points $\{x_1, \dots, x_T\}$ before observing any response value:
#
# - **Uniform Cartesian grid / minimax covering:** Covering $\mathcal{X} \subset \mathbb{R}^d$ with $T$ points leaves a worst-case fill distance (largest empty ball radius) proportional to $h_T \sim T^{-1/d}$. Near an interior twice-differentiable minimum with positive-definite Hessian $\nabla^2 f(x^{\ast}) \succeq \lambda_{\min} \mathbf{I}$, Taylor expansion gives $f(x) - f^{\ast} \approx \frac{1}{2}(x - x^{\ast})^{\top}\nabla^2 f(x^{\ast})(x - x^{\ast})$, so non-adaptive worst-case simple regret decays no faster than
#
# $$
# r_T^{\mathrm{fixed}} = \mathcal{O}(h_T^2) = \mathcal{O}\left(T^{-2/d}\right).
# $$
#
# - **Sequential surrogate-guided sampling (Bayesian optimization):** Conditioning a Gaussian process prior $f \sim \mathcal{GP}(m_0, k)$ on $\mathcal{D}_t$ yields a predictive normal distribution $f(x) \mid \mathcal{D}_t \sim \mathcal{N}(\mu_t(x), \sigma_t^2(x))$ at every untested candidate $x \in \mathcal{X}$. An acquisition function $\alpha_t(x)$ converts $(\mu_t(x), \sigma_t(x))$ into the expected utility of testing $x$ next:
#
# $$
# x_{t+1} \in \arg\max_{x \in \mathcal{X}} \alpha_t(x), \qquad \operatorname{EI}_t(x) = \mathbb{E}\left[\max\left(f_{\min, t} - f(x), 0\right) \mid \mathcal{D}_t\right],
# $$
#
# where $f_{\min, t} = \min_{1 \le s \le t} y_s$ is the current incumbent value. Once coarse exploration identifies the basin containing $x^{\ast}$, subsequent evaluations refine that neighborhood directly rather than subdividing high-cost regions of $\mathcal{X}$.
#
# ### Benchmark Test Problem: Forrester's Function
#
# To visualize every step in one dimension, we use the synthetic algebraic engineering benchmark of Forrester, Sobester, and Keane (2008) on $\mathcal{X} = [0, 1]$:
#
# $$
# f(x) = (6x - 2)^2 \sin(12x - 4), \qquad x \in [0, 1],
# $$
#
# which exhibits a shallow deceptive local minimum near $x \approx 0.14$, a broad central ridge around $x \approx 0.45$, and a narrow global minimum $f^{\ast} \approx -6.020740$ at $x^{\ast} \approx 0.757249$.
#
# | Symbol | Meaning | Dimensions / Units |
# | :--- | :--- | :--- |
# | $x, \mathcal{X}$ | Design vector and compact box $\prod_{j=1}^d [a_j, b_j]$ | Dimensionless (scaled to $[0, 1]^d$ internally) |
# | $f(x), f^{\ast}$ | True black-box objective and global minimum $\min_{x \in \mathcal{X}} f(x)$ | Objective units (dimensionless for Forrester) |
# | $T, t$ | Total evaluation budget and current evaluation index ( $1 \le t \le T$ ) | Integer count |
# | $r_t$ | Simple regret $\min_{1 \le s \le t} f(x_s) - f^{\ast}$ | Objective units |
# | $h_T$ | Space-filling covering radius $\sup_{x \in \mathcal{X}} \min_{1 \le s \le T} \lVert x - x_s \rVert_2$ | Design-space length |
# | $\mu_t(x), \sigma_t(x)$ | GP posterior predictive mean and standard deviation given $\mathcal{D}_t$ | Objective units |
# | $f_{\min, t}$ | Best observed objective value after $t$ evaluations | Objective units |
# | $\operatorname{EI}_t(x)$ | Expected Improvement over $f_{\min, t}$ at candidate $x$ | Objective units |

# %%
from engbayesopt import acquisition as acq
from engbayesopt import baselines
from engbayesopt import bayesopt as bo
from engbayesopt import benchmarks as bm
from engbayesopt import gp
from engbayesopt import kernels as kn

# %% [markdown]
# ## 3. Inside the Algorithm: Step-by-Step Verification and Numerical Watch-Outs
#
# Before invoking `engbayesopt`, we construct a single sequential Bayesian optimization decision from scratch using only NumPy and `math.erfc`. Given $n = 4$ initial observations of Forrester's function at $X_4 = [0.10, 0.40, 0.60, 0.95]^{\top}$, we:
#
# 1. Form the Matérn $\nu = 5/2$ covariance matrix $\mathbf{K}_y = \mathbf{K}(X_4, X_4) + \sigma_n^2 \mathbf{I}$ with constant plug-in mean $m_0 = \bar{y}$, lengthscale $\ell = 0.20$, signal variance $\sigma_f^2 = 1.0$, and nugget $\sigma_n^2 = 10^{-6}$.
# 2. Factor $\mathbf{K}_y = \mathbf{L}\mathbf{L}^{\top}$ via Cholesky decomposition and compute $\mu_4(x)$ and $\sigma_4(x)$ across a dense test grid.
# 3. Evaluate closed-form Expected Improvement $\operatorname{EI}_4(x) = (f_{\min,4} - \mu_4(x))\Phi(z) + \sigma_4(x)\phi(z)$ with $z = (f_{\min,4} - \mu_4(x))/\sigma_4(x)$ to select experiment $x_5$.

# %%
def matern52_np(x1: np.ndarray, x2: np.ndarray, ell: float = 0.20, sf2: float = 1.0) -> np.ndarray:
    """Minimal 1-D Matern 5/2 covariance matrix in pure NumPy."""
    r = np.abs(x1[:, None] - x2[None, :]) / ell
    a = math.sqrt(5.0) * r
    return sf2 * (1.0 + a + (a * a) / 3.0) * np.exp(-a)


X4 = np.array([[0.10], [0.40], [0.60], [0.95]])
y4 = np.array([bm.forrester(x) for x in X4])
xx = np.linspace(0.0, 1.0, 401)

# Step 1 & 2: Cholesky GP conditioning with plug-in constant mean
m0 = float(np.mean(y4))
noise_var = 1e-6
K_y = matern52_np(X4[:, 0], X4[:, 0]) + (noise_var + 1e-12) * np.eye(len(X4))
L_chol = np.linalg.cholesky(K_y)
alpha_vec = np.linalg.solve(L_chol.T, np.linalg.solve(L_chol, y4 - m0))

K_star = matern52_np(X4[:, 0], xx)
mu_manual = m0 + K_star.T @ alpha_vec
V_mat = np.linalg.solve(L_chol, K_star)
var_manual = np.maximum(1.0 - np.sum(V_mat * V_mat, axis=0), 0.0)
std_manual = np.sqrt(var_manual)

# Step 3: Closed-form Expected Improvement in pure NumPy
f_best4 = float(np.min(y4))
z_score = np.where(std_manual > 0.0, (f_best4 - mu_manual) / std_manual, 0.0)
phi_pdf = np.exp(-0.5 * z_score * z_score) / math.sqrt(2.0 * math.pi)
Phi_cdf = 0.5 * np.vectorize(math.erfc)(-z_score / math.sqrt(2.0))
ei_manual = np.where(
    std_manual > 0.0,
    (f_best4 - mu_manual) * Phi_cdf + std_manual * phi_pdf,
    np.maximum(f_best4 - mu_manual, 0.0),
)
x5_manual = float(xx[int(np.argmax(ei_manual))])

# Cross-check against engbayesopt GP (holding hyperparameters fixed)
gp_ref = gp.GP(kn.Matern(0.20, 1.0, 2.5), noise=noise_var, mean="constant", fit_noise=False).fit(
    X4, y4, optimize=False
)
pred_ref = gp_ref.predict(xx[:, None])
ei_ref = acq.expected_improvement(pred_ref["mean"], pred_ref["std"], f_best4)

mean_err = float(np.max(np.abs(mu_manual - pred_ref["mean"])))
var_err = float(np.max(np.abs(var_manual - pred_ref["var"])))
ei_err = float(np.max(np.abs(ei_manual - ei_ref)))

assert mean_err < 1e-12, f"Posterior mean mismatch: {mean_err}"
assert var_err < 1e-12, f"Posterior variance mismatch: {var_err}"
assert ei_err < 1e-12, f"Expected Improvement mismatch: {ei_err}"
assert float(np.max(ei_manual)) > 0.05 and 0.10 < x5_manual < 0.30, (
    f"Expected initial EI query near deceptive left dip (0.10, 0.30), got {x5_manual}"
)

print("4-point observations y_4 =", [round(float(v), 4) for v in y4])
print(f"4-point incumbent f_min = {f_best4:.4f} at x = {float(X4[int(np.argmin(y4)), 0]):.2f}")
print(f"Max posterior std at x = {float(xx[int(np.argmax(std_manual))]):.3f}; min posterior mean at x = {float(xx[int(np.argmin(mu_manual))]):.3f}")
print(f"Next sequential query by EI: x_5 = {x5_manual:.4f} (EI = {float(np.max(ei_manual)):.4f})")
print(f"Max discrepancy vs engbayesopt: mean = {mean_err:.2e}, var = {var_err:.2e}, EI = {ei_err:.2e}")

# %% [markdown]
# Why does Expected Improvement place $x_5 = 0.1575$ on this first step rather than jumping straight to $x^{\ast} = 0.7572$? Inspect the four initial values $\mathbf{y}_4 = [-0.6566, +0.1148, -0.1494, +12.3033]^{\top}$ at $X_4 = [0.10, 0.40, 0.60, 0.95]^{\top}$: the wide gap between $f(0.60) = -0.1494$ and $f(0.95) = +12.3033$ straddles the narrow global canyon near $x^{\ast} = 0.7572$ ( $f^{\ast} = -6.0207$ ) without resolving it, leaving the 4-point incumbent at $f(0.10) = -0.6566$ adjacent to Forrester's deceptive left local minimum ( $f \approx -0.99$ near $x \approx 0.14$ ). With unit prior variance $\sigma_f^2 = 1.0$, the surrogate first probes $x_5 = 0.1575$ to test how deep that observed dip goes; once hyperparameter fitting scales $\sigma_f^2 \approx 30.7$ to the data range (Section 4 and Exercise 2) and rules out the shallow left dip, the wide uncertainty band across $[0.60, 0.95]$ drives subsequent queries straight into the true global well.
#
# ### Numerical Watch-Outs
#
# 1. **Target and domain scaling:** Raw engineering objectives may span $10^5$ Pa while inputs range from $10^{-4}$ to $10^3$. Fitting a unit-variance kernel directly to unscaled data distorts hyperparameter bounds. `bo.optimize` maps inputs affinely onto $[0, 1]^d$ (`bm.to_unit`) and standardizes targets to zero mean and unit standard deviation (`gp.standardize_y`) at every iteration.
# 2. **Starved initial designs:** With too few initial points ( $n_{\mathrm{init}} \le 2$ ), maximum-likelihood lengthscales can collapse or blow up, causing the acquisition function to over-exploit a local dip before discovering deeper basins. A practical rule of thumb for low-dimensional problems is $n_{\mathrm{init}} \approx \max(4, 2d)$.
# 3. **Single-seed luck in random baselines:** On a one-dimensional domain, twelve uniform random draws have probability $1 - (1 - 0.04)^{12} \approx 0.39$ of landing within $\pm 0.02$ of $x^{\ast}$ purely by chance. Fair comparisons always aggregate simple regret across multiple independent random seeds.

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# We now benchmark the full `engbayesopt` workflow at a fixed total budget of $T = 12$ evaluations on Forrester's function (`Tier 1` analytical benchmark minimization). First, we inspect a single representative campaign (`n_init=4, n_iter=8`) alongside the four-point fitted posterior; second, we aggregate simple regret $r_t$ across 12 independent seeds for Latin hypercube sampling (`baselines.lhs_search`), uniform random search (`baselines.random_search`), and Bayesian optimization (`bo.optimize`), contrasted against the deterministic 12-point grid (`baselines.grid_search`).

# %%
f_obj = bm.forrester
f_star = bm.CATALOG["forrester"]["fmin"]
x_star = bm.CATALOG["forrester"]["xmin"][0]
bounds_1d = bm.CATALOG["forrester"]["bounds"]

# Fitted 4-point surrogate (hyperparameters estimated by multi-start L-BFGS) and 12-eval runs
gp_fit4 = gp.GP(kn.Matern(0.20, 1.0, 2.5), noise=1e-6, fit_noise=False).fit(X4, y4, rng=R(2))
pred_fit4 = gp_fit4.predict(xx[:, None])

grid_12 = baselines.grid_search(f_obj, bounds_1d, 12)
lhs_12 = baselines.lhs_search(f_obj, bounds_1d, 12, R(0))
rnd_12 = baselines.random_search(f_obj, bounds_1d, 12, R(1))
bo_12 = bo.optimize(f_obj, bounds_1d, n_init=4, n_iter=8, rng=R(3))

# Multi-seed ensemble (12 independent seeds) for statistically fair regret comparison
n_seeds = 12
reg_grid = bo.simple_regret(grid_12["y"], f_star)
reg_lhs_all = np.array([bo.simple_regret(baselines.lhs_search(f_obj, bounds_1d, 12, R(s))["y"], f_star) for s in range(n_seeds)])
reg_rnd_all = np.array([bo.simple_regret(baselines.random_search(f_obj, bounds_1d, 12, R(100 + s))["y"], f_star) for s in range(n_seeds)])
reg_bo_all = np.array([bo.simple_regret(bo.optimize(f_obj, bounds_1d, n_init=4, n_iter=8, rng=R(s))["y"], f_star) for s in range(n_seeds)])

summary_rows = [
    ("Uniform grid (deterministic)", grid_12["best_y"], reg_grid[-1], reg_grid[-1]),
    ("Latin hypercube (12 seeds)", float(np.median(f_star + reg_lhs_all[:, -1])), float(np.median(reg_lhs_all[:, -1])), float(np.percentile(reg_lhs_all[:, -1], 75))),
    ("Random search (12 seeds)", float(np.median(f_star + reg_rnd_all[:, -1])), float(np.median(reg_rnd_all[:, -1])), float(np.percentile(reg_rnd_all[:, -1], 75))),
    ("Bayesian opt 4 + 8 (12 seeds)", float(np.median(f_star + reg_bo_all[:, -1])), float(np.median(reg_bo_all[:, -1])), float(np.percentile(reg_bo_all[:, -1], 75))),
]
table(summary_rows, ["Strategy (T = 12)", "Median best f", "Median regret r_12", "75th-pct regret"], fmt="%.5f")

assert len(bo_12["y"]) == 12, "Total BO evaluation count must match budget T = 12"
assert bo_12["best_y"] - f_star < 1e-4, f"Single-run BO regret too large: {bo_12['best_y'] - f_star}"
assert float(np.median(reg_bo_all[:, -1])) < 1e-3, "Median 12-seed BO simple regret must be < 1e-3"
assert float(np.median(reg_bo_all[:, -1])) < 0.01 * reg_grid[-1], "BO must improve over 12-pt grid by > 100x"

# %%
# Figure 1: Surrogate uncertainty after 4 points and the 12-evaluation sequential trajectory
y_true = np.array([f_obj(x) for x in xx])
fig, (ax1, ax2) = figure(1, 2, width=6.8, height=2.9)

ax1.plot(xx, y_true, "--", color="#444444", lw=1.1, label=r"True $f(x)$")
ax1.plot(xx, pred_fit4["mean"], color=COLORS["cobalt"], lw=1.7, label=r"GP mean $\mu_4(x)$")
ax1.fill_between(
    xx,
    pred_fit4["mean"] - 2.0 * pred_fit4["std"],
    pred_fit4["mean"] + 2.0 * pred_fit4["std"],
    color=COLORS["ice"],
    alpha=0.95,
    label=r"$\pm 2\sigma_4(x)$ band",
)
ax1.scatter(X4[:, 0], y4, color="#111111", s=32, zorder=4, label="4 observations")
ax1.set_xlabel(r"Design variable $x$ (-)")
ax1.set_ylabel(r"Objective $f(x)$ (-)")
ax1.set_xlim(-0.03, 1.03)
ax1.set_ylim(-9.0, 18.0)
ax1.legend(loc="upper left", fontsize=7.8)
panel_label(ax1, "(a)", x=0.80, y=0.95)

ax2.plot(xx, y_true, "--", color="#444444", lw=1.1, label=r"True $f(x)$")
ax2.scatter(
    bo_12["X"][:4, 0],
    bo_12["y"][:4],
    marker="s",
    s=34,
    color="#777777",
    zorder=3,
    label="Initial LHS (1-4)",
)
seq_steps = np.arange(1, 9)
sc = ax2.scatter(
    bo_12["X"][4:, 0],
    bo_12["y"][4:],
    c=seq_steps,
    cmap=JOSEY_CMAP,
    s=42,
    edgecolors="#222222",
    linewidths=0.5,
    zorder=4,
    label="Sequential EI (5-12)",
)
ax2.axvline(x_star, ls=":", color=COLORS["crimson"], lw=1.0)
cbar = fig.colorbar(sc, ax=ax2, ticks=[1, 4, 8], pad=0.02)
cbar.set_label("Sequential step", fontsize=8.5)
ax2.set_xlabel(r"Design variable $x$ (-)")
ax2.set_ylabel(r"Objective $f(x)$ (-)")
ax2.set_xlim(-0.03, 1.03)
ax2.set_ylim(-9.0, 18.0)
ax2.legend(loc="upper left", fontsize=7.8)
panel_label(ax2, "(b)", x=0.88, y=0.95)

show_figure(fig, "ch00_surrogate_and_sequential")

# %%
# Figure 2: Multi-seed simple regret convergence across evaluations t = 1..12
eval_idx = np.arange(1, 13)
fig, ax = figure(width=6.4, height=2.8)

ax.semilogy(eval_idx, np.maximum(reg_grid, 1e-7), "s--", color="#666666", lw=1.3, ms=4.2, label="Uniform grid (12 pts)")
ax.semilogy(
    eval_idx,
    np.maximum(np.median(reg_rnd_all, axis=0), 1e-7),
    "^-.",
    color=COLORS["cerulean"],
    lw=1.4,
    ms=4.2,
    label="Random search (median, 12 seeds)",
)
ax.semilogy(
    eval_idx,
    np.maximum(np.median(reg_lhs_all, axis=0), 1e-7),
    "o-",
    color=COLORS["coral"],
    lw=1.4,
    ms=4.2,
    label="Latin hypercube (median, 12 seeds)",
)

bo_med = np.maximum(np.median(reg_bo_all, axis=0), 1e-7)
bo_q25 = np.maximum(np.percentile(reg_bo_all, 25, axis=0), 1e-7)
bo_q75 = np.maximum(np.percentile(reg_bo_all, 75, axis=0), 1e-7)
ax.fill_between(eval_idx, bo_q25, bo_q75, color=COLORS["peach"], alpha=0.85, label="BO interquartile band")
ax.semilogy(eval_idx, bo_med, "D-", color=COLORS["crimson"], lw=1.8, ms=4.5, label="Bayesian opt (4 + 8, median)")
ax.axvline(4.5, ls=":", color="#555555", lw=1.0)
ax.text(4.65, 1.5e-2, "Sequential EI starts", fontsize=8.2, color="#444444")

ax.set_xlabel("Cumulative objective evaluations $t$ (-)")
ax.set_ylabel(r"Simple regret $r_t = f_{\min,t} - f^{\ast}$ (-)")
ax.set_xlim(0.75, 12.25)
ax.set_ylim(1e-6, 15.0)
ax.legend(loc="lower left", fontsize=7.8)

show_figure(fig, "ch00_regret_comparison")

# %% [markdown]
# ### How to Read Figures 1 and 2
#
# - **Figure 1(a) — Surrogate belief from 4 observations:** The dashed gray curve is the true Forrester benchmark (unknown to the algorithm), the solid cobalt curve is the fitted Matérn $\nu = 5/2$ posterior mean $\mu_4(x)$, and the pale-ice ribbon is the $\pm 2\sigma_4(x)$ credible band. Notice how the band pinches to near-zero width at the four black data markers and swells over unsampled spans, turning missing data into an explicit map of plausible improvement.
# - **Figure 1(b) — Sequential concentration of budget:** Gray squares mark the four initial space-filling evaluations (`bo.initial_design`), while the circles colored from cool plum to deep carmine along the Josey palette trace sequential choices $1 \dots 8$. Early steps probe uncertain regions; later steps cluster tightly on the vertical crimson dotted line at $x^{\ast} = 0.7572$, reaching $f_{\min, 12} = -6.02072$ ( $r_{12} = 1.6 \times 10^{-5}$ ).
# - **Figure 2 — Multi-seed simple regret trajectories:** Up to $t = 4$ (left of the vertical dotted divider), Bayesian optimization evaluates its four-point Latin hypercube initial design without sequential feedback and exhibits high median regret ( $r_4 \approx 4.53$, alongside $2.24$ to $3.04$ for the non-adaptive space-filling baselines). Immediately after sequential Expected Improvement begins at $t = 5$, median BO regret drops by more than five orders of magnitude to $r_{12} \approx 1.1 \times 10^{-5}$, whereas the deterministic 12-point grid stalls at $r_{12} = 0.435$ because its fixed mesh spacing straddles the narrow well.

# %% [markdown]
# ## 5. Summary and Self-Check Questions
#
# ### Key Takeaways
#
# - **Fixed designs ignore incoming evidence:** Non-adaptive grids and space-filling designs allocate identical point density to high-cost plateaus and promising basins, limiting worst-case simple regret in $d$ dimensions to $\mathcal{O}(T^{-2/d})$.
# - **Anatomy of the Bayesian optimization loop:** (1) Evaluate a small space-filling initial design; (2) fit a probabilistic surrogate to all data collected so far; (3) maximize an acquisition function trading off low $\mu_t(x)$ against large $\sigma_t(x)$; (4) evaluate the objective at the maximizer and repeat until the budget is exhausted.
# - **Statistical benchmarking requires multiple seeds:** Single trajectories of random or Latin hypercube search can occasionally strike a narrow 1-D well by chance; median and interquartile simple regret across seeds separate systematic sample efficiency from luck.
#
# ### Self-Check Questions
#
# 1. **Question:** Why does `bo.optimize` avoid choosing the point with the lowest posterior mean $\arg\min_x \mu_t(x)$ at every step?  
#    **Answer:** Pure mean minimization ignores predictive uncertainty $\sigma_t(x)$; if the initial design misses the global basin, $\mu_t(x)$ is lowest near the best point already observed, trapping the search permanently in a local minimum without exploring wide-band gaps.
#
# 2. **Question:** Under what conditions would uniform random search or CMA-ES be preferable to Gaussian-process Bayesian optimization?  
#    **Answer:** When single objective evaluations take microseconds rather than minutes or hours, and the budget exceeds $T \sim 10^4$ calls, the $\mathcal{O}(t^3)$ Cholesky surrogate refit and inner acquisition optimization cost more wall-clock time than simply evaluating the objective directly.
#
# 3. **Question:** Why is simple regret $r_t = \min_{s \le t} f(x_s) - f^{\ast}$ monotonically non-increasing with $t$ on noise-free benchmarks, even when step $t+1$ explores a high-cost region?  
#    **Answer:** Because $r_t$ tracks the *incumbent* best evaluation observed up to step $t$; an exploratory evaluation with $f(x_{t+1}) > f_{\min, t}$ still updates the GP posterior (shrinking $\sigma_{t+1}$ around $x_{t+1}$ ) while leaving $f_{\min, t+1} = f_{\min, t}$ unchanged.

# %% [markdown]
# ## 6. Exercises
#
# 1. **Two-dimensional budget comparison on the six-hump camel benchmark:** Repeat the $T = 12$ budget study on `bm.CATALOG["six_hump_camel"]` over $[-3, 3] \times [-2, 2]$ (global minimum $f^{\ast} = -1.031628$ ). Compare a deterministic $3 \times 4$ Cartesian grid against Latin hypercube sampling ( $T = 12$ ) and Bayesian optimization ( $n_{\mathrm{init}} = 4$, $n_{\mathrm{iter}} = 8$ ) across 5 seeds (`0` through `4`), reporting best objective values and simple regrets.
# 2. **Five manual sequential steps vs. pure exploitation and pure exploration:** Starting from the four-point Forrester dataset $X_4 = [[0.10], [0.40], [0.60], [0.95]]^{\top}$, run five sequential Expected Improvement updates using `gp.GP(kn.Matern(0.20, 1.0, 2.5), noise=1e-6, fit_noise=False)`. At each step, print and compare $\arg\max_x \sigma_t(x)$ (pure exploration), $\arg\min_x \mu_t(x)$ (pure exploitation), and $\arg\max_x \operatorname{EI}_t(x)$, showing how EI first resolves the deceptive left dip and then jumps into the global $[0.60, 0.95]$ basin.
# 3. **Implement the 1-D sequential loop yourself and diagnose structural differences:** Write a self-contained loop using `bo.fit_model` and `acq.expected_improvement` maximized over a 2001-point uniform grid on $[0, 1]$, starting from four equally spaced points `np.linspace(0.0, 1.0, 4)` and running 8 sequential steps on Forrester's function. Compare its evaluation trajectory and final simple regret against `bo.optimize(bm.forrester, [(0.0, 1.0)], n_init=4, n_iter=8, rng=R(3))` and against `bo.optimize` initialized with the same four endpoint-inclusive points `X0`, explaining how both the initial design and the inner acquisition optimizer differ while verifying all three reach $r_{12} < 10^{-3}$.
#
# [Worked Solutions](../solutions/00_solutions.ipynb)
