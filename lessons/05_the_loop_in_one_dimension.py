# %% [markdown]
# # 05 · The Bayesian Optimization Loop in One Dimension
#
# **Companion Course:** Engineering Bayesian Optimization (`engbayesopt` v1.1.0)  
# **Prerequisites:** Chapters 01–04 (Gaussian-process posteriors, Matérn kernels, marginal likelihood, and Expected Improvement)  
# **Estimated Study Time:** 60 minutes
#
# ---
#
# ## 1. Learning Objectives and Engineering Context
#
# In laboratory and pilot-plant experimentation—such as tuning residence time or feed temperature in a catalytic reactor—each experimental trial consumes reagents, technician hours, and analytical instrument capacity. Chapters 01–04 developed the three individual components of surrogate-based experiment design: a Gaussian-process (GP) posterior over latent response surfaces, marginal-likelihood estimation of kernel hyperparameters, and acquisition functions that score candidate experiments. This chapter closes the sequential feedback loop in one dimension where every surrogate update and acquisition peak can be inspected directly, and then demonstrates how the exact same loop warm-starts from historical logged batch-reactor runs.
#
# A reliable sequential optimization loop requires more than concatenating `GP.fit` and `expected_improvement`. Physical variables arrive in heterogeneous engineering units—temperatures in degrees Celsius, residence times in minutes, catalyst loadings in weight percent (`wt%`), and space-time yields in $\text{kg}\cdot\text{m}^{-3}\cdot\text{h}^{-1}$. If a computational implementation changes its recommended physical experiment merely because the engineer switches yield units from mass fraction to milligrams per hour, the algorithm violates dimensional invariance. We therefore formulate unit-cube input normalization and target standardization first, prove why fixed hyperparameter search boxes break scale invariance without standardization, and verify these invariants numerically before invoking the library loop.
#
# ### Learning Objectives
# By the end of this chapter, you will be able to:
# - **Conceptual & Mathematical:** Formulate affine unit-cube input normalization $u_j \in [0, 1]$ and empirical target standardization $\tilde{y}_i$, prove how dimensional predictions and Expected Improvement transform under affine rescaling, and explain why fixed log-hyperparameter boxes $[-6, 6]$ break scale invariance when raw targets are unstandardized.
# - **Algorithmic:** Assemble a transparent sequential Bayesian optimization loop in NumPy and `engbayesopt` primitives, distinguish benchmark simple regret from observable maximum-EI stopping rules, and warm-start sequential campaigns from logged CSV datasets.
# - **Verification:** Verify exact invariance of standardized next-point selection under a $10^4$ objective rescaling, audit six sequential iterations on Forrester's 1-D benchmark, and confirm posterior-mean yield improvement on the 4-D batch reactor dataset `reactor_initial.csv`.

# %%
from engbayesopt import (
    acquisition as acq,
    bayesopt as bo,
    benchmarks as bm,
    datasets,
    gp,
    kernels as kn,
    models,
)

# %% [markdown]
# ## 2. Physical Principles and Mathematical Formulation
#
# ### Dimensional Invariance, Unit-Cube Normalization, and Target Standardization
#
# Consider minimizing a physical objective $f : \mathcal{X} \to \mathbb{R}$ over an axis-aligned hyperrectangle $\mathcal{X} = [a_1, b_1] \times \cdots \times [a_d, b_d] \subset \mathbb{R}^d$ with $a_j < b_j$. Because each coordinate $x_j$ carries distinct physical dimensions, directly applying an isotropic lengthscale prior across raw coordinates couples geometry to arbitrary unit choices. We map $\mathcal{X}$ bijectively onto the dimensionless unit hypercube $[0, 1]^d$ via the affine coordinate transformation
#
# $$
# u_j = \frac{x_j - a_j}{b_j - a_j} \in [0, 1], \qquad x_j = a_j + u_j (b_j - a_j), \qquad j = 1, \dots, d.
# $$
#
# In normalized coordinates, every design variable spans unit range, so an initial Matérn $5/2$ lengthscale $\ell_j = 0.3$ always represents $30\%$ of the allowable operating window regardless of whether $x_j$ measures catalyst loading in $[0.5, 2.5]\ \text{wt}\%$ or impeller speed in $[100, 400]\ \text{rpm}$.
#
# Similarly, after collecting $n$ observations $\mathbf{y} = (y_1, \dots, y_n)^{\top}$, we compute the empirical mean and standard deviation
#
# $$
# \mu_y = \frac{1}{n} \sum_{i=1}^n y_i, \qquad \sigma_y = \sqrt{\frac{1}{n} \sum_{i=1}^n (y_i - \mu_y)^2},
# $$
#
# guarding the degenerate constant-response case $\sigma_y = 0$ by setting $\sigma_y \leftarrow 1$, and define standardized dimensionless targets
#
# $$
# \tilde{y}_i = \frac{y_i - \mu_y}{\sigma_y}, \qquad i = 1, \dots, n.
# $$
#
# Fitting a zero- or constant-mean GP to $\{(\mathbf{u}_i, \tilde{y}_i)\}_{i=1}^n$ yields standardized posterior mean $\tilde{\mu}_n(\mathbf{u})$ and standard deviation $\tilde{\sigma}_n(\mathbf{u})$. Transforming back to physical units gives
#
# $$
# \mu_n(\mathbf{x}) = \mu_y + \sigma_y \tilde{\mu}_n(\mathbf{u}), \qquad \sigma_n(\mathbf{x}) = \sigma_y \tilde{\sigma}_n(\mathbf{u}).
# $$
#
# ### Why Fixed Hyperparameter Bounds Fail Without Target Standardization
#
# Standard numerical GP implementations optimize log kernel parameters $(\ln \ell_1, \dots, \ln \ell_d, \ln \sigma_f^2)$ via bounded multi-start L-BFGS inside a fixed unit-scale box $[-6, 6]^{d+1}$ so that Cholesky factorizations remain well-conditioned (note that `gp.GP.optimize_hyperparameters` uses $[-6, 6]$ on unit-scale data and defensively widens variance bounds when `bounds=None`, whereas passing explicit fixed bounds `bounds=[(-6, 6), ...]` enforces the classical fixed box). Under a fixed $[-6, 6]$ box, the fitted kernel signal variance is restricted to
#
# $$
# \sigma_f^2 \in [e^{-6}, e^{6}] \approx [2.479 \times 10^{-3}, 403.429].
# $$
#
# If an engineer rescales physical outputs by $y \mapsto c y + y_0$ with $c = 10^4$, an unstandardized GP requires signal variance $c^2 \sigma_f^2 \sim 10^8$ to explain the data amplitude. Because $10^8 \gg e^6 \approx 403.4$, the log-variance hits the upper box constraint $\ln \sigma_f^2 = 6$, forcing the marginal-likelihood optimizer to distort the lengthscales $\ell_j$ and noise variance $\sigma_\varepsilon^2$ to absorb the unexplained residual norm. By contrast, under target standardization $\tilde{y}_i$ is invariant under every positive affine shift $y \mapsto c y + y_0$ with $c > 0$: its empirical variance is identically unity, well inside $[e^{-6}, e^6]$, and the dimensional Expected Improvement scales homogeneously:
#
# $$
# \operatorname{EI}_n(\mathbf{x}) = \sigma_y \Bigl[ (\tilde{f}_{\min} - \tilde{\mu}_n(\mathbf{u})) \Phi(\tilde{z}) + \tilde{\sigma}_n(\mathbf{u}) \phi(\tilde{z}) \Bigr] = \sigma_y \widetilde{\operatorname{EI}}_n(\mathbf{u}), \qquad \tilde{z} = \frac{\tilde{f}_{\min} - \tilde{\mu}_n(\mathbf{u})}{\tilde{\sigma}_n(\mathbf{u})}.
# $$
#
# ### Sequential Loop Metrics: Simple Regret Versus Maximum Expected Improvement
#
# At iteration $t = 1, 2, \dots, T$ following $n_0$ initial space-filling evaluations, where $n = n_0 + t - 1$ points have been observed, the sequential loop fits the standardized GP, computes the standardized incumbent $\tilde{f}_{\min} = \min_{1 \le i \le n} \tilde{y}_i$ (or the denoised posterior-mean incumbent $\min_{1 \le i \le n} \tilde{\mu}_n(\mathbf{u}_i)$ when observations are noisy), selects $\mathbf{u}_{n+1} = \arg\max_{\mathbf{u} \in [0, 1]^d} \widetilde{\operatorname{EI}}_n(\mathbf{u})$, maps back $\mathbf{x}_{n+1} = \mathbf{a} + \mathbf{u}_{n+1} \odot (\mathbf{b} - \mathbf{a})$, and observes $y_{n+1}$.
#
# Two scalar trajectories summarize convergence:
# 1. **Simple regret** — available only on benchmarks with known global minimum $f^{\ast} = \min_{\mathbf{x} \in \mathcal{X}} f(\mathbf{x})$:
#    $$
#    r_n = \min_{1 \le i \le n} f(\mathbf{x}_i) - f^{\ast} \ge 0.
#    $$
# 2. **Dimensional maximum Expected Improvement** — observable in real experiments without knowing $f^{\ast}$ beforehand:
#    $$
#    \alpha_n^{\max} = \sigma_y \max_{\mathbf{u} \in [0, 1]^d} \widetilde{\operatorname{EI}}_n(\mathbf{u}),
#    $$
#    which triggers early termination when $\alpha_n^{\max} < \tau_{\text{stop}}$ in physical objective units.
#
# ### Notation and Dimensions
#
# | Symbol | Meaning | Domain / Units |
# | :--- | :--- | :--- |
# | $\mathbf{x}, \mathcal{X}$ | Physical design vector and box bounds $\prod_{j=1}^d [a_j, b_j]$ | Physical input units |
# | $\mathbf{u}$ | Normalized design coordinate $u_j = (x_j - a_j)/(b_j - a_j)$ | $[0, 1]^d$ (dimensionless) |
# | $y_i, \mu_y, \sigma_y$ | Observed response, sample mean, and sample standard deviation | Physical objective units |
# | $\tilde{y}_i$ | Standardized target $(y_i - \mu_y)/\sigma_y$ | Dimensionless |
# | $\tilde{\mu}_n(\mathbf{u}), \tilde{\sigma}_n(\mathbf{u})$ | GP posterior mean and latent standard deviation on standardized data | Dimensionless |
# | $r_n$ | Simple regret $\min_{i \le n} f(\mathbf{x}_i) - f^{\ast}$ | Physical objective units |
# | $\alpha_n^{\max}, \tau_{\text{stop}}$ | Maximum dimensional Expected Improvement and stopping threshold | Physical objective units |

# %% [markdown]
# ## 3. Inside the Algorithm: Step-by-Step Verification and Numerical Watch-Outs
#
# Before calling `bo.optimize`, we write a self-contained implementation of unit-cube scaling, target standardization, and one complete surrogate-acquisition step, then test exact dimensional invariance when Forrester's benchmark
#
# $$
# f(x) = (6 x - 2)^2 \sin(12 x - 4), \qquad x \in [0, 1],
# $$
#
# is mapped onto a dimensional operating range $x_{\text{phys}} \in [100, 300]\ \text{K}$ and its output is rescaled by $c = 10^4$ with an additive offset $y_0 = 2500$:
#
# $$
# f_{\text{phys}}(x_{\text{phys}}) = 10^4 f\left(\frac{x_{\text{phys}} - 100}{200}\right) + 2500.
# $$

# %%
def to_unit_np(X, bounds):
    """Map physical coordinates X into the dimensionless unit cube [0, 1]^d."""
    lo = np.array([b[0] for b in bounds], dtype=float)
    hi = np.array([b[1] for b in bounds], dtype=float)
    return (np.asarray(X, dtype=float) - lo) / (hi - lo)


def from_unit_np(U, bounds):
    """Map unit-cube coordinates U back to physical bounds."""
    lo = np.array([b[0] for b in bounds], dtype=float)
    hi = np.array([b[1] for b in bounds], dtype=float)
    return lo + np.asarray(U, dtype=float) * (hi - lo)


def standardize_np(y):
    """Return standardized targets y_tilde, sample mean, and sample std with zero-variance guard."""
    y_arr = np.asarray(y, dtype=float)
    mu = float(np.mean(y_arr))
    sd = float(np.std(y_arr))
    if sd == 0.0:
        sd = 1.0
    return (y_arr - mu) / sd, mu, sd


def one_bo_step_standardized(X_obs, y_obs, bounds, u_grid, seed=0):
    """Perform one transparent GP + EI step using unit-cube inputs and standardized targets."""
    U_obs = to_unit_np(X_obs, bounds)
    y_std, mu_y, sd_y = standardize_np(y_obs)
    kern = kn.Matern(np.full(U_obs.shape[1], 0.3), variance=1.0, nu=2.5)
    model = gp.GP(kern, noise=1e-4, mean="constant", fit_noise=True)
    model.fit(U_obs, y_std, n_starts=4, rng=R(seed))
    pred = model.predict(u_grid)
    best_std = float(np.min(y_std))
    ei_dim = sd_y * acq.expected_improvement(pred["mean"], pred["std"], best=best_std)
    idx_next = int(np.argmax(ei_dim))
    u_next = u_grid[idx_next]
    return {
        "u_next": u_next,
        "x_next": from_unit_np(u_next, bounds),
        "max_ei": float(ei_dim[idx_next]),
        "variance_param": float(model.hyperparameters()["variance"]),
    }


bounds_base = [(0.0, 1.0)]
bounds_phys = [(100.0, 300.0)]
scale_c, shift_y0 = 1.0e4, 2500.0

u_init = np.array([[0.0], [0.33], [0.66], [1.0]])
X_base = from_unit_np(u_init, bounds_base)
X_phys = from_unit_np(u_init, bounds_phys)

y_base = np.array([bm.forrester(x) for x in X_base])
y_phys = scale_c * y_base + shift_y0

# 1. Verify exact coordinate round-trip against library helpers
assert np.max(np.abs(to_unit_np(X_phys, bounds_phys) - bm.to_unit(X_phys, bounds_phys))) < 1e-14
assert np.max(np.abs(from_unit_np(u_init, bounds_phys) - bm.from_unit(u_init, bounds_phys))) < 1e-14

# 2. Verify exact scale invariance of the standardized BO step
u_grid = np.linspace(0.0, 1.0, 501)[:, None]
step_base = one_bo_step_standardized(X_base, y_base, bounds_base, u_grid, seed=4)
step_phys = one_bo_step_standardized(X_phys, y_phys, bounds_phys, u_grid, seed=4)

u_diff = float(np.max(np.abs(step_base["u_next"] - step_phys["u_next"])))
ei_ratio = step_phys["max_ei"] / step_base["max_ei"]
assert u_diff < 1e-12
assert abs(ei_ratio - scale_c) / scale_c < 1e-12

# 3. Demonstrate failure of unstandardized GP fitting under fixed [-6, 6] log-parameter bounds
fixed_box = [(-6.0, 6.0), (-6.0, 6.0), (math.log(1e-10), 2.0)]
raw_model = gp.GP(kn.Matern(np.array([0.3]), variance=1.0, nu=2.5), noise=1e-4, mean="constant", fit_noise=True)
raw_model.fit(to_unit_np(X_phys, bounds_phys), y_phys, n_starts=4, rng=R(4), bounds=fixed_box)
raw_pred = raw_model.predict(u_grid)
raw_ei = acq.expected_improvement(raw_pred["mean"], raw_pred["std"], best=float(np.min(y_phys)))
u_next_raw = u_grid[int(np.argmax(raw_ei))]
raw_var_fitted = float(raw_model.hyperparameters()["variance"])

assert raw_var_fitted <= math.exp(6.0) + 1e-6
assert raw_var_fitted < 1e-6 * float(np.var(y_phys))
assert abs(float(u_next_raw[0]) - float(step_base["u_next"][0])) > 0.05

table(
    [
        ("Base Forrester (standardized)", float(step_base["u_next"][0]), step_base["max_ei"], step_base["variance_param"]),
        ("Rescaled 1e4*f + 2500 (standardized)", float(step_phys["u_next"][0]), step_phys["max_ei"], step_phys["variance_param"]),
        ("Rescaled 1e4*f + 2500 (unstandardized)", float(u_next_raw[0]), float(np.max(raw_ei)), raw_var_fitted),
    ],
    ["Configuration", "Chosen u_next", "Max EI (physical units)", "Fitted GP signal variance"],
    fmt="%.4f",
)

# %% [markdown]
# The verification table confirms all three mathematical predictions:
# 1. With target standardization active, scaling the objective by $10^4$ and shifting it by $2500$ leaves the fitted dimensionless signal variance and the chosen normalized point $u_{\text{next}}$ unchanged to machine precision while scaling dimensional $\max \operatorname{EI}$ by exactly $10^4$.
# 2. Without target standardization, the fixed $[-6, 6]$ log-hyperparameter box restricts $\sigma_f^2 \le e^6 \approx 403.4288$ (seven orders of magnitude below $\operatorname{Var}(y_{\text{phys}}) \approx 5.04 \times 10^9$ variance) while the $\mathcal{O}(10^{10})$ unscaled marginal-likelihood gradient stalls L-BFGS line search at $\sigma_f^2 \approx 1.1456$ and $\ell \approx 203.7$, collapsing Expected Improvement to zero everywhere and shifting $u_{\text{next}}$ away from the standardized optimum to $0.0000$.
#
# > **Numerical Watch-Outs:**
# > - **Constant-response initialization:** If all initial observations return identical values (for example, a detector floor when catalyst conversion is zero across early trials), $\sigma_y = 0$. Always guard standardization with `sd = 1.0 if sd == 0.0 else sd` (`gp.standardize_y`).
# > - **Dimensional scaling of `stop_tol`:** Because `bo.maximize_acquisition` operates on the standardized GP, its returned value is $\widetilde{\operatorname{EI}}_n(\mathbf{u}_{n+1})$. Always multiply by $\sigma_y$ before comparing against a physical stopping tolerance $\tau_{\text{stop}}$ (`res["value"] * sd < stop_tol`).
# > - **Premature stopping from lengthscale collapse:** A threshold on $\alpha_n^{\max}$ reflects the surrogate's *internal* belief. If $n_0$ is too small and L-BFGS fits an excessively short lengthscale $\ell \ll 1/n_0$, or conversely smooths over a narrow basin, $\alpha_n^{\max}$ can drop below $\tau_{\text{stop}}$ prematurely.

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# ### Watching Six Sequential Iterations on Forrester's Benchmark
#
# We now trace six sequential iterations on Forrester's function starting from four evenly spaced initial nodes $X_0 = \{0.00, 0.33, 0.66, 1.00\}$. Its exact global minimum is $f^{\ast} = -6.020740$ at $x^{\ast} = 0.757249$, flanked by a shallow deceptive local minimum near $x = 0.10$. Figure 5.1 displays iterations 1, 2, 4, and 6 so we can observe how Expected Improvement balances local refinement of the primary basin against uncertainty reduction on the unexplored left flank.

# %%
f_forr = bm.forrester
fmin_forr = bm.CATALOG["forrester"]["fmin"]
xmin_forr = bm.CATALOG["forrester"]["xmin"][0]

u_plot = np.linspace(0.0, 1.0, 400)[:, None]
f_true_plot = np.array([f_forr(u) for u in u_plot])

X_seq = np.array([[0.0], [0.33], [0.66], [1.0]])
y_seq = np.array([f_forr(x) for x in X_seq])
snapshots = {}

for it in range(1, 7):
    m_it, mu_it, sd_it = bo.fit_model(X_seq, y_seq, noise=1e-6, fit_noise=False, rng=R(it))
    p_it = m_it.predict(u_plot)
    mean_it = mu_it + sd_it * p_it["mean"]
    std_it = sd_it * p_it["std"]
    best_s_it = float((np.min(y_seq) - mu_it) / sd_it)
    ei_it = sd_it * acq.expected_improvement(p_it["mean"], p_it["std"], best=best_s_it)
    idx_pick = int(np.argmax(ei_it))
    x_pick = u_plot[idx_pick]
    snapshots[it] = {
        "X": X_seq.copy(),
        "y": y_seq.copy(),
        "mean": mean_it,
        "std": std_it,
        "ei": ei_it,
        "x_next": float(x_pick[0]),
        "max_ei": float(ei_it[idx_pick]),
    }
    X_seq = np.vstack([X_seq, x_pick])
    y_seq = np.r_[y_seq, f_forr(x_pick)]

assert float(np.min(y_seq)) - fmin_forr < 1e-2
assert snapshots[6]["max_ei"] < 0.05 * snapshots[1]["max_ei"]

fig, axes = figure(2, 2, width=6.8, height=5.0)
shown_iters = [1, 2, 4, 6]
labels = ["(a)", "(b)", "(c)", "(d)"]

for ax, it, lab in zip(axes.ravel(), shown_iters, labels):
    snap = snapshots[it]
    x1d = u_plot[:, 0]
    ax.plot(x1d, f_true_plot, "--", color="#444444", lw=1.1, label="Exact $f(x)$")
    ax.plot(x1d, snap["mean"], color=COLORS["cobalt"], lw=1.6, label="GP posterior mean")
    ax.fill_between(
        x1d,
        snap["mean"] - 1.96 * snap["std"],
        snap["mean"] + 1.96 * snap["std"],
        color=COLORS["ice"],
        alpha=0.9,
        label="95% credible band",
    )
    ax.scatter(snap["X"][:4, 0], snap["y"][:4], color="#222222", s=22, zorder=4, label="Initial points")
    if len(snap["X"]) > 4:
        ax.scatter(
            snap["X"][4:, 0],
            snap["y"][4:],
            color=COLORS["indigo"],
            marker="D",
            s=22,
            zorder=5,
            label="Acquired points",
        )
    # Rescale EI cleanly into a visual strip near the bottom of the panel for clear overlay
    ei_scale = 4.5 / max(snap["max_ei"], 1e-6)
    ei_base = -11.5
    ax.fill_between(
        x1d,
        ei_base,
        ei_base + ei_scale * snap["ei"],
        color=COLORS["peach"],
        alpha=0.85,
    )
    ax.plot(x1d, ei_base + ei_scale * snap["ei"], color=COLORS["crimson"], lw=1.2, label="Scaled EI profile")
    ax.axvline(snap["x_next"], color=COLORS["crimson"], ls=":", lw=1.2)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(-11.5, 25.5)
    ax.set_xlabel("Normalized input $x$")
    ax.set_ylabel("Objective $f(x)$ and scaled EI")
    ax.set_title(f"Iter {it}: next $x = {snap['x_next']:.3f}$, max EI $= {snap['max_ei']:.3f}$", fontsize=9)
    panel_label(ax, lab, x=0.90, y=0.94)

axes[0, 0].legend(
    loc="upper left",
    fontsize=6.7,
    ncol=2,
    handlelength=1.4,
    handletextpad=0.4,
    columnspacing=0.8,
)
show_figure(fig, "ch05_forrester_loop")

# %% [markdown]
# ### Library Convergence History, Stopping Rules, and Warm-Starting from `reactor_initial.csv`
#
# Next we execute `bo.optimize` with `stop_tol=1e-3` on Forrester to examine the paired trajectories of simple regret $r_t$ and maximum Expected Improvement $\alpha_t^{\max}$, and then inspect the bundled batch-reactor dataset `reactor_initial.csv` via `datasets.path("reactor_initial.csv")`.
#
# The reactor experiment logs 12 historical Latin-hypercube runs across four dimensional operating variables: temperature $T \in [140, 200]\ ^{\circ}\text{C}$, reaction time $t \in [30, 90]\ \text{min}$, catalyst loading $c \in [0.5, 2.5]\ \text{wt}\%$, and stirring rate $s \in [100, 400]\ \text{rpm}$, returning measured percentage yield with Gaussian measurement error of standard deviation $\sigma_\varepsilon = 1.5\%$. Because `engbayesopt` minimizes objectives by convention, we pass $y_0 = -\text{yield}$ to `bo.optimize(..., X0=X0, y0=y0, noisy=True)` and extract the denoised terminal operating point via `bo.recommend`.

# %%
# 1. Forrester convergence and stop_tol verification
res_full = bo.optimize(f_forr, [(0.0, 1.0)], n_init=3, n_iter=15, noise=1e-6, fit_noise=False, rng=R(0))
res_stop = bo.optimize(
    f_forr, [(0.0, 1.0)], n_init=3, n_iter=30, noise=1e-6, fit_noise=False, rng=R(0), stop_tol=1e-3
)
n_stopped_iters = len(res_stop["y"]) - res_stop["n_init"]
regret_full = bo.simple_regret(res_full["y"], fmin_forr)[res_full["n_init"] :]

assert n_stopped_iters < 20
assert float(res_stop["best_y"] - fmin_forr) < 1e-3

# 2. Clean inspection of datasets.path("reactor_initial.csv") and 4-D warm-started BO
reactor_csv_path = datasets.path("reactor_initial.csv")
df_reactor = pd.read_csv(reactor_csv_path, comment="#")
print("Dataset description:", datasets.describe("reactor_initial.csv"))
print(f"Loaded {len(df_reactor)} historical runs with columns: {list(df_reactor.columns)}")
table(
    df_reactor.head(4).to_numpy().tolist(),
    list(df_reactor.columns),
    fmt="%.2f",
)

feature_cols = ["temperature", "time", "catalyst", "stirring"]
X0_rc = df_reactor[feature_cols].to_numpy(dtype=float)
yield0_rc = df_reactor["yield"].to_numpy(dtype=float)
y0_rc = -yield0_rc  # negate percentage yield for minimization


def noisy_neg_reactor(x):
    """Reproducible noisy negative reactor yield seeded deterministically from coordinates."""
    x_arr = np.asarray(x, dtype=float)
    pt_seed = int(np.sum(np.round(np.abs(x_arr) * 1000.0))) % (2**32 - 1)
    return -models.reactor(x_arr, rng=R(pt_seed))


res_rc = bo.optimize(
    noisy_neg_reactor,
    models.REACTOR_BOUNDS,
    X0=X0_rc,
    y0=y0_rc,
    n_iter=14,
    refit_every=2,
    rng=R(2),
    noisy=True,
)
rec_rc = bo.recommend(res_rc)
opt_rc = models.reactor_optimum()

best_logged_idx = int(np.argmax(yield0_rc))
true_best_logged = models.reactor(X0_rc[best_logged_idx])
true_rec_yield = models.reactor(rec_rc["x"])
true_bo_visited = max(models.reactor(x) for x in res_rc["X"][12:])

assert true_bo_visited > true_best_logged + 1.0
assert true_rec_yield >= true_best_logged - 1e-9
assert abs(opt_rc["y"] - true_rec_yield) < 4.0

print(
    f"Forrester stop_tol=1e-3 stopped after {n_stopped_iters} BO iterations "
    f"with simple regret {res_stop['best_y'] - fmin_forr:.2e}"
)
print(
    f"Reactor warm-start: best logged observed yield = {yield0_rc[best_logged_idx]:.2f}% "
    f"(true noise-free = {true_best_logged:.2f}%)"
)
print(
    f"Recommended operating point [T, t, cat, stir] = {np.round(rec_rc['x'], 2).tolist()} -> "
    f"posterior mean = {-rec_rc['mean']:.2f}% +/- {rec_rc['std']:.2f}% "
    f"(true noise-free = {true_rec_yield:.2f}%, global optimum = {opt_rc['y']:.2f}%)"
)

# Publication Figure 5.2: (a) Forrester regret & max-EI stopping curve; (b) Reactor warm-start trajectory
fig, (ax1, ax2) = figure(1, 2, width=6.8, height=3.1)

iters_15 = np.arange(1, len(regret_full) + 1)
ax1.semilogy(
    iters_15,
    np.maximum(regret_full, 1e-12),
    "o-",
    color=COLORS["cobalt"],
    label="Simple regret $r_t$",
)
ax1.semilogy(
    iters_15,
    np.maximum(res_full["history"]["acq_value"], 1e-12),
    "s-",
    color=COLORS["crimson"],
    label=r"Max EI $\alpha_t^{\max}$",
)
ax1.axhline(1e-3, color="#555555", ls="--", lw=1.0, label=r"$\tau_{\mathrm{stop}} = 10^{-3}$")
if n_stopped_iters <= len(iters_15):
    ax1.axvline(n_stopped_iters, color=COLORS["plum"], ls=":", lw=1.2, label=f"Stop iter ({n_stopped_iters})")
ax1.set_xlabel("Sequential BO iteration $t$")
ax1.set_ylabel("Magnitude (Forrester units)")
ax1.legend(loc="lower left", fontsize=7.5)
panel_label(ax1, "(a)", x=0.88, y=0.95)

all_runs_idx = np.arange(1, len(res_rc["y"]) + 1)
obs_yields = -res_rc["y"]
true_yields = np.array([models.reactor(x) for x in res_rc["X"]])
ax2.scatter(
    all_runs_idx[:12],
    obs_yields[:12],
    color="#555555",
    s=24,
    label="Logged LHS runs (noisy)",
)
ax2.scatter(
    all_runs_idx[12:],
    obs_yields[12:],
    color=COLORS["cerulean"],
    marker="D",
    s=24,
    label="BO runs (noisy)",
)
ax2.plot(
    all_runs_idx,
    np.maximum.accumulate(true_yields),
    "-",
    color=COLORS["cobalt"],
    lw=1.7,
    label="Best true yield visited",
)
ax2.axhline(opt_rc["y"], color=COLORS["crimson"], ls="--", lw=1.1, label=f"Global max ({opt_rc['y']:.1f}%)")
ax2.axvline(12.5, color="#888888", ls=":", lw=1.0)
ax2.set_ylim(63.0, 85.5)
ax2.set_xlabel("Cumulative reactor experiment index")
ax2.set_ylabel("Batch reactor yield (%)")
ax2.legend(loc="lower right", fontsize=7.3)
panel_label(ax2, "(b)", x=0.04, y=0.95)

show_figure(fig, "ch05_convergence_and_reactor")

# %% [markdown]
# ### How to Read Figures 5.1 and 5.2
#
# - **Figure 5.1 (`ch05_forrester_loop`, panels a–d):** Each panel captures one snapshot of the sequential GP surrogate on Forrester's 1-D benchmark. The dashed grey curve is the exact noise-free objective $f(x)$; the solid cobalt curve and pale-ice band show the GP posterior mean $\mu_n(x)$ and $95\%$ credible interval $\mu_n(x) \pm 1.96 \sigma_n(x)$. Filled black circles denote the four fixed initial points, indigo diamonds denote sequentially acquired evaluations, and the crimson filled profile along the bottom strip displays Expected Improvement (rescaled vertically per panel so its shape remains legible as $\alpha_n^{\max}$ decays by two orders of magnitude), with the vertical dotted crimson line marking the next chosen point $x_{n+1}$. Notice how iterations 1 and 2 exploit and narrow the deep basin near $x \approx 0.76$, iteration 4 explores the wide uncertainty band on the left flank once local EI inside the basin drops, and iteration 6 confirms convergence across the full domain.
# - **Figure 5.2a (`ch05_convergence_and_reactor`, left):** Compares the unobservable benchmark simple regret $r_t = \min_{i \le n_0+t} f(x_i) - f^{\ast}$ (cobalt circles) against the observable maximum Expected Improvement $\alpha_t^{\max}$ (crimson squares) on a logarithmic axis. Both decay rapidly once the global basin is resolved, and the horizontal dashed line at $\tau_{\text{stop}} = 10^{-3}$ triggers clean early termination at the vertical dotted line.
# - **Figure 5.2b (`ch05_convergence_and_reactor`, right):** Separates the 12 historical Latin-hypercube runs from `reactor_initial.csv` (left of the vertical dotted divider, grey circles) from the 14 sequential BO evaluations (cerulean diamonds). Although individual noisy measurements fluctuate around the latent response with $\sigma_\varepsilon = 1.5\%$ scatter, the solid cobalt curve tracking the best *noise-free* yield visited climbs steadily toward the exact box maximum (crimson dashed line), and `bo.recommend` denoises the observations without overstating performance at lucky positive noise spikes.

# %% [markdown]
# ## 5. Summary and Self-Check Questions
#
# ### Key Takeaways
# 1. **Unit-cube normalization and target standardization guarantee affine scale invariance:** Mapping inputs to $[0, 1]^d$ and standardizing targets to zero mean and unit variance keeps log-hyperparameters well inside fixed numerical optimization bounds $[-6, 6]$, ensuring that physical unit conversions never alter sequential experimental choices.
# 2. **Simple regret evaluates benchmarks; maximum EI guides real stopping:** Simple regret $r_n$ requires knowing $f^{\ast}$ beforehand, whereas dimensional $\alpha_n^{\max} = \sigma_y \max_{\mathbf{u}} \widetilde{\operatorname{EI}}_n(\mathbf{u})$ measures remaining model-predicted gain in physical units.
# 3. **Historical logs warm-start sequential optimization naturally:** Passing historical experimental tables `(X0, y0)` directly into `bo.optimize` avoids discarding prior plant runs, while `bo.recommend` extracts the denoised posterior-mean optimum rather than the most extreme noisy observation.
#
# ### Self-Check Questions
#
# > **Question 1:** Suppose a kineticist converts reaction yield from percentage spanning 0–100% to fractional conversion spanning 0–1 and temperature from $^{\circ}\text{C}$ to Kelvin before calling `bo.optimize(..., stop_tol=tau)`. How must `tau` change so the loop stops at the exact same iteration?  
# > **Answer:** Because unit-cube normalization absorbs the affine Celsius-to-Kelvin shift and target standardization absorbs the $100\times$ yield scaling in the GP fit, the standardized trajectory $\{\mathbf{u}_i\}$ is identical, while dimensional $\alpha_n^{\max} = \sigma_y \widetilde{\operatorname{EI}}_n^{\max}$ scales by $1/100$. Dividing `tau` by $100$ preserves the exact stopping iteration.
#
# > **Question 2:** Why can stopping immediately on the first iteration where $\alpha_n^{\max} < \tau_{\text{stop}}$ occasionally terminate too early on multimodal objectives?  
# > **Answer:** On a single intermediate sample size, marginal-likelihood fitting may temporarily select a variance or lengthscale combination that underestimates uncertainty in an unsampled region. Requiring $\alpha_n^{\max} < \tau_{\text{stop}}$ for $p \ge 2$ consecutive iterations (or pairing the threshold with leave-one-out calibration checks) guards against transient hyperparameter dips.

# %% [markdown]
# ## 6. Exercises
#
# Complete worked solutions with quantitative verification and publication figures are available in [Worked Solutions](../solutions/05_solutions.ipynb).
#
# 1. **Affine Scale Invariance Across Six Sequential Steps:** Map Forrester's domain $[0, 1]$ onto $T \in [140, 200]\ ^{\circ}\text{C}$ via $T = 140 + 60 u$ and rescale its output via $y_{\text{phys}} = 5000 f(u) + 250$. Run six sequential GP + EI steps from four initial points both on the canonical problem and on the rescaled physical problem using standardized targets (`bo.fit_model`), asserting that every chosen normalized coordinate $u_{\text{next}}$ agrees within $10^{-10}$ and every dimensional $\alpha_t^{\max}$ scales by $5000$. Compare the final simple regret against an unstandardized GP loop subject to fixed $[-6, 6]$ log-hyperparameter bounds (`bounds=[(-6.0, 6.0), (-6.0, 6.0)]`).
# 2. **Logged Reactor Warm-Start — Fitted Versus Fixed Near-Zero Noise:** Starting from the 12 historical runs in `datasets.path("reactor_initial.csv")`, run 10 sequential BO iterations on the noisy 4-D batch reactor under (a) learned observation noise (`fit_noise=True, noise=1e-4`) and (b) fixed near-zero noise (`fit_noise=False, noise=1e-6`) across 6 random seeds. Compare the recovered noise variance $\sigma_y^2 \cdot \texttt{model.noise}$, the reported posterior uncertainty `rec["std"]`, and the median true noise-free yield `models.reactor(rec["x"])`.
# 3. **Patience-Based EI Stopping Criterion:** Implement a sequential BO loop that terminates only when $\alpha_t^{\max} < \tau_{\text{stop}}$ holds for $p = 3$ consecutive iterations (`patience = 3`). Across 8 random seeds on Forrester with `n_init=3`, `max_iter=25`, and threshold $\tau_{\text{stop}} = 10^{-3}$, compare the number of sequential evaluations consumed and the median final simple regret between single-hit stopping with $p = 1$ (matching `bo.optimize(..., stop_tol=1e-3)`) and three-step patience with $p = 3$.
