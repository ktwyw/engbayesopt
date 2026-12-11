# %% [markdown]
# # 11 · Unknown Constraints
#
# **Course:** *Bayesian Optimization from Scratch in Python* — Part IV: Engineering Extensions  
# **Prerequisites:** [Chapter 05 (The Loop in One Dimension)](05_the_loop_in_one_dimension.ipynb), Gaussian process regression, Karush–Kuhn–Tucker (KKT) optimality conditions  
# **Estimated Study Time:** 65 minutes
#
# ---
#
# ## 1. Learning Objectives and Engineering Context
#
# Engineering design spaces are rarely simple bounding boxes. In hydrothermal materials synthesis, combinations of high temperature and long residence time decompose the target crystal phase into unwanted byproducts; in compressor design, operating too close to the peak efficiency ridge triggers aerodynamic surge; in PDE-based shape optimisation, certain geometries fail mesh generation or violate maximum von Mises stress limits. Unlike algebraic box bounds $l_k \le x_k \le u_k$, these admissibility limits are *unknown black-box constraints* $c_j(\mathbf{x}) \le 0$ that can only be measured by running the experiment or simulation itself.
#
# Every infeasible experiment incurs real laboratory or computational cost, yet avoiding the boundary completely is often suboptimal because high-performance designs frequently sit directly on an active physical limit (such as maximum allowable temperature or stress). Constrained Bayesian optimisation models each unknown constraint $c_j(\mathbf{x})$ with its own Gaussian process and balances objective improvement against the predictive probability of feasibility.
#
# ### Learning Objectives
# By the end of this chapter, you will be able to:
# - **Conceptual & Mathematical:** Formulate Expected Feasible Improvement (EFI), explain why standardized constraint GPs must be unstandardized before evaluating $P(c_j(\mathbf{x}) \le 0)$, justify switching to pure Probability of Feasibility $(\operatorname{PoF})$ when zero feasible observations exist, and distinguish interior constrained optima from boundary-active KKT optima.
# - **Algorithmic:** Implement unstandardized joint $\operatorname{PoF}$ and $\operatorname{EFI}$ from scratch in NumPy and verify them against `engbayesopt.constraints`.
# - **Verification & Engineering Application:** Contrast an interior-optimum constrained Branin benchmark $(x_1^2 + x_2^2 \le 50)$ against a tight boundary-active benchmark $(x_1^2 + x_2^2 \le 12)$, and warm-start a 20-step sequential synthesis campaign from the 15 logged runs in `materials_initial.csv` while separating noisy winner's-curse observations from denoised posterior-mean recommendations.

# %% [markdown]
# ## 2. Physical Principles and Mathematical Formulation
#
# ### 2.1 Black-Box Inequality Constraints and KKT Geometry
# Consider minimizing an unknown objective $f(\mathbf{x})$ over a bounded box $\mathcal{X} \subset \mathbb{R}^d$ subject to $m$ black-box inequality constraints:
#
# $$\min_{\mathbf{x} \in \mathcal{X}} f(\mathbf{x}) \quad \text{subject to} \quad c_j(\mathbf{x}) \le 0, \qquad j = 1, \dots, m$$
#
# At a smooth constrained local minimum $\mathbf{x}^{\ast}$ satisfying constraint qualification, the Karush–Kuhn–Tucker (KKT) conditions require primal feasibility $c_j(\mathbf{x}^{\ast}) \le 0$, dual multipliers $\lambda_j^{\ast} \ge 0$, complementary slackness $\lambda_j^{\ast} c_j(\mathbf{x}^{\ast}) = 0$, and stationarity $\nabla f(\mathbf{x}^{\ast}) + \sum_{j=1}^m \lambda_j^{\ast} \nabla c_j(\mathbf{x}^{\ast}) = \mathbf{0}$ (plus box-bound terms). Two distinct geometric regimes arise:
# 1. **Strictly interior optimum (where $c_j(\mathbf{x}^{\ast}) < 0$ across all constraints):** Complementary slackness forces $\lambda_j^{\ast} = 0$ and $\nabla f(\mathbf{x}^{\ast}) = \mathbf{0}$. For example, the 2-D Branin surface has three unconstrained global minima $(f^{\ast} = 5/(4\pi) \approx 0.3979)$: $(-\pi, 12.275)$ at squared radius $r^2 = 160.55$, $(9.4248, 2.475)$ at $r^2 = 94.95$, and $(\pi, 2.275)$ at $r^2 = 15.05$. Imposing $c_A(\mathbf{x}) = x_1^2 + x_2^2 - 50 \le 0$ eliminates the first two minima while leaving $(\pi, 2.275)$ **strictly interior** $(c_A = -34.95 < 0)$.
# 2. **Boundary-active optimum (where $c_j(\mathbf{x}^{\ast}) = 0$ holds for at least one index):** Tightening the disk to $c_B(\mathbf{x}) = x_1^2 + x_2^2 - 12 \le 0$ excludes all three unconstrained minima $(15.05 > 12)$. The constrained optimum moves onto the active circle $x_1^2 + x_2^2 = 12$ with $\lambda^{\ast} > 0$ and $\nabla f(\mathbf{x}^{\ast}) = -2\lambda^{\ast}\mathbf{x}^{\ast}$, requiring the optimiser to probe right up to the zero-contour $c_B(\mathbf{x}) = 0$.
#
# ### 2.2 Expected Feasible Improvement and Unstandardization
# Given $n$ joint evaluations $\mathcal{D}_n = \{(\mathbf{x}_i, y_i, \mathbf{c}_i)\}_{i=1}^n$, we fit one GP to the objective $f$ and $m$ conditionally independent GPs to the continuous constraint margins $c_1, \dots, c_m$ (Gardner et al. 2014; Gelbart, Snoek & Adams 2014). Let $\mathcal{F}_n = \{i \in \{1,\dots,n\} : \max_{1 \le j \le m} c_{i,j} \le 0\}$ denote the index set of feasible observations. When $\mathcal{F}_n \neq \emptyset$, the incumbent is the best *feasible* observation $f_{\min}^{\text{feas}} = \min_{i \in \mathcal{F}_n} y_i$. Defining the feasible improvement utility $I_{\text{feas}}(\mathbf{x}) = \max(0, f_{\min}^{\text{feas}} - f(\mathbf{x})) \prod_{j=1}^m \mathbb{I}[c_j(\mathbf{x}) \le 0]$ and taking expectations under conditional independence of the posterior GPs yields Expected Feasible Improvement:
#
# $$\operatorname{EFI}(\mathbf{x}) = \operatorname{EI}\left(\mathbf{x}; f_{\min}^{\text{feas}}\right) \prod_{j=1}^m P\left(c_j(\mathbf{x}) \le 0 \mid \mathcal{D}_n\right) = \operatorname{EI}\left(\mathbf{x}; f_{\min}^{\text{feas}}\right) \prod_{j=1}^m \Phi\left(-\frac{\mu_{c_j}(\mathbf{x})}{\sigma_{c_j}(\mathbf{x})}\right)$$
#
# **Critical unstandardization identity:** Numerical GP solvers fit standardized targets $\tilde{c}_{i,j} = (c_{i,j} - \bar{c}_j)/s_{c_j}$ so kernel variance bounds remain scale-free. The standardized GP predicts $\tilde{\mu}_{c_j}(\mathbf{x})$ and $\tilde{\sigma}_{c_j}(\mathbf{x})$, whereas physical feasibility requires $c_j(\mathbf{x}) \le 0$, which is equivalent to $\tilde{c}_j(\mathbf{x}) \le -\bar{c}_j / s_{c_j}$ (rather than $\tilde{c}_j(\mathbf{x}) \le 0$ in standardized units). Converting back to physical units via $\mu_{c_j}(\mathbf{x}) = \bar{c}_j + s_{c_j}\tilde{\mu}_{c_j}(\mathbf{x})$ and $\sigma_{c_j}(\mathbf{x}) = s_{c_j}\tilde{\sigma}_{c_j}(\mathbf{x})$ (`con_scales` in `engbayesopt.constraints`) is mandatory:
#
# $$P(c_j(\mathbf{x}) \le 0 \mid \mathcal{D}_n) = \Phi\left(-\frac{\bar{c}_j + s_{c_j}\tilde{\mu}_{c_j}(\mathbf{x})}{s_{c_j}\tilde{\sigma}_{c_j}(\mathbf{x})}\right)$$
#
# ### 2.3 All-Infeasible Regime $(\mathcal{F}_n = \emptyset)$
# When an initial space-filling design contains zero feasible points $(\mathcal{F}_n = \emptyset)$, $f_{\min}^{\text{feas}}$ does not exist. Substituting an infeasible objective value $y_i$ as a pseudo-incumbent can trap the search inside a low-objective but deeply infeasible basin. Following Gelbart et al. (2014), `constraints.optimize_constrained` switches cleanly to maximizing the joint Probability of Feasibility
#
# $$\operatorname{PoF}(\mathbf{x}) = \prod_{j=1}^m \Phi\left(-\frac{\mu_{c_j}(\mathbf{x})}{\sigma_{c_j}(\mathbf{x})}\right)$$
#
# until the first feasible design is discovered, after which $\operatorname{EFI}$ automatically takes over. Because the constraint GP is trained on the continuous signed values $c_j(\mathbf{x}_i)$ rather than binary flags, its gradient points downhill from positive violations toward the zero level set $c_j(\mathbf{x}) = 0$.
#
# | Symbol | Meaning | Units / Domain |
# | :--- | :--- | :--- |
# | $c_j(\mathbf{x})$ | The $j\text{-th}$ black-box inequality constraint (feasible if and only if $c_j(\mathbf{x}) \le 0$ holds) | Physical constraint units |
# | $\mathcal{F}_n$ | Feasible observation index set $\{i : \max_j c_{i,j} \le 0\}$ | Subset of $\{1, \dots, n\}$ |
# | $f_{\min}^{\text{feas}}$ | Best observed objective value among feasible points $i \in \mathcal{F}_n$ | Objective units |
# | $\bar{c}_j, s_{c_j}$ | Empirical mean and standard deviation of constraint $j$ (`con_scales`) | Physical constraint units |
# | $\mu_{c_j}(\mathbf{x}), \sigma_{c_j}(\mathbf{x})$ | Unstandardized posterior mean and std of constraint $j$ | Physical constraint units |
# | $\operatorname{PoF}(\mathbf{x})$ | Joint probability of feasibility $\prod_{j=1}^m \Phi(-\mu_{c_j}(\mathbf{x})/\sigma_{c_j}(\mathbf{x}))$ | $[0, 1]$ |
# | $\operatorname{EFI}(\mathbf{x})$ | Expected Feasible Improvement $\operatorname{EI}(\mathbf{x}; f_{\min}^{\text{feas}})\operatorname{PoF}(\mathbf{x})$ | Objective units $(\ge 0)$ |

# %% [markdown]
# ## 3. Inside the Algorithm: Step-by-Step Verification and Numerical Watch-Outs
#
# We first build unstandardized $\operatorname{PoF}$ and $\operatorname{EFI}$ from scratch in NumPy and verify three mathematical properties:
# 1. Naive evaluation $\Phi(-\tilde{\mu}_c / \tilde{\sigma}_c)$ on standardized GP predictions produces severe feasibility probability errors whenever $\bar{c} \neq 0$, whereas unstandardizing with $(\bar{c}, s_c)$ matches `constraints.joint_probability_feasible` and `constraints.expected_feasible_improvement` to machine precision $(< 10^{-14})$.
# 2. When $\sigma_{c_j}(\mathbf{x}) \to 0$ at a noise-free observed point, $\operatorname{PoF}(\mathbf{x})$ converges cleanly to $1$ if $c_j(\mathbf{x}) \le 0$ and $0$ if $c_j(\mathbf{x}) > 0$ without `0 / 0` `NaN` propagation.
# 3. On an extreme small-disk constraint where all 6 initial LHS points are infeasible $(\mathcal{F}_6 = \emptyset)$, maximizing $\operatorname{PoF}$ locates the feasible region within a handful of evaluations.
#
# > **Numerical Watch-Outs:**
# > - **Forgetting `con_scales` after `bayesopt.fit_model`:** `fit_model(U, c_vals)` standardizes `c_vals` to zero mean and unit variance. If 90% of initial points are infeasible $(\bar{c} > 0)$, passing `con_scales=None` treats $\bar{c}$ as the feasibility threshold and falsely labels infeasible regions as $> 50\%$ feasible.
# > - **Zero-variance division at noiseless training points:** At $\sigma_{c_j}(\mathbf{x}) = 0$, compute $z = -\mu_{c_j}/\sigma_{c_j}$ inside `np.where(std > 0, -mean / std, np.where(mean <= 0, np.inf, -np.inf))` so $\Phi(+\infty) = 1$ and $\Phi(-\infty) = 0$.
# > - **Noisy constrained winner's curse:** When $f(\mathbf{x})$ is corrupted by measurement noise, the raw minimum feasible observation `best_y` overestimates performance; always inspect the posterior-mean denoised recommendation `recommend_x` / `recommend_mean`.

# %%
from engbayesopt import acquisition as acq, bayesopt as bo, benchmarks as bm, constraints as cn, datasets, models, special

branin = bm.CATALOG["branin"]
con_tight = lambda x: float(x[0] ** 2 + x[1] ** 2 - 12.0)

# Fit standardized objective and constraint GPs on 10 initial points (mostly infeasible: bar_c >> 0)
U_demo = bo.initial_design(10, 2, R(5))
X_demo = bm.from_unit(U_demo, branin["bounds"])
y_demo = np.array([branin["f"](x) for x in X_demo])
c_demo = np.array([con_tight(x) for x in X_demo])

obj_gp, y_bar, y_std = bo.fit_model(U_demo, y_demo, rng=R(5))
con_gp, c_bar, c_std = bo.fit_model(U_demo, c_demo, rng=R(6))
assert c_bar > 20.0  # mean constraint value is strongly positive (most of box has r^2 >> 12)


def pof_scratch(con_models, U_eval, con_scales):
    """Unstandardized joint Probability of Feasibility from scratch."""
    Ue = np.atleast_2d(np.asarray(U_eval, float))
    pof = np.ones(len(Ue))
    for m_c, (cm, cs) in zip(con_models, con_scales):
        q = m_c.predict(Ue)
        mu_phys = cm + cs * q["mean"]
        sd_phys = cs * q["std"]
        with np.errstate(divide="ignore", invalid="ignore"):
            z = np.where(sd_phys > 0.0, -mu_phys / sd_phys, np.where(mu_phys <= 0.0, np.inf, -np.inf))
        pof *= special.norm_cdf(z)
    return pof


def efi_scratch(obj_model, con_models, U_eval, best_s_feas, con_scales):
    """Expected Feasible Improvement from scratch."""
    p_obj = obj_model.predict(np.atleast_2d(U_eval))
    ei = acq.expected_improvement(p_obj["mean"], p_obj["std"], best_s_feas)
    return ei * pof_scratch(con_models, U_eval, con_scales)


U_test = R(8).random((60, 2))
pof_exact = pof_scratch([con_gp], U_test, [(c_bar, c_std)])
pof_lib = cn.joint_probability_feasible([con_gp], U_test, con_scales=[(c_bar, c_std)])
pof_naive_unscaled = cn.joint_probability_feasible([con_gp], U_test, con_scales=[(0.0, 1.0)])

# Verify machine-precision agreement with library and quantify huge error if con_scales is omitted
assert float(np.max(np.abs(pof_exact - pof_lib))) < 1e-14
assert float(np.max(np.abs(pof_exact - pof_naive_unscaled))) > 0.40

# Verify EFI match when a feasible point is appended
u_feas_pt = bm.to_unit(np.array([[2.0, 2.0]]), branin["bounds"])
best_s_demo = float((branin["f"]([2.0, 2.0]) - y_bar) / y_std)
efi_exact = efi_scratch(obj_gp, [con_gp], U_test, best_s_demo, [(c_bar, c_std)])
efi_lib = cn.expected_feasible_improvement(obj_gp, [con_gp], U_test, best_s_demo, con_scales=[(c_bar, c_std)])
assert float(np.max(np.abs(efi_exact - efi_lib))) < 1e-14

# Verify zero-std limit without NaNs
p_zero = cn.probability_feasible(np.array([-0.5, 0.0, 0.5]), np.array([0.0, 0.0, 0.0]))
assert np.array_equal(p_zero, np.array([1.0, 1.0, 0.0]))

# Verify all-infeasible initialization recovery via PoF mode on a tiny feasible disk (radius 2, ~5.6% of box area)
small_disk = lambda x: float((x[0] - 3.0) ** 2 + (x[1] - 2.5) ** 2 - 4.0)
res_recovery = cn.optimize_constrained(branin["f"], [small_disk], branin["bounds"], n_init=6, n_iter=14, rng=R(10))
init_feas_count = int(res_recovery["feasible"][:6].sum())
first_feas_iter = next(h["iteration"] for h in res_recovery["history"] if h["feasible"])
assert init_feas_count == 0 and first_feas_iter <= 6 and res_recovery["best_y"] < 0.60

print(
    f"Sample constraint mean c_bar={c_bar:.2f}: max |unstandardized PoF - naive unscaled PoF| = "
    f"{float(np.max(np.abs(pof_exact - pof_naive_unscaled))):.3f}"
)
print(
    f"Max |scratch EFI - library EFI| = {float(np.max(np.abs(efi_exact - efi_lib))):.2e} | "
    f"All-infeasible recovery: {init_feas_count}/6 initial feasible -> first feasible at iter {first_feas_iter}, "
    f"final best_y = {res_recovery['best_y']:.4f}"
)

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# ### 4.1 Interior vs. Boundary-Active Constrained Branin Optima
# We first contrast the two circular constraint regimes on 2-D Branin (with $n_{\text{init}} = 8$ and $n_{\text{iter}} = 22$, giving 30 evaluations total):
# - **Loose disk $x_1^2 + x_2^2 \le 50$:** excludes $(-\pi, 12.275)$ $(r^2 = 160.55)$ and $(9.4248, 2.475)$ $(r^2 = 94.95)$, while $(\pi, 2.275)$ $(r^2 = 15.05 < 50)$ remains strictly interior with $f^{\ast} = 0.3979$.
# - **Tight disk $x_1^2 + x_2^2 \le 12$:** excludes all three unconstrained minima $(15.05 > 12)$, pushing the exact constrained optimum onto the active boundary $x_1^2 + x_2^2 = 12$.

# %%
con_loose = lambda x: float(x[0] ** 2 + x[1] ** 2 - 50.0)

# Exact boundary minimum on x1^2 + x2^2 = 12 inside [-5, 10] x [0, 15]
theta_grid = np.linspace(0.0, math.pi, 10000)
x_circ12 = np.column_stack([math.sqrt(12.0) * np.cos(theta_grid), math.sqrt(12.0) * np.sin(theta_grid)])
in_box = (x_circ12[:, 0] >= -5.0) & (x_circ12[:, 0] <= 10.0) & (x_circ12[:, 1] >= 0.0)
f_circ12 = np.array([branin["f"](x) for x in x_circ12[in_box]])
idx_c12 = int(np.argmin(f_circ12))
x_opt_12 = x_circ12[in_box][idx_c12]
f_opt_12 = float(f_circ12[idx_c12])

res_50 = cn.optimize_constrained(branin["f"], [con_loose], branin["bounds"], n_init=8, n_iter=22, rng=R(3))
res_12 = cn.optimize_constrained(branin["f"], [con_tight], branin["bounds"], n_init=8, n_iter=22, rng=R(3))

r2_50 = float(np.sum(res_50["best_x"] ** 2))
r2_12 = float(np.sum(res_12["best_x"] ** 2))
assert r2_50 < 20.0 and abs(res_50["best_y"] - branin["fmin"]) < 0.02
assert 11.2 < r2_12 <= 12.0001 and abs(res_12["best_y"] - f_opt_12) < 0.05

gx1 = np.linspace(-5.0, 10.0, 140)
gx2 = np.linspace(0.0, 15.0, 140)
GX1, GX2 = np.meshgrid(gx1, gx2)
GZ = np.array([[branin["f"]([a, b_]) for a in gx1] for b_ in gx2])
R2_GRID = GX1**2 + GX2**2
uncon_minima = np.array([[-math.pi, 12.275], [math.pi, 2.275], [9.42478, 2.475]])

fig, axes = figure(1, 2, width=7.2, height=3.2)
for ax_i, (res_i, r2_lim, title_i, lbl_i, x_true) in zip(
    axes,
    [
        (res_50, 50.0, r"Interior Optimum ($x_1^2 + x_2^2 \leq 50$)", "(a)", np.array([math.pi, 2.275])),
        (res_12, 12.0, r"Boundary-Active Optimum ($x_1^2 + x_2^2 \leq 12$)", "(b)", x_opt_12),
    ],
):
    cf = ax_i.contourf(GX1, GX2, np.log10(GZ), levels=18, cmap=JOSEY_CMAP)
    ax_i.contourf(GX1, GX2, R2_GRID, levels=[r2_lim, 400.0], colors=["#dddddd"], alpha=0.55)
    ax_i.contour(GX1, GX2, R2_GRID - r2_lim, levels=[0.0], colors=[COLORS["carmine"]], linewidths=1.8)
    ax_i.scatter(uncon_minima[:, 0], uncon_minima[:, 1], marker="+", c="black", s=55, lw=1.2, zorder=4, label="Uncon. minima")
    feas_m = res_i["feasible"]
    ax_i.scatter(
        res_i["X"][feas_m, 0], res_i["X"][feas_m, 1],
        c=COLORS["cobalt"], edgecolor="white", s=28, lw=0.6, zorder=4, label="Feasible evals",
    )
    ax_i.scatter(
        res_i["X"][~feas_m, 0], res_i["X"][~feas_m, 1],
        marker="x", c=COLORS["carmine"], s=28, lw=1.1, zorder=4, label="Infeasible evals",
    )
    ax_i.scatter(
        res_i["best_x"][0], res_i["best_x"][1],
        marker="*", c="#ffcc00", edgecolor="black", s=130, lw=0.8, zorder=5, label="Best feasible",
    )
    cb = fig.colorbar(cf, ax=ax_i, pad=0.02)
    cb.set_label(r"$\log_{10} f(x_1, x_2)$")
    ax_i.set_xlabel(r"$x_1$")
    ax_i.set_ylabel(r"$x_2$")
    ax_i.set_title(title_i)
    ax_i.legend(loc="upper right", fontsize=7.3)
    panel_label(
        ax_i,
        lbl_i,
        x=0.14,
        y=0.95,
        bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "none", "alpha": 0.86},
    )

show_figure(fig, "ch11_branin_constraints")
print(
    f"Loose r^2<=50: best_y={res_50['best_y']:.4f} at {res_50['best_x'].round(3)} (r^2={r2_50:.2f}, strictly interior; f*={branin['fmin']:.4f})"
)
print(
    f"Tight r^2<=12: best_y={res_12['best_y']:.4f} at {res_12['best_x'].round(3)} (r^2={r2_12:.2f}, active boundary; exact f_circ*={f_opt_12:.4f} at {x_opt_12.round(3)})"
)

# %% [markdown]
# ### 4.2 Warm-Starting Materials Synthesis from `materials_initial.csv`
# We now load the 15 logged hydrothermal syntheses in `datasets.path("materials_initial.csv")` over four normalized process variables (precursor ratio $x_1$, temperature $x_2$, reaction time $x_3$, and solution pH $x_4$ values). Decomposition occurs whenever $c(\mathbf{x}) = x_2 + 0.8 x_3 - 1.15 > 0$. Rather than discarding the 15 historical experiments, we warm-start `constraints.optimize_constrained` directly via `X0`, `y0 = -yield`, and `C0` for $n_{\text{iter}} = 20$ sequential syntheses (35 syntheses total). Because `models.materials_yield` has experimental measurement noise (with noise scale $\sigma_{\varepsilon} = 0.02$, clipped to $[0, 1]$ unit yield), we compare the raw best feasible observation `-res_mat["best_y"]` against the denoised posterior-mean recommendation `-res_mat["recommend_mean"]` and the true noise-free yield at `res_mat["recommend_x"]`.

# %%
mi_df = pd.read_csv(datasets.path("materials_initial.csv"), comment="#")
X0_mat = mi_df[["x1", "x2", "x3", "x4"]].to_numpy()
y0_mat = -mi_df["yield"].to_numpy()
C0_mat = np.array([[models.materials_feasible(x)] for x in X0_mat])

# Verify exact consistency between the CSV binary feasible column and continuous purity margin C0 <= 0
assert len(mi_df) == 15
assert np.array_equal((C0_mat[:, 0] <= 0.0).astype(int), mi_df["feasible"].to_numpy())

init_feas_yield = float(mi_df.loc[mi_df["feasible"] == 1, "yield"].max())
seed_counter = [100]


def f_materials_neg(x):
    seed_counter[0] += 1
    return -models.materials_yield(x, R(seed_counter[0]))


res_mat = cn.optimize_constrained(
    f_materials_neg,
    [models.materials_feasible],
    models.MATERIALS_BOUNDS,
    n_iter=20,
    rng=R(7),
    X0=X0_mat,
    y0=y0_mat,
    C0=C0_mat,
)

assert len(res_mat["y"]) == 35  # 15 warm-started + 20 sequential EFI syntheses
raw_best_yield = -res_mat["best_y"]
denoised_rec_yield = -res_mat["recommend_mean"]
true_rec_yield = models.materials_yield(res_mat["recommend_x"])
new_infeas = int((~res_mat["feasible"][15:]).sum())

# Exact noise-free constrained maximum (at x1=0.65, x4=1.0, optimizing x2, x3 subject to x2 + 0.8*x3 <= 1.15)
x2_g, x3_g = np.meshgrid(np.linspace(0.0, 1.0, 201), np.linspace(0.0, 1.0, 201))
feas_g = (x2_g + 0.8 * x3_g - 1.15) <= 0.0
true_grid_vals = np.array(
    [models.materials_yield([0.65, a, b_, 1.0]) for a, b_ in zip(x2_g[feas_g], x3_g[feas_g])]
)
true_opt_yield = float(true_grid_vals.max())

assert true_rec_yield > init_feas_yield + 0.20
assert abs(denoised_rec_yield - true_rec_yield) < 0.04

# Track running best feasible noisy yield and true noise-free yield over all 35 syntheses
all_yields_noisy = -res_mat["y"]
all_feas = res_mat["feasible"]
running_best_true = []
best_true_so_far = 0.0
for idx_s in range(len(all_yields_noisy)):
    if all_feas[idx_s]:
        best_true_so_far = max(best_true_so_far, models.materials_yield(res_mat["X"][idx_s]))
    running_best_true.append(best_true_so_far)

fig, axes = figure(1, 2, width=7.1, height=3.0)

# Panel (a): Projection onto (x2 temperature, x3 time) showing phase-decomposition boundary x2 + 0.8 x3 = 1.15
t_line = np.linspace(0.0, 1.0, 100)
x3_bound = (1.15 - t_line) / 0.8
axes[0].fill_between(t_line, np.minimum(x3_bound, 1.0), 1.0, color="#e8dede", alpha=0.7, label="Decomposed (c > 0)")
axes[0].plot(t_line, x3_bound, color=COLORS["carmine"], lw=1.8, label=r"$x_2 + 0.8x_3 = 1.15$")
axes[0].scatter(
    X0_mat[mi_df["feasible"] == 1, 1], X0_mat[mi_df["feasible"] == 1, 2],
    c=COLORS["cerulean"], edgecolor="black", s=34, lw=0.6, label="Logged feas. (11)",
)
axes[0].scatter(
    X0_mat[mi_df["feasible"] == 0, 1], X0_mat[mi_df["feasible"] == 0, 2],
    marker="x", c="#555555", s=34, lw=1.1, label="Logged infeas. (4)",
)
X_new_mat = res_mat["X"][15:]
feas_new_mat = res_mat["feasible"][15:]
axes[0].scatter(
    X_new_mat[feas_new_mat, 1], X_new_mat[feas_new_mat, 2],
    c=COLORS["cobalt"], edgecolor="white", s=40, lw=0.6, zorder=4, label="EFI feas.",
)
if (~feas_new_mat).any():
    axes[0].scatter(
        X_new_mat[~feas_new_mat, 1], X_new_mat[~feas_new_mat, 2],
        marker="x", c=COLORS["carmine"], s=40, lw=1.3, zorder=4, label="EFI infeas.",
    )
axes[0].scatter(
    res_mat["recommend_x"][1], res_mat["recommend_x"][2],
    marker="*", c="#ffcc00", edgecolor="black", s=135, lw=0.8, zorder=5, label="Recommended",
)
axes[0].set_xlim(0.0, 1.0)
axes[0].set_ylim(0.0, 1.0)
axes[0].set_xlabel(r"Normalized temperature $x_2$")
axes[0].set_ylabel(r"Normalized reaction time $x_3$")
axes[0].set_title(r"Phase-Purity Boundary in $(x_2, x_3)$")
axes[0].legend(loc="lower left", fontsize=7.0)
panel_label(axes[0], "(a)")

# Panel (b): Synthesis campaign progression (runs 1..15 logged, runs 16..35 warm-started EFI)
runs_axis = np.arange(1, 36)
axes[1].scatter(
    runs_axis[all_feas], all_yields_noisy[all_feas],
    c=COLORS["cobalt"], s=26, alpha=0.85, label="Feasible observed yield",
)
axes[1].scatter(
    runs_axis[~all_feas], all_yields_noisy[~all_feas],
    marker="x", c=COLORS["carmine"], s=32, lw=1.2, label="Infeasible (decomposed)",
)
axes[1].plot(runs_axis, running_best_true, "-", color=COLORS["indigo"], lw=1.8, label="Best noise-free yield")
axes[1].axhline(true_opt_yield, color=COLORS["carmine"], ls=":", lw=1.3, label=f"True opt. ({true_opt_yield:.3f})")
axes[1].axvline(15.5, color="#666666", ls="--", lw=1.0)
axes[1].set_xlabel("Synthesis run (1–15 logged, 16–35 EFI)")
axes[1].set_ylabel("Phase-pure synthesis yield")
axes[1].set_title("Warm-Started Synthesis Trajectory")
axes[1].legend(loc="lower right", fontsize=7.3)
panel_label(axes[1], "(b)")

show_figure(fig, "ch11_materials_warmstart")
print(
    f"Initial 15 logged syntheses: 11 feasible, best yield = {init_feas_yield:.4f}"
)
print(
    f"After 20 warm-started EFI runs (35 total, {new_infeas} new infeasible): "
    f"raw best noisy yield = {raw_best_yield:.4f}, denoised posterior-mean = {denoised_rec_yield:.4f}, "
    f"true noise-free yield at recommend_x {res_mat['recommend_x'].round(3)} = {true_rec_yield:.4f} "
    f"(exact constrained max = {true_opt_yield:.4f})"
)

# %% [markdown]
# ### How to Read Figures 1 and 2
# - **Figure 1 (`ch11_branin_constraints`):** Both panels show exact $\log_{10} f(x_1, x_2)$ contours of the 2-D Branin surface with the infeasible region $(c(\mathbf{x}) > 0)$ shaded grey beyond the red zero-contour circle and the three unconstrained global minima marked by black + crosses. In Panel **(a)** $(x_1^2 + x_2^2 \le 50)$, two unconstrained minima lie in the shaded infeasible zone while $(\pi, 2.275)$ sits well inside the feasible disk; EFI locates the interior star without clustering along the circle. In Panel **(b)** $(x_1^2 + x_2^2 \le 12)$, all three black + crosses lie outside the feasible disk; EFI places informative probes right across the active circle boundary $x_1^2 + x_2^2 = 12$ and converges onto the KKT boundary star.
# - **Figure 2 (`ch11_materials_warmstart`):** Panel **(a)** projects all 35 4-D syntheses onto temperature $x_2$ and reaction time $x_3$ against the phase-decomposition line $x_2 + 0.8x_3 = 1.15$: warm-started EFI probes along the safe side of the boundary to map the decomposition cliff while placing the denoised recommendation star at the feasible interior peak $(x_2, x_3) \approx (0.40, 0.52)$. Panel **(b)** separates the 15 historical CSV syntheses (left of the vertical dashed line, with best yield $0.6866$ observed) from the 20 sequential EFI syntheses (runs 16–35): while individual noisy measurements overshoot up to $0.9978$ due to $\sigma_{\varepsilon} = 0.02$ observation noise, the denoised GP recommendation (`recommend_mean` equal to $0.9507$ yield) closely tracks the true noise-free yield (giving $0.9424$ at `recommend_x` versus the $0.9500$ global constrained optimum).

# %% [markdown]
# ## 5. Summary and Self-Check Questions
#
# ### Key Takeaways
# 1. **Product acquisition structure:** Expected Feasible Improvement $\operatorname{EFI}(\mathbf{x}) = \operatorname{EI}(\mathbf{x}; f_{\min}^{\text{feas}}) \prod_{j=1}^m P(c_j(\mathbf{x}) \le 0)$ naturally shrinks utility in regions predicted to fail while retaining controlled boundary exploration where $\sigma_{c_j}(\mathbf{x})$ is large.
# 2. **Mandatory unstandardization and all-infeasible fallback:** Constraint GPs trained on standardized values $\tilde{c}_j$ must be rescaled back to physical units before evaluating $\Phi(-\mu_{c_j}/\sigma_{c_j})$. When $\mathcal{F}_n = \emptyset$, maximizing pure $\operatorname{PoF}(\mathbf{x})$ avoids infeasible-objective bias.
# 3. **Interior vs. boundary-active KKT optima and noisy recommendations:** Constrained BO handles both inactive interior minima and active boundary KKT optima; under experimental noise, `recommend_x` (minimum posterior mean over feasible observations) prevents winner's-curse overclaiming.
#
# ### Self-Check Questions
# > **Question 1:** Suppose a standardized constraint GP predicts $\tilde{\mu}_c(\mathbf{x}) = -0.5$ and $\tilde{\sigma}_c(\mathbf{x}) = 0.5$ at a candidate $\mathbf{x}$, while the training constraint data had mean $\bar{c} = +2.0$ and standard deviation $s_c = 2.0$. What is the true physical probability of feasibility $P(c(\mathbf{x}) \le 0)$, and what erroneous value would you obtain if you forgot `con_scales`?  
# > **Answer:** In physical units, $\mu_c(\mathbf{x}) = 2.0 + 2.0(-0.5) = +1.0$ and $\sigma_c(\mathbf{x}) = 2.0(0.5) = 1.0$, so the candidate is predicted to be *infeasible* with $P(c(\mathbf{x}) \le 0) = \Phi(-1.0 / 1.0) = \Phi(-1) \approx 0.1587$. Omitting `con_scales` computes $\Phi(-(-0.5)/0.5) = \Phi(+1) \approx 0.8413$, inverting an infeasible prediction into an $84\%$ feasible one.
#
# > **Question 2:** Why is recording the continuous constraint margin (for example, purity margin or stress minus yield stress) far more sample-efficient than recording only a binary `0/1` pass/fail indicator when the initial design is 100% infeasible?  
# > **Answer:** When every initial point fails, binary flags are identically zero (`[0, 0, ..., 0]`), giving a zero-gradient flat classification surface with no directional cue toward the feasible set. Continuous constraint margins reveal *how severely* each point violated the limit, allowing the constraint GP to extrapolate downhill toward the zero contour $c(\mathbf{x}) = 0$.

# %% [markdown]
# ## 6. Exercises
#
# Complete worked solutions with self-verifying assertions and figures are provided in [Worked Solutions](../solutions/11_solutions.ipynb).
#
# 1. **Hard Feasibility Threshold vs. Smooth EFI on Boundary-Active Branin:** On the tight boundary-active Branin problem (with constraint $c(\mathbf{x}) = x_1^2 + x_2^2 - 12 \le 0$, $n_{\text{init}} = 6$, and $n_{\text{iter}} = 14$ steps), compare `constraints.optimize_constrained` against a hard-threshold rule that zeroes out $\operatorname{EI}(\mathbf{x})$ wherever $P(c(\mathbf{x}) \le 0) < 0.50$ (falling back to $\operatorname{PoF}$ if no candidate satisfies $P \ge 0.50$ anywhere) across 3 seeds (`R(0)` through `R(2)`). Compare median best feasible objective value and median infeasible evaluation count.
# 2. **Multi-Constraint Warm-Started Materials Synthesis:** Warm-start from the 15 logged syntheses in `materials_initial.csv` and add a second operational constraint $c_2(\mathbf{x}) = x_1 + x_4 - 1.30 \le 0$ limiting combined precursor ratio and pH alongside thermal phase purity $c_1(\mathbf{x}) = x_2 + 0.8x_3 - 1.15 \le 0$ for $n_{\text{iter}} = 15$ sequential syntheses (`R(7)`). Report how the active second constraint shifts `recommend_x`, `-recommend_mean`, and the true noise-free constrained optimum.
# 3. **Implement a Standalone Constrained EFI Loop From Scratch:** Without calling `constraints.optimize_constrained`, write a 2-GP constrained BO loop from scratch (including `fit_model`, unstandardized $\operatorname{PoF}$ fallback when $\mathcal{F}_n = \emptyset$, and $\operatorname{EFI}$ maximization) and verify across 3 seeds (`R(10)` through `R(12)`) on tight Branin $(x_1^2 + x_2^2 \le 12)$ that every seed locates the active circle boundary within $0.08$ of the exact constrained minimum.
