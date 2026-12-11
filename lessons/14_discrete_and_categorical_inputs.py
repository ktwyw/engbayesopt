# %% [markdown]
# # 14 · Discrete, Categorical, and Log-Scaled Inputs
#
# **Course:** *Bayesian Optimization from Scratch in Python* — Part IV: Engineering Extensions  
# **Prerequisites:** [Chapter 02 (Kernels and What They Assume)](02_kernels_and_what_they_assume.ipynb), [Chapter 05 (The Loop in One Dimension)](05_the_loop_in_one_dimension.ipynb), [Chapter 11 (Unknown Constraints)](11_unknown_constraints.ipynb)  
# **Estimated Study Time:** 65 minutes
#
# ---
#
# ## 1. Learning Objectives and Engineering Context
#
# Real engineering design tables mix heterogeneous variable types. A catalytic process table combines continuous reactor temperature, a solvent concentration spanning four orders of magnitude (from $10^{-4}$ to $10^{-1}\text{ mol L}^{-1}$ in molarity), an integer number of distillation stages, and an unordered categorical metal choice $\{\text{Pd}, \text{Pt}, \text{Ni}, \text{Cu}, \text{Ru}\}$. Similarly, neural-network hyperparameter tuning combines a log-scaled learning rate, power-of-two mini-batch sizes $\{16, 32, \dots, 512\}$, continuous dropout rate, and divergent runs that blow up when the step size exceeds stability limits.
#
# Applying a stationary isotropic Gaussian process directly to raw mixed coordinates fails in three distinct ways: linear lengthscales compress lower decades of positive rate parameters into a tiny corner, naive post-hoc rounding of continuous acquisition maximizers can stall repeatedly at an already-evaluated integer grid node, and integer-coding unordered categories imposes spurious midpoint relationships. When the search space is further dominated by sharp axis-aligned thresholds or conditional variables, tree-ensemble surrogates such as SMAC's Random Forest provide a non-stationary alternative.
#
# ### Learning Objectives
# By the end of this chapter, you will be able to:
# - **Conceptual & Mathematical:** Formulate log-scale input warping (`constraints.LogTransform`), explain why naive post-hoc rounding of continuous GP acquisition argmaxes can cycle at the same discrete grid point, derive ARD one-hot categorical distances, and derive SMAC's Random-Forest predictive variance via the law of total variance.
# - **Algorithmic:** Demonstrate continuous-rounding stagnation vs. discrete-aware acquisition evaluation from scratch in NumPy, and verify the SMAC law-of-total-variance decomposition (within-leaf plus between-tree variance) against `engbayesopt.forest.RandomForest`.
# - **Verification & Engineering Application:** Warm-start a 20-trial sequential hyperparameter optimization campaign directly from the 40 historical runs in `hyperparam_log.csv` (`40 -> 60` trials), and benchmark ARD one-hot GP-BO against Random-Forest BO on categorical and conditional surfaces.

# %% [markdown]
# ## 2. Physical Principles and Mathematical Formulation
#
# ### 2.1 Log-Scale Warping for Multi-Decade Positive Variables
# Stationary kernels $k(x, x') = \kappa(\lvert x - x' \rvert / \ell)$ assume constant spatial frequency across the domain. For a positive rate parameter $x \in [x_{\min}, x_{\max}]$ spanning several decades (such as learning rate $\eta \in [10^{-4}, 10^{-1}]$ or reaction rate constant $k_0$ in Arrhenius kinetics), physical sensitivity depends on *relative ratios* $x' / x$ rather than absolute differences $x' - x$: doubling $\eta$ from $10^{-4}$ to $2 \times 10^{-4}$ has a comparable dynamical effect to doubling $\eta$ from $10^{-2}$ to $2 \times 10^{-2}$, yet their linear separations differ by $100\times$. `constraints.LogTransform(x_min, x_max)` maps $[x_{\min}, x_{\max}] \leftrightarrow [0, 1]$ bijectively via
#
# $$u = \frac{\ln x - \ln x_{\min}}{\ln x_{\max} - \ln x_{\min}} \in [0, 1], \qquad x(u) = \exp\left(\ln x_{\min} + u(\ln x_{\max} - \ln x_{\min})\right)$$
#
# In warped coordinate $u$, a stationary kernel becomes a scale-invariant function of $\lvert \ln(x' / x) \rvert$: equal multiplicative ratios map to equal Euclidean steps $\Delta u$.
#
# ### 2.2 Discrete Grids and Why Naive Post-Hoc Rounding Cycles
# Suppose an input takes values on a discrete grid $\mathcal{G} = \{g_1, \dots, g_M\}$ (for example, powers of two $B = 2^k$ with $k \in \{4, 5, 6, 7, 8, 9\}$ for mini-batch size). A tempting shortcut maximizes a continuous GP acquisition $\alpha_{\text{cont}}(u)$ over $u \in [0, 1]$ and rounds the continuous maximizer afterward: $g_{\text{next}} = \operatorname{round}_{\mathcal{G}}(u^{\ast})$.
#
# **Why post-hoc rounding stalls:** Suppose grid node $g_k \in \mathcal{G}$ has already been evaluated noiselessly (giving $\sigma(g_k) = 0$ and $\operatorname{EI}(g_k) = 0$ at that node). Inside the Voronoi rounding cell $\mathcal{V}_k = (g_k - \Delta / 2, g_k + \Delta / 2)$, any off-grid point $u \neq g_k$ has strictly positive GP predictive uncertainty $\sigma(u) > 0$. Whenever $g_k$ sits in a steep basin with $\mu(u) \approx f_{\min}$, $\operatorname{EI}(u)$ attains local peaks at off-grid points $u^{\ast} \in \mathcal{V}_k \setminus \{g_k\}$. If those peaks exceed $\operatorname{EI}$ on unvisited grid nodes, continuous optimization returns $u^{\ast} \in \mathcal{V}_k$, and post-hoc rounding snaps $u^{\ast} \mapsto g_k$ — re-evaluating the *exact same grid point* indefinitely without altering the posterior on $\mathcal{G}$. Evaluating the acquisition *exclusively on valid discrete grid points* (or embedding the decoder inside the acquisition evaluation so $\tilde{\alpha}(u) = \alpha(\operatorname{round}_{\mathcal{G}}(u))$ piecewise) sets $\tilde{\alpha}(u) = \operatorname{EI}(g_k) = 0$ across the entire cell $\mathcal{V}_k$, preventing duplicate cycling identically.
#
# ### 2.3 Unordered Categorical Inputs and ARD One-Hot Kernels
# Assigning integer labels $c \in \{0, 1, \dots, K - 1\}$ to an unordered catalyst family $\{\text{Pd}, \text{Pt}, \text{Ni}, \text{Cu}, \text{Ru}\}$ forces a 1-D kernel to assume category $1$ lies geometrically between $0$ and $2$. One-hot encoding embeds category $c$ as standard basis vector $\mathbf{e}_c \in \{0, 1\}^K$. Under an Automatic Relevance Determination (ARD) kernel with category lengthscales $\ell_1, \dots, \ell_K$, the squared scaled distance between two categories is
#
# $$d_{\text{ARD}}^2(\mathbf{e}_c, \mathbf{e}_{c'}) = \sum_{j=1}^K \frac{(e_{c,j} - e_{c',j})^2}{\ell_j^2} = \begin{cases} 0, & c = c' \\ \ell_c^{-2} + \ell_{c'}^{-2}, & c \neq c' \end{cases}$$
#
# Every distinct pair is separated symmetrically without artificial ordering, and a large lengthscale $\ell_c$ allows category $c$ to share information broadly while a short $\ell_{c'}$ isolates an outlier category $c'$. When optimizing continuously over $[0, 1]^K$, decoding via $c = \arg\max_{1 \le j \le K} u_j$ (or optimizing directly over the $K$ exact vertices $\mathbf{e}_1, \dots, \mathbf{e}_K$ for small $K$ values) produces valid category proposals.
#
# ### 2.4 SMAC Random-Forest Surrogate and Law of Total Variance
# When objectives exhibit sharp step discontinuities or conditional hierarchies (where parameter $x_2$ is active only if $x_1 > 0.5$ or if solver choice $c = \text{Adam}$ holds), smooth Matérn kernels smear jumps across lengthscale $\ell$. Sequential Model-based Algorithm Configuration (SMAC; Hutter, Hoos & Leyton-Brown 2011) replaces the GP with an ensemble of $B$ bootstrapped axis-aligned regression trees. Let tree $b \in \{1,\dots,B\}$ route query $\mathbf{x}$ to leaf $L_b(\mathbf{x})$, whose bootstrap training responses have sample mean $\mu_b(\mathbf{x})$ and **within-leaf empirical variance** $\sigma_b^2(\mathbf{x})$. Treating the forest predictive density as an equally weighted Gaussian mixture of $B$ leaf components $p(y \mid \mathbf{x}) = B^{-1} \sum_{b=1}^B \mathcal{N}(y; \mu_b(\mathbf{x}), \sigma_b^2(\mathbf{x}))$, the **law of total variance** $\operatorname{Var}(Y) = \mathbb{E}[\operatorname{Var}(Y \mid B)] + \operatorname{Var}(\mathbb{E}[Y \mid B])$ yields
#
# $$\mu(\mathbf{x}) = \frac{1}{B}\sum_{b=1}^B \mu_b(\mathbf{x}), \qquad \sigma^2(\mathbf{x}) = \frac{1}{B}\sum_{b=1}^B \sigma_b^2(\mathbf{x}) + \left(\frac{1}{B}\sum_{b=1}^B \mu_b(\mathbf{x})^2 - \mu(\mathbf{x})^2\right) = \frac{1}{B}\sum_{b=1}^B \left(\mu_b(\mathbf{x})^2 + \sigma_b^2(\mathbf{x})\right) - \mu(\mathbf{x})^2$$
#
# Retaining the within-leaf variance term $B^{-1}\sum_b \sigma_b^2(\mathbf{x})$ is crucial: if all $B$ trees make similar splits on a coarse leaf (`min_leaf >= 3`) containing noisy or heterogeneous observations, naive between-tree variance $B^{-1}\sum_b (\mu_b - \mu)^2$ collapses near zero even though actual leaf uncertainty $\sigma_b^2$ remains large.
#
# | Symbol | Meaning | Units / Domain |
# | :--- | :--- | :--- |
# | $u = T_{\log}(x)$ | Log-warped coordinate $(\ln x - \ln x_{\min}) / (\ln x_{\max} - \ln x_{\min})$ | $[0, 1]$ |
# | $\mathcal{G}$ | Finite discrete or integer grid of admissible settings | Finite subset of $\mathcal{X}$ |
# | $\mathbf{e}_c$ | One-hot basis vector for category $c \in \{1, \dots, K\}$ | $\{0, 1\}^K$ |
# | $B$ | Number of bootstrapped regression trees in Random Forest | Integer $(B \ge 10)$ |
# | $\mu_b(\mathbf{x}), \sigma_b^2(\mathbf{x})$ | Leaf sample mean and within-leaf variance of tree $b$ at $\mathbf{x}$ | Objective / squared units |
# | $\mu(\mathbf{x}), \sigma^2(\mathbf{x})$ | Forest mixture mean and total predictive variance (SMAC) | Objective / squared units |

# %% [markdown]
# ## 3. Inside the Algorithm: Step-by-Step Verification and Numerical Watch-Outs
#
# Before running high-level loops, we verify three core mechanisms in NumPy:
# 1. **Exact bijective log/discrete encoding:** `LogTransform` and power-of-two exponent mapping invert all 40 historical rows of `hyperparam_log.csv` to machine precision.
# 2. **Post-hoc rounding cycling proof:** On a 1-D integer-grid objective $f(k) = (k - 3.22)^2$ $(k \in \{0, 1, \dots, 6\})$ where $k \in \{0, 3, 6\}$ have already been evaluated noiselessly, continuous maximization of $\operatorname{EI}(x)$ over $x \in [0, 6]$ lands at an off-grid point $x^{\ast} \approx 3.31 \in (2.5, 3.5)$, whose post-hoc integer rounding `round(x*) == 3` re-selects the *already-observed* point $k = 3$ (`EI(3) == 0`), whereas grid-restricted acquisition evaluation cleanly selects the unvisited optimal neighbor $k = 4$ (or $k = 2$ nearby).
# 3. **SMAC law-of-total-variance decomposition:** Extracting $(\mu_b(\mathbf{x}), \sigma_b^2(\mathbf{x}))$ directly from the leaves of `forest.RandomForest` confirms that total variance equals `mean(within_leaf_var) + var(tree_means)` to $< 10^{-14}$ and strictly exceeds naive between-tree variance wherever leaves are non-constant.
#
# > **Numerical Watch-Outs:**
# > - **Post-hoc rounding on noiseless or low-noise GPs:** Never round `res["x"]` *after* continuous L-BFGS on $\operatorname{EI}$ when discrete grid spacing exceeds the GP lengthscale or local basin width; either evaluate acquisition candidates directly on the discrete grid or decode inside the acquisition objective.
# > - **Diverged / crashed trial spikes (`val_loss = 2.0`):** Recording numerical blow-ups as an arbitrary huge constant creates an artificial cliff that inflates a stationary GP's global signal variance $\sigma_f^2$ and noise estimate $\sigma_{\varepsilon}^2$; tree surrogates isolate cliffs locally via threshold splits, while GPs benefit from either an adaptive penalty cap or a separate $\operatorname{PoF}$ failure classifier (Exercise 2).
# > - **Random-forest extrapolation flatlining:** Regression trees predict piecewise-constant leaf means and cannot extrapolate trends outside the convex hull of observed data; space-filling initial designs across the full box remain essential.

# %%
from engbayesopt import acquisition as acq, baselines, bayesopt as bo, constraints as cn, datasets, forest, gp, kernels as kn, models

# 1. Verify exact round-trip log + discrete encoding on all 40 rows of hyperparam_log.csv
hl_df = pd.read_csv(datasets.path("hyperparam_log.csv"), comment="#")
assert len(hl_df) == 40
lr_tf = cn.LogTransform(1e-4, 1e-1)


def encode_hyper(lr_arr, bs_arr, dr_arr) -> np.ndarray:
    return np.column_stack([
        lr_tf.to_unit(lr_arr),
        (np.log2(np.asarray(bs_arr, float)) - 4.0) / 5.0,
        np.asarray(dr_arr, float) / 0.9,
    ])


def decode_hyper_one(u_vec) -> list:
    lr_val = float(lr_tf.from_unit(float(u_vec[0])))
    bs_val = int(2 ** int(np.clip(round(4.0 + 5.0 * float(u_vec[1])), 4, 9)))
    dr_val = float(0.9 * np.clip(float(u_vec[2]), 0.0, 1.0))
    return [lr_val, bs_val, dr_val]


U0_hl = encode_hyper(hl_df["learning_rate"], hl_df["batch_size"], hl_df["dropout"])
y0_hl = hl_df["val_loss"].to_numpy()
decoded_check = [decode_hyper_one(u) for u in U0_hl]
assert np.allclose([d[0] for d in decoded_check], hl_df["learning_rate"].to_numpy(), rtol=1e-12)
assert [d[1] for d in decoded_check] == hl_df["batch_size"].astype(int).tolist()
assert np.allclose([d[2] for d in decoded_check], hl_df["dropout"].to_numpy(), atol=1e-12)

# 2. Prove naive post-hoc rounding cycles at an already-observed integer node, while grid-aware EI advances
grid_int = np.arange(0, 7, dtype=float)  # admissible integers {0, 1, 2, 3, 4, 5, 6}
f_int_1d = lambda z: (z - 3.22) ** 2
X_obs_int = np.array([[0.0], [3.0], [6.0]])
y_obs_int = f_int_1d(X_obs_int[:, 0])
gp_int = gp.GP(kn.Matern(1.1, 4.0, 2.5), noise=1e-10, fit_noise=False).fit(X_obs_int, y_obs_int, optimize=False)

x_cont_dense = np.linspace(0.0, 6.0, 1201)[:, None]
p_cont = gp_int.predict(x_cont_dense)
ei_cont = acq.expected_improvement(p_cont["mean"], p_cont["std"], float(y_obs_int.min()))
x_cont_argmax = float(x_cont_dense[int(np.argmax(ei_cont)), 0])
rounded_naive = float(round(x_cont_argmax))

p_grid_only = gp_int.predict(grid_int[:, None])
ei_grid_only = acq.expected_improvement(p_grid_only["mean"], p_grid_only["std"], float(y_obs_int.min()))
grid_aware_choice = float(grid_int[int(np.argmax(ei_grid_only))])

assert rounded_naive in set(X_obs_int[:, 0])  # post-hoc rounding snaps back onto already-evaluated k = 3
assert float(ei_grid_only[int(rounded_naive)]) < 1e-4  # EI at already-observed k = 3 vanishes up to GP jitter
assert grid_aware_choice not in set(X_obs_int[:, 0]) and grid_aware_choice == 4.0

# 3. Verify SMAC law-of-total-variance decomposition on RandomForest
f_step = lambda u: (u[0] - 0.7) ** 2 + (0.5 * (u[1] - 0.2) ** 2 if u[0] > 0.5 else 0.35) + 0.1 * abs(u[2] - 0.4)
U_rf_train = R(3).random((60, 3))
y_rf_train = np.array([f_step(u) for u in U_rf_train])
rf_demo = forest.RandomForest(n_trees=30, min_leaf=4).fit(U_rf_train, y_rf_train, R(4))

U_rf_test = R(5).random((25, 3))
M_leaves = np.empty((len(rf_demo.trees), len(U_rf_test)))
V_leaves = np.empty((len(rf_demo.trees), len(U_rf_test)))
for b_idx, tree_b in enumerate(rf_demo.trees):
    for i_pt, x_pt in enumerate(U_rf_test):
        M_leaves[b_idx, i_pt], V_leaves[b_idx, i_pt] = forest._predict_leaf(tree_b, x_pt)

within_leaf_term = np.mean(V_leaves, axis=0)
between_tree_term = np.var(M_leaves, axis=0)
total_var_scratch = within_leaf_term + between_tree_term
rf_lib_pred = rf_demo.predict(U_rf_test)

assert float(np.max(np.abs(total_var_scratch - rf_lib_pred["var"]))) < 1e-14
assert float(np.mean(within_leaf_term)) > 0.0
assert np.all(rf_lib_pred["var"] >= between_tree_term - 1e-15)

print(
    f"Discrete cycling proof: continuous EI argmax = {x_cont_argmax:.3f} -> naive round = {int(rounded_naive)} "
    f"(already observed, EI={ei_grid_only[int(rounded_naive)]:.4f}), whereas grid-aware EI selects k = {int(grid_aware_choice)}"
)
print(
    f"SMAC variance decomposition (mean over 25 test pts): within-leaf = {float(np.mean(within_leaf_term)):.5f} + "
    f"between-tree = {float(np.mean(between_tree_term)):.5f} = total {float(np.mean(rf_lib_pred['var'])):.5f} "
    f"(max |scratch - library| = {float(np.max(np.abs(total_var_scratch - rf_lib_pred['var']))):.2e})"
)

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# ### 4.1 Warm-Starting Hyperparameter Optimization from `hyperparam_log.csv`
# Inspecting the 40 historical trials in `hyperparam_log.csv` reveals that 38 runs converged (`status == "ok"`, best `val_loss = 0.2004`) while 2 runs at high learning rate and small batch size diverged (`status == "diverged"`, `val_loss = 2.0000`, corresponding to the instability region $\eta > 0.05$ and $B < 64$ in `models.hyperparameter_loss`). Rather than discarding the 40 historical trials, we warm-start 20 sequential trials (`n_iter=20`, 60 total trials) directly from `(U0_hl, y0_hl)` using `forest.forest_bo` — whose axis-aligned splits naturally isolate the $\eta > 0.05, B < 64$ divergence cliff — and compare against warm-started log-warped GP-BO with adaptive failure capping (Figure 1).

# %%
n_div_init = int((hl_df["status"] == "diverged").sum())
init_best_loss = float(y0_hl.min())

# Warm-start 20 sequential Random-Forest BO trials from the 40 logged trials (60 total)
rf_seed_box = [300]


def f_hyper_decoded(u_vec):
    rf_seed_box[0] += 1
    return models.hyperparameter_loss(decode_hyper_one(u_vec), R(rf_seed_box[0]))


res_rf_warm = forest.forest_bo(
    f_hyper_decoded,
    [(0.0, 1.0)] * 3,
    n_iter=20,
    rng=R(14),
    n_cand=2500,
    X0=U0_hl,
    y0=y0_hl,
    n_trees=40,
    min_leaf=3,
)

# Warm-start 20 sequential log-warped GP-BO trials with modest cap on diverged spikes so cliff does not distort GP scale
gp_seed_box = [300]
cap_level = float(np.max(y0_hl[y0_hl < 2.0])) + 0.15
y0_hl_capped = np.where(y0_hl >= 2.0, cap_level, y0_hl)
gp_raw_losses = list(y0_hl)


def f_hyper_capped(u_vec):
    gp_seed_box[0] += 1
    raw_v = models.hyperparameter_loss(decode_hyper_one(u_vec), R(gp_seed_box[0]))
    gp_raw_losses.append(raw_v)
    return cap_level if raw_v >= 2.0 else raw_v


res_gp_warm = bo.optimize(
    f_hyper_capped,
    [(0.0, 1.0)] * 3,
    n_iter=20,
    rng=R(14),
    X0=U0_hl,
    y0=y0_hl_capped,
    noisy=True,
)
rec_gp = bo.recommend(res_gp_warm)
cfg_rf_best = decode_hyper_one(res_rf_warm["best_x"])
cfg_gp_rec = decode_hyper_one(rec_gp["x"])
true_loss_rf = models.hyperparameter_loss(cfg_rf_best)
true_loss_gp = models.hyperparameter_loss(cfg_gp_rec)

assert len(res_rf_warm["y"]) == 60 and len(gp_raw_losses) == 60
assert res_rf_warm["best_y"] < init_best_loss
assert true_loss_rf < 0.215 and true_loss_gp < 0.215

ok_df = hl_df[hl_df["status"] == "ok"]
div_df = hl_df[hl_df["status"] == "diverged"]

fig, axes = figure(1, 2, width=7.2, height=3.0)

# Panel (a): Log10 learning-rate bowl across the 40 logged trials + warm-started optimal basin
lr_curve = np.logspace(-4.0, -1.0, 200)
ideal_slice = [models.hyperparameter_loss([lr_v, 64, 0.30]) for lr_v in lr_curve]
axes[0].plot(np.log10(lr_curve), ideal_slice, "k--", lw=1.2, label="Slice (B=64, dr=0.3)")
axes[0].scatter(
    np.log10(ok_df["learning_rate"]), ok_df["val_loss"],
    c=COLORS["cobalt"], edgecolor="white", s=34, lw=0.5, zorder=3, label="38 logged ok",
)
axes[0].scatter(
    np.log10(div_df["learning_rate"]), np.full(len(div_df), 0.82),
    marker="^", c=COLORS["carmine"], s=48, zorder=4, label="2 diverged (loss=2.0)",
)
axes[0].scatter(
    math.log10(cfg_gp_rec[0]), true_loss_gp,
    marker="*", c="#ffcc00", edgecolor="black", s=135, lw=0.8, zorder=5, label="Warm-start rec.",
)
axes[0].set_ylim(0.16, 0.88)
axes[0].set_xlabel(r"$\log_{10}(\mathrm{learning\ rate}\ \eta)$")
axes[0].set_ylabel("Validation loss")
axes[0].set_title("Log-Warped Bowl in hyperparam_log.csv")
axes[0].legend(loc="upper center", fontsize=7.2)
panel_label(axes[0], "(a)")

# Panel (b): Best validation loss trajectory from logged trial 1..40 through warm-started trials 41..60
trials_ax = np.arange(1, 61)
best_rf_curve = np.minimum.accumulate(res_rf_warm["y"])
best_gp_curve = np.minimum.accumulate(np.array(gp_raw_losses))
axes[1].plot(trials_ax[:40], best_rf_curve[:40], "-", color="#777777", lw=1.7, label="40 logged CSV trials")
axes[1].plot(trials_ax[39:], best_rf_curve[39:], "-", color=COLORS["carmine"], lw=1.9, label="Warm-started Forest-BO")
axes[1].plot(trials_ax[39:], best_gp_curve[39:], "--", color=COLORS["cobalt"], lw=1.7, label="Warm-started capped GP-BO")
axes[1].axhline(0.2000, color="black", ls=":", lw=1.2, label="Noise-free optimum (0.2000)")
axes[1].axvline(40.5, color="#666666", ls="--", lw=1.0)
axes[1].set_ylim(0.172, 0.255)
axes[1].set_xlabel("Trial index (1–40 logged, 41–60 BO)")
axes[1].set_ylabel("Running minimum validation loss")
axes[1].set_title("Warm-Started 60-Trial Progression")
axes[1].legend(loc="upper right", fontsize=7.2)
panel_label(axes[1], "(b)")

show_figure(fig, "ch14_hyperparam_warmstart")
print(
    f"Logged 40 trials ({n_div_init} diverged): best observed loss = {init_best_loss:.4f}"
)
print(
    f"Warm-started Forest-BO (60 total): raw best = {res_rf_warm['best_y']:.4f}, "
    f"best config = (lr={cfg_rf_best[0]:.5f}, batch={cfg_rf_best[1]}, dropout={cfg_rf_best[2]:.3f}), "
    f"noise-free loss = {true_loss_rf:.4f}"
)
print(
    f"Warm-started capped GP-BO (60 total): raw best = {min(gp_raw_losses):.4f}, "
    f"recommended config = (lr={cfg_gp_rec[0]:.5f}, batch={cfg_gp_rec[1]}, dropout={cfg_gp_rec[2]:.3f}), "
    f"noise-free loss = {true_loss_gp:.4f}"
)

# %% [markdown]
# ### 4.2 Categorical Catalyst Selection and Conditional Hierarchies
# Finally, we test ARD one-hot encoding on a mixed continuous-temperature plus 5-catalyst reaction landscape (with temperature $T \in [0, 1]$ and metal $c \in \{\text{Pd}, \text{Pt}, \text{Ni}, \text{Cu}, \text{Ru}\}$, attaining its global minimum of ${-0.300}$ at $T = 0.60$ on Pt), and compare GP-BO against SMAC Random-Forest BO across 6 seeds on a strongly discontinuous multi-branch conditional surface where downstream variables activate only along specific discrete branches (Figure 2).

# %%
catalysts = ["Pd", "Pt", "Ni", "Cu", "Ru"]
cat_offsets = {"Pd": 0.0, "Pt": -0.30, "Ni": 1.20, "Cu": 0.80, "Ru": 0.40}


def f_mixed_catalyst(u_vec) -> float:
    T_val = float(u_vec[0])
    c_name = catalysts[int(np.argmax(u_vec[1:6]))]
    return 3.0 * (T_val - 0.60) ** 2 + cat_offsets[c_name] + 0.5 * (T_val - 0.30) ** 2 * float(c_name == "Ni")


rng_cat = R(1)
U0_cat6 = rng_cat.random((15, 6))
y0_cat6 = np.array([f_mixed_catalyst(u) for u in U0_cat6])
ard_k6 = kn.Matern(np.full(6, 0.5), 1.0, 2.5)
res_cat6 = bo.optimize(f_mixed_catalyst, [(0.0, 1.0)] * 6, X0=U0_cat6, y0=y0_cat6, n_iter=25, rng=rng_cat, kernel=ard_k6)

best_cat_name = catalysts[int(np.argmax(res_cat6["best_x"][1:6]))]
seq_cats = [catalysts[int(np.argmax(u[1:6]))] for u in res_cat6["X"][15:]]
cat_counts = {c_nm: seq_cats.count(c_nm) for c_nm in catalysts}

assert best_cat_name == "Pt" and abs(res_cat6["best_y"] - (-0.30)) < 0.01
assert cat_counts["Pt"] >= 10  # sequential proposals concentrate heavily on the optimal catalyst Pt


def f_hierarchical_discontinuous(u_vec) -> float:
    """Multi-threshold conditional hierarchy with sharp regime jumps (optimum 0.0)."""
    mode = int(min(math.floor(4.0 * float(u_vec[0])), 3))  # 4 discrete solver branches
    if mode == 0:
        return 0.85 + 0.3 * float(u_vec[1])
    if mode == 1:
        return 0.55 + 0.4 * abs(float(u_vec[2]) - 0.8)
    if mode == 2:
        # Active optimal branch only when u[1] > 0.60; sharp cliff otherwise
        if float(u_vec[1]) > 0.60:
            return 0.4 * (float(u_vec[1]) - 0.80) ** 2 + 0.5 * (float(u_vec[2]) - 0.25) ** 2 + 0.2 * abs(float(u_vec[3]) - 0.50)
        return 1.10
    return 0.70 + 0.2 * (float(u_vec[3]) - 0.2) ** 2


gp_hier_vals = [bo.optimize(f_hierarchical_discontinuous, [(0.0, 1.0)] * 4, n_init=12, n_iter=24, rng=R(30 + k), refit_every=4)["best_y"] for k in range(6)]
rf_hier_vals = [forest.forest_bo(f_hierarchical_discontinuous, [(0.0, 1.0)] * 4, n_init=12, n_iter=24, rng=R(30 + k), n_trees=30, min_leaf=2, max_features=4)["best_y"] for k in range(6)]
rnd_hier_vals = [baselines.random_search(f_hierarchical_discontinuous, [(0.0, 1.0)] * 4, 36, R(300 + k))["best_y"] for k in range(6)]

assert float(np.median(rf_hier_vals)) < 0.08 and float(np.median(gp_hier_vals)) < 0.12
assert float(np.median(rf_hier_vals)) < 0.5 * float(np.median(rnd_hier_vals))
assert float(np.median(gp_hier_vals)) < float(np.median(rnd_hier_vals))

fig, axes = figure(1, 2, width=7.1, height=3.0)

# Panel (a): Sequential query allocation across the 5 unordered catalysts under ARD one-hot GP-BO
x_cats = np.arange(len(catalysts))
bar_cols = [COLORS["carmine"] if c == "Pt" else COLORS["cobalt"] for c in catalysts]
axes[0].bar(x_cats, [cat_counts[c] for c in catalysts], color=bar_cols, edgecolor="black", lw=0.8, width=0.58)
axes[0].set_xticks(x_cats)
axes[0].set_xticklabels(catalysts)
axes[0].set_xlabel("Catalyst metal (ARD one-hot block)")
axes[0].set_ylabel("Sequential evaluations (out of 25)")
axes[0].set_title("One-Hot GP Catalyst Allocation")
panel_label(axes[0], "(a)")

# Panel (b): 6-seed final regret comparison on the 4-branch conditional discontinuous hierarchy
positions = [0, 1, 2]
bp_data = [gp_hier_vals, rf_hier_vals, rnd_hier_vals]
bplot = axes[1].boxplot(bp_data, positions=positions, widths=0.45, patch_artist=True, showfliers=False)
for patch, col in zip(bplot["boxes"], [COLORS["ice"], COLORS["peach"], "#e5e5e5"]):
    patch.set_facecolor(col)
    patch.set_edgecolor("black")
for med_line in bplot["medians"]:
    med_line.set_color(COLORS["carmine"])
    med_line.set_linewidth(1.8)
for idx_p, vals_p in zip(positions, bp_data):
    axes[1].scatter(np.full(len(vals_p), idx_p), vals_p, c="black", s=20, zorder=4)
axes[1].set_xticks(positions)
axes[1].set_xticklabels(["Matérn GP", "SMAC Forest", "Random"])
axes[1].set_ylabel("Best value after 36 evals (opt 0)")
axes[1].set_title("Discontinuous Conditional Hierarchy")
panel_label(axes[1], "(b)")

show_figure(fig, "ch14_categorical_and_forest")
print(
    f"ARD one-hot catalyst best: {best_cat_name} at T={res_cat6['best_x'][0]:.3f}, "
    f"y={res_cat6['best_y']:.4f} (exact -0.3000) | Sequential counts: {cat_counts}"
)
print(
    f"4-branch discontinuous hierarchy (6-seed median best): "
    f"Matérn GP-BO = {float(np.median(gp_hier_vals)):.4f}, SMAC Forest-BO = {float(np.median(rf_hier_vals)):.4f}, "
    f"Random Search = {float(np.median(rnd_hier_vals)):.4f}"
)

# %% [markdown]
# ### How to Read Figures 1 and 2
# - **Figure 1 (`ch14_hyperparam_warmstart`):** Panel **(a)** plots the 38 converged validation losses from `hyperparam_log.csv` (blue circles) against $\log_{10} \eta$ alongside the exact 1-D analytical slice at $B = 64, \text{dropout} = 0.3$ (black dashed curve); red upward triangles indicate the two diverged high-learning-rate trials (`val_loss = 2.0`), and the yellow star marks the warm-started recommendation near the bottom of the quadratic log-learning-rate bowl (centered at $\log_{10} \eta^{\ast} = -2.5$, or $\eta^{\ast} \approx 3.16 \times 10^{-3}$ in physical units). Panel **(b)** plots the running best observed validation loss across the 40 historical CSV trials (left of vertical dashed line) followed by 20 genuinely warm-started trials (41–60) for both Random-Forest BO and failure-capped GP-BO.
# - **Figure 2 (`ch14_categorical_and_forest`):** Panel **(a)** shows how ARD one-hot GP-BO distributes 25 sequential queries across the five unordered catalysts after 15 random initial trials, rapidly concentrating evaluations on the optimal `Pt` catalyst (red bar). Panel **(b)** compares 6-seed final objective distributions on the 4-branch discontinuous conditional hierarchy against Random Search: axis-aligned SMAC Random-Forest splits isolate the active `mode == 2, u_1 > 0.60` sub-basin cleanly without gradient inner solves or $O(n^3)$ Cholesky factorizations, outperforming Random Search by a wide margin.

# %% [markdown]
# ## 5. Summary and Self-Check Questions
#
# ### Key Takeaways
# 1. **Input warping restores stationarity:** Positive multi-decade rate inputs (such as $\eta$, $k_0$, and molar concentrations) must be mapped to $[0, 1]$ via `LogTransform` so a single stationary lengthscale models relative ratios uniformly across orders of magnitude.
# 2. **Grid-aware acquisition avoids post-hoc rounding traps:** Rounding a continuous acquisition maximizer after optimization can snap off-grid EI peaks repeatedly back onto an already-evaluated discrete point; evaluating acquisition candidates directly on valid decoded grid configurations prevents duplicate cycling.
# 3. **ARD one-hot vs. SMAC Random Forests:** ARD one-hot encoding handles small unordered categorical sets smoothly inside a GP, whereas SMAC's Random Forest — using total mixture variance $\sigma^2(\mathbf{x}) = B^{-1}\sum_b (\mu_b^2 + \sigma_b^2) - \mu^2$ — excels when threshold cliffs and conditional hierarchies violate smooth stationary priors.
#
# ### Self-Check Questions
# > **Question 1:** Why does SMAC compute predictive variance as $\sigma^2(\mathbf{x}) = B^{-1}\sum_{b=1}^B (\mu_b(\mathbf{x})^2 + \sigma_b^2(\mathbf{x})) - \mu(\mathbf{x})^2$ rather than simply taking the sample variance across the $B$ tree predictions $\mu_1(\mathbf{x}), \dots, \mu_B(\mathbf{x})$?  
# > **Answer:** Each regression tree stops splitting at `min_leaf >= 3`, so a leaf $L_b(\mathbf{x})$ averages several distinct observations with non-zero within-leaf spread $\sigma_b^2(\mathbf{x}) > 0$. If all $B$ bootstrap trees choose similar high-level splits, their leaf means $\mu_b(\mathbf{x})$ nearly coincide, causing between-tree variance $B^{-1}\sum_b (\mu_b - \mu)^2$ to vanish even in high-noise or poorly resolved regions. Including $B^{-1}\sum_b \sigma_b^2(\mathbf{x})$ obeys the law of total variance for a Gaussian mixture over leaves.
#
# > **Question 2:** What artificial geometric assumption does encoding five unordered catalysts `["Pd", "Pt", "Ni", "Cu", "Ru"]` as a single scalar $c \in \{0, 1, 2, 3, 4\}$ impose on a 1-D Matérn kernel, and how does ARD one-hot encoding remove it?  
# > **Answer:** Scalar integer coding forces collinear distances $\lvert c - c' \rvert$, implying `Pt` $(1)$ must correlate more strongly with `Pd` $(0)$ and `Ni` $(2)$ than with `Ru` $(4)$, and forcing any smooth GP path from `Pd` to `Ni` to pass through `Pt`. One-hot vectors $\mathbf{e}_c \in \{0, 1\}^5$ lie at orthogonal simplex vertices whose pairwise squared ARD distance $\ell_c^{-2} + \ell_{c'}^{-2}$ carries zero ordering bias.

# %% [markdown]
# ## 6. Exercises
#
# Complete worked solutions with self-verifying assertions and figures are provided in [Worked Solutions](../solutions/14_solutions.ipynb).
#
# 1. **Integer Coding vs. ARD One-Hot Encoding Under Adversarial Category Ordering:** Permute the five catalysts into the adversarial order `["Ni", "Pt", "Cu", "Ru", "Pd"]` so optimal `Pt` $(-0.30)$ is sandwiched directly between the two worst catalysts `Ni` $(+1.20)$ and `Cu` $(+0.80)$. Compare 1-D integer-encoded GP-BO against 5-column ARD one-hot GP-BO (with $n_{\text{init}} = 4$ and $n_{\text{iter}} = 18$ iterations) across 5 seeds (`R(0)` through `R(4)`), reporting median best objective value and success rate of identifying `Pt`.
# 2. **Handling Diverged Trials (`val_loss == 2.0`) When Warm-Starting `hyperparam_log.csv`:** Starting from all 40 logged trials in `hyperparam_log.csv`, compare three 20-step sequential GP-BO strategies (`R(20)`): (A) passing raw `val_loss = 2.0` penalties directly into one GP, (B) adaptive modest capping at `max(converged) + 0.15`, and (C) fitting a $\operatorname{PoF}$ failure-classifier GP on all trials (`-1` converged, `+1` diverged) paired with an objective GP trained *exclusively on converged trials* via Expected Feasible Improvement. Report raw best observed validation loss, posterior-mean recommended noise-free loss, and newly triggered diverged trials.
# 3. **Implement Bagged Regression Trees With Law-of-Total-Variance Uncertainty From Scratch:** Write a recursive axis-aligned regression tree in pure NumPy storing both leaf mean $\mu_b$ and within-leaf variance $\sigma_b^2$, bag $B = 25$ bootstrap trees (`max_features = d`), and verify its test RMSE and law-of-total-variance predictive standard deviation against `forest.RandomForest(n_trees=25, min_leaf=3, max_features=3)` on a 3-D conditional function.
