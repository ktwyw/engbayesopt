# %% [markdown]
# # Solutions · 14 — Discrete, Categorical, and Log-Scaled Inputs
#
# **Companion Chapter:** [Chapter 14](../notebooks/14_discrete_and_categorical_inputs.ipynb)  
# **Scope:** Quantitative solutions for Exercises 1–3 with self-verifying assertions and publication visuals.
#
# ---
#
# ## Exercise 1: Integer Coding vs. ARD One-Hot Encoding Under Adversarial Category Ordering
#
# ### Mathematical Strategy
# Under the adversarial permutation `cats_adv = ["Ni", "Pt", "Cu", "Ru", "Pd"]`, the true optimal catalyst `Pt` (having offset ${-0.30}$ units) sits at integer index $1$, flanked immediately by the two worst catalysts `Ni` (at index $0$, with offset $+1.20$ units) and `Cu` (at index $2$, with offset $+0.80$ units). When a 1-D integer coordinate $u_1 \in [0, 1]$ maps linearly across `[0..4]`, any initial design that samples `Ni` and `Cu` without landing directly in the narrow `Pt` bin $[0.2, 0.4)$ induces a high interpolated GP posterior mean across index $1$, screening `Pt` behind an artificial barrier. By contrast, 5-column ARD one-hot encoding places every catalyst at an orthogonal vertex of $[0, 1]^5$, so high losses on `Ni` and `Cu` never interpolate across `Pt`.

# %%
from engbayesopt import acquisition as acq, bayesopt as bo, constraints as cn, datasets, forest, kernels as kn, models

cats_adv = ["Ni", "Pt", "Cu", "Ru", "Pd"]
cat_eff = {"Pd": 0.0, "Pt": -0.30, "Ni": 1.20, "Cu": 0.80, "Ru": 0.40}


def eval_catalyst_phys(T_val: float, c_name: str) -> float:
    return 3.0 * (T_val - 0.60) ** 2 + cat_eff[c_name] + 0.5 * (T_val - 0.30) ** 2 * float(c_name == "Ni")


def f_integer_adv(u_vec) -> float:
    idx = min(int(math.floor(5.0 * float(u_vec[1]))), 4)
    return eval_catalyst_phys(float(u_vec[0]), cats_adv[idx])


def f_onehot_adv(u_vec) -> float:
    idx = int(np.argmax(u_vec[1:6]))
    return eval_catalyst_phys(float(u_vec[0]), cats_adv[idx])


int_bests, int_cats = [], []
oh_bests, oh_cats = [], []

for k_s in range(5):
    r_int = bo.optimize(f_integer_adv, [(0.0, 1.0)] * 2, n_init=4, n_iter=18, rng=R(k_s), refit_every=3)
    c_i = cats_adv[min(int(math.floor(5.0 * float(r_int["best_x"][1]))), 4)]
    int_bests.append(r_int["best_y"])
    int_cats.append(c_i)

    k_ard = kn.Matern(np.full(6, 0.5), 1.0, 2.5)
    r_oh = bo.optimize(f_onehot_adv, [(0.0, 1.0)] * 6, n_init=4, n_iter=18, rng=R(k_s), kernel=k_ard, refit_every=3)
    c_o = cats_adv[int(np.argmax(r_oh["best_x"][1:6]))]
    oh_bests.append(r_oh["best_y"])
    oh_cats.append(c_o)

ex1_rows = [
    ("1-D integer coding (adversarial order)", float(np.median(int_bests)), float(np.mean(int_bests)), f"{int_cats.count('Pt')} / 5"),
    ("5-D ARD one-hot coding", float(np.median(oh_bests)), float(np.mean(oh_bests)), f"{oh_cats.count('Pt')} / 5"),
]
table(ex1_rows, ["encoding", "median best y (opt -0.30)", "mean best y", "Pt found (seeds)"], fmt="%.4f")

assert oh_cats.count("Pt") > int_cats.count("Pt")
assert float(np.median(oh_bests)) < float(np.median(int_bests)) - 0.15
assert float(np.median(oh_bests)) < -0.28

# %% [markdown]
# ### Interpretation of Exercise 1
# With a sparse initial budget (`n_init = 4`, `n_iter = 18`, 22 total evaluations across 5 seeds), the adversarial ordering `["Ni", "Pt", "Cu", "Ru", "Pd"]` exposes the structural flaw of 1-D integer coding: whenever the 4 initial points miss the `[0.2, 0.4)` `Pt` bin while sampling its high-loss neighbors `Ni` $(+1.20)$ and `Cu` $(+0.80)$, smooth 1-D GP interpolation erects a high predicted-mean barrier over `Pt` and traps 3 of 5 seeds on the suboptimal `Pd` endpoint (giving median best loss $0.0000$, with `Pt` found on `2 / 5` seeds). By contrast, 5-D ARD one-hot encoding places every catalyst at an orthogonal simplex vertex so unfavorable observations on `Ni` and `Cu` leave `Pt` unscreened, locating `Pt` on `4 / 5` seeds (achieving median best loss ${-0.2997}$ across seeds).
#
# ---
#
# ## Exercise 2: Handling Diverged Trials (`val_loss == 2.0`) When Warm-Starting `hyperparam_log.csv`
#
# ### Mathematical Strategy
# In `hyperparam_log.csv`, 38 converged trials lie in $[0.2004, 0.7278]$ while 2 diverged trials jump discontinuously to `2.0000`. We warm-start 20 sequential trials (`R(20)`, 60 total trials) under three surrogate formulations:
# - **Strategy A (Raw constant penalty `2.0`):** Fits one GP to all $y_i$ directly; the two `2.0` spikes inflate target variance $s_y^2$ and fitted GP signal variance $\sigma_f^2 s_y^2$ several-fold, forcing short lengthscales to interpolate the cliff and distorting the smooth bowl near $0.200$.
# - **Strategy B (Adaptive modest cap):** Caps diverged outputs at $\max_{i \in \text{ok}} y_i + 0.15$, preserving repulsion away from unstable high learning rates without distorting the global variance scale.
# - **Strategy C (PoF failure classifier + converged-only GP):** Fits a constraint GP to $c_i = -1$ (`ok`) vs. $+1$ (`diverged`) across *all* trials while fitting the objective GP *exclusively* to converged trials, selecting proposals via Expected Feasible Improvement $\operatorname{EFI}(\mathbf{u}) = \operatorname{EI}_{\text{ok}}(\mathbf{u}) P(c(\mathbf{u}) \le 0)$.

# %%
hl_df = pd.read_csv(datasets.path("hyperparam_log.csv"), comment="#")
lt = cn.LogTransform(1e-4, 1e-1)
U0 = np.column_stack([
    lt.to_unit(hl_df["learning_rate"].to_numpy()),
    (np.log2(hl_df["batch_size"].to_numpy()) - 4.0) / 5.0,
    hl_df["dropout"].to_numpy() / 0.9,
])
y0 = hl_df["val_loss"].to_numpy()


def decode_cfg(u_vec):
    return [
        float(lt.from_unit(float(u_vec[0]))),
        int(2 ** int(np.clip(round(4.0 + 5.0 * float(u_vec[1])), 4, 9))),
        0.9 * float(np.clip(float(u_vec[2]), 0.0, 1.0)),
    ]


# Strategy A: Raw constant penalty 2.0
sb_a = [500]
res_a = bo.optimize(
    lambda u: (sb_a.__setitem__(0, sb_a[0] + 1) or models.hyperparameter_loss(decode_cfg(u), R(sb_a[0]))),
    [(0.0, 1.0)] * 3,
    n_iter=20,
    rng=R(20),
    X0=U0,
    y0=y0,
    noisy=True,
    refit_every=2,
)
rec_a = bo.recommend(res_a)
true_rec_a = models.hyperparameter_loss(decode_cfg(rec_a["x"]))
target_var_a = float(np.var(res_a["y"]))

# Strategy B: Adaptive cap (worst converged + 0.15)
sb_b = [500]
seen_ok_b = list(y0[y0 < 2.0])
y0_b = np.where(y0 >= 2.0, max(seen_ok_b) + 0.15, y0)
raw_b = list(y0)


def f_cap_b(u):
    sb_b[0] += 1
    v = models.hyperparameter_loss(decode_cfg(u), R(sb_b[0]))
    raw_b.append(v)
    if v >= 2.0:
        return max(seen_ok_b) + 0.15
    seen_ok_b.append(v)
    return v


res_b = bo.optimize(f_cap_b, [(0.0, 1.0)] * 3, n_iter=20, rng=R(20), X0=U0, y0=y0_b, noisy=True, refit_every=2)
rec_b = bo.recommend(res_b)
true_rec_b = models.hyperparameter_loss(decode_cfg(rec_b["x"]))
target_var_b = float(np.var(res_b["y"]))

# Strategy C: PoF classifier GP on all trials + objective GP strictly on converged trials
sb_c = [500]
U_c, y_c = U0.copy(), y0.copy()
rng_c = R(20)
for it_c in range(20):
    ok_m = y_c < 2.0
    c_bin = np.where(ok_m, -1.0, 1.0)
    if it_c % 2 == 0:
        om_c, omu_c, osd_c = bo.fit_model(U_c[ok_m], y_c[ok_m], rng=rng_c)
        cm_c, cmu_c, csd_c = bo.fit_model(U_c, c_bin, rng=rng_c)
    else:
        ys_ok, omu_c, osd_c = engbayesopt.gp.standardize_y(y_c[ok_m])
        om_c.fit(U_c[ok_m], ys_ok, optimize=False)
        cs_all, cmu_c, csd_c = engbayesopt.gp.standardize_y(c_bin)
        cm_c.fit(U_c, cs_all, optimize=False)
    bs_c = acq.noisy_ei_incumbent(om_c)
    cand_c = rng_c.random((2000, 3))
    efi_c = cn.expected_feasible_improvement(om_c, [cm_c], cand_c, bs_c, con_scales=[(cmu_c, csd_c)])
    u_next = cand_c[int(np.argmax(efi_c))]
    sb_c[0] += 1
    v_next = models.hyperparameter_loss(decode_cfg(u_next), R(sb_c[0]))
    U_c = np.vstack([U_c, u_next])
    y_c = np.r_[y_c, v_next]

ok_fin = y_c < 2.0
om_fin, omu_fin, osd_fin = bo.fit_model(U_c[ok_fin], y_c[ok_fin], rng=rng_c)
pred_ok_fin = omu_fin + osd_fin * om_fin.predict(U_c[ok_fin])["mean"]
u_rec_c = U_c[ok_fin][int(np.argmin(pred_ok_fin))]
true_rec_c = models.hyperparameter_loss(decode_cfg(u_rec_c))
target_var_c = float(np.var(y_c[ok_fin]))

ex2_rows = [
    ("A: Raw constant penalty (2.0)", float(np.min(res_a["y"])), true_rec_a, target_var_a, int(np.sum(res_a["y"][40:] >= 2.0))),
    ("B: Adaptive cap (worst_ok + 0.15)", float(np.min(raw_b)), true_rec_b, target_var_b, int(sum(v >= 2.0 for v in raw_b[40:]))),
    ("C: PoF classifier + converged GP", float(np.min(y_c)), true_rec_c, target_var_c, int(np.sum(y_c[40:] >= 2.0))),
]
table(
    ex2_rows,
    ["strategy", "raw min observed loss", "noise-free loss at rec", "surrogate target var", "new diverged/20"],
    fmt="%.4f",
)

# Verify target-variance inflation of Strategy A and superior recommendations of Strategies B and C
assert target_var_a > 2.5 * target_var_b and target_var_a > 3.0 * target_var_c
assert true_rec_b <= true_rec_a and true_rec_c <= true_rec_a
assert float(np.min(raw_b)) < 0.2004 and float(np.min(y_c)) < 0.2004

# %% [markdown]
# ### Interpretation of Exercise 2
# Leaving the two `val_loss = 2.0` cliff values unshielded inside a single stationary GP (Strategy A) inflates the surrogate target variance to $0.1088$ — more than triple that of adaptive capping (down to $0.0343$ under Strategy B) and quadrupling converged-only modeling (down to $0.0271$ under Strategy C) — so Strategy A stalls at raw minimum $0.2004$ with recommended noise-free loss $0.2111$. Removing the spike distortion improves both raw observed minima and denoised noise-free recommendations: adaptive capping (Strategy B) reaches raw minimum $0.1919$ and noise-free recommended loss $0.2039$, while decoupling failure classification from a converged-only objective GP via EFI (Strategy C) achieves the lowest raw observed loss $(0.1893)$ and a noise-free recommended loss of $0.2010$ (within $1.0 \times 10^{-3}$ of the exact $0.2000$ global floor) with zero new diverged runs.
#
# ---
#
# ## Exercise 3: Implement Bagged Regression Trees With Law-of-Total-Variance Uncertainty From Scratch
#
# ### Mathematical Strategy
# Each regression tree splits greedily on the coordinate $j$ and midpoint threshold $\tau$ minimizing child sum of squared errors $n_L \operatorname{Var}(\mathbf{y}_L) + n_R \operatorname{Var}(\mathbf{y}_R)$ subject to `min_leaf = 3`. Crucially, every leaf stores *both* its sample mean $\mu_b = \bar{y}_{\text{leaf}}$ and its within-leaf variance $\sigma_b^2 = \operatorname{Var}(\mathbf{y}_{\text{leaf}})$ so the $B = 25$ bootstrap ensemble aggregates total SMAC uncertainty via $\sigma^2(\mathbf{x}) = B^{-1}\sum_{b=1}^B (\mu_b(\mathbf{x})^2 + \sigma_b^2(\mathbf{x})) - \mu(\mathbf{x})^2$.

# %%
def fit_tree_scratch(X_tr, y_tr, min_leaf: int = 3, depth: int = 0, max_depth: int = 12):
    """Recursive CART regression tree storing (leaf_mean, within_leaf_variance)."""
    if len(y_tr) < 2 * min_leaf or depth >= max_depth or float(np.ptp(y_tr)) == 0.0:
        return ("leaf", float(np.mean(y_tr)), float(np.var(y_tr)))
    best_split = None
    for j in range(X_tr.shape[1]):
        order = np.argsort(X_tr[:, j])
        xs, ys = X_tr[order, j], y_tr[order]
        for k in range(min_leaf, len(y_tr) - min_leaf + 1):
            if xs[k] == xs[k - 1]:
                continue
            sse = float(np.var(ys[:k]) * k + np.var(ys[k:]) * (len(y_tr) - k))
            if best_split is None or sse < best_split[0]:
                best_split = (sse, j, 0.5 * float(xs[k] + xs[k - 1]))
    if best_split is None:
        return ("leaf", float(np.mean(y_tr)), float(np.var(y_tr)))
    _, j_best, thr_best = best_split
    left_m = X_tr[:, j_best] <= thr_best
    right_m = ~left_m
    return (
        "split",
        j_best,
        thr_best,
        fit_tree_scratch(X_tr[left_m], y_tr[left_m], min_leaf, depth + 1, max_depth),
        fit_tree_scratch(X_tr[right_m], y_tr[right_m], min_leaf, depth + 1, max_depth),
    )


def predict_tree_scratch(node, x_one) -> tuple[float, float]:
    while node[0] == "split":
        node = node[3] if x_one[node[1]] <= node[2] else node[4]
    return node[1], node[2]


f_cond3 = lambda u: (u[0] - 0.70) ** 2 + (0.5 * (u[1] - 0.20) ** 2 if u[0] > 0.50 else 0.35) + 0.1 * abs(u[2] - 0.40)

rng_tr = R(0)
X_train = rng_tr.random((90, 3))
y_train = np.array([f_cond3(x) for x in X_train])
X_test = rng_tr.random((60, 3))
y_test = np.array([f_cond3(x) for x in X_test])

# Fit 25 bagged trees from scratch and compare with library RandomForest(max_features=3)
n_trees = 25
rng_bag = R(10)
trees_scratch = []
for _ in range(n_trees):
    boot_idx = rng_bag.integers(0, len(X_train), len(X_train))
    trees_scratch.append(fit_tree_scratch(X_train[boot_idx], y_train[boot_idx], min_leaf=3, max_depth=12))

M_scr = np.empty((n_trees, len(X_test)))
V_scr = np.empty((n_trees, len(X_test)))
for b_i, tr_b in enumerate(trees_scratch):
    for p_i, xp in enumerate(X_test):
        M_scr[b_i, p_i], V_scr[b_i, p_i] = predict_tree_scratch(tr_b, xp)

mean_scr = np.mean(M_scr, axis=0)
std_between_only = np.std(M_scr, axis=0)
std_total_scr = np.sqrt(np.maximum(np.mean(M_scr**2 + V_scr, axis=0) - mean_scr**2, 0.0))

rf_lib = forest.RandomForest(n_trees=25, min_leaf=3, max_depth=12, max_features=3).fit(X_train, y_train, R(10))
pred_lib = rf_lib.predict(X_test)

rmse_scr = float(np.sqrt(np.mean((mean_scr - y_test) ** 2)))
rmse_lib = float(np.sqrt(np.mean((pred_lib["mean"] - y_test) ** 2)))

assert abs(rmse_scr - rmse_lib) < 0.015
assert abs(float(np.mean(std_total_scr)) - float(np.mean(pred_lib["std"]))) < 0.015
assert float(np.mean(std_total_scr)) > 1.02 * float(np.mean(std_between_only))
assert np.all(std_total_scr >= std_between_only - 1e-15)

fig, axes = figure(1, 2, width=7.1, height=3.0)

# Panel (a): Exercise 2 Strategy comparison (noise-free loss at recommendation vs raw min)
strat_labels = ["Const 2.0\n(Strat. A)", "Adapt. Cap\n(Strat. B)", "PoF + GP\n(Strat. C)"]
xp_s = np.arange(3)
raw_mins = [r[1] for r in ex2_rows]
true_recs = [r[2] for r in ex2_rows]
wb = 0.34
axes[0].bar(xp_s - 0.5 * wb, raw_mins, width=wb, color=COLORS["cerulean"], edgecolor="black", lw=0.7, label="Raw min observed")
axes[0].bar(xp_s + 0.5 * wb, true_recs, width=wb, color=COLORS["carmine"], edgecolor="black", lw=0.7, label="Noise-free at rec.")
axes[0].axhline(0.2000, color="black", ls=":", lw=1.2, label="True floor (0.2000)")
axes[0].set_ylim(0.18, 0.225)
axes[0].set_xticks(xp_s)
axes[0].set_xticklabels(strat_labels)
axes[0].set_ylabel("Validation loss")
axes[0].set_title("Ex. 2: Divergence Handling Strategies")
axes[0].legend(loc="upper right", fontsize=7.2)
panel_label(axes[0], "(a)")

# Panel (b): Exercise 3 parity and uncertainty comparison (scratch total std vs naive between-tree std)
order_t = np.argsort(y_test)
axes[1].plot(np.arange(len(y_test)), y_test[order_t], "k--", lw=1.2, label=r"True conditional $f(\mathbf{x})$")
axes[1].plot(np.arange(len(y_test)), mean_scr[order_t], "-", color=COLORS["cobalt"], lw=1.6, label="Scratch forest mean")
axes[1].fill_between(
    np.arange(len(y_test)),
    (mean_scr - 2.0 * std_total_scr)[order_t],
    (mean_scr + 2.0 * std_total_scr)[order_t],
    color=COLORS["ice"], alpha=0.85, label=r"SMAC total $\pm 2\sigma$",
)
axes[1].fill_between(
    np.arange(len(y_test)),
    (mean_scr - 2.0 * std_between_only)[order_t],
    (mean_scr + 2.0 * std_between_only)[order_t],
    color=COLORS["coral"], alpha=0.35, label=r"Between-tree only $\pm 2\sigma$",
)
axes[1].set_xlabel("Sorted test point index")
axes[1].set_ylabel("Response value")
axes[1].set_title("Ex. 3: Total vs. Between-Tree Spread")
axes[1].legend(loc="upper left", fontsize=7.2)
panel_label(axes[1], "(b)", x=0.96, y=0.14, ha="right")

show_figure(fig, "sol14_discrete_and_forest_diagnostics")
print(
    f"Scratch bagged trees (max_features=3): RMSE = {rmse_scr:.4f}, mean total std = {float(np.mean(std_total_scr)):.4f} "
    f"(vs naive between-tree std = {float(np.mean(std_between_only)):.4f})"
)
print(
    f"Library RandomForest (max_features=3): RMSE = {rmse_lib:.4f}, mean total std = {float(np.mean(pred_lib['std'])):.4f}"
)

# %% [markdown]
# ### Interpretation of Exercise 3
# When configured with identical `max_features = 3` (`d = 3`), our pure-NumPy bagged regression tree ensemble matches `forest.RandomForest` closely in both predictive RMSE and total predictive standard deviation. Panel **(b)** illustrates why SMAC's law-of-total-variance formula is essential: the outer blue $\pm 2\sigma$ envelope (which includes within-leaf variance $B^{-1}\sum_b \sigma_b^2$ in every tree) covers the true conditional curve across the step transition, whereas the narrower coral band (between-tree spread alone) underestimates residual leaf heterogeneity.
