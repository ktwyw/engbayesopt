# %% [markdown]
# # 12 · Multi-Objective Optimization
#
# **Course:** *Bayesian Optimization from Scratch in Python* — Part IV: Engineering Extensions  
# **Prerequisites:** [Chapter 05 (The Loop in One Dimension)](05_the_loop_in_one_dimension.ipynb), Gaussian process posteriors, Monte Carlo integration  
# **Estimated Study Time:** 65 minutes
#
# ---
#
# ## 1. Learning Objectives and Engineering Context
#
# Chemical reactor engineers maximize single-pass conversion while minimizing noble-metal catalyst cost; aerospace structural designers minimize airframe mass while minimizing peak compliance; machine-learning engineers minimize validation error while minimizing inference latency. Whenever two or more physical objectives conflict, no single input $\mathbf{x}$ optimizes all criteria simultaneously. Instead, the engineering deliverable is the *Pareto optimal set* of non-dominated designs — every design for which improving one objective strictly degrades at least one other — enabling downstream decision-makers to inspect quantitative trade-offs before committing capital.
#
# Mapping a multi-objective trade-off curve under an expensive evaluation budget requires either (i) a set-valued quality metric whose expected improvement guides one GP per objective toward uncovered gaps along the front, or (ii) a randomized scalarization family capable of reaching both convex and non-convex regions of the front.
#
# ### Learning Objectives
# By the end of this chapter, you will be able to:
# - **Conceptual & Mathematical:** Define Pareto dominance $\mathbf{y} \prec \mathbf{y}'$, derive exact 2-D staircase hypervolume integration and reference-filtered Monte Carlo hypervolume, explain why failing to filter points outside the reference vector $\mathbf{r}$ corrupts the Monte Carlo bounding box, and formulate Expected Hypervolume Improvement (EHVI) alongside ParEGO's augmented Chebyshev scalarization.
# - **Algorithmic:** Implement Pareto filtering, 2-D staircase hypervolume, reference-filtered Monte Carlo hypervolume in $M$ dimensions, and augmented Chebyshev scalarization from scratch in NumPy and verify them against `engbayesopt.multiobjective`.
# - **Verification & Engineering Application:** Benchmark EHVI on the analytical ZDT1 front, and warm-start a 15-step sequential multi-objective campaign directly from the 25 historical reactor runs in `catalyst_pareto.csv` (`X0`, `Y0`) to expand the 25-run front to 40 runs.

# %% [markdown]
# ## 2. Physical Principles and Mathematical Formulation
#
# ### 2.1 Pareto Dominance and the Hypervolume Indicator
# All $M$ objectives are cast in minimization form $\mathbf{f}(\mathbf{x}) = [f_1(\mathbf{x}), \dots, f_M(\mathbf{x})]^{\top} \in \mathbb{R}^M$ (so maximizing conversion $C$ becomes minimizing $f_1 = -C$ in standard form). An outcome vector $\mathbf{y} \in \mathbb{R}^M$ *Pareto-dominates* $\mathbf{y}' \in \mathbb{R}^M$, written $\mathbf{y} \prec \mathbf{y}'$, if and only if it is no worse in every objective and strictly better in at least one:
#
# $$\mathbf{y} \prec \mathbf{y}' \iff \left(\forall j \in \{1,\dots,M\},  y_j \le y_j'\right)  \land  \left(\exists k \in \{1,\dots,M\},  y_k < y_k'\right)$$
#
# Given finite observations $\mathbf{Y}_n = \{\mathbf{y}_1, \dots, \mathbf{y}_n\}$, the empirical Pareto front is $\mathcal{P}_n = \{\mathbf{y} \in \mathbf{Y}_n : \nexists \mathbf{y}' \in \mathbf{Y}_n \text{ with } \mathbf{y}' \prec \mathbf{y}\}$. To measure both proximity to the true front and spread along it with a single strictly Pareto-compliant scalar, fix a worst-acceptable *reference point* $\mathbf{r} \in \mathbb{R}^M$. The hypervolume indicator $\operatorname{HV}(\mathbf{Y}_n, \mathbf{r})$ is the Lebesgue measure of the region dominated by $\mathbf{Y}_n$ and bounded strictly above by $\mathbf{r}$:
#
# $$\operatorname{HV}(\mathbf{Y}_n, \mathbf{r}) = \lambda_M\left(\bigcup_{\mathbf{y} \in \mathcal{P}_{\mathbf{r}}} [\mathbf{y}, \mathbf{r}]\right), \qquad \mathcal{P}_{\mathbf{r}} = \operatorname{Pareto}\left(\{\mathbf{y} \in \mathbf{Y}_n : \mathbf{y} < \mathbf{r} \text{ componentwise}\}\right)$$
#
# - **Exact 2-D staircase integration $(M = 2)$:** Sorting $\mathcal{P}_{\mathbf{r}} = \{\mathbf{y}_{(1)}, \dots, \mathbf{y}_{(K)}\}$ in strictly increasing order of $y_{(1),1} < y_{(2),1} < \dots < y_{(K),1}$ forces $y_{(1),2} > y_{(2),2} > \dots > y_{(K),2}$ (otherwise one point would dominate another). Partitioning the union of rectangles into horizontal strips yields the exact $O(K \log K)$ staircase sum:
#
# $$\operatorname{HV}_2(\mathbf{Y}_n, \mathbf{r}) = \sum_{i=1}^{K} \left(r_1 - y_{(i),1}\right)\left(y_{\text{prev},2} - y_{(i),2}\right), \qquad y_{\text{prev},2} = \begin{cases} r_2, & i = 1 \\ y_{(i-1),2}, & i > 1 \end{cases}$$
#
# - **Reference-filtered Monte Carlo integration $(M \ge 2)$:** Let $l_j = \min_{\mathbf{y} \in \mathcal{P}_{\mathbf{r}}} y_j$ for $j = 1,\dots,M$. Every point in $\mathcal{P}_{\mathbf{r}}$ satisfies $l_j \le y_j < r_j$, so the hypervolume union lies strictly inside the tight bounding box $\mathcal{B} = [\mathbf{l}, \mathbf{r}]$ of positive volume $V_{\mathcal{B}} = \prod_{j=1}^M (r_j - l_j) > 0$. Drawing $S$ uniform samples $\mathbf{u}^{(s)} \sim \mathcal{U}(\mathcal{B})$ gives $\widehat{\operatorname{HV}}_S = V_{\mathcal{B}} S^{-1} \sum_{s=1}^S \mathbb{I}[\exists \mathbf{y} \in \mathcal{P}_{\mathbf{r}} : \mathbf{y} \le \mathbf{u}^{(s)}]$.
#   - **Why pre-filtering $\mathbf{y} < \mathbf{r}$ before forming $\mathbf{l}$ is essential:** Any observation $\mathbf{y}^{\text{out}}$ violating $y_k^{\text{out}} \ge r_k$ contributes *zero* dominated measure inside $(-\infty, \mathbf{r}]$. If $\mathbf{y}^{\text{out}}$ is not discarded first, two corruptions occur: (1) if $y_j^{\text{out}} \ll \min_{\mathbf{y} \in \mathcal{P}_{\mathbf{r}}} y_j$ in another coordinate $j \neq k$, $\mathbf{l}$ stretches wildly outward, inflating $V_{\mathcal{B}}$ and Monte Carlo variance while counting spurious volume if $\mathbf{y}^{\text{out}}$ is retained in dominance tests; (2) if all points violate $y_k \ge r_k$, $r_k - l_k$ can even become negative, returning an unphysical negative volume.
#
# ### 2.2 Expected Hypervolume Improvement (EHVI)
# Fitting $M$ independent GPs (tracking standardization scales $(\bar{y}_j, s_{y_j})$ per objective) yields a joint predictive distribution $\mathbf{f}(\mathbf{x}) \mid \mathcal{D}_n \sim \mathcal{N}(\boldsymbol{\mu}(\mathbf{x}), \operatorname{diag}(\boldsymbol{\sigma}^2(\mathbf{x})))$. Expected Hypervolume Improvement scores each candidate $\mathbf{x}$ by the expected expansion of the dominated region:
#
# $$\operatorname{EHVI}(\mathbf{x}) = \mathbb{E}\left[\operatorname{HV}\left(\mathcal{P}_{\mathbf{r}} \cup \{\mathbf{f}(\mathbf{x})\}, \mathbf{r}\right) - \operatorname{HV}\left(\mathcal{P}_{\mathbf{r}}, \mathbf{r}\right) \mid \mathcal{D}_n\right]$$
#
# In 2-D, `multiobjective.ehvi_mc` evaluates the exact staircase difference across $N_{\text{MC}}$ posterior fantasy draws; for $M \ge 3$, it pre-samples a single shared common-random-numbers (CRN) grid of undominated points inside $[\mathbf{l}, \mathbf{r}]$ so dominated fantasy draws produce identically zero increment without independent MC noise.
#
# ### 2.3 ParEGO Augmented Chebyshev Scalarization
# Because EHVI scales steeply with $M$, Knowles (2006) proposed ParEGO: at each iteration, normalize observed objectives onto $[0, 1]^M$ via $\tilde{y}_{i,j} = (y_{i,j} - y_{j,\min}) / (y_{j,\max} - y_{j,\min})$, draw a random weight vector $\mathbf{w} \in \Delta^{M-1}$ $(\sum_{j=1}^M w_j = 1, w_j \ge 0)$, form the augmented Chebyshev (Tchebycheff) scalar target
#
# $$s_{\mathbf{w}}(\tilde{\mathbf{y}}) = \max_{1 \le j \le M} w_j \tilde{y}_j + \rho \sum_{j=1}^M w_j \tilde{y}_j, \qquad \rho = 0.05$$
#
# fit a single GP to $\{(\mathbf{u}_i, s_{\mathbf{w}}(\tilde{\mathbf{y}}_i))\}_{i=1}^n$, and maximize standard single-objective $\operatorname{EI}$. Unlike pure linear weighting $(\sum_j w_j \tilde{y}_j)$, whose flat hyperplanes cannot touch points inside non-convex Pareto dents, the $\max_j w_j \tilde{y}_j$ corner reaches every Pareto-optimal point regardless of front convexity; adding the small linear tilt $\rho = 0.05$ breaks flat ties along the axes so weakly dominated points are strictly penalized.
#
# | Symbol | Meaning | Units / Domain |
# | :--- | :--- | :--- |
# | $M$ | Number of conflicting minimization objectives | Integer $(M \ge 2)$ |
# | $\mathbf{y} \prec \mathbf{y}'$ | Strict Pareto dominance (where $y_j \le y_j'$ for every objective and $y_k < y_k'$ for at least one index) | Boolean relation on $\mathbb{R}^M$ |
# | $\mathbf{r}$ | Worst-acceptable hypervolume reference vector | Objective units $(\mathbb{R}^M)$ |
# | $\mathcal{P}_{\mathbf{r}}$ | Non-dominated subset of observations satisfying $\mathbf{y} < \mathbf{r}$ | Finite subset of $\mathbb{R}^M$ |
# | $\operatorname{HV}(\mathbf{Y}, \mathbf{r})$ | Dominated Lebesgue measure bounded above by $\mathbf{r}$ | Product of objective units |
# | $\operatorname{EHVI}(\mathbf{x})$ | Expected hypervolume increment from evaluating $\mathbf{x}$ | Product of objective units $(\ge 0)$ |
# | $s_{\mathbf{w}}(\tilde{\mathbf{y}})$ | ParEGO augmented Chebyshev scalarization $(\rho = 0.05)$ | Dimensionless scalar |

# %% [markdown]
# ## 3. Inside the Algorithm: Step-by-Step Verification and Numerical Watch-Outs
#
# We implement Pareto dominance filtering, exact 2-D staircase hypervolume, reference-filtered Monte Carlo hypervolume, and augmented Chebyshev scalarization from scratch in NumPy, and verify three properties:
# 1. Exact agreement between our from-scratch 2-D staircase integration and `multiobjective.hypervolume_2d`, and $O(S^{-1/2})$ agreement with `multiobjective.hypervolume_mc`.
# 2. Inserting an out-of-reference outlier $\mathbf{y}^{\text{out}} = [-7.5, 3.0]$ (having $y_2^{\text{out}} = 3.0 > r_2 = 2.5$ outside the reference box) leaves the true hypervolume completely invariant (`0.0` change), whereas an unfiltered naive MC box that includes $\mathbf{y}^{\text{out}}$ in $\mathbf{l} = \min \mathbf{Y}$ inflates the sampling box volume by $4\times$.
# 3. On a non-convex Pareto arc $y_2 = (1 - y_1^{1/2})^2$ vs. $y_2 = 1 - y_1^2$ (concave under minimization), linear scalarization $\mathbf{w}^{\top}\mathbf{y}$ can only minimize at the two endpoints for *every* weight $w_1 \in (0, 1)$, whereas augmented Chebyshev $(\rho = 0.05)$ recovers interior non-convex Pareto points cleanly.
#
# > **Numerical Watch-Outs:**
# > - **Reference-point filtering order:** Always filter `P = Y[(Y < ref).all(axis=1)]` *before* computing `lo = P.min(axis=0)` or running dominance checks in hypervolume routines; an outlier with $y_1 \ll 0$ and $y_2 > r_2$ is non-dominated in $\mathbf{Y}$ yet contributes zero volume below $\mathbf{r}$.
# > - **Sign convention for mixed max/min objectives:** `engbayesopt.multiobjective` minimizes every column of `Y`. When maximizing catalyst conversion $C \in [0, 1]$, negate $f_1 = -C$ and choose $r_1 = 0.0$ (corresponding to $0\%$ conversion) so $f_1 < r_1$ means $C > 0$.
# > - **Fixed reference point across comparisons:** `parego` and `ehvi_loop` set an internal reference from `Y.max(axis=0)` at initialization; when comparing two multi-objective runs externally, always pass an explicit common `ref` vector to `hypervolume_2d`.

# %%
from engbayesopt import bayesopt as bo, benchmarks as bm, datasets, models, multiobjective as mo


def pareto_mask_scratch(Y_arr: np.ndarray) -> np.ndarray:
    """Boolean mask of non-dominated rows under minimization."""
    Ya = np.atleast_2d(np.asarray(Y_arr, float))
    n = len(Ya)
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        if keep[i]:
            dom = np.all(Ya <= Ya[i], axis=1) & np.any(Ya < Ya[i], axis=1)
            keep[i] = not bool(np.any(dom))
    return keep


def hv2d_scratch(Y_arr: np.ndarray, ref_pt) -> float:
    """Exact 2-D hypervolume via reference filtering and sorted staircase strips."""
    Ya = np.atleast_2d(np.asarray(Y_arr, float))
    rv = np.asarray(ref_pt, float)
    P = Ya[np.all(Ya < rv, axis=1)]
    if len(P) == 0:
        return 0.0
    P = P[pareto_mask_scratch(P)]
    P = P[np.argsort(P[:, 0])]
    area = 0.0
    y2_prev = float(rv[1])
    for y1_i, y2_i in P:
        area += (float(rv[0]) - float(y1_i)) * (y2_prev - float(y2_i))
        y2_prev = float(y2_i)
    return float(area)


def hvmc_filtered_scratch(Y_arr: np.ndarray, ref_pt, rng, n_samples: int = 40000) -> float:
    """Reference-filtered Monte Carlo hypervolume in M dimensions."""
    Ya = np.atleast_2d(np.asarray(Y_arr, float))
    rv = np.asarray(ref_pt, float)
    P = Ya[np.all(Ya < rv, axis=1)]
    if len(P) == 0:
        return 0.0
    P = P[pareto_mask_scratch(P)]
    lo = P.min(axis=0)
    vol = float(np.prod(rv - lo))
    pts = lo + rng.random((n_samples, Ya.shape[1])) * (rv - lo)
    dom = np.zeros(n_samples, dtype=bool)
    for p in P:
        dom |= np.all(pts >= p, axis=1)
    return float(dom.mean() * vol)


# 1. Verify Pareto mask, exact 2-D staircase HV, and filtered MC HV
rng_v = R(0)
Y_demo = rng_v.random((35, 2)) * 2.0
Y_demo[:, 1] = 2.0 - 0.75 * Y_demo[:, 0] + 0.45 * rng_v.random(35)
ref_demo = np.array([2.5, 2.5])

assert np.array_equal(pareto_mask_scratch(Y_demo), mo.pareto_mask(Y_demo))
hv_exact = hv2d_scratch(Y_demo, ref_demo)
hv_lib = mo.hypervolume_2d(Y_demo, ref_demo)
hv_mc_s = hvmc_filtered_scratch(Y_demo, ref_demo, R(1), n_samples=60000)
hv_mc_lib = mo.hypervolume_mc(Y_demo, ref_demo, R(1), n=60000)

assert abs(hv_exact - hv_lib) < 1e-14
assert abs(hv_mc_s - hv_mc_lib) < 1e-14
assert abs(hv_mc_s - hv_exact) < 1.5e-2

# 2. Demonstrate why failing to filter points outside ref corrupts naive MC bounding boxes
Y_with_outlier = np.vstack([Y_demo, np.array([-7.5, 3.0])])  # y2 = 3.0 > ref[1] = 2.5 -> zero true HV gain
assert abs(hv2d_scratch(Y_with_outlier, ref_demo) - hv_exact) < 1e-14
assert abs(hvmc_filtered_scratch(Y_with_outlier, ref_demo, R(2), 40000) - hv_exact) < 2e-2

# Naive unfiltered MC bug: lo = Y.min(0) = [-5.0, ...] stretches box and countspts >= [-5, 3] (or inflates box variance)
lo_bug = Y_with_outlier.min(axis=0)
box_vol_bug = float(np.prod(ref_demo - lo_bug))
box_vol_clean = float(np.prod(ref_demo - Y_demo[np.all(Y_demo < ref_demo, axis=1)].min(axis=0)))
assert box_vol_bug > 3.5 * box_vol_clean  # bounding-box volume inflated more than 3.5x by a single irrelevant outlier

# 3. Verify augmented Chebyshev reaches interior of a non-convex (concave) Pareto front y2 = 1 - y1^2
t_front = np.linspace(0.0, 1.0, 501)
Y_concave = np.column_stack([t_front, 1.0 - t_front**2])
w_mid = np.array([0.5, 0.5])
idx_linear = int(np.argmin(Y_concave @ w_mid))
s_cheb = np.max(w_mid * Y_concave, axis=1) + 0.05 * (Y_concave @ w_mid)
assert float(np.max(np.abs(s_cheb - mo.chebyshev_scalarization(Y_concave, w_mid, rho=0.05)))) < 1e-15
idx_cheb = int(np.argmin(s_cheb))

assert t_front[idx_linear] in (0.0, 1.0)  # linear sum misses the entire interior of the concave front
assert 0.55 < t_front[idx_cheb] < 0.68  # augmented Chebyshev cleanly selects the interior trade-off point

print(
    f"2-D HV exact={hv_exact:.4f} vs filtered MC={hv_mc_s:.4f} | "
    f"Outlier invariance check: HV(Y U outlier)={hv2d_scratch(Y_with_outlier, ref_demo):.4f} "
    f"(unfiltered box volume inflated {box_vol_bug / box_vol_clean:.2f}x)"
)
print(
    f"Concave front interior test (w=[0.5, 0.5]): linear min at y1={t_front[idx_linear]:.2f}, "
    f"augmented Chebyshev min at y1={t_front[idx_cheb]:.3f}"
)

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# ### 4.1 Analytical Verification on ZDT1 (`ehvi_loop` vs. Exact Convex Front)
# Before tackling noisy experimental data, we verify `multiobjective.ehvi_loop` on the 2-input ZDT1 benchmark (where $f_1(\mathbf{x}) = x_1$ and $f_2(\mathbf{x}) = g(\mathbf{x})(1 - \sqrt{f_1/g})$ with $g(\mathbf{x}) = 1 + 9 x_2$, whose exact global Pareto front is $f_2 = 1 - \sqrt{f_1}$ at $x_2 = 0$ on the boundary). Using $n_{\text{init}} = 6$ and $n_{\text{iter}} = 16$ (22 evaluations total), we compare the discovered Pareto set and hypervolume convergence against the analytical front (Figure 1).

# %%
zdt2 = lambda x: mo.zdt1(x)[:2]
res_zdt = mo.ehvi_loop(zdt2, [(0.0, 1.0)] * 2, 2, n_init=6, n_iter=16, rng=R(2), n_cand=200)
zdt_true_front = mo.zdt1_front(300)
ref_zdt = np.array([1.2, 2.5])

hv_zdt_init = mo.hypervolume_2d(res_zdt["Y"][:6], ref_zdt)
hv_zdt_final = mo.hypervolume_2d(res_zdt["Y"], ref_zdt)
hv_zdt_ideal = mo.hypervolume_2d(zdt_true_front, ref_zdt)
hv_zdt_curve = [mo.hypervolume_2d(res_zdt["Y"][: k], ref_zdt) for k in range(6, len(res_zdt["Y"]) + 1)]

assert hv_zdt_final > 0.90 * hv_zdt_ideal
assert int(res_zdt["pareto"].sum()) >= 7

fig, axes = figure(1, 2, width=7.1, height=3.0)
axes[0].plot(zdt_true_front[:, 0], zdt_true_front[:, 1], "k--", lw=1.3, label=r"Exact front $1 - \sqrt{f_1}$")
axes[0].scatter(res_zdt["Y"][:6, 0], res_zdt["Y"][:6, 1], c="#888888", s=30, label="Initial 6 LHS")
axes[0].scatter(
    res_zdt["Y"][6:, 0], res_zdt["Y"][6:, 1],
    c=COLORS["cobalt"], edgecolor="white", s=36, lw=0.6, zorder=3, label="16 EHVI queries",
)
P_zdt = res_zdt["Y"][res_zdt["pareto"]]
P_zdt = P_zdt[np.argsort(P_zdt[:, 0])]
axes[0].scatter(
    P_zdt[:, 0], P_zdt[:, 1], facecolors="none", edgecolors=COLORS["carmine"], s=85, lw=1.4, zorder=4, label="Empirical Pareto",
)
axes[0].set_xlim(-0.03, 1.15)
axes[0].set_ylim(-0.05, 2.6)
axes[0].set_xlabel(r"Objective $f_1(\mathbf{x})$")
axes[0].set_ylabel(r"Objective $f_2(\mathbf{x})$")
axes[0].set_title("EHVI on 2-D ZDT1 (22 Evaluations)")
axes[0].legend(loc="upper right", fontsize=7.5)
panel_label(axes[0], "(a)")

axes[1].plot(np.arange(6, 23), hv_zdt_curve, "-o", color=COLORS["cobalt"], ms=4, lw=1.7, label="EHVI hypervolume")
axes[1].axhline(hv_zdt_ideal, color=COLORS["carmine"], ls=":", lw=1.4, label=f"Exact front HV ({hv_zdt_ideal:.3f})")
axes[1].set_xlabel("Cumulative evaluations")
axes[1].set_ylabel("Hypervolume at ref = (1.2, 2.5)")
axes[1].set_title("Hypervolume Convergence Toward Ideal")
axes[1].legend(loc="lower right", fontsize=7.8)
panel_label(axes[1], "(b)")

show_figure(fig, "ch12_zdt1_ehvi")
print(
    f"ZDT1 HV at ref=(1.2, 2.5): initial 6 runs = {hv_zdt_init:.4f} -> after 16 EHVI steps = {hv_zdt_final:.4f} "
    f"({100.0 * hv_zdt_final / hv_zdt_ideal:.1f}% of exact front HV {hv_zdt_ideal:.4f})"
)

# %% [markdown]
# ### 4.2 Warm-Starting Catalyst Trade-Off Mapping from `catalyst_pareto.csv`
# We now load the 25 logged reactor experiments in `datasets.path("catalyst_pareto.csv")` over normalized catalyst loading, temperature, and residence time. Each experiment reports `conversion` (to be maximized) and `cost` (to be minimized), which we map to minimization coordinates $\mathbf{y} = [-\text{conversion}, \text{cost}]^{\top}$ with engineering reference point $\mathbf{r} = [0.0, 1.2]$ (representing zero conversion and a maximum tolerable cost of $1.2$ units). Rather than starting from scratch, we warm-start `multiobjective.ehvi_loop` directly from all 25 logged experiments (`X0=X0_cat`, `Y0=Y0_cat`) for $n_{\text{iter}} = 15$ sequential evaluations (40 runs total), and plot the expanded Pareto staircase in physical `(conversion, cost)` coordinates (Figure 2).

# %%
cat_df = pd.read_csv(datasets.path("catalyst_pareto.csv"), comment="#")
X0_cat = cat_df[["loading", "temperature", "residence"]].to_numpy()
Y0_cat = np.column_stack([-cat_df["conversion"].to_numpy(), cat_df["cost"].to_numpy()])
ref_cat = np.array([0.0, 1.2])

assert len(cat_df) == 25
mask0_cat = mo.pareto_mask(Y0_cat)
hv0_cat = mo.hypervolume_2d(Y0_cat, ref_cat)

cat_seed = [200]


def f_catalyst_noisy(x):
    cat_seed[0] += 1
    return models.catalyst(x, R(cat_seed[0]))


res_cat = mo.ehvi_loop(
    f_catalyst_noisy,
    models.CATALYST_BOUNDS,
    n_obj=2,
    n_iter=15,
    rng=R(12),
    n_cand=250,
    X0=X0_cat,
    Y0=Y0_cat,
)

assert len(res_cat["Y"]) == 40  # 25 logged + 15 warm-started EHVI runs
hv_cat_prog = np.array([mo.hypervolume_2d(res_cat["Y"][: k], ref_cat) for k in range(25, 41)])
hv_final_cat = float(hv_cat_prog[-1])
n_pareto_init = int(mask0_cat.sum())
n_pareto_final = int(res_cat["pareto"].sum())

assert hv_final_cat > hv0_cat + 0.04
assert n_pareto_final > n_pareto_init

# Prepare physical coordinates (conversion = -Y[:, 0], cost = Y[:, 1]) and Pareto staircases up to ref (0.0, 1.2)
P0_min = Y0_cat[mask0_cat]
P0_min = P0_min[np.argsort(P0_min[:, 0])]  # sorted by -conversion ascending => conversion descending
P1_min = res_cat["Y"][res_cat["pareto"]]
P1_min = P1_min[np.argsort(P1_min[:, 0])]

fig, axes = figure(1, 2, width=7.2, height=3.1)

# Panel (a): Physical (conversion, cost) scatter + initial vs expanded Pareto staircases
axes[0].scatter(
    cat_df["conversion"], cat_df["cost"],
    c="#8a8a8a", s=28, alpha=0.85, label="25 logged CSV runs",
)
axes[0].scatter(
    -res_cat["Y"][25:, 0], res_cat["Y"][25:, 1],
    c=COLORS["cobalt"], edgecolor="white", s=42, lw=0.6, zorder=3, label="15 warm-start EHVI runs",
)
# Staircase in (conversion, cost): as conversion decreases toward 0, cost steps down
axes[0].step(
    np.r_[-P0_min[:, 0], 0.0], np.r_[P0_min[:, 1], ref_cat[1]],
    where="post", color=COLORS["cerulean"], ls="--", lw=1.4, label=f"Initial front ({n_pareto_init} pts)",
)
axes[0].step(
    np.r_[-P1_min[:, 0], 0.0], np.r_[P1_min[:, 1], ref_cat[1]],
    where="post", color=COLORS["carmine"], lw=1.8, zorder=4, label=f"40-run front ({n_pareto_final} pts)",
)
axes[0].scatter(
    -P1_min[:, 0], P1_min[:, 1],
    facecolors="none", edgecolors=COLORS["carmine"], s=76, lw=1.3, zorder=5,
)
axes[0].set_xlim(0.0, 1.0)
axes[0].set_ylim(0.18, 1.22)
axes[0].set_xlabel("Single-pass conversion (maximize)")
axes[0].set_ylabel("Normalized catalyst cost (minimize)")
axes[0].set_title("Warm-Started Catalyst Pareto Expansion")
axes[0].legend(loc="upper left", fontsize=7.2)
panel_label(axes[0], "(a)", x=0.96, y=0.14, ha="right")

# Panel (b): Hypervolume progression from logged run 25 through run 40
runs_cat = np.arange(25, 41)
axes[1].plot(runs_cat, hv_cat_prog, "-o", color=COLORS["carmine"], ms=4.2, lw=1.8, label="Warm-started EHVI")
axes[1].axhline(hv0_cat, color="#666666", ls="--", lw=1.1, label=f"25-run logged HV ({hv0_cat:.4f})")
axes[1].set_xlabel("Catalyst evaluations (25 logged + 15 EHVI)")
axes[1].set_ylabel("Hypervolume at ref = (0.0, 1.2)")
axes[1].set_title("Catalyst Hypervolume Growth")
axes[1].legend(loc="lower right", fontsize=7.8)
panel_label(axes[1], "(b)")

show_figure(fig, "ch12_catalyst_pareto")
print(
    f"Logged 25 runs: {n_pareto_init} Pareto points, HV={hv0_cat:.4f} (max conversion={cat_df['conversion'].max():.4f}, min cost={cat_df['cost'].min():.4f})"
)
print(
    f"Expanded 40 runs (25 logged + 15 EHVI): {n_pareto_final} Pareto points, HV={hv_final_cat:.4f} "
    f"(max conversion={float((-res_cat['Y'][:, 0]).max()):.4f}, min cost={float(res_cat['Y'][:, 1].min()):.4f})"
)

# %% [markdown]
# ### How to Read Figures 1 and 2
# - **Figure 1 (`ch12_zdt1_ehvi`):** Panel **(a)** shows 6 initial LHS evaluations (grey circles) and 16 sequential `ehvi_loop` evaluations (blue circles) against the analytical convex ZDT1 front $f_2 = 1 - \sqrt{f_1}$ (black dashed curve). Red open circles mark the non-dominated subset, which spreads evenly from $f_1 = 0$ to $f_1 = 1$ rather than crowding a single scalar optimum. Panel **(b)** confirms rapid monotone convergence past $90\%$ of the exact analytical front hypervolume within 22 total function calls.
# - **Figure 2 (`ch12_catalyst_pareto`):** Panel **(a)** plots physical catalyst performance (`conversion` on the horizontal axis to maximize, `cost` on the vertical axis to minimize). Grey markers are the 25 historical runs loaded from `catalyst_pareto.csv` (dashed blue Pareto staircase, 11 non-dominated runs); solid blue circles are the 15 sequential `ehvi_loop` proposals warm-started via `X0, Y0`, pushing the red 40-run Pareto staircase outward into both the high-conversion corner (up to $0.8643$ conversion) and the low-cost corner (down to $0.2253$ cost) while filling the intermediate knee. Panel **(b)** tracks the corresponding monotone hypervolume expansion at reference $\mathbf{r} = [0.0, 1.2]$ from $0.5762$ at run 25 to $0.6280$ at run 40.

# %% [markdown]
# ## 5. Summary and Self-Check Questions
#
# ### Key Takeaways
# 1. **Pareto compliance of hypervolume:** Hypervolume strictly increases whenever a new observation dominates previously uncovered objective space below $\mathbf{r}$, making Expected Hypervolume Improvement a principled multi-objective generalization of Expected Improvement.
# 2. **Reference filtering before Monte Carlo bounding boxes:** Out-of-reference observations $(\mathbf{y} \not< \mathbf{r})$ must be removed *before* forming the Monte Carlo sampling box $[\mathbf{l}, \mathbf{r}]$ so outliers cannot distort box dimensions or dominance counts.
# 3. **EHVI vs. ParEGO trade-off:** EHVI fits $M$ independent GPs and targets front gaps directly for small objective counts $(M \in \{2, 3\})$, whereas ParEGO's randomized augmented Chebyshev scalarization $(\rho = 0.05)$ requires only one scalar GP fit per step and reaches non-convex fronts cleanly.
#
# ### Self-Check Questions
# > **Question 1:** Why does ParEGO use $\max_j w_j \tilde{y}_j + \rho \sum_j w_j \tilde{y}_j$ with $\rho = 0.05$ instead of either pure linear scalarization $\sum_j w_j \tilde{y}_j$ or pure Chebyshev $\max_j w_j \tilde{y}_j$ $(\rho = 0)$?  
# > **Answer:** Pure linear scalarization has flat hyperplane level sets whose supporting tangents can never touch points inside non-convex (concave under minimization) dents of a Pareto front. Pure Chebyshev $(\rho = 0)$ has right-angle L-shaped level sets that reach non-convex dents, but its flat axis-parallel edges assign identical scalar values to weakly dominated points (for example, $[0.4, 0.5]$ and $[0.4, 0.4]$ under weights $[0.8, 0.2]$ on the normalized cube). Adding $\rho \sum_j w_j \tilde{y}_j$ tilts the L-edges slightly so strict Pareto improvements always strictly decrease $s_{\mathbf{w}}(\tilde{\mathbf{y}})$.
#
# > **Question 2:** Suppose an observation has $\mathbf{y} = [-0.95, 1.45]$ while the reference point is $\mathbf{r} = [0.0, 1.20]$. How much hypervolume does $\mathbf{y}$ contribute to $\operatorname{HV}(\mathbf{Y}, \mathbf{r})$, and what happens if $\mathbf{y}$ is left inside the bounding-box calculation `lo = Y.min(axis=0)`?  
# > **Answer:** Because $y_2 = 1.45 > r_2 = 1.20$, the rectangle $[\mathbf{y}, \mathbf{r}]$ is empty in coordinate 2, so $\mathbf{y}$ contributes *zero* hypervolume below $\mathbf{r}$. Leaving $\mathbf{y}$ inside `Y.min(axis=0)` pulls $l_1$ down to ${-0.95}$, expanding the Monte Carlo sampling box into regions where no valid point dominates up to $\mathbf{r}$ and inflating sampling variance (or, if all points exceed $r_2$, making $r_2 - l_2 < 0$ unphysically).

# %% [markdown]
# ## 6. Exercises
#
# Complete worked solutions with self-verifying assertions and figures are provided in [Worked Solutions](../solutions/12_solutions.ipynb).
#
# 1. **Warm-Started EHVI vs. Warm-Started ParEGO on `catalyst_pareto.csv`:** Starting from the 25 logged runs in `catalyst_pareto.csv`, compare `multiobjective.ehvi_loop` and `multiobjective.parego` for $n_{\text{iter}} = 10$ sequential evaluations across 3 random seeds (`R(10)` through `R(12)`), evaluating hypervolume consistently at the fixed reference $\mathbf{r} = [0.0, 1.2]$. Compare median final hypervolume, median Pareto-set cardinality, and wall-clock runtime.
# 2. **Normalized Ideal-Point Knee Selection on the Expanded Catalyst Front:** From the 35-run warm-started catalyst Pareto front, normalize the non-dominated objective vectors onto $[0, 1]^2$ using the front's empirical nadir and utopian bounds, locate the *knee design* minimizing Euclidean distance to the utopian origin $(0, 0)$, and report its physical operating inputs `(loading, temperature, residence)` alongside its noise-free conversion and cost.
# 3. **3-Objective Extruded Hypervolume Identity Check:** Construct a 2-D non-dominated set $\mathbf{Y}_2 \in \mathbb{R}^{4 \times 2}$ below $\mathbf{r}_2 = [4.0, 4.0]$ and extrude it into 3-D by appending a constant third objective $y_{i,3} = c_3 = 1.0$ with reference $\mathbf{r}_3 = [4.0, 4.0, 3.0]$ (plus an out-of-reference outlier at $[-2.0, 0.5, 3.8]$ outside the third coordinate). Implement 3-D reference-filtered Monte Carlo hypervolume from scratch and verify that it equals the exact extruded analytical prism volume $(r_{3,3} - c_3) \operatorname{HV}_2(\mathbf{Y}_2, \mathbf{r}_2)$ within $1\%$ relative error while rejecting the outlier.
