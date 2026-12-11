# %% [markdown]
# # Solutions · 16 — Bayesian Optimization versus Designed Experiments
#
# Worked quantitative solutions to the three exercises in [Chapter 16](../notebooks/16_bayesian_optimisation_versus_designed_experiments.ipynb), with self-verifying numerical assertions and the publication figure `sol16_hybrid_screening_bo`.

# %%
from engbayesopt import (
    baselines,
    bayesopt as bo,
    benchmarks as bm,
    models,
    optim,
)


def coded_to_physical(U, bounds) -> np.ndarray:
    lo = np.array([b[0] for b in bounds], float)
    hi = np.array([b[1] for b in bounds], float)
    return 0.5 * (lo + hi) + 0.5 * (hi - lo) * np.asarray(U, float)


def face_centered_ccd(k: int, n_center: int = 1, alpha: float = 1.0) -> np.ndarray:
    grids = np.meshgrid(*([(-1.0, 1.0)] * k), indexing="ij")
    cube = np.column_stack([g.ravel() for g in grids])
    axial = np.vstack([alpha * np.eye(k), -alpha * np.eye(k)])
    return np.vstack([cube, axial, np.zeros((n_center, k), float)])


def quadratic_vandermonde(U) -> np.ndarray:
    U_arr = np.atleast_2d(np.asarray(U, float))
    n_obs, k = U_arr.shape
    cols = [np.ones(n_obs)] + [U_arr[:, j] for j in range(k)]
    for i in range(k):
        for j in range(i + 1, k):
            cols.append(U_arr[:, i] * U_arr[:, j])
    for j in range(k):
        cols.append(U_arr[:, j] ** 2)
    return np.column_stack(cols)


def fit_and_maximise_rsm(U, y) -> np.ndarray:
    U_arr = np.atleast_2d(np.asarray(U, float))
    _, k = U_arr.shape
    X_des = quadratic_vandermonde(U_arr)
    beta, _, _, _ = np.linalg.lstsq(X_des, y, rcond=None)
    b_lin = beta[1 : 1 + k]
    B_mat = np.zeros((k, k), float)
    idx = 1 + k
    for i in range(k):
        for j in range(i + 1, k):
            B_mat[i, j] = B_mat[j, i] = 0.5 * beta[idx]
            idx += 1
    for j in range(k):
        B_mat[j, j] = beta[idx]
        idx += 1

    def neg_quad(u_vec):
        val = float(beta[0] + b_lin @ u_vec + u_vec @ (B_mat @ u_vec))
        grad = b_lin + 2.0 * (B_mat @ u_vec)
        return -val, -grad

    starts = [np.zeros(k)] + [U_arr[i] for i in np.argsort(-y)[:6]] + [np.ones(k), -np.ones(k)]
    res = optim.multistart(neg_quad, starts, bounds=[(-1.0, 1.0)] * k, tol=1e-12)
    return res["x"]


# %% [markdown]
# ## Exercise 1
#
# We benchmark a full-box 25-run 4-D face-centered CCD quadratic RSM against 25-run sequential noisy GP-BO (`n_init=8, n_iter=17, noisy=True`) and 25-run Random Search on `models.materials_yield` with noise $\sigma_\varepsilon = 0.02$ on $[0, 1]^4$ across four paired seeds (`0..3`). Because `models.materials_yield` separates multiplicatively into a localized Gaussian peak at $(x_1, x_2) = (0.65, 0.40)$, a sine wave maximised at $x_3 = \pi/6 \approx 0.5236$, and a linear ramp maximised at $x_4 = 1.0$, its exact unconstrained noise-free box maximum is $y^{\ast} = 0.9 \times 1.0 \times 1.0 \times 1.0 + 0.05 = 0.9500$.

# %%
x_mat_opt = np.array([0.65, 0.40, math.pi / 6.0, 1.0], float)
y_mat_opt = models.materials_yield(x_mat_opt)
assert abs(y_mat_opt - 0.95) < 1e-12

U_ccd25 = face_centered_ccd(4, n_center=1, alpha=1.0)
X_ccd25_mat = coded_to_physical(U_ccd25, models.MATERIALS_BOUNDS)

mat_rsm_reg, mat_bo_reg, mat_rnd_reg = [], [], []
for s in range(4):
    y_m_rsm = np.array([models.materials_yield(x, R(3000 * s + i + 1)) for i, x in enumerate(X_ccd25_mat)], float)
    u_m_rec = fit_and_maximise_rsm(U_ccd25, y_m_rsm)
    x_m_rsm = coded_to_physical(u_m_rec, models.MATERIALS_BOUNDS)
    mat_rsm_reg.append(y_mat_opt - models.materials_yield(x_m_rsm))

    cnt_m = [0]

    def f_neg_mat(x, _s=s):
        cnt_m[0] += 1
        return -models.materials_yield(x, R(3000 * _s + cnt_m[0]))

    r_m_bo = bo.optimize(
        f_neg_mat, models.MATERIALS_BOUNDS, n_init=8, n_iter=17, rng=R(100 + s), noisy=True, refit_every=6
    )
    mat_bo_reg.append(y_mat_opt - models.materials_yield(bo.recommend(r_m_bo)["x"]))

    cnt_mr = [0]

    def f_neg_mat_rnd(x, _s=s):
        cnt_mr[0] += 1
        return -models.materials_yield(x, R(3000 * _s + cnt_mr[0]))

    r_m_rn = baselines.random_search(f_neg_mat_rnd, models.MATERIALS_BOUNDS, 25, R(200 + s))
    mat_rnd_reg.append(y_mat_opt - models.materials_yield(r_m_rn["best_x"]))

ex1_mat_rows = [
    ("Full-box 25-run CCD-RSM", float(np.median(mat_rsm_reg)), float(np.max(mat_rsm_reg))),
    ("Sequential 25-run GP-BO", float(np.median(mat_bo_reg)), float(np.max(mat_bo_reg))),
    ("25-run Random Search", float(np.median(mat_rnd_reg)), float(np.max(mat_rnd_reg))),
]
table(ex1_mat_rows, ["method on materials_yield", "median simple regret", "worst-seed regret"], "%.4f")

assert np.median(mat_bo_reg) < 0.35 * np.median(mat_rsm_reg), "GP-BO substantially outperforms quadratic RSM on localized peak"

# %% [markdown]
# On `models.materials_yield`, 16 of the 25 CCD points sit at the corners $\{0, 1\}^4$ where the Gaussian factor $\exp(-8[(x_1 - 0.65)^2 + 0.5(x_2 - 0.4)^2])$ has already decayed nearly to $0.05$. Fitting a global paraboloid across flat corners and one interior point distorts peak location, giving a median simple regret of `0.1018` (worst `0.1056`), whereas sequential GP-BO concentrates samples inside the localized peak and reaches a median simple regret of `0.0065` (worst `0.0071`), outperforming both CCD-RSM (`16x` lower median regret) and 25-run Random Search (`0.2501` median, `0.3010` worst).

# %% [markdown]
# ## Exercise 2
#
# We construct the 10-run $2^{4-1}_{\text{IV}} + 2$ centre-point fractional factorial screen on $[-1, 1]^4$ with defining relation $u_4 = u_1 u_2 u_3$ for `models.reactor` and compare its OLS first-order main effects $\hat{\beta}_j$ against half the Monte Carlo box-averaged posterior-mean gradient $\frac{1}{2}\mathbb{E}_{\mathbf{u}\in[0,1]^4}[\partial \hat{\mu}_y / \partial u_j]$ from a 40-run noisy GP-BO model; here the factor of $1/2$ converts per-unit-cube derivative $\Delta u_{\text{unit}} = 1$ to per-coded-unit half-range $\Delta u_{\text{coded}} = 1$, since $u_{\text{coded}} = 2 u_{\text{unit}} - 1$.

# %%
base_cube3 = np.array([[a, b, c] for a in (-1.0, 1.0) for b in (-1.0, 1.0) for c in (-1.0, 1.0)], float)
U_frac10 = np.vstack([np.column_stack([base_cube3, base_cube3[:, 0] * base_cube3[:, 1] * base_cube3[:, 2]]), np.zeros((2, 4))])
X_frac10 = coded_to_physical(U_frac10, models.REACTOR_BOUNDS)
y_frac10 = np.array([models.reactor(x, R(700 + i)) for i, x in enumerate(X_frac10)], float)
beta_screen = np.linalg.lstsq(np.column_stack([np.ones(10), U_frac10]), y_frac10, rcond=None)[0][1:]

cnt_g = [0]


def f_neg_reactor_g(x):
    cnt_g[0] += 1
    return -models.reactor(x, R(900 + cnt_g[0]))


r_bo40 = bo.optimize(f_neg_reactor_g, models.REACTOR_BOUNDS, n_init=10, n_iter=30, rng=R(1), noisy=True, refit_every=5)
U_mc = R(12).random((300, 4))
# d(y_hat)/d(u_unit) = -r["y_sd"] * d(mean_std)/d(u_unit); coded effect per half-range is 0.5 * d(y_hat)/d(u_unit)
gp_half_grads = np.array([-0.5 * r_bo40["y_sd"] * r_bo40["model"].predict_grad(u)["dmean"] for u in U_mc])
gp_main_effects = gp_half_grads.mean(axis=0)
true_linear_effects = np.array([6.0, 3.0, -2.0, 1.0], float)

factor_names = ["temperature (T)", "time (t)", "catalyst (c)", "stirring (s)"]
ex2_rows = [
    (factor_names[j], true_linear_effects[j], float(beta_screen[j]), float(gp_main_effects[j])) for j in range(4)
]
table(ex2_rows, ["factor", "true coded linear beta_j", "10-run 2^(4-1) OLS", "40-run GP avg half-grad"], "%.3f")

# Probe local GP catalyst half-gradient at low T (u_unit=0.2 -> u_coded=-0.6) vs high T (u_unit=0.95 -> u_coded=+0.9)
dc_low_T = float(-0.5 * r_bo40["y_sd"] * r_bo40["model"].predict_grad(np.array([0.2, 0.7, 0.5, 0.5]))["dmean"][2])
dc_high_T = float(-0.5 * r_bo40["y_sd"] * r_bo40["model"].predict_grad(np.array([0.95, 0.7, 0.5, 0.5]))["dmean"][2])
print(f"Local GP catalyst half-gradient: at u_T = -0.6 -> {dc_low_T:+.3f} %, at u_T = +0.9 -> {dc_high_T:+.3f} %")

assert np.array_equal(np.sign(beta_screen), np.sign(true_linear_effects))
assert gp_main_effects[0] > gp_main_effects[1] > 0.0, "GP gradient recovers positive T > t main drivers"
assert gp_main_effects[0] > abs(gp_main_effects[3]), "GP gradient ranks T well above weak stirring |s|"
assert dc_low_T < 0.0 and dc_high_T > dc_low_T + 2.0, "GP local gradient captures the strong positive T*c interaction across temperature"

# %% [markdown]
# Because the 10-run $2^{4-1}$ fractional factorial balances corners symmetrically around $\mathbf{u}_{\text{coded}} = \mathbf{0}$, its OLS estimates `[+6.160, +2.645, -1.486, +0.587]` recover all four analytical box-centre signs `[+6.000, +3.000, -2.000, +1.000]`. By contrast, the 40-run BO surrogate places 30 sequential runs adaptively near the high-temperature optimum where $u_T \to +1$, accurately ranking the dominant positive drivers $T > t > \lvert s \rvert$ (`[+5.227, +2.352, -0.257, +0.190]`) while its box-averaged catalyst slope reflects adaptive sampling in the high-temperature regime where $+4 u_T u_c$ reverses the local catalyst half-gradient from `-2.151 %` at $u_T = -0.6$ to `+1.835 %` at $u_T = +0.9$ (`+3.986 %` shift). That sampling-induced shift illustrates why orthogonal screening designs provide unbiased global main-effect estimates, whereas BO surrogates concentrate resolution around the active optimum basin.

# %% [markdown]
# ## Exercise 3
#
# Finally, we compare three 40-run reactor campaigns across four paired seeds (`0..3`):
#
# 1. **Hybrid Screen + 3-D GP-BO (`10 + 30 = 40` runs):** Spend 10 runs on the full-box $2^{4-1}_{\text{IV}} + 2$ centre-point screen over $[-1, 1]^4$, lock the factor with weakest $\lvert \hat{\beta}_j \rvert$ at its favourable coded bound $\operatorname{sign}(\hat{\beta}_j) \in \{-1, +1\}$, and spend 30 sequential runs of 3-D noisy GP-BO warm-started with the 10 projected screening observations.
# 2. **Pure 4-D Sequential GP-BO (`10` LHS + `30` sequential = `40` runs).**
# 3. **Full-box 40-run 4-D CCD-RSM** (`28`-run CCD + `12` factorial replicates).

# %%
opt_r = models.reactor_optimum()
U_ccd40 = np.vstack([face_centered_ccd(4, n_center=4, alpha=1.0), face_centered_ccd(4, n_center=0, alpha=1.0)[:12]])
X_ccd40 = coded_to_physical(U_ccd40, models.REACTOR_BOUNDS)


def run_hybrid_40(seed: int) -> tuple[float, int]:
    cnt = [0]

    def f_noisy_pos(x):
        cnt[0] += 1
        return models.reactor(x, R(5000 * seed + cnt[0]))

    y10 = np.array([f_noisy_pos(x) for x in X_frac10], float)
    coef = np.linalg.lstsq(np.column_stack([np.ones(10), U_frac10]), y10, rcond=None)[0][1:]
    drop_j = int(np.argmin(np.abs(coef)))
    keep_idx = [j for j in range(4) if j != drop_j]
    lo_d, hi_d = models.REACTOR_BOUNDS[drop_j]
    fixed_val = hi_d if coef[drop_j] >= 0.0 else lo_d

    def f_neg_3d(x3):
        x_full = np.insert(np.asarray(x3, float), drop_j, fixed_val)
        return -f_noisy_pos(x_full)

    r3 = bo.optimize(
        f_neg_3d,
        [models.REACTOR_BOUNDS[j] for j in keep_idx],
        X0=X_frac10[:, keep_idx],
        y0=-y10,
        n_iter=30,
        rng=R(20 + seed),
        noisy=True,
        refit_every=6,
    )
    assert cnt[0] == 40
    rec3 = bo.recommend(r3)["x"]
    x_final = np.insert(rec3, drop_j, fixed_val)
    return models.reactor(x_final), drop_j


hyb_out = [run_hybrid_40(s) for s in range(4)]
hyb_yields = np.array([o[0] for o in hyb_out])
dropped_factors = [o[1] for o in hyb_out]

pure_bo_yields = []
ccd40_yields = []
for s in range(4):
    cnt_p = [0]

    def f_neg_p(x, _s=s):
        cnt_p[0] += 1
        return -models.reactor(x, R(5000 * _s + cnt_p[0]))

    rp = bo.optimize(f_neg_p, models.REACTOR_BOUNDS, n_init=10, n_iter=30, rng=R(40 + s), noisy=True, refit_every=6)
    assert cnt_p[0] == 40
    pure_bo_yields.append(models.reactor(bo.recommend(rp)["x"]))

    y40_rsm = np.array([models.reactor(x, R(5000 * s + i + 1)) for i, x in enumerate(X_ccd40)], float)
    u40_rec = fit_and_maximise_rsm(U_ccd40, y40_rsm)
    ccd40_yields.append(models.reactor(coded_to_physical(u40_rec, models.REACTOR_BOUNDS)))

pure_bo_yields = np.array(pure_bo_yields)
ccd40_yields = np.array(ccd40_yields)

ex3_rows = [
    ("Hybrid (10-run 2^(4-1) + 30-run 3-D BO)", float(np.median(hyb_yields)), float(np.min(hyb_yields)), float(np.max(hyb_yields))),
    ("Pure 4-D Sequential GP-BO (40 runs)", float(np.median(pure_bo_yields)), float(np.min(pure_bo_yields)), float(np.max(pure_bo_yields))),
    ("Full-box 40-run 4-D CCD-RSM", float(np.median(ccd40_yields)), float(np.min(ccd40_yields)), float(np.max(ccd40_yields))),
]
table(ex3_rows, ["40-run strategy", "median true yield (%)", "worst seed (%)", "best seed (%)"], "%.2f")
print("Factor index locked after 10-run screen per seed (3 = stirring):", dropped_factors)

assert np.median(hyb_yields) > 80.5
assert np.median(pure_bo_yields) > 80.5
assert np.median(ccd40_yields) > 81.0

fig, axes = figure(1, 2, width=7.1, height=3.1)
x_m1 = np.arange(3)
axes[0].bar(
    x_m1,
    [float(np.median(mat_rsm_reg)), float(np.median(mat_bo_reg)), float(np.median(mat_rnd_reg))],
    width=0.52,
    color=[COLORS["cobalt"], COLORS["crimson"], COLORS["coral"]],
)
axes[0].set_xticks(x_m1)
axes[0].set_xticklabels(["Full-box\nCCD", "Seq.\nGP-BO", "Random\nSearch"])
axes[0].set_ylabel("Median regret (materials) [-]")
panel_label(axes[0], "(a)", x=0.04, y=0.95)

strat_labels = ["Hybrid\nScreen+BO", "Pure 4-D\nGP-BO", "Full-box\nCCD-RSM"]
for idx_s, (arr_y, col_s) in enumerate(
    zip((hyb_yields, pure_bo_yields, ccd40_yields), (COLORS["indigo"], COLORS["crimson"], COLORS["cobalt"]))
):
    jitter = np.linspace(-0.09, 0.09, len(arr_y))
    axes[1].scatter(np.full(len(arr_y), idx_s) + jitter, arr_y, color=col_s, s=26, alpha=0.85, zorder=4)
    axes[1].hlines(float(np.median(arr_y)), idx_s - 0.22, idx_s + 0.22, colors="black", lw=2.0, zorder=5)
axes[1].axhline(opt_r["y"], ls="--", color="#444444", lw=1.1, label=f"Exact opt {opt_r['y']:.2f} %")
axes[1].set_xticks(np.arange(3))
axes[1].set_xticklabels(strat_labels)
axes[1].set_ylim(79.5, 82.8)
axes[1].set_ylabel("True reactor yield [%]")
axes[1].legend(loc="lower right", fontsize=7.4)
panel_label(axes[1], "(b)", x=0.04, y=0.95)

show_figure(fig, "sol16_hybrid_screening_bo")

# %% [markdown]
# Across the four paired seeds, the hybrid two-stage strategy identifies stirring (factor index `3` on every seed: `[3, 3, 3, 3]`) as weakest, locks it at its favourable upper bound $400\text{ rpm}$, and achieves a median true yield of `81.85 %` (range `81.49 %` to `82.16 %`), compared with `81.90 %` (range `81.78 %` to `82.16 %`) for pure 4-D GP-BO and `81.66 %` (range `81.46 %` to `82.31 %`) for the 40-run full-box CCD-RSM. Figure `sol16_hybrid_screening_bo` contrasts GP-BO's strong advantage on the non-quadratic materials synthesis landscape (panel **(a)**) with the tight convergence of all three model-based strategies near $y^{\ast} = 82.31\text{ \%}$ on the quadratic batch reactor (panel **(b)**).
