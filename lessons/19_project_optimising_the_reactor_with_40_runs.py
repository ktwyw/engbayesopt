# %% [markdown]
# # 19 · Project: Optimizing the Reactor with 40 Runs
#
# ## 1. Learning Objectives and Engineering Context
#
# Process-development campaigns rarely begin on a blank sheet. More commonly, a pilot plant or synthesis team hands over a small historical operating log with noisy yield assays and authorises a strict remaining experimental budget to deliver a defensible commercial operating recipe.
#
# In this capstone project we start from the 12 historical pilot runs in `reactor_initial.csv` and spend **28 additional noisy experimental runs** — a strict total campaign budget of **40 runs** (`12 logged + 28 new = 40 total`) — across four controllable batch-reactor variables: temperature $T \in [140, 200]\text{ }^{\circ}\mathrm{C}$, residence time $t \in [30, 90]\text{ min}$, catalyst loading $c \in [0.5, 2.5]\text{ wt\%}$, and impeller stirring speed $s \in [100, 400]\text{ rpm}$.
#
# **Transparent synthetic testbed disclosure:** To grade every student policy objectively against an exact noise-free ground truth, the black-box oracle `models.reactor(x, rng)` evaluates a closed-form 4-D synthetic response surface corrupted by additive Gaussian assay noise of standard deviation $\sigma_\varepsilon = 1.5\text{ \%}$ yield. Refined by bounded L-BFGS (`models.reactor_optimum()`), its exact continuous noise-free box maximum is $y^{\ast} = 82.3095\text{ \%}$ at $T^{\ast} = 200.0\text{ }^{\circ}\mathrm{C}$, $t^{\ast} = 82.99\text{ min}$, $c^{\ast} = 2.50\text{ wt\%}$, and $s^{\ast} = 400.0\text{ rpm}$. Throughout campaign execution, our algorithms observe **only** noisy calls to the oracle; the noise-free truth is consulted exclusively in the post-campaign grading audit.
#
# **Learning objectives**
#
# - **Conceptual:** Execute a complete warm-started Bayesian-optimisation campaign under a hard 40-run budget, mitigate the winner's curse on noisy historical logs, and balance sequential precision against 4-reactor parallel batch turnaround.
# - **Algorithmic:** Reconstruct warm-start unit-cube scaling, GP posterior shrinkage of noisy historical outliers, and noisy expected-improvement incumbent selection in pure NumPy before invoking `bo.optimize` and `bo.recommend`.
# - **Verification:** Audit ARD lengthscales, Leave-One-Out cross-validation residuals, and acquisition decay; benchmark sequential (`batch=1`), parallel (`batch=4`), and space-filling LHS (`28` non-sequential runs) policies across four independent experimental seeds; and verify true noise-free yield $> 80.5\text{ \%}$ on every sequential seed.
#
# **Prerequisites:** Chapters 00–18. **Estimated study time:** 2–4 h.

# %%
from engbayesopt import (
    acquisition as acq,
    bayesopt as bo,
    benchmarks as bm,
    datasets,
    diagnostics as dg,
    gp,
    kernels as kn,
    models,
)

# %% [markdown]
# ## 2. Physical Principles and Mathematical Formulation
#
# ### Warm-Started Budget Accounting and Maximisation Sign Convention
#
# Let $\mathcal{D}_0 = \{(\mathbf{x}_i, y_i)\}_{i=1}^{N_0}$ denote the $N_0 = 12$ logged reactor trials in `reactor_initial.csv`, and let $N_{\text{new}} = 28$ denote the remaining experimental allocation so that total evaluations satisfy
#
# $$N_{\text{total}} = N_0 + N_{\text{new}} = 12 + 28 = 40$$
#
# Each physical operating vector $\mathbf{x} = (T, t, c, s)^{\top} \in \mathcal{X}$ is mapped affinely to $\mathbf{u} \in [0, 1]^4$ via $u_j = (x_j - a_j)/(b_j - a_j)$. Because `engbayesopt` minimises objectives by convention, we pass negated noisy observations $g(\mathbf{x}) = -y(\mathbf{x})$ to the surrogate and standardise $\tilde{\mathbf{g}} = (\mathbf{g} - \bar{g})/s_g$ prior to fitting a Matérn $\nu = 5/2$ ARD Gaussian process:
#
# $$k_{5/2}(\mathbf{u}, \mathbf{u}') = \sigma_f^2 \left(1 + \sqrt{5} r + \frac{5}{3} r^2\right)\exp\bigl(-\sqrt{5} r\bigr), \qquad r = \left(\sum_{j=1}^4 \frac{(u_j - u_j')^2}{\ell_j^2}\right)^{1/2}$$
#
# ### Denoised Incumbent Selection and Final Operating Recommendation
#
# Noisy chemical yield assays create an immediate **winner's curse**: in `reactor_initial.csv`, historical Run 3 recorded an observed yield of $82.49\text{ \%}$ — slightly *above* the true physical ceiling $y^{\ast} = 82.31\text{ \%}$ because a $+3.39\text{ \%}$ positive assay error inflated Run 3's true yield of $79.10\text{ \%}$. Using raw $g_{\min} = \min_{i \le n} g_i = -82.49\text{ \%}$ as the expected-improvement incumbent would set an unreachable bar and starve exploitation. Instead, noisy EI (`noisy=True`) anchors improvement against the smallest posterior mean at the evaluated locations,
#
# $$g_{\text{inc}}^{(n)} = \min_{1 \le i \le n} \hat{\mu}_g(\mathbf{u}_i), \qquad \operatorname{EI}_{\text{noisy}}(\mathbf{u}) = \bigl(g_{\text{inc}}^{(n)} - \hat{\mu}_g(\mathbf{u})\bigr)\Phi(z) + \hat{\sigma}_g(\mathbf{u})\phi(z)$$
#
# with $z = \bigl(g_{\text{inc}}^{(n)} - \hat{\mu}_g(\mathbf{u})\bigr)/\hat{\sigma}_g(\mathbf{u})$. For a parallel 4-reactor block (`batch=4`), $N_{\text{new}} = 28$ experiments execute in $7$ rounds of $q = 4$ proposals spread within each round by González-type Lipschitz local penalisation. At budget exhaustion $N_{\text{total}} = 40$, the risk-neutral denoised operating recommendation (`bo.recommend`) selects the evaluated recipe with the highest GP posterior-mean yield:
#
# $$\mathbf{x}_{\text{rec}} = \arg\min_{\mathbf{x} \in \mathbf{X}_{1:40}} \hat{\mu}_g(\mathbf{x}) = \arg\max_{\mathbf{x} \in \mathbf{X}_{1:40}} \hat{\mu}_y(\mathbf{x})$$
#
# ### Notation Table
#
# | Symbol | Meaning | Units / Domain |
# |---|---|---|
# | $T, t, c, s$ | Temperature, residence time, catalyst loading, stirring speed | $^{\circ}\mathrm{C}, \text{min}, \text{wt\%}, \text{rpm}$ |
# | $N_0, N_{\text{new}}, N_{\text{total}}$ | Historical logged runs (12), new experimental budget (28), total runs (40) | $[-]$ |
# | $q, R_{\text{rounds}}$ | Parallel reactor batch size (1 or 4) and sequential rounds (28 or 7) | $[-]$ |
# | $y(\mathbf{x}), \mu_{\text{true}}(\mathbf{x})$ | Noisy measured batch yield and latent noise-free reactor yield | $\text{\%}$ |
# | $\sigma_\varepsilon$ | Experimental yield assay standard deviation (1.5) | $\text{\%}$ |
# | $\ell_T, \ell_t, \ell_c, \ell_s$ | Unit-cube ARD lengthscales learned by marginal likelihood | $[-]$ |
# | $\hat{\mu}_y(\mathbf{x}_{\text{rec}}), \hat{\sigma}_y(\mathbf{x}_{\text{rec}})$ | Surrogate predicted latent yield mean and latent SD at recommendation | $\text{\%}$ |

# %% [markdown]
# ## 3. Inside the Algorithm: Step-by-Step Verification and Numerical Watch-Outs
#
# We load `reactor_initial.csv` with $N_0 = 12$ runs and inspect the first sequential decision (`Run 13`) from scratch before calling `bo.optimize`:
#
# 1. Transform `X0` to `[0, 1]^4`, standardise `-y0`, fit an ARD Matérn $5/2$ GP, and compare raw observed yields against GP-denoised posterior means at all 12 historical points.
# 2. Verify our manual noisy-EI incumbent and candidate evaluation against `acq.noisy_ei_incumbent` and `bo.predict_original`.

# %%
rc_log = pd.read_csv(datasets.path("reactor_initial.csv"), comment="#")
factor_cols = ["temperature", "time", "catalyst", "stirring"]
bounds_rx = models.REACTOR_BOUNDS
X0 = rc_log[factor_cols].to_numpy(float)
y0 = rc_log["yield"].to_numpy(float)
N0 = len(y0)
N_NEW = 28
N_TOTAL = N0 + N_NEW
assert N0 == 12 and N_TOTAL == 40

U0 = bm.to_unit(X0, bounds_rx)
g0_std, g0_mean, g0_sd = gp.standardize_y(-y0)
m0_gp = gp.GP(kn.Matern(np.full(4, 0.3), 1.0, 2.5), noise=1e-4, mean="constant", fit_noise=True).fit(
    U0, g0_std, n_starts=4, rng=R(0)
)
m0_assay = gp.GP(
    kn.Matern(np.full(4, 0.4), 1.0, 2.5), noise=(1.5 / g0_sd) ** 2, mean="constant", fit_noise=False
).fit(U0, g0_std, optimize=False)
p0_std = m0_gp.predict(U0)
p0_assay = m0_assay.predict(U0)
y0_denoised = -(g0_mean + g0_sd * p0_std["mean"])
y0_assay_denoised = -(g0_mean + g0_sd * p0_assay["mean"])

inc_manual = float(np.min(p0_std["mean"]))
inc_lib = acq.noisy_ei_incumbent(m0_gp)
idx_raw_best = int(np.argmax(y0))
idx_den_best = int(np.argmax(y0_denoised))

print(f"Historical log summary: N0 = {N0} runs, yield range [{y0.min():.2f}, {y0.max():.2f}] %")
print(
    f"Raw best logged run     : Run {int(rc_log['run'].iloc[idx_raw_best])} -> observed = {y0[idx_raw_best]:.2f} %, "
    f"GP-denoised = {y0_denoised[idx_raw_best]:.2f} % (shrinkage = {y0[idx_raw_best] - y0_denoised[idx_raw_best]:+.2f} %)"
)
print(
    f"Best GP-denoised logged : Run {int(rc_log['run'].iloc[idx_den_best])} -> observed = {y0[idx_den_best]:.2f} %, "
    f"GP-denoised = {y0_denoised[idx_den_best]:.2f} %"
)

U_test_cand = R(7).random((1000, 4))
p_cand = m0_gp.predict(U_test_cand)
z_manual = (inc_manual - p_cand["mean"]) / np.maximum(p_cand["std"], 1e-12)
from engbayesopt import special as sf

ei_manual = np.where(
    p_cand["std"] > 0, (inc_manual - p_cand["mean"]) * sf.norm_cdf(z_manual) + p_cand["std"] * sf.norm_pdf(z_manual), 0.0
)
ei_lib = acq.expected_improvement(p_cand["mean"], p_cand["std"], inc_lib)

assert abs(inc_manual - inc_lib) < 1e-12
assert np.allclose(np.maximum(ei_manual, 0.0), ei_lib, atol=1e-12)
print(
    f"Assay-regularised Run 3 : observed = {y0[idx_raw_best]:.2f} % -> denoised = {y0_assay_denoised[idx_raw_best]:.2f} % "
    f"(shrinkage = {y0_assay_denoised[idx_raw_best] - y0[idx_raw_best]:+.2f} %)"
)
assert y0_assay_denoised[idx_raw_best] < y0[idx_raw_best] - 0.5, "Assay noise variance shrinks Run 3 positive spike"

# %% [markdown]
# ### Numerical Watch-Outs
#
# 1. **Strict total-budget accounting (`12 + 28 = 40`):** Passing `X0` (12 runs) together with `n_iter = 40` would consume `52` total reactor experiments (`12 + 40`), violating a 40-run project ceiling. Always set `n_iter = (40 - len(X0)) // batch` (`28` for `batch=1`; `7` for `batch=4`) and assert both `oracle_calls == 28` and `len(result["y"]) == 40`.
# 2. **Historical winner's curse:** Never judge campaign improvement by subtracting `max(y0) = 82.49 %` from noisy yields; `82.49 %` contains $+3.39\text{ \%}$ positive assay noise above Run 3's true noise-free yield of $79.10\text{ \%}$ (the highest true yield among the 12 logged runs).
# 3. **Stationary GP boundary pull-back:** When true optimal operating conditions sit on equipment limits — here $T = 200\text{ }^{\circ}\mathrm{C}$, $c = 2.5\text{ wt\%}$, and $s = 400\text{ rpm}$ — a constant-mean stationary GP pulls $\hat{\mu}_y(\mathbf{x}_{\text{rec}})$ slightly downward toward the sample mean $\bar{y} \approx 77\text{ \%}$, making posterior-mean predictions slightly conservative near box corners.
# 4. **Latent mean SD versus replicate assay SD:** `rec["std"]` from `bo.recommend` quantifies uncertainty in the *true mean yield curve* $\mu_{\text{true}}(\mathbf{x}_{\text{rec}})$; a single confirmation batch at $\mathbf{x}_{\text{rec}}$ has predictive standard deviation $\sqrt{\hat{\sigma}_y^2(\mathbf{x}_{\text{rec}}) + \hat{\sigma}_\varepsilon^2}$.

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# We compare three pre-registered experimental policies under the exact same `12 + 28 = 40` budget, first examining a detailed single-campaign run with full Chapter 17 diagnostics and then auditing robustness across **four independent experimental noise seeds** (`0..3`):
#
# - **Strategy A — Sequential Noisy EI (`12 + 28 x 1 = 40` runs):** One reactor trial per round (`batch=1, n_iter=28, noisy=True`).
# - **Strategy B — Parallel 4-Reactor Block Noisy EI (`12 + 7 x 4 = 40` runs):** Seven rounds of four simultaneous trials (`batch=4, n_iter=7, noisy=True`) diversified by local penalisation, cutting laboratory turnaround time fourfold.
# - **Strategy C — Space-Filling LHS Control (`12 + 28 = 40` runs):** Twenty-eight non-sequential Latin-hypercube trials evaluated in one fixed schedule, combined with the 12 historical runs, fitted with the same ARD Matérn $5/2$ GP (`n_iter=0`), and recommended by denoised posterior mean (`bo.recommend`).

# %%
def execute_strategy(kind_code: str, seed: int) -> dict:
    """Run one 40-run reactor campaign (12 historical + 28 new noisy oracle calls) for a given seed."""
    calls = [0]

    def noisy_oracle_neg(x):
        calls[0] += 1
        return -models.reactor(x, R(10000 * seed + 100 + calls[0]))

    if kind_code in ("A", "B"):
        batch_sz = 1 if kind_code == "A" else 4
        rng_ab = R((10 if kind_code == "A" else 20) + seed)
        U_ab = bm.to_unit(X0, bounds_rx)
        y_ab = (-y0).copy()
        model_ab = None
        refit_step = 6 if batch_sz == 1 else 2
        for it_ab in range(N_NEW // batch_sz):
            if model_ab is None or it_ab % refit_step == 0:
                model_ab, _, _ = bo.fit_model(U_ab, y_ab, rng=rng_ab, n_starts=2)
            else:
                ys_ab, _, _ = gp.standardize_y(y_ab)
                model_ab.fit(U_ab, ys_ab, optimize=False)
            best_sab = acq.noisy_ei_incumbent(model_ab)
            L_est = acq.estimate_lipschitz(model_ab, [(0.0, 1.0)] * 4, rng_ab, n=150) if batch_sz > 1 else None
            pend_ab = []
            for _ in range(batch_sz):
                pr_ab = bo.maximize_acquisition(
                    model_ab,
                    4,
                    rng_ab,
                    kind="ei",
                    best_s=best_sab,
                    n_random=500,
                    n_starts=2,
                    pending=np.array(pend_ab) if pend_ab else None,
                    lipschitz=L_est,
                )
                pend_ab.append(pr_ab["x"])
            new_yab = np.array([noisy_oracle_neg(bm.from_unit(u_p, bounds_rx)) for u_p in pend_ab], float)
            U_ab = np.vstack([U_ab, pend_ab])
            y_ab = np.r_[y_ab, new_yab]
        res = bo.optimize(
            noisy_oracle_neg, bounds_rx, X0=bm.from_unit(U_ab, bounds_rx), y0=y_ab, n_iter=0, rng=rng_ab, noisy=True
        )
    elif kind_code == "C":
        rng_c = R(30 + seed)
        U_lhs = bo.initial_design(N_NEW, 4, rng_c)
        X_lhs = bm.from_unit(U_lhs, bounds_rx)
        g_lhs = np.array([noisy_oracle_neg(x) for x in X_lhs], float)
        res = bo.optimize(
            noisy_oracle_neg,
            bounds_rx,
            X0=np.vstack([X0, X_lhs]),
            y0=np.r_[-y0, g_lhs],
            n_iter=0,
            rng=rng_c,
            noisy=True,
        )
    else:
        raise ValueError(f"Unknown strategy {kind_code}")

    assert calls[0] == N_NEW, f"Expected {N_NEW} new oracle calls, used {calls[0]}"
    assert len(res["y"]) == N_TOTAL, f"Expected {N_TOTAL} total runs, found {len(res['y'])}"
    rec = bo.recommend(res)
    return {
        "result": res,
        "rec_x": rec["x"],
        "pred_yield": -rec["mean"],
        "pred_sd": rec["std"],
        "calls": calls[0],
    }


# Multi-seed campaign execution across seeds 0..3 (grading against noise-free truth only after all runs finish)
n_seeds_cap = 4
campaigns = {k: [execute_strategy(k, s) for s in range(n_seeds_cap)] for k in ("A", "B", "C")}

opt_true = models.reactor_optimum()
best_logged_true = max(models.reactor(x) for x in X0)
run3_true = models.reactor(X0[2])

# Post-hoc grading table across 4 seeds
grade_rows = []
true_yields_by_strat = {}
for code_k, label_k in (
    ("A", "A: Sequential Noisy EI (12 + 28x1)"),
    ("B", "B: Batch-4 Noisy EI (12 + 7x4)"),
    ("C", "C: Space-Filling LHS + GP (12 + 28)"),
):
    ty = np.array([models.reactor(c["rec_x"]) for c in campaigns[code_k]], float)
    true_yields_by_strat[code_k] = ty
    grade_rows.append(
        (label_k, float(np.median(ty)), float(np.mean(ty)), float(np.min(ty)), float(np.max(ty)), float(opt_true["y"] - np.median(ty)))
    )

print(
    f"Exact continuous box optimum : {opt_true['y']:.4f} % at { {k: round(float(v), 4) for k, v in zip(factor_cols, opt_true['x'])} }\n"
    f"Best historical true yield   : {best_logged_true:.2f} % (Run 12); Run 3 observed 82.49 % had true yield {run3_true:.2f} %\n"
)
table(
    grade_rows,
    ["40-run strategy", "median true (%)", "mean true (%)", "worst seed (%)", "best seed (%)", "median regret (%)"],
    "%.2f",
)

assert np.all(true_yields_by_strat["A"] > 80.5), "Every sequential noisy-EI seed achieves true yield > 80.5 %"
assert np.median(true_yields_by_strat["A"]) > np.median(true_yields_by_strat["C"])
assert np.median(true_yields_by_strat["B"]) > 80.5

# Detailed diagnostics on Seed 0 of Strategy A
campA0 = campaigns["A"][0]
rA0 = campA0["result"]
hpA0 = rA0["model"].hyperparameters()
looA0 = rA0["model"].loo()
z_loo_A0 = (rA0["model"].y - looA0["mean"]) / np.sqrt(looA0["var"])
ard_matrix_A = np.array(
    [[c["result"]["model"].hyperparameters()[f"lengthscale_{j}"] for j in range(4)] for c in campaigns["A"]],
    float,
)
med_ard_A = np.median(ard_matrix_A, axis=0)
est_noise_sd_A0 = math.sqrt(hpA0["noise"]) * rA0["y_sd"]

print(
    f"\nSeed-0 Strategy A Diagnostics:\n"
    f"  Recommended recipe  : { {k: round(float(v), 4) for k, v in zip(factor_cols, campA0['rec_x'])} }\n"
    f"  Predicted yield     : {campA0['pred_yield']:.2f} +- {campA0['pred_sd']:.2f} % "
    f"(post-hoc true yield = {models.reactor(campA0['rec_x']):.2f} %)\n"
    f"  Median ARD l_j (4s) : { {k: round(float(v), 4) for k, v in zip(factor_cols, med_ard_A)} } -> stirring has longest lengthscale\n"
    f"  Estimated assay SD  : {est_noise_sd_A0:.2f} % (true noise SD = 1.50 %)\n"
    f"  LOO std-residual SD : {float(z_loo_A0.std()):.2f} (standardised LOO RMSE = {looA0['rmse']:.3f})"
)
assert int(np.argmax(med_ard_A)) == 3, "ARD consistently identifies stirring as the least sensitive factor"

fig, axes = figure(1, 2, width=7.2, height=3.1)
# Panel (a): Running best true yield evaluated across the 40 runs (median + IQR over 4 seeds) for A, B, C
ev_40 = np.arange(1, N_TOTAL + 1)
for code_k, lbl_k, col_k, ls_k in (
    ("A", "A: Sequential ($q=1$)", COLORS["crimson"], "-"),
    ("B", "B: Parallel ($q=4$)", COLORS["cobalt"], "--"),
    ("C", "C: LHS Control", COLORS["coral"], "-."),
):
    true_trajs = np.array(
        [[models.reactor(x) for x in c["result"]["X"]] for c in campaigns[code_k]],
        float,
    )
    best_true_trajs = np.maximum.accumulate(true_trajs, axis=1)
    med_tr = np.median(best_true_trajs, axis=0)
    q25_tr = np.quantile(best_true_trajs, 0.25, axis=0)
    q75_tr = np.quantile(best_true_trajs, 0.75, axis=0)
    axes[0].plot(ev_40, med_tr, color=col_k, ls=ls_k, lw=1.8, label=lbl_k)
    if code_k in ("A", "C"):
        axes[0].fill_between(ev_40, q25_tr, q75_tr, color=col_k, alpha=0.14)

axes[0].axhline(opt_true["y"], ls=":", color="#333333", lw=1.2, label=f"Ceiling $y^{{\\ast}} = {opt_true['y']:.2f}\\%$")
axes[0].axvline(12.5, ls="--", color="#777777", lw=0.9)
axes[0].set_xlim(1, 40)
axes[0].set_ylim(77.5, 82.8)
axes[0].set_xlabel("Reactor runs (1–12 logged, 13–40 new) [-]")
axes[0].set_ylabel("Best true yield visited [%]")
axes[0].legend(loc="lower right", fontsize=7.2)
panel_label(axes[0], "(a)", x=0.04, y=0.95)

# Panel (b): ARD lengthscales across the 4 seeds of Strategy A
x_f = np.arange(4)
short_names = ["Temp\n$T$", "Time\n$t$", "Cat.\n$c$", "Stir\n$s$"]
for s_i in range(n_seeds_cap):
    jitter = (s_i - 1.5) * 0.06
    axes[1].scatter(x_f + jitter, ard_matrix_A[s_i], color=COLORS["cobalt"], s=24, alpha=0.8, zorder=4)
axes[1].bar(x_f, med_ard_A, width=0.48, color=COLORS["ice"], edgecolor=COLORS["indigo"], lw=1.2, label="4-seed median $\\ell_j$")
axes[1].set_yscale("log")
axes[1].set_xticks(x_f)
axes[1].set_xticklabels(short_names)
axes[1].set_ylabel("Unit-cube ARD lengthscale $\\ell_j$ [-]")
axes[1].legend(loc="upper center", fontsize=7.4)
panel_label(axes[1], "(b)", x=0.04, y=0.95)

show_figure(fig, "ch19_campaign_progress_and_ard")

# %%
# Figure 2: Posterior-mean yield contour slice (T, t) at recommended (c, s) + LOO parity check
T_grid = np.linspace(bounds_rx[0][0], bounds_rx[0][1], 90)
t_grid = np.linspace(bounds_rx[1][0], bounds_rx[1][1], 90)
TG, tG = np.meshgrid(T_grid, t_grid)
c_fix, s_fix = campA0["rec_x"][2], campA0["rec_x"][3]
X_slice = np.column_stack([TG.ravel(), tG.ravel(), np.full(TG.size, c_fix), np.full(TG.size, s_fix)])
pred_slice = -bo.predict_original(rA0, X_slice)["mean"].reshape(TG.shape)

fig, axes = figure(1, 2, width=7.2, height=3.2)
cf = axes[0].contourf(TG, tG, pred_slice, levels=16, cmap=JOSEY_CMAP)
cb = fig.colorbar(cf, ax=axes[0], pad=0.03)
cb.set_label("GP posterior-mean yield $\\hat{\\mu}_y(T, t)$ [%]")
axes[0].scatter(X0[:, 0], X0[:, 1], s=24, c="white", edgecolors="black", lw=0.85, label="12 logged runs", zorder=4, clip_on=False)
axes[0].scatter(
    rA0["X"][12:, 0],
    rA0["X"][12:, 1],
    s=20,
    color=COLORS["crimson"],
    edgecolors="white",
    lw=0.5,
    label="28 BO runs",
    zorder=5,
    clip_on=False,
)
axes[0].scatter(
    [campA0["rec_x"][0]],
    [campA0["rec_x"][1]],
    marker="P",
    s=82,
    color=COLORS["indigo"],
    edgecolors="white",
    lw=0.85,
    label="BO recommendation",
    zorder=6,
    clip_on=False,
)
axes[0].scatter(
    [opt_true["x"][0]],
    [opt_true["x"][1]],
    marker="*",
    s=92,
    color="gold",
    edgecolors="black",
    lw=0.8,
    label="Exact optimum",
    zorder=7,
    clip_on=False,
)
axes[0].set_xlim(140.0, 201.8)
axes[0].set_ylim(30.0, 90.0)
axes[0].set_xlabel("Reactor temperature $T$ [$^{\\circ}\\mathrm{C}$]")
axes[0].set_ylabel("Residence time $t$ [min]")
leg_rx = axes[0].legend(loc="lower left", fontsize=7.2, frameon=True, facecolor="white", framealpha=0.88, edgecolor="none")
leg_rx.set_zorder(8)
panel_label(
    axes[0],
    "(a)",
    x=0.04,
    y=0.95,
    bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "none", "alpha": 0.86},
    zorder=8,
)

y_obs_A0 = -rA0["y"]
y_loo_A0 = -(rA0["y_mean"] + rA0["y_sd"] * looA0["mean"])
sd_loo_A0 = rA0["y_sd"] * np.sqrt(looA0["var"])
lims_y = [min(float(y_obs_A0.min()), float(y_loo_A0.min())) - 3.0, max(float(y_obs_A0.max()), float(y_loo_A0.max())) + 3.0]
axes[1].plot(lims_y, lims_y, "--", color="#555555", lw=1.1, label="Parity $\\hat{y}_{-i} = y_i$")
axes[1].errorbar(
    y_obs_A0[:12],
    y_loo_A0[:12],
    yerr=1.96 * sd_loo_A0[:12],
    fmt="s",
    ms=4.0,
    color=COLORS["indigo"],
    ecolor=COLORS["sky"],
    elinewidth=1.0,
    capsize=2,
    label="12 logged ($\\pm 1.96\\hat{\\sigma}_{-i}$)",
)
axes[1].errorbar(
    y_obs_A0[12:],
    y_loo_A0[12:],
    yerr=1.96 * sd_loo_A0[12:],
    fmt="o",
    ms=3.8,
    color=COLORS["crimson"],
    ecolor=COLORS["peach"],
    elinewidth=1.0,
    capsize=2,
    label="28 BO runs ($\\pm 1.96\\hat{\\sigma}_{-i}$)",
)
axes[1].set_xlim(lims_y)
axes[1].set_ylim(lims_y)
axes[1].set_xlabel("Observed noisy yield $y_i$ [%]")
axes[1].set_ylabel("Analytic LOO yield $\\hat{y}_{-i}$ [%]")
axes[1].legend(loc="upper left", fontsize=7.2)
panel_label(axes[1], "(b)", x=0.88, y=0.14)

show_figure(fig, "ch19_reactor_surface_and_diagnostics")

# Formal capstone hand-off report
on_upper_T = bool(campA0["rec_x"][0] > 197.0)
on_upper_c = bool(campA0["rec_x"][2] > 2.42)
print(
    f"=== Engineering Hand-Off Report: Batch Reactor Campaign (40 Total Runs) ===\n"
    f"1. Budget Accounting : 12 historical LHS runs + 28 new sequential runs = 40 total runs.\n"
    f"2. Operating Recipe  : T = {campA0['rec_x'][0]:.1f} C, t = {campA0['rec_x'][1]:.1f} min, "
    f"c = {campA0['rec_x'][2]:.2f} wt%, s = {campA0['rec_x'][3]:.0f} rpm.\n"
    f"3. Yield Forecast    : {campA0['pred_yield']:.2f} +- {campA0['pred_sd']:.2f} % (latent mean +- 1 SD); "
    f"estimated single-batch assay noise SD = {est_noise_sd_A0:.2f} %.\n"
    f"4. Multi-Seed Audit  : Sequential noisy EI achieves {np.median(true_yields_by_strat['A']):.2f} % median true yield "
    f"(min {np.min(true_yields_by_strat['A']):.2f} %, max {np.max(true_yields_by_strat['A']):.2f} %) vs {opt_true['y']:.2f} % ceiling.\n"
    f"5. Schedule Option   : 4-reactor parallel batches (7 rounds x 4) achieve {np.median(true_yields_by_strat['B']):.2f} % median true yield "
    f"in 75 % fewer calendar rounds, outperforming non-sequential LHS ({np.median(true_yields_by_strat['C']):.2f} %).\n"
    f"6. Process Caveats   : Upper-bound saturation on T ({on_upper_T}) and catalyst ({on_upper_c}); "
    f"recommend 3 confirmation replicates at x_rec and safety review for T > 200 C."
)

# %% [markdown]
# ### How to Read Figures 1 and 2
#
# - **Figure 1 (`ch19_campaign_progress_and_ard`):** Panel **(a)** tracks the best true noise-free yield visited across all 40 cumulative runs (`1–12` historical log, vertical dashed divider, followed by `13–40` newly allocated trials) across four independent experimental seeds. At final denoised sign-off (`bo.recommend`), **Strategy A** (`batch=1`) achieves `81.47 %` median true yield (`mean 81.55 %`, worst `81.09 %`, best `82.16 %`, median regret `0.84 %`, exceeding `80.5 %` on every seed), **Strategy B** (`batch=4`, seven parallel rounds) also achieves `81.47 %` median true yield (`mean 81.55 %`, worst `81.34 %`, best `81.92 %`, median regret `0.84 %`), and the non-sequential **Strategy C** LHS control remains at `79.10 %` median true yield (`mean 79.35 %`, worst `78.74 %`, best `80.47 %`, median regret `3.21 %`). Panel **(b)** plots the fitted unit-cube ARD lengthscales across the four seeds of Strategy A: median lengthscales `[0.9441, 1.3648, 1.7638, 10.2191]` for $(T, t, c, s)$ show stirring speed $s$ varying nearly an order of magnitude more gently than temperature, time, and catalyst loading.
# - **Figure 2 (`ch19_reactor_surface_and_diagnostics`):** Panel **(a)** slices Seed-0 Strategy A's final GP posterior-mean yield surface $\hat{\mu}_y(T, t)$ at the recommended catalyst and stirring settings of $c = 1.67\text{ wt\%}$ and $s = 400\text{ rpm}$. Whereas the 12 historical runs (white circles) span the full plane thinly, the 28 sequential BO trials (crimson circles) cluster along the upper-temperature ridge near $T = 200\text{ }^{\circ}\mathrm{C}$ and $t \approx 81\text{ min}$, placing the recommendation (`80.63 +- 0.46 %` forecast, `81.41 %` true yield) adjacent to the exact continuous ceiling (`82.31 %`, gold star). Panel **(b)** plots closed-form LOO predicted yields $\hat{y}_{-i} \pm 1.96 \hat{\sigma}_{-i}$ against observed noisy yields $y_i$ across all 40 runs, confirming calibrated uncertainty (`LOO std-residual SD = 1.02`, `estimated assay SD = 1.73 %` versus `1.50 %` true).

# %% [markdown]
# ## 5. Summary and Self-Check Questions
#
# **Key takeaways**
#
# 1. Warm-starting from historical pilot logs requires denoising observed peaks via `acq.noisy_ei_incumbent` and recommending final operating conditions via posterior-mean maximisation (`bo.recommend`) so lucky measurement spikes never stall the campaign.
# 2. Within a fixed 40-run budget (`12 logged + 28 new`), sequential noisy EI and 4-reactor parallel local-penalisation batches both concentrate trials along the high-temperature, high-catalyst ridge around $T \approx 200\text{ }^{\circ}\mathrm{C}$, $t \approx 83\text{ min}$, and $c \approx 2.5\text{ wt\%}$, and consistently exceed $80.5\text{ \%}$ true yield across seeds.
# 3. ARD lengthscales and LOO cross-validation turn a black-box optimisation trace into interpretable chemical-engineering insight: identifying weak stirring sensitivity, verifying assay noise $\hat{\sigma}_\varepsilon \approx 1.5\text{ \%}$, and flagging active equipment-bound constraints for follow-up scale-up studies.
#
# **Self-check questions**
#
# - **Q1.** Why is Strategy A's GP posterior-mean forecast at $\mathbf{x}_{\text{rec}}$ typically $0.8\text{ \%}$ to $1.8\text{ \%}$ *lower* than the true noise-free yield $82.3\text{ \%}$ when $\mathbf{x}_{\text{rec}}$ lies on the upper box corner?
#   - *Answer:* A stationary Matérn GP with constant mean $\bar{y} \approx 77\text{ \%}$ has data only on the interior side of a box corner; shrinkage toward the prior mean pulls corner predictions slightly downward without preventing `bo.recommend` from identifying the corner as the argmax.
# - **Q2.** When does Strategy B (`7` rounds of `batch=4`) dominate Strategy A (`28` rounds of `batch=1`) in industrial reactor development?
#   - *Answer:* Whenever four parallel lab reactors are available and per-round turnaround (setup, reaction, GC/HPLC workup) dominates experimental cost: `7` parallel rounds compress a 28-day sequential campaign into one week while losing well under half a percentage point of median yield.
# - **Q3.** ARD reports a large unit-cube lengthscale $\ell_s > 1.5$ on stirring speed. Does that mean stirring has *strictly zero* effect on yield?
#   - *Answer:* No. A long lengthscale indicates *gentle, nearly linear* variation across $[0, 1]$ rather than zero slope; in `models.reactor`, stirring contributes $+1.0 u_4$ (`+1.0 %` yield from $250\text{ rpm}$ to $400\text{ rpm}$ at the upper limit), so pushing $s \to 400\text{ rpm}$ captures an extra percentage point of yield that fixing $s = 250\text{ rpm}$ forfeits.

# %% [markdown]
# ## 6. Exercises
#
# Complete worked solutions with exact `12 + N_new` budget accounting, quantitative assertions, and publication figures are available in [Worked Solutions](../solutions/19_solutions.ipynb).
#
# 1. **Tight-budget campaign (`12 logged + 12 new = 24` total runs versus `12 + 28 = 40` total runs):** Run sequential noisy EI (`batch=1`) across four seeds (`0..3`) when only $N_{\text{new}} = 12$ new reactor trials are authorised (`24` total runs) and compare against the standard $N_{\text{new}} = 28$ allocation (`40` total runs). Quantify the loss in median true noise-free yield, verify how the surrogate's stated latent standard deviation `rec["std"]` responds to the smaller budget, and check empirical interval coverage against the true yield at $\mathbf{x}_{\text{rec}}$.
# 2. **Fixing the weak stirring factor at $250\text{ rpm}$ (`3-D` search, `12 + 28 = 40` total runs):** Because ARD identifies stirring speed as weakly active, test a dimension-reduced policy that fixes all `28` new trials at the midpoint $s = 250\text{ rpm}$ (`u_4 = 0`) and optimises over the 3-D box $(T, t, c)$ warm-started from `X0[:, :3]` and `-y0` across four seeds (`0..3`). Compare its true 4-D yield `models.reactor([T_rec, t_rec, c_rec, 250.0])` against full 4-D sequential BO (`12 + 28 = 40`), verifying the $\approx 1.0\text{ \%}$ theoretical ceiling penalty.
# 3. **Full capstone ablation (`total runs` in $\{24, 40\}$ times `batch size` $q \in \{1, 4\}$ times `recommendation rule`):** Write a reusable `run_reactor_campaign(n_new, batch, seed)` function enforcing `total_runs == 12 + n_new` and evaluate all four `(n_new, batch)` combinations $n_{\text{new}} \in \{12, 28\}$ (`24` versus `40` total runs) and $q \in \{1, 4\}$ across four seeds (`0..3`), recording both the denoised posterior-mean recommendation `bo.recommend` and the naive raw best-observed recipe `best_x`. Plot the multi-seed ablation in `sol19_capstone_ablation`.
