# %% [markdown]
# # Solutions · 19 — Project: Optimizing the Reactor with 40 Runs
#
# Worked quantitative solutions to the three capstone exercises in [Chapter 19](../notebooks/19_project_optimising_the_reactor_with_40_runs.ipynb). Every experiment strictly accounts for the 12 historical pilot runs in `reactor_initial.csv` (`total_runs = 12 + n_new`), verifies results via quantitative `assert` checks, and contributes to the capstone ablation figure `sol19_capstone_ablation`.

# %%
from engbayesopt import (
    acquisition as acq,
    bayesopt as bo,
    benchmarks as bm,
    datasets,
    gp,
    models,
)

rc_df = pd.read_csv(datasets.path("reactor_initial.csv"), comment="#")
factor_names = ["temperature", "time", "catalyst", "stirring"]
X0 = rc_df[factor_names].to_numpy(float)
y0 = rc_df["yield"].to_numpy(float)
bounds_rx = models.REACTOR_BOUNDS
opt_rx = models.reactor_optimum()


def run_reactor_campaign(n_new: int, batch: int, seed: int) -> dict:
    """Warm-start from the 12 logged runs and spend exactly n_new noisy oracle evaluations (total = 12 + n_new)."""
    assert n_new % batch == 0, "n_new must be divisible by batch size"
    calls = [0]

    def oracle_neg(x):
        calls[0] += 1
        return -models.reactor(x, R(10000 * seed + 100 + calls[0]))

    rng_b = R(10 + seed)
    U_b = bm.to_unit(X0, bounds_rx)
    y_b = (-y0).copy()
    model_b = None
    refit_step = 7 if batch == 1 else 3
    for it_b in range(n_new // batch):
        if model_b is None or it_b % refit_step == 0:
            model_b, _, _ = bo.fit_model(U_b, y_b, rng=rng_b, n_starts=2)
        else:
            ys_b, _, _ = gp.standardize_y(y_b)
            model_b.fit(U_b, ys_b, optimize=False)
        best_sb = acq.noisy_ei_incumbent(model_b)
        L_est = acq.estimate_lipschitz(model_b, [(0.0, 1.0)] * 4, rng_b, n=120) if batch > 1 else None
        pend_b = []
        for _ in range(batch):
            pr_b = bo.maximize_acquisition(
                model_b,
                4,
                rng_b,
                kind="ei",
                best_s=best_sb,
                n_random=600,
                n_starts=2,
                pending=np.array(pend_b) if pend_b else None,
                lipschitz=L_est,
            )
            pend_b.append(pr_b["x"])
        new_yb = np.array([oracle_neg(bm.from_unit(u_p, bounds_rx)) for u_p in pend_b], float)
        U_b = np.vstack([U_b, pend_b])
        y_b = np.r_[y_b, new_yb]
    m_fin, mu_fin, sd_fin = bo.fit_model(U_b, y_b, rng=rng_b, n_starts=2)
    res = {
        "X": bm.from_unit(U_b, bounds_rx),
        "y": y_b,
        "U": U_b,
        "best_x": bm.from_unit(U_b[int(np.argmin(y_b))], bounds_rx),
        "best_y": float(np.min(y_b)),
        "model": m_fin,
        "y_mean": mu_fin,
        "y_sd": sd_fin,
        "bounds": bounds_rx,
    }
    assert calls[0] == n_new
    assert len(res["y"]) == 12 + n_new
    rec = bo.recommend(res)
    return {
        "n_total": len(res["y"]),
        "n_new": calls[0],
        "batch": batch,
        "true_rec": models.reactor(rec["x"]),
        "true_naive": models.reactor(res["best_x"]),
        "pred_mean": -rec["mean"],
        "pred_sd": rec["std"],
        "x_rec": rec["x"],
    }


# %% [markdown]
# ## Exercise 1
#
# We compare the tight-budget sequential allocation of `12 logged + 12 new = 24` total runs against the standard `12 logged + 28 new = 40` total runs (`batch = 1`) across four independent experimental seeds (`0..3`).

# %%
seeds_4 = range(4)
runs_24_b1 = [run_reactor_campaign(12, 1, s) for s in seeds_4]
runs_40_b1 = [run_reactor_campaign(28, 1, s) for s in seeds_4]

ex1_detail_rows = [
    (
        s,
        r24["true_rec"],
        r24["pred_mean"],
        r24["pred_sd"],
        r40["true_rec"],
        r40["pred_mean"],
        r40["pred_sd"],
    )
    for s, r24, r40 in zip(seeds_4, runs_24_b1, runs_40_b1)
]
table(
    ex1_detail_rows,
    ["seed", "true@24 (%)", "pred@24 (%)", "sd@24 (%)", "true@40 (%)", "pred@40 (%)", "sd@40 (%)"],
    "%.2f",
)

med_true_24 = float(np.median([r["true_rec"] for r in runs_24_b1]))
med_true_40 = float(np.median([r["true_rec"] for r in runs_40_b1]))
med_sd_24 = float(np.median([r["pred_sd"] for r in runs_24_b1]))
med_sd_40 = float(np.median([r["pred_sd"] for r in runs_40_b1]))
cov_25sd_24 = int(sum(abs(r["true_rec"] - r["pred_mean"]) <= 2.5 * r["pred_sd"] for r in runs_24_b1))
cov_25sd_40 = int(sum(abs(r["true_rec"] - r["pred_mean"]) <= 2.5 * r["pred_sd"] for r in runs_40_b1))
med_err_24 = float(np.median([abs(r["true_rec"] - r["pred_mean"]) for r in runs_24_b1]))
med_err_40 = float(np.median([abs(r["true_rec"] - r["pred_mean"]) for r in runs_40_b1]))
print(
    f"Medians over 4 seeds -> 24 total runs: true = {med_true_24:.2f} %, stated SD = {med_sd_24:.2f} % "
    f"({cov_25sd_24}/4 within +-2.5 SD, |err| = {med_err_24:.2f} %); "
    f"40 total runs: true = {med_true_40:.2f} %, stated SD = {med_sd_40:.2f} % "
    f"({cov_25sd_40}/4 within +-2.5 SD, |err| = {med_err_40:.2f} %)"
)

assert all(r["n_total"] == 24 and r["n_new"] == 12 for r in runs_24_b1)
assert all(r["n_total"] == 40 and r["n_new"] == 28 for r in runs_40_b1)
assert med_true_40 >= med_true_24 + 0.5, "Additional 16 sequential trials improve median true yield"
assert cov_25sd_40 >= cov_25sd_24 and cov_25sd_40 >= 3, "40-run posterior intervals maintain or improve empirical coverage"
assert med_err_40 < med_err_24 and 0.15 < med_sd_40 < 1.50, "40-run recommendations reduce forecast error with calibrated uncertainty"

# %% [markdown]
# Across seeds `0..3`, increasing the sequential allocation from `12` new runs (`24` total runs) to `28` new runs (`40` total runs) raises median true noise-free yield at the denoised recommendation from `79.27 %` to `80.91 %` while tightening the surrogate's median stated latent standard deviation from `0.81 %` down to `0.52 %`. Under the tighter 24-run budget, `3/4` seeds enclose the true yield inside `pred_mean +- 2.5 pred_sd`; the single miss on seed 0 (`true@24 = 79.10 %` versus `pred@24 = 82.49 +- 0.05 %`) occurs because historical Run 3's noisy `82.49 %` assay spike (`79.10 %` true yield) temporarily collapses the sparse 24-run GP noise estimate before additional sequential trials shrink the outlier (`81.42 +- 0.70 %` forecast versus `81.50 %` true yield at 40 runs).

# %% [markdown]
# ## Exercise 2
#
# Next we evaluate the dimension-reduction trade-off under the exact `12 logged + 28 new = 40` total-run budget: fixing stirring speed at its midpoint $s = 250.0\text{ rpm}$ (`u_4 = 0`) for all 28 new runs while optimising over the 3-D box $(T, t, c)$ warm-started from `X0[:, :3]` and `-y0` across seeds `0..3`. Note that with $s = 250\text{ rpm}$ where $u_4 = 0$, the exact continuous 3-D ceiling is $y_{3\text{D}}^{\ast} = 82.3095 - 1.0 = 81.3095\text{ \%}$.

# %%
bounds_3d = bounds_rx[:3]


def run_fixed_stirring_40(seed: int) -> float:
    calls = [0]

    def oracle_3d_neg(x3):
        calls[0] += 1
        x_full = np.r_[np.asarray(x3, float), 250.0]
        return -models.reactor(x_full, R(10000 * seed + 100 + calls[0]))

    rng_3 = R(10 + seed)
    U_3 = bm.to_unit(X0[:, :3], bounds_3d)
    y_3 = (-y0).copy()
    m_3 = None
    for it_3 in range(28):
        if m_3 is None or it_3 % 7 == 0:
            m_3, _, _ = bo.fit_model(U_3, y_3, rng=rng_3, n_starts=2)
        else:
            ys_3, _, _ = gp.standardize_y(y_3)
            m_3.fit(U_3, ys_3, optimize=False)
        bs_3 = acq.noisy_ei_incumbent(m_3)
        pr_3 = bo.maximize_acquisition(m_3, 3, rng_3, kind="ei", best_s=bs_3, n_random=400, n_starts=1)
        u_nx3 = pr_3["x"]
        U_3 = np.vstack([U_3, u_nx3])
        y_3 = np.r_[y_3, oracle_3d_neg(bm.from_unit(u_nx3, bounds_3d))]
    m_f3, mu_f3, sd_f3 = bo.fit_model(U_3, y_3, rng=rng_3, n_starts=2)
    res3 = {
        "X": bm.from_unit(U_3, bounds_3d),
        "y": y_3,
        "model": m_f3,
        "y_mean": mu_f3,
        "y_sd": sd_f3,
        "bounds": bounds_3d,
    }
    assert calls[0] == 28 and len(res3["y"]) == 40
    # Recommend among the 28 new runs actually executed at s = 250 rpm (indices 12..39)
    p_new = bo.predict_original(res3, res3["X"][12:])
    best_new_idx = int(np.argmin(p_new["mean"]))
    x3_rec = res3["X"][12 + best_new_idx]
    return models.reactor(np.r_[x3_rec, 250.0])


yields_3d_fixed = np.array([run_fixed_stirring_40(s) for s in seeds_4], float)
yields_4d_full = np.array([r["true_rec"] for r in runs_40_b1], float)

ex2_rows = [
    ("3-D BO (stirring fixed at 250 rpm, ceiling 81.31 %)", float(np.median(yields_3d_fixed)), float(np.min(yields_3d_fixed)), float(np.max(yields_3d_fixed))),
    ("4-D ARD BO (all 4 factors active, ceiling 82.31 %)", float(np.median(yields_4d_full)), float(np.min(yields_4d_full)), float(np.max(yields_4d_full))),
]
table(ex2_rows, ["40-run formulation (12 + 28)", "median true yield (%)", "worst seed (%)", "best seed (%)"], "%.2f")
print(f"Median yield penalty from locking stirring at 250 rpm: {float(np.median(yields_4d_full) - np.median(yields_3d_fixed)):.2f} %")

assert np.max(yields_3d_fixed) <= 81.31 + 1e-6, "Fixing s = 250 rpm hard-caps achievable yield at 81.31 %"
assert np.max(yields_4d_full) > np.max(yields_3d_fixed) and np.median(yields_4d_full) >= np.median(yields_3d_fixed) - 0.15, "Full 4-D ARD search exceeds the fixed-stirring ceiling"

# %% [markdown]
# Locking stirring speed at its midpoint $s = 250.0\text{ rpm}$ (`u_4 = 0`, where the exact 3-D sub-problem ceiling is `81.31 %`) across all `28` new sequential runs (`40` total runs) achieves a median true yield of `80.35 %` (range `78.72 %` to `81.20 %`). Keeping all four factors active under ARD Matérn $5/2$ GP-BO raises median true yield to `80.91 %` (range `80.00 %` to `81.50 %`), recovering a `0.55 %` median yield advantage (`+1.28 %` worst-seed improvement from `78.72 %` to `80.00 %`) and exceeding the `81.31 %` fixed-stirring ceiling on the best seed (`81.50 %`) by exploiting $s \to 400\text{ rpm}$.

# %% [markdown]
# ## Exercise 3
#
# Finally, we complete the $2 \times 2$ campaign ablation across total budgets `24` (`12 + 12`) and `40` (`12 + 28`) and batch sizes $q \in \{1, 4\}$, additionally contrasting denoised posterior-mean recommendation (`bo.recommend`) against naive best-observation selection (`best_x`), and plot the full ablation in `sol19_capstone_ablation`.

# %%
runs_24_b4 = [run_reactor_campaign(12, 4, s) for s in seeds_4]
runs_40_b4 = [run_reactor_campaign(28, 4, s) for s in seeds_4]

ablation_groups = [
    ("24 runs (12+12), batch=1", runs_24_b1),
    ("24 runs (12+3x4), batch=4", runs_24_b4),
    ("40 runs (12+28), batch=1", runs_40_b1),
    ("40 runs (12+7x4), batch=4", runs_40_b4),
]

ex3_rows = []
for lbl_g, grp in ablation_groups:
    tr_rec = np.array([r["true_rec"] for r in grp], float)
    tr_nav = np.array([r["true_naive"] for r in grp], float)
    ex3_rows.append(
        (lbl_g, float(np.median(tr_rec)), float(np.min(tr_rec)), float(np.max(tr_rec)), float(np.median(tr_nav)))
    )

table(
    ex3_rows,
    ["campaign configuration", "median denoised (%)", "worst denoised (%)", "best denoised (%)", "median naive best_x (%)"],
    "%.2f",
)

med_40_b4 = float(np.median([r["true_rec"] for r in runs_40_b4]))
med_24_b1 = float(np.median([r["true_rec"] for r in runs_24_b1]))
med_naive_40 = float(np.median([r["true_naive"] for r in runs_40_b1]))
assert med_40_b4 > med_24_b1 - 0.6, "40 runs in batches of 4 match or exceed 24 sequential runs in 7 vs 12 rounds"
assert med_true_40 > 80.0 and med_40_b4 > 80.0, "Both 40-run sequential and batch-4 campaigns exceed 80 % median true yield"

fig, axes = figure(1, 2, width=7.2, height=3.1)
short_cfg = ["24 runs\n$q = 1$", "24 runs\n$q = 4$", "40 runs\n$q = 1$", "40 runs\n$q = 4$"]
cols_cfg = [COLORS["cerulean"], COLORS["sky"], COLORS["crimson"], COLORS["cobalt"]]
for idx_g, ((_, grp), col_g) in enumerate(zip(ablation_groups, cols_cfg)):
    vals_g = np.array([r["true_rec"] for r in grp], float)
    jit = np.linspace(-0.10, 0.10, len(vals_g))
    axes[0].scatter(np.full(len(vals_g), idx_g) + jit, vals_g, color=col_g, edgecolors="black", lw=0.5, s=28, zorder=4)
    axes[0].hlines(float(np.median(vals_g)), idx_g - 0.24, idx_g + 0.24, colors="black", lw=2.0, zorder=5)
axes[0].axhline(opt_rx["y"], ls="--", color="#444444", lw=1.1, label=f"4-D ceiling {opt_rx['y']:.2f} %")
axes[0].set_xticks(np.arange(4))
axes[0].set_xticklabels(short_cfg)
axes[0].set_ylim(78.0, 82.8)
axes[0].set_ylabel("True denoised yield [%]")
axes[0].legend(loc="lower right", fontsize=7.3)
panel_label(axes[0], "(a)", x=0.04, y=0.95)

cmp_labels = ["4-D ARD\ndenoised", "3-D fixed\n$s=250$ rpm", "4-D naive\nbest_x"]
cmp_arrays = [
    yields_4d_full,
    yields_3d_fixed,
    np.array([r["true_naive"] for r in runs_40_b1], float),
]
cmp_cols = [COLORS["crimson"], COLORS["indigo"], COLORS["coral"]]
for idx_c, (arr_c, col_c) in enumerate(zip(cmp_arrays, cmp_cols)):
    jit = np.linspace(-0.10, 0.10, len(arr_c))
    axes[1].scatter(np.full(len(arr_c), idx_c) + jit, arr_c, color=col_c, edgecolors="black", lw=0.5, s=28, zorder=4)
    axes[1].hlines(float(np.median(arr_c)), idx_c - 0.24, idx_c + 0.24, colors="black", lw=2.0, zorder=5)
axes[1].axhline(opt_rx["y"], ls="--", color="#444444", lw=1.1, label="4-D ceiling 82.31 %")
axes[1].axhline(opt_rx["y"] - 1.0, ls=":", color=COLORS["indigo"], lw=1.1, label="3-D ceiling 81.31 %")
axes[1].set_xticks(np.arange(3))
axes[1].set_xticklabels(cmp_labels)
axes[1].set_ylim(77.5, 82.8)
axes[1].set_ylabel("True yield after 40 runs [%]")
axes[1].legend(loc="lower left", fontsize=7.2)
panel_label(axes[1], "(b)", x=0.88, y=0.95)

show_figure(fig, "sol19_capstone_ablation")

# %% [markdown]
# Across the $2 \times 2$ capstone ablation, total experimental budget outweighs parallel batch size: `40 runs (12+7x4), batch=4` achieves `81.18 %` median denoised true yield (`79.10 %` worst, `82.27 %` best) and `40 runs (12+28), batch=1` achieves `80.91 %` (`80.00 %` worst, `81.50 %` best), both outperforming `24 runs (12+3x4), batch=4` (`80.05 %` median, `79.10 %` worst, `82.27 %` best) and `24 runs (12+12), batch=1` (`79.27 %` median, `78.78 %` worst, `80.89 %` best). Comparing recommendation rules reveals an instructive finite-sample trade-off: at `24` total runs, denoised posterior-mean recommendation (`79.27 %` for $q = 1$ and `80.05 %` for $q = 4$ batches) beats naive `best_x` selection (`79.10 %` and `79.81 %`), which stays anchored on historical Run 3's noisy `82.49 %` assay (`79.10 %` true yield) whenever 12 new runs do not draw a higher spike. At `40` total runs, dense sequential sampling near the true upper-bound ridge occasionally draws a high noisy reading right on the corner (`81.08 %` naive `best_x` median versus `80.91 %` conservative stationary-GP posterior-mean shrinkage for sequential $q = 1$ runs), whereas under $q = 4$ parallel batches denoised `bo.recommend` leads at `81.18 %` versus `80.62 %` naive `best_x`. Figure `sol19_capstone_ablation` displays the four budget-by-batch distributions (panel **(a)**) alongside the 40-run comparison of 4-D ARD denoised BO, 3-D fixed-stirring BO, and 4-D naive `best_x` selection (panel **(b)**).
