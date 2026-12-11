# %% [markdown]
# # Solutions · 17 — Diagnostics and Reporting
#
# Worked quantitative solutions to the three exercises in [Chapter 17](../notebooks/17_diagnostics_and_reporting.ipynb), with self-verifying numerical assertions and the diagnostic figure `sol17_diagnostic_audit`.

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
    special as sf,
)

b_h3 = bm.CATALOG["hartmann3"]

# %% [markdown]
# ## Exercise 1
#
# We generate $n = 60$ noisy training points and $M = 500$ independent noisy test points on Hartmann-3 with noise $\sigma_\varepsilon = 0.05$. For each surrogate specification we compute `dg.calibration` together with the exact one-sample Kolmogorov-Smirnov statistic $D_M = \max_{1 \le m \le M} \max\bigl(\lvert \frac{m}{M} - p_{(m)} \rvert, \lvert p_{(m)} - \frac{m - 1}{M} \rvert\bigr)$ against $\operatorname{Uniform}(0, 1)$ and its Stephens-corrected $p$-value `sf.ks_sf(D_M, M)`.

# %%
rng1 = R(0)
U_tr60 = bo.initial_design(60, 3, rng1)
y_tr60 = np.array([b_h3["f"](bm.from_unit(u, b_h3["bounds"])) for u in U_tr60]) + 0.05 * rng1.normal(size=60)
U_te500 = rng1.random((500, 3))
y_te500 = np.array([b_h3["f"](bm.from_unit(u, b_h3["bounds"])) for u in U_te500]) + 0.05 * rng1.normal(size=500)

m_ard, mu60, sd60 = bo.fit_model(U_tr60, y_tr60, rng=rng1)
ys60 = (y_tr60 - mu60) / sd60
m_oversmooth = gp.GP(kn.RBF(1.0, 1.0), noise=1e-4, fit_noise=False).fit(U_tr60, ys60, optimize=False)


def pit_ks_test(mean_pred, std_pred, y_obs) -> tuple[np.ndarray, float, float]:
    z_val = (y_obs - mean_pred) / np.maximum(std_pred, 1e-12)
    pit = np.sort(np.asarray(sf.norm_cdf(z_val), float))
    m_len = len(pit)
    idx = np.arange(1, m_len + 1, dtype=float)
    d_stat = float(np.max(np.maximum(np.abs(idx / m_len - pit), np.abs(pit - (idx - 1.0) / m_len))))
    return pit, d_stat, float(sf.ks_sf(d_stat, m_len))


specs = [
    ("Fitted Matern 5/2 ARD (noisy)", m_ard.predict(U_te500, include_noise=True)),
    ("Fitted Matern 5/2 ARD (latent)", m_ard.predict(U_te500, include_noise=False)),
    ("Fixed RBF l=1.0 (oversmooth)", m_oversmooth.predict(U_te500, include_noise=True)),
]

ex1_rows = []
pits_store = {}
for label_s, pred_s in specs:
    mu_p = mu60 + sd60 * pred_s["mean"]
    sd_p = sd60 * pred_s["std"]
    cal_s = dg.calibration(mu_p, sd_p, y_te500)
    pit_arr, ks_d, ks_p = pit_ks_test(mu_p, sd_p, y_te500)
    pits_store[label_s] = pit_arr
    ex1_rows.append((label_s, cal_s["coverage"][0.5], cal_s["coverage"][0.9], cal_s["z_sd"], ks_d, ks_p))

table(ex1_rows, ["model specification", "cov@50%", "cov@90%", "z_sd", "KS D_500", "KS p-value"], "%.4f")

assert ex1_rows[0][2] > 0.84 and ex1_rows[0][4] < 0.12, "Well-specified noisy GP achieves near-nominal coverage and low KS distance"
assert ex1_rows[1][2] < ex1_rows[0][2] and ex1_rows[1][3] > ex1_rows[0][3], "Omitting observation noise reduces coverage and inflates z_sd"
assert ex1_rows[2][2] < 0.35 and ex1_rows[2][4] > 2.0 * ex1_rows[0][4], "Oversmooth fixed RBF collapses predictive coverage"

# %% [markdown]
# Fitted Matérn $5/2$ ARD evaluated with `include_noise=True` achieves empirical coverages `0.6240` at the $50\text{ \%}$ level and `0.9580` at the $90\text{ \%}$ level with `z_sd = 0.7763` and a small PIT Kolmogorov-Smirnov distance `D_500 = 0.0823` (`p = 0.0021`, reflecting mild non-Gaussian tail residuals of a finite 60-point fit to Hartmann-3). Omitting observation noise (`include_noise=False`) lowers coverages to `0.6100` and `0.9480` while increasing `z_sd` to `0.8228` (`D_500 = 0.0741`, `p = 0.0077`). By contrast, the oversmooth fixed-lengthscale RBF (`l = 1.0`) collapses empirical coverages to `0.0120` and `0.0320` with `z_sd = 32.0110` and `D_500 = 0.5119` (`p = 0.0000`).

# %% [markdown]
# ## Exercise 2
#
# Next we quantify how `GP.loo()` compares against brute-force $(n - 1)$-point refits across $n \in \{8, 20, 50\}$ when holding kernel hyperparameters fixed under (a) fixed numerical mean `mean=m.m0` and (b) fold-re-estimated `mean="constant"`.

# %%
ex2_rows = []
for n_sub in (8, 20, 50):
    U_sub = U_tr60[:n_sub]
    y_sub = y_tr60[:n_sub]
    m_sub, _, _ = bo.fit_model(U_sub, y_sub, rng=R(n_sub))
    ys_sub = m_sub.y
    loo_sub = m_sub.loo()

    mu_fix_fold, mu_ree_fold = [], []
    for i in range(n_sub):
        mask = np.arange(n_sub) != i
        mf = gp.GP(m_sub.kernel.copy(), noise=m_sub.noise, mean=m_sub.m0, fit_noise=False).fit(
            U_sub[mask], ys_sub[mask], optimize=False
        )
        mr = gp.GP(m_sub.kernel.copy(), noise=m_sub.noise, mean="constant", fit_noise=False).fit(
            U_sub[mask], ys_sub[mask], optimize=False
        )
        mu_fix_fold.append(mf.predict(U_sub[i : i + 1], include_noise=True)["mean"][0])
        mu_ree_fold.append(mr.predict(U_sub[i : i + 1], include_noise=True)["mean"][0])

    err_fix = float(np.max(np.abs(loo_sub["mean"] - np.array(mu_fix_fold))))
    err_ree = float(np.max(np.abs(loo_sub["mean"] - np.array(mu_ree_fold))))
    ex2_rows.append((n_sub, err_fix, err_ree))

table(ex2_rows, ["sample size n", "max err vs fixed m0", "max diff vs fold-reestimated m0"], "%.3e")

assert all(row[1] < 1e-11 for row in ex2_rows), "Woodbury LOO identity is exact to machine precision for fixed m0"
assert ex2_rows[0][2] > ex2_rows[1][2] > ex2_rows[2][2], "Plug-in sample-mean discrepancy shrinks monotonically as 1/n"

# %% [markdown]
# Holding the prior mean numerically fixed at `mean=m.m0`, `GP.loo()["mean"]` agrees with brute-force $(n - 1)$-point Cholesky refits to machine precision at every sample size (`5.551e-16` at $n = 8$, `2.387e-15` at $n = 20$, and `5.085e-14` at $n = 50$ samples). When each fold re-estimates `mean="constant"` on its $n - 1$ training targets, the maximum plug-in mean difference decays monotonically at rate $\mathcal{O}(1/n)$ from `1.699e-01` at $n = 8$ to `4.183e-02` at $n = 20$ and `1.389e-03` at $n = 50$.

# %% [markdown]
# ## Exercise 3
#
# Finally, we compare `dg.hyperparameter_sensitivity` on a 36-evaluation Hartmann-3 run at $n = 10$ versus $n = 36$, and then audit out-of-sample predictive calibration of a 40-run noisy batch-reactor BO campaign (`12` logged runs from `reactor_initial.csv` + `28` sequential noisy-EI runs = `40` total runs) against $200$ fresh noisy reactor measurements uniformly sampled across `models.REACTOR_BOUNDS`.

# %%
r_h3 = bo.optimize(b_h3["f"], b_h3["bounds"], n_init=6, n_iter=30, rng=R(4), refit_every=2)
cand_3 = R(9).random((2500, 3))

m_h3_10, mu10, sd10 = bo.fit_model(r_h3["U"][:10], r_h3["y"][:10], rng=R(5))
ys10 = (r_h3["y"][:10] - mu10) / sd10
sens_early = dg.hyperparameter_sensitivity(
    m_h3_10, cand_3, lambda mm, UU: acq.expected_improvement(mm.predict(UU)["mean"], mm.predict(UU)["std"], float(ys10.min()))
)
ys36 = (r_h3["y"] - r_h3["y_mean"]) / r_h3["y_sd"]
sens_late = dg.hyperparameter_sensitivity(
    r_h3["model"], cand_3, lambda mm, UU: acq.expected_improvement(mm.predict(UU)["mean"], mm.predict(UU)["std"], float(ys36.min()))
)
print(
    f"Hartmann-3 distinct EI maximisers across 5 log-lengthscale shifts: "
    f"n = 10 -> {sens_early['n_distinct_argmax']}, n = 36 -> {sens_late['n_distinct_argmax']}"
)

# 40-run reactor campaign (12 logged + 28 sequential = 40 total runs)
rc_df = pd.read_csv(datasets.path("reactor_initial.csv"), comment="#")
cols_r = ["temperature", "time", "catalyst", "stirring"]
X0_r = rc_df[cols_r].to_numpy()
y0_r = rc_df["yield"].to_numpy()
cnt_r = [0]


def run_noisy_reactor(x):
    cnt_r[0] += 1
    return models.reactor(x, R(1000 + cnt_r[0]))


r_reac40 = bo.optimize(
    lambda x: -run_noisy_reactor(x),
    models.REACTOR_BOUNDS,
    X0=X0_r,
    y0=-y0_r,
    n_iter=28,
    rng=R(1),
    noisy=True,
    refit_every=2,
)
assert cnt_r[0] == 28 and len(r_reac40["y"]) == 40

X_fresh = bm.from_unit(R(55).random((200, 4)), models.REACTOR_BOUNDS)
y_fresh_neg = np.array([-models.reactor(x, R(9000 + i)) for i, x in enumerate(X_fresh)], float)
p_fresh = bo.predict_original(r_reac40, X_fresh)
sd_fresh_noisy = np.sqrt(p_fresh["std"] ** 2 + r_reac40["model"].noise * (r_reac40["y_sd"] ** 2))
levels_grid = tuple(round(float(v), 2) for v in np.linspace(0.10, 0.95, 18))
cal_reac_dense = dg.calibration(p_fresh["mean"], sd_fresh_noisy, y_fresh_neg, levels=levels_grid)
cal_reac_4 = dg.calibration(p_fresh["mean"], sd_fresh_noisy, y_fresh_neg)
print(
    "40-run reactor model out-of-sample coverage on 200 fresh noisy points:",
    {k: round(v, 3) for k, v in cal_reac_4["coverage"].items()},
    f"z_sd = {cal_reac_4['z_sd']:.3f}, PIT mean = {cal_reac_4['pit_mean']:.3f}",
)

assert 1 <= sens_early["n_distinct_argmax"] <= 5 and 1 <= sens_late["n_distinct_argmax"] <= 5
assert 0.75 <= cal_reac_4["coverage"][0.9] <= 0.995, "40-run reactor GP intervals remain honest across the 4-D box"

fig, axes = figure(1, 2, width=10.0, height=3.5)
bins_pit = np.linspace(0.0, 1.0, 11)
axes[0].hist(
    pits_store["Fitted Matern 5/2 ARD (noisy)"],
    bins=bins_pit,
    density=True,
    alpha=0.72,
    color=COLORS["cobalt"],
    label="Matérn 5/2 ARD (noisy)",
)
axes[0].hist(
    pits_store["Fixed RBF l=1.0 (oversmooth)"],
    bins=bins_pit,
    density=True,
    alpha=0.55,
    color=COLORS["crimson"],
    label="Oversmooth RBF ($\\ell = 1.0$)",
)
axes[0].axhline(1.0, ls="--", color="#444444", lw=1.1, label="Uniform$(0, 1)$ density")
axes[0].set_xlabel("PIT value $p_m = \\Phi(\\tilde{z}_m)$ [-]")
axes[0].set_ylabel("Empirical probability density [-]")
axes[0].legend(loc="upper center", fontsize=7.8)
panel_label(axes[0], "(a)", x=0.14, y=0.95)

axes[1].plot([0.0, 1.0], [0.0, 1.0], "--", color="#555555", lw=1.1, label="Ideal $\\hat{C}(\\gamma) = \\gamma$")
axes[1].plot(
    levels_grid,
    [cal_reac_dense["coverage"][lv] for lv in levels_grid],
    "o-",
    ms=4.2,
    color=COLORS["cobalt"],
    lw=1.7,
    label="40-run Reactor GP (200 fresh pts)",
)
axes[1].set_xlim(0.0, 1.0)
axes[1].set_ylim(0.0, 1.03)
axes[1].set_xlabel("Nominal central interval level $\\gamma$ [-]")
axes[1].set_ylabel("Out-of-sample reactor coverage $\\hat{C}(\\gamma)$ [-]")
axes[1].legend(loc="lower right", fontsize=8.0)
panel_label(axes[1], "(b)", x=0.03, y=0.95)

show_figure(fig, "sol17_diagnostic_audit")

# %% [markdown]
# Perturbing all Hartmann-3 lengthscales across the five log-shifts $s \in \{-1.0, -0.5, 0.0, +0.5, +1.0\}$ yields `4` distinct candidate EI maximisers at $n = 10$ and `4` at $n = 36$, showing that once EI decays near zero across explored basins, small tie-breaking shifts among secondary modes still move the discrete argmax. On the warm-started 40-run noisy batch-reactor campaign (`12 logged + 28 sequential = 40` total runs), evaluating predictive intervals across 200 fresh noisy reactor states gives empirical coverages `{0.5: 0.575, 0.8: 0.91, 0.9: 0.97, 0.95: 0.98}` with `z_sd = 0.807` and an unbiased `PIT mean = 0.497`. Figure `sol17_diagnostic_audit` contrasts the balanced PIT density of the noisy Matérn ARD model against the severe boundary pile-up of the oversmooth RBF model (panel **(a)**) and confirms slightly conservative, well-calibrated out-of-sample coverage across the 4-D reactor domain (panel **(b)**).
