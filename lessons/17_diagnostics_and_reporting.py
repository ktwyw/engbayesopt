# %% [markdown]
# # 17 — Diagnostics and Reporting
#
# ## 1. Learning Objectives and Engineering Context
#
# Every Bayesian-optimisation run returns a candidate operating state, yet a bare vector of numbers without uncertainty verification, model-stability evidence, and convergence caveats is unsuitable for engineering sign-off. A Gaussian-process surrogate can interpolate its training log while remaining severely overconfident between points, pinning ARD lengthscales against optimiser bounds, or proposing a next trial that jumps across the operating window under a modest shift in estimated correlation scale.
#
# This chapter assembles five quantitative diagnostics — closed-form Leave-One-Out (LOO) cross-validation, central predictive-interval calibration, ARD hyperparameter-drift tracking, lengthscale-perturbation sensitivity of the acquisition maximiser, and multi-seed median/interquartile regret summaries — into a reproducible engineering report template.
#
# **Learning objectives**
#
# - **Conceptual:** Interpret predictive-interval coverage curves, standardised LOO residuals, ARD lengthscale drift, acquisition fragility, and acquisition-decay stopping rules.
# - **Algorithmic:** Derive and verify the $\mathcal{O}(n^3)$ analytic block-matrix LOO formulas $\mu_{-i} = y_i - \alpha_i / [\mathbf{K}_y^{-1}]_{ii}$ and $\sigma_{-i}^2 = 1 / [\mathbf{K}_y^{-1}]_{ii}$ (accounting explicitly for the fixed plug-in mean $m_0$ when `mean='constant'`), and implement empirical interval-coverage calibration from scratch in NumPy.
# - **Verification:** Audit well-specified versus misspecified surrogates on Hartmann-3, verify LOO predictions to machine precision against brute-force fold refits, and generate a complete engineering optimisation report.
#
# **Prerequisites:** Chapters 01–07 (Cholesky GP posteriors, marginal likelihood fitting, expected improvement, and noisy recommendations). **Estimated study time:** 60 min.

# %%
from engbayesopt import (
    acquisition as acq,
    bayesopt as bo,
    benchmarks as bm,
    diagnostics as dg,
    gp,
    kernels as kn,
    special as sf,
)

# %% [markdown]
# ## 2. Physical Principles and Mathematical Formulation
#
# ### Fast Analytic Leave-One-Out Cross-Validation
#
# Refitting an $n$-point GP from scratch on all $n$ leave-one-out folds would cost $\mathcal{O}(n^4)$ operations. Holding the fitted kernel hyperparameters $\boldsymbol{\theta}$ and the plug-in prior mean $m_0$ fixed across folds, the partitioned inverse (Woodbury / Schur-complement identity; Rasmussen and Williams 2006, Section 5.4.2, Eq. 5.12) yields every held-out predictive distribution from a single Cholesky factorisation of $\mathbf{K}_y = \mathbf{K}(\mathbf{X}, \mathbf{X}) + \sigma_\varepsilon^2 \mathbf{I}_n$. With $\boldsymbol{\alpha} = \mathbf{K}_y^{-1}(\mathbf{y} - m_0 \mathbf{1})$, the predictive mean and noisy predictive variance for observation $y_i$ given $\mathbf{y}_{-i}$ are
#
# $$\mu_{-i} = y_i - \frac{\alpha_i}{\bigl[\mathbf{K}_y^{-1}\bigr]_{ii}}, \qquad \sigma_{-i}^2 = \frac{1}{\bigl[\mathbf{K}_y^{-1}\bigr]_{ii}}$$
#
# > **Important plug-in mean note (`mean='constant'`):** In `GP.loo()`, $m_0 = \frac{1}{n}\sum_{j=1}^n y_j$ is held fixed at its full-sample value rather than re-estimated as $m_{0,-i} = \frac{1}{n-1}\sum_{j \ne i} y_j$ on each fold. Consequently, `GP.loo()` matches $(n - 1)$-point GP refits **identically** when `mean` is fixed numerically at `m.m0`, and differs by at most $\mathcal{O}(1/n)$ from fold-re-estimated sample means.
#
# From $(\mu_{-i}, \sigma_{-i})$, we form the standardised LOO residuals and total LOO log predictive density:
#
# $$z_i = \frac{y_i - \mu_{-i}}{\sigma_{-i}}, \qquad \mathcal{L}_{\text{LOO}}(\boldsymbol{\theta}) = \sum_{i=1}^n \left(-\frac{1}{2}\log(2\pi \sigma_{-i}^2) - \frac{1}{2} z_i^2\right)$$
#
# Under an accurate surrogate and Gaussian errors, $\{z_i\}_{i=1}^n$ has mean near $0$ and standard deviation near $1$; $s_z \gg 1$ diagnoses overconfident narrow intervals, whereas $s_z \ll 1$ diagnoses overly conservative wide intervals.
#
# ### Empirical Coverage Calibration and Probability Integral Transform
#
# Given $M$ held-out noisy validation points $(\tilde{\mathbf{x}}_m, \tilde{y}_m)$ with predictive means $\hat{\mu}_m$ and noisy predictive standard deviations $\hat{\sigma}_{\text{pred}, m} = \sqrt{\sigma_N^2(\tilde{\mathbf{x}}_m) + \hat{\sigma}_\varepsilon^2}$, the standardised residuals $\tilde{z}_m = (\tilde{y}_m - \hat{\mu}_m) / \hat{\sigma}_{\text{pred}, m}$ define the empirical central coverage at nominal confidence level $\gamma \in (0, 1)$ and the Probability Integral Transform (PIT) values $p_m$:
#
# $$\hat{C}(\gamma) = \frac{1}{M}\sum_{m=1}^M \mathbb{I}\Bigl(\lvert \tilde{z}_m \rvert \le \Phi^{-1}\bigl(\tfrac{1 + \gamma}{2}\bigr)\Bigr), \qquad p_m = \Phi(\tilde{z}_m)$$
#
# For a calibrated predictive distribution, $\hat{C}(\gamma) \approx \gamma$ across all $\gamma \in (0, 1)$, $\operatorname{SD}(\tilde{z}) \approx 1$, and $p_m \sim \operatorname{Uniform}(0, 1)$ with mean $0.5$.
#
# ### Acquisition Sensitivity and Multi-Seed Regret Reporting
#
# To test whether the proposed next experiment $\mathbf{u}_{\text{next}} = \arg\max_{\mathbf{u}} a(\mathbf{u}; \hat{\boldsymbol{\ell}})$ relies on poorly identified early lengthscales, `dg.hyperparameter_sensitivity` perturbs all log-lengthscales simultaneously by shifts $s \in \{-1.0, -0.5, 0.0, +0.5, +1.0\}$ so $\boldsymbol{\ell}^{(s)} = e^s \hat{\boldsymbol{\ell}}$ without re-optimising, counting the distinct discrete maximisers across a shared candidate pool. Finally, across $S$ independent campaign seeds with evaluation histories $\{y_{s,1:B}\}_{s=1}^S$, simple regret $r_{s,t} = \max\bigl(\min_{k \le t} y_{s,k} - f^{\ast}, 0\bigr)$ is skewed and non-negative, so `dg.regret_summary` reports the non-parametric median and interquartile envelope $[q_{25}(t), q_{75}(t)]$.
#
# ### Notation Table
#
# | Symbol | Meaning | Units / Domain |
# |---|---|---|
# | $\mathbf{K}_y, \boldsymbol{\alpha}$ | Noisy covariance matrix $\mathbf{K} + \sigma_\varepsilon^2 \mathbf{I}_n$ and weight vector $\mathbf{K}_y^{-1}(\mathbf{y} - m_0 \mathbf{1})$ | $\text{std}^2, \text{std}^{-1}$ |
# | $\mu_{-i}, \sigma_{-i}^2$ | Analytic LOO predictive mean and noisy variance for datum $i$ | $\text{std}, \text{std}^2$ |
# | $z_i, \mathcal{L}_{\text{LOO}}$ | Standardised LOO residual $(y_i - \mu_{-i})/\sigma_{-i}$ and LOO log predictive density | $[-]$ |
# | $\gamma, \hat{C}(\gamma)$ | Nominal central interval level and empirical validation coverage | $(0, 1)$ |
# | $p_m = \Phi(\tilde{z}_m)$ | Probability Integral Transform value on validation point $m$ | $(0, 1)$ |
# | $s, e^s \hat{\boldsymbol{\ell}}$ | Log-lengthscale perturbation shift and perturbed lengthscale vector | $[-]$ |
# | $q_{25}(t), q_{75}(t)$ | First and third quartiles of simple regret across seeds at evaluation $t$ | $\text{objective}$ |

# %% [markdown]
# ## 3. Inside the Algorithm: Step-by-Step Verification and Numerical Watch-Outs
#
# Before calling `GP.loo` or `dg.calibration`, we build both algorithms directly in NumPy on $n = 45$ noisy Hartmann-3 samples:
#
# 1. Compute $\mathbf{K}_y^{-1}$ from the Cholesky factor $\mathbf{L}$, form $\mu_{-i}$ and $\sigma_{-i}^2$ analytically, and compare against $45$ brute-force $(n - 1)$-point GP fits under both **fixed plug-in mean** (`mean=m.m0`) and **re-estimated fold mean** (`mean="constant"`).
# 2. Compute central coverage intervals from Wichura's inverse normal `sf.norm_ppf` and verify exact machine-precision agreement with `dg.calibration`.

# %%
b_h3 = bm.CATALOG["hartmann3"]
rng_v = R(17)
U_tr = bo.initial_design(45, 3, rng_v)
y_tr = np.array([b_h3["f"](bm.from_unit(u, b_h3["bounds"])) for u in U_tr]) + 0.05 * rng_v.normal(size=45)
m_tr, mu_tr, sd_tr = bo.fit_model(U_tr, y_tr, rng=rng_v)
ys_tr = (y_tr - mu_tr) / sd_tr

# Manual analytic LOO from stored Cholesky factor L and weight vector alpha
K_inv_manual = np.linalg.solve(m_tr.L.T, np.linalg.solve(m_tr.L, np.eye(len(ys_tr))))
diag_kinv = np.diag(K_inv_manual)
mu_loo_manual = ys_tr - m_tr.alpha / diag_kinv
var_loo_manual = 1.0 / diag_kinv
z_loo_manual = (ys_tr - mu_loo_manual) / np.sqrt(var_loo_manual)
lpd_manual = float(np.sum(-0.5 * np.log(2.0 * math.pi * var_loo_manual) - 0.5 * (z_loo_manual**2)))

# Brute-force (n - 1)-point GP fits: fixed plug-in m0 vs re-estimated constant m0
bf_fixed_mu, bf_fixed_var, bf_reest_mu = [], [], []
for i in range(len(ys_tr)):
    keep = np.arange(len(ys_tr)) != i
    m_fix = gp.GP(m_tr.kernel.copy(), noise=m_tr.noise, mean=m_tr.m0, fit_noise=False).fit(
        U_tr[keep], ys_tr[keep], optimize=False
    )
    p_fix = m_fix.predict(U_tr[i : i + 1], include_noise=True)
    bf_fixed_mu.append(p_fix["mean"][0])
    bf_fixed_var.append(p_fix["var"][0])

    m_ree = gp.GP(m_tr.kernel.copy(), noise=m_tr.noise, mean="constant", fit_noise=False).fit(
        U_tr[keep], ys_tr[keep], optimize=False
    )
    bf_reest_mu.append(m_ree.predict(U_tr[i : i + 1], include_noise=True)["mean"][0])

loo_lib = m_tr.loo()
err_fixed_mu = float(np.max(np.abs(mu_loo_manual - np.array(bf_fixed_mu))))
err_fixed_var = float(np.max(np.abs(var_loo_manual - np.array(bf_fixed_var))))
diff_reest_mu = float(np.max(np.abs(mu_loo_manual - np.array(bf_reest_mu))))

print(f"Max LOO discrepancy vs fixed-m0 brute-force refits: mean = {err_fixed_mu:.2e}, var = {err_fixed_var:.2e}")
print(f"Max LOO difference when m0 is re-estimated per fold (O(1/n) effect): {diff_reest_mu:.4f}")
print(f"Analytic LOO LPD = {lpd_manual:.4f} (library GP.loo = {loo_lib['log_pred_density']:.4f})")

assert err_fixed_mu < 1e-11 and err_fixed_var < 1e-11
assert np.allclose(mu_loo_manual, loo_lib["mean"], atol=1e-12)
assert abs(lpd_manual - loo_lib["log_pred_density"]) < 1e-10
assert diff_reest_mu < 0.15, "Fold re-estimation of sample mean differs only at O(1/n)"


def calibration_from_scratch(pred_mean, pred_std, y_obs, levels=(0.5, 0.8, 0.9, 0.95)) -> dict:
    z_val = (np.asarray(y_obs, float) - np.asarray(pred_mean, float)) / np.maximum(np.asarray(pred_std, float), 1e-12)
    cov = {lv: float(np.mean(np.abs(z_val) <= sf.norm_ppf(0.5 + 0.5 * lv))) for lv in levels}
    return {"coverage": cov, "z_sd": float(z_val.std()), "pit_mean": float(np.mean(sf.norm_cdf(z_val)))}


U_val = rng_v.random((400, 3))
y_val = np.array([b_h3["f"](bm.from_unit(u, b_h3["bounds"])) for u in U_val]) + 0.05 * rng_v.normal(size=400)
p_val = m_tr.predict(U_val, include_noise=True)
cal_manual = calibration_from_scratch(mu_tr + sd_tr * p_val["mean"], sd_tr * p_val["std"], y_val)
cal_lib = dg.calibration(mu_tr + sd_tr * p_val["mean"], sd_tr * p_val["std"], y_val)

assert abs(cal_manual["z_sd"] - cal_lib["z_sd"]) < 1e-12
assert all(abs(cal_manual["coverage"][lv] - cal_lib["coverage"][lv]) < 1e-12 for lv in (0.5, 0.8, 0.9, 0.95))

# %% [markdown]
# ### Numerical Watch-Outs
#
# 1. **Latent versus observation uncertainty (`include_noise=True`):** Auditing predictive coverage against noisy laboratory measurements using latent standard deviation $\sigma_N(\mathbf{x})$ (`include_noise=False`) omits the irreducible measurement variance $\hat{\sigma}_\varepsilon^2$ and falsely flags a well-calibrated GP as overconfident near training points where $\sigma_N(\mathbf{x}) \to 0$.
# 2. **Post-selection optimism of fixed-hyperparameter LOO:** Because $\hat{\boldsymbol{\theta}}$ was fitted on all $n$ observations, `GP.loo()` does not penalise hyperparameter overfitting on very small designs where $n \le 2d + 2$; pair LOO residuals with `dg.hyperparameter_sensitivity` during early iterations.
# 3. **Pinned ARD lengthscales:** In `GP.optimize_hyperparameters`, log-parameters are bounded in $[-6, 6]$, corresponding to unit-cube lengthscales $\ell_j \in [e^{-6}, e^{6}] \approx [0.0025, 403.4]$. A lengthscale near $e^6$ indicates an inert axis (or insufficient data along that coordinate); a lengthscale near $e^{-6}$ indicates noise or cliffs being interpolated as ultra-short signal.
# 4. **Premature stopping on a single acquisition dip:** If refitting momentarily inflates $\hat{\ell}$ or $\hat{\sigma}_\varepsilon^2$, maximum EI can dip below tolerance on one step and rebound once new data resolve curvature. Require stability of hyperparameters alongside sustained low EI before terminating a campaign.

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# We execute a complete diagnostic workflow on the 3-D Hartmann benchmark:
#
# 1. **Predictive calibration and LOO audit (`ch17_calibration_and_loo`):** Compare nominal versus empirical central coverage across $\gamma \in [0.05, 0.98]$ on $M = 400$ noisy test points for (a) fitted Matérn $5/2$ ARD with observation noise (`include_noise=True`), (b) the same model omitting observation noise (`include_noise=False`), and (c) an oversmooth misspecified RBF kernel with fixed lengthscale $\ell = 1.0$. Alongside, plot the analytic LOO predictions $\hat{y}_{-i} \pm 1.96 \hat{\sigma}_{-i}$ in physical units against observed training responses.
# 2. **Hyperparameter drift, acquisition sensitivity, and multi-seed convergence (`ch17_drift_and_convergence`):** Track ARD lengthscales $(\ell_1, \ell_2, \ell_3)$ every three evaluations across a 36-evaluation Hartmann-3 run (`6` initial + `30` sequential), evaluate `dg.hyperparameter_sensitivity` at $n = 12$, summarise five-seed simple regret via `dg.regret_summary`, and print a complete engineering optimisation report.

# %%
# Calibration curves across 19 nominal levels for well-specified, latent-only, and oversmooth models
m_bad_rbf = gp.GP(kn.RBF(1.0, 1.0), noise=1e-3, fit_noise=False).fit(U_tr, ys_tr, optimize=False)
p_val_latent = m_tr.predict(U_val, include_noise=False)
p_val_bad = m_bad_rbf.predict(U_val, include_noise=True)

levels_dense = tuple(round(float(v), 2) for v in np.linspace(0.05, 0.95, 19))
cov_good = dg.calibration(mu_tr + sd_tr * p_val["mean"], sd_tr * p_val["std"], y_val, levels=levels_dense)
cov_latent = dg.calibration(mu_tr + sd_tr * p_val_latent["mean"], sd_tr * p_val_latent["std"], y_val, levels=levels_dense)
cov_bad = dg.calibration(mu_tr + sd_tr * p_val_bad["mean"], sd_tr * p_val_bad["std"], y_val, levels=levels_dense)

cal_summary_rows = [
    ("Fitted Matern 5/2 ARD (noisy)", cov_good["coverage"][0.5], cov_good["coverage"][0.9], cov_good["z_sd"], cov_good["pit_mean"]),
    ("Fitted Matern 5/2 ARD (latent only)", cov_latent["coverage"][0.5], cov_latent["coverage"][0.9], cov_latent["z_sd"], cov_latent["pit_mean"]),
    ("Fixed oversmooth RBF (l = 1.0)", cov_bad["coverage"][0.5], cov_bad["coverage"][0.9], cov_bad["z_sd"], cov_bad["pit_mean"]),
]
table(cal_summary_rows, ["surrogate specification", "cov@50%", "cov@90%", "z_sd", "PIT mean"], "%.3f")
assert abs(cov_good["coverage"][0.9] - 0.90) < 0.08, "Well-specified noisy GP achieves honest ~90% coverage"
assert cov_bad["z_sd"] > 3.0, "Oversmooth fixed-lengthscale RBF severely underestimates predictive error"

fig, axes = figure(1, 2, width=10.2, height=3.7)
axes[0].plot([0.0, 1.0], [0.0, 1.0], "--", color="#555555", lw=1.1, label="Ideal calibration $\\hat{C}(\\gamma) = \\gamma$")
axes[0].plot(
    levels_dense,
    [cov_good["coverage"][lv] for lv in levels_dense],
    "o-",
    ms=4,
    color=COLORS["cobalt"],
    label="Matérn 5/2 ARD (with noise)",
)
axes[0].plot(
    levels_dense,
    [cov_latent["coverage"][lv] for lv in levels_dense],
    "s--",
    ms=3.8,
    color=COLORS["coral"],
    label="Matérn 5/2 ARD (latent $\\sigma_N$)",
)
axes[0].plot(
    levels_dense,
    [cov_bad["coverage"][lv] for lv in levels_dense],
    "^-.",
    ms=4,
    color=COLORS["crimson"],
    label="Misspecified RBF ($\\ell = 1.0$)",
)
axes[0].set_xlim(0.0, 1.0)
axes[0].set_ylim(0.0, 1.02)
axes[0].set_xlabel("Nominal central interval level $\\gamma$ [-]")
axes[0].set_ylabel("Empirical validation coverage $\\hat{C}(\\gamma)$ [-]")
axes[0].legend(loc="upper left", fontsize=7.6)
panel_label(axes[0], "(a)", x=0.90, y=0.36)

y_loo_orig = mu_tr + sd_tr * loo_lib["mean"]
sd_loo_orig = sd_tr * np.sqrt(loo_lib["var"])
lims = [min(float(y_tr.min()), float(y_loo_orig.min())) - 0.3, max(float(y_tr.max()), float(y_loo_orig.max())) + 0.3]
axes[1].plot(lims, lims, "--", color="#555555", lw=1.1, label="Parity $\\hat{y}_{-i} = y_i$")
axes[1].errorbar(
    y_tr,
    y_loo_orig,
    yerr=1.96 * sd_loo_orig,
    fmt="o",
    ms=4.2,
    color=COLORS["cobalt"],
    ecolor=COLORS["sky"],
    elinewidth=1.1,
    capsize=2,
    label="LOO $\\hat{y}_{-i} \\pm 1.96\\hat{\\sigma}_{-i}$",
)
axes[1].set_xlim(lims)
axes[1].set_ylim(lims)
axes[1].set_xlabel("Observed Hartmann-3 response $y_i$ [-]")
axes[1].set_ylabel("Analytic LOO prediction $\\hat{y}_{-i}$ [-]")
axes[1].legend(loc="upper left", fontsize=8.0)
panel_label(axes[1], "(b)", x=0.90, y=0.14)

show_figure(fig, "ch17_calibration_and_loo")

# %%
# Hyperparameter drift, acquisition sensitivity, and 5-seed simple-regret summary on Hartmann-3
snap_models, snap_evals = [], []


def record_snapshots(it, X_cur, y_cur, mdl):
    if it % 3 == 0 or it == 29:
        snap_models.append(mdl)
        snap_evals.append(6 + it)


r_main = bo.optimize(b_h3["f"], b_h3["bounds"], n_init=6, n_iter=30, rng=R(1), callback=record_snapshots)
drift_rows = dg.lengthscale_table(snap_models, snap_evals)
print("ARD hyperparameter trajectory over sequential Hartmann-3 optimisation:")
table(drift_rows, ["evals", "l_1", "l_2", "l_3", "variance", "noise"], "%.3f")

# Acquisition lengthscale-perturbation sensitivity at n = 12 evaluations vs final n = 36
U_12 = r_main["U"][:12]
ys_12 = (r_main["y"][:12] - r_main["y"][:12].mean()) / r_main["y"][:12].std()
m_12 = bo.fit_model(U_12, r_main["y"][:12], rng=R(2))[0]
cand_pool = R(3).random((2000, 3))
sens_12 = dg.hyperparameter_sensitivity(
    m_12,
    cand_pool,
    lambda mm, UU: acq.expected_improvement(mm.predict(UU)["mean"], mm.predict(UU)["std"], float(ys_12.min())),
)
ys_36 = (r_main["y"] - r_main["y_mean"]) / r_main["y_sd"]
sens_36 = dg.hyperparameter_sensitivity(
    r_main["model"],
    cand_pool,
    lambda mm, UU: acq.expected_improvement(mm.predict(UU)["mean"], mm.predict(UU)["std"], float(ys_36.min())),
)
print(
    f"Distinct EI argmax candidates across 5 log-lengthscale shifts [-1..+1]: "
    f"at n = 12 -> {sens_12['n_distinct_argmax']}, at n = 36 -> {sens_36['n_distinct_argmax']}"
)

# Multi-seed simple-regret envelope via dg.regret_summary
seed_runs = [r_main["y"]] + [
    bo.optimize(b_h3["f"], b_h3["bounds"], n_init=6, n_iter=30, rng=R(10 + s), refit_every=2)["y"] for s in range(4)
]
reg_sum = dg.regret_summary(seed_runs, b_h3["fmin"])
conv_iter = dg.convergence_from_acquisition(r_main["history"]["acq_value"], 1e-3)
loo_final = r_main["model"].loo()
rec_final = bo.recommend(r_main)
hp_final = r_main["model"].hyperparameters()

assert reg_sum["median"][-1] < 0.02, "Median 36-evaluation simple regret on Hartmann-3 is below 0.02"
assert conv_iter is not None and conv_iter < 30, "Maximum EI decays below 1e-3 before budget exhaustion"

fig, axes = figure(1, 2, width=10.2, height=3.7)
ev_snap = [row[0] for row in drift_rows]
for j_ax, (lbl, col_l, mk_l) in enumerate(
    zip(("$\\ell_1$ (axis 1)", "$\\ell_2$ (axis 2)", "$\\ell_3$ (axis 3)"), palette(3), ("o", "s", "^"))
):
    axes[0].plot(ev_snap, [row[1 + j_ax] for row in drift_rows], marker=mk_l, color=col_l, lw=1.6, label=lbl)
axes[0].set_yscale("log")
axes[0].set_xlabel("Cumulative evaluations $n$ [-]")
axes[0].set_ylabel("Fitted unit-cube lengthscale $\\ell_j$ [-]")
axes[0].legend(loc="upper right", fontsize=8.0)
panel_label(axes[0], "(a)", x=0.90, y=0.14)

ev_all = np.arange(1, 37)
axes[1].semilogy(ev_all, np.maximum(reg_sum["median"], 1e-6), color=COLORS["cobalt"], lw=1.8, label="Median simple regret (5 seeds)")
axes[1].fill_between(
    ev_all,
    np.maximum(reg_sum["q25"], 1e-6),
    np.maximum(reg_sum["q75"], 1e-6),
    color=COLORS["ice"],
    alpha=0.9,
    label="Interquartile range $[q_{25}, q_{75}]$",
)
ev_seq = np.arange(7, 37)
axes[1].semilogy(
    ev_seq,
    np.maximum(r_main["history"]["acq_value"], 1e-6),
    "--",
    color=COLORS["crimson"],
    lw=1.5,
    label="Seed-1 max EI value",
)
axes[1].axhline(1e-3, ls=":", color="#444444", lw=1.0, label="Stopping gate $\\mathrm{EI}_{\\max} = 10^{-3}$")
axes[1].set_xlabel("Cumulative evaluations $n$ [-]")
axes[1].set_ylabel("Simple regret / max EI [-]")
axes[1].legend(loc="lower left", fontsize=7.6)
panel_label(axes[1], "(b)", x=0.90, y=0.95)

show_figure(fig, "ch17_drift_and_convergence")

interior_flag = bool(np.all((rec_final["x"] > 0.02) & (rec_final["x"] < 0.98)))
drift_tail = [round(abs(math.log(drift_rows[-1][j + 1] / drift_rows[-2][j + 1])), 3) for j in range(3)]
print(
    f"--- Structured Engineering Optimisation Report (Hartmann-3) ---\n"
    f"Budget & Policy : {len(r_main['y'])} evaluations (6 LHS initial + 30 sequential EI).\n"
    f"Recommendation  : x_rec = {rec_final['x'].round(4).tolist()}, predicted mean = {rec_final['mean']:.4f} +- {rec_final['std']:.4f} "
    f"(best observed = {r_main['best_y']:.4f}, true fmin = {b_h3['fmin']:.4f}).\n"
    f"Surrogate Audit : Matern 5/2 ARD lengthscales = {[round(hp_final[f'lengthscale_{j}'], 3) for j in range(3)]}, "
    f"noise var = {hp_final['noise'] * r_main['y_sd']**2:.2e}, standardised LOO RMSE = {loo_final['rmse']:.3f}.\n"
    f"Convergence     : Max EI crossed 1e-3 at sequential iteration {conv_iter} (evaluation {7 + conv_iter}); "
    f"late log-lengthscale drift = {drift_tail}; interior optimum = {interior_flag}."
)

# %% [markdown]
# ### How to Read Figures 1 and 2
#
# - **Figure 1 (`ch17_calibration_and_loo`):** In panel **(a)**, the well-specified Matérn $5/2$ ARD surrogate evaluated with `include_noise=True` (cobalt circles) tracks the $45^{\circ}$ nominal-equals-empirical diagonal closely (`cov@50% = 0.623`, `cov@90% = 0.948`, `z_sd = 0.806`). Omitting observation noise (`include_noise=False`, coral squares) reduces empirical coverage (`cov@50% = 0.608`, `cov@90% = 0.935`, `z_sd = 0.854`) because latent $\sigma_N(\mathbf{x})$ vanishes near training data while test observations remain noisy. Fixing an oversmooth RBF lengthscale $\ell = 1.0$ (crimson triangles) collapses $90\text{ \%}$ coverage to `0.130` (`13.0 %`) with `z_sd = 13.561`. Panel **(b)** plots closed-form LOO predictions $\hat{y}_{-i} \pm 1.96 \hat{\sigma}_{-i}$ against observed responses $y_i$, confirming unbiased held-out tracking along the parity line.
# - **Figure 2 (`ch17_drift_and_convergence`):** Panel **(a)** follows the three ARD lengthscales on a logarithmic scale from $n = 6$ to $n = 35$: early estimates shift by more than a factor of three while exploring basins, then stabilise over the final twelve evaluations with $\ell_1 > \ell_3 > \ell_2$ reflecting Hartmann-3's gentler curvature along $x_1$. Panel **(b)** pairs the five-seed median simple-regret trajectory and interquartile band (which require the known optimum $f^{\ast}$ to compute) with the practical observable stopping signal $\max_{\mathbf{u}}\operatorname{EI}(\mathbf{u})$ (dashed crimson curve), which crosses $10^{-3}$ once the main basin is resolved.

# %% [markdown]
# ## 5. Summary and Self-Check Questions
#
# **Key takeaways**
#
# 1. Closed-form LOO cross-validation $\mu_{-i} = y_i - \alpha_i / [\mathbf{K}_y^{-1}]_{ii}$ and $\sigma_{-i}^2 = 1 / [\mathbf{K}_y^{-1}]_{ii}$ audits surrogate accuracy and uncertainty calibration in $\mathcal{O}(n^3)$ time without extra function evaluations.
# 2. Validation coverage must compare noisy observations against $\sqrt{\sigma_N^2(\mathbf{x}) + \hat{\sigma}_\varepsilon^2}$ (`include_noise=True`) across multiple nominal levels $\gamma \in \{0.50, 0.80, 0.90, 0.95\}$ alongside $s_z \approx 1$ and $\overline{\text{PIT}} \approx 0.50$.
# 3. Every engineering optimisation deliverable should report the recommended operating point, posterior mean and standard deviation, ARD lengthscales, LOO error, acquisition convergence evidence, and boundary or drift caveats.
#
# **Self-check questions**
#
# - **Q1.** Why does `GP.loo()` agree to $10^{-12}$ with brute-force fold refitting when `mean=m.m0`, yet show a small discrepancy when each fold refits `mean="constant"`?
#   - *Answer:* The Woodbury identity assumes a fixed prior mean vector $m_0 \mathbf{1}$ across all $n$ rows of $\mathbf{K}_y$; re-estimating $m_{0,-i} = \frac{1}{n-1}\sum_{j \ne i} y_j$ perturbs the residual vector by $(y_i - \bar{y})/(n - 1) = \mathcal{O}(1/n)$.
# - **Q2.** On validation data, a surrogate exhibits empirical $90\text{ \%}$ coverage of $0.91$, yet its PIT mean is $0.68$. Is the surrogate well calibrated?
#   - *Answer:* No. Central coverage checks symmetric two-sided width $\lvert z \rvert \le z_{0.95}$ and can look acceptable when intervals are slightly wide even though a PIT mean of $0.68 > 0.50$ reveals systematic downward prediction bias with $\tilde{y}_m > \hat{\mu}_m$ on average.
# - **Q3.** At $n = 10$ evaluations, `dg.hyperparameter_sensitivity` returns `n_distinct_argmax = 5` across five lengthscale perturbations. What operational action should you take?
#   - *Answer:* Do not terminate or trust a single plug-in hyperparameter fit; continue sequential data collection (or average acquisition scores across multi-start / perturbed hyperparameter samples) until lengthscales stabilise.

# %% [markdown]
# ## 6. Exercises
#
# Complete worked solutions with quantitative verification assertions and publication figures are available in [Worked Solutions](../solutions/17_solutions.ipynb).
#
# 1. **Calibration and PIT goodness-of-fit under kernel misspecification:** Fit three surrogates to $n = 60$ noisy Hartmann-3 observations with noise $\sigma_\varepsilon = 0.05$ and evaluate them on $M = 500$ independent noisy validation points: (a) fitted Matérn $5/2$ ARD with `include_noise=True`, (b) fitted Matérn $5/2$ ARD with `include_noise=False`, and (c) fixed oversmooth RBF with $\ell = 1.0$, $\sigma_\varepsilon^2 = 10^{-4}$, and `optimize=False`. Compute empirical $50\text{ \%}$ and $90\text{ \%}$ coverages, standardised residual SD $s_z$, and the one-sample Kolmogorov-Smirnov uniformity $p$-value of the PIT values $p_m = \Phi(\tilde{z}_m)$ using `sf.ks_sf`.
# 2. **Scaling of the plug-in constant-mean LOO discrepancy with sample size:** For sample sizes $n \in \{8, 20, 50\}$ on noisy Hartmann-3, compare `GP.loo()["mean"]` against brute-force $(n - 1)$-point refits under both fixed numerical mean `mean=m.m0` and fold-re-estimated `mean="constant"` (holding fitted kernel hyperparameters and noise fixed). Verify machine-precision agreement below $10^{-11}$ for fixed $m_0$ at all $n$ and verify that the maximum plug-in discrepancy decays monotonically as $n$ increases.
# 3. **Acquisition fragility and out-of-sample calibration of a 40-run reactor campaign:** Compare `dg.hyperparameter_sensitivity` on Hartmann-3 at $n = 10$ versus $n = 36$ evaluations, then warm-start a 40-run noisy batch-reactor BO campaign (`12` logged runs from `reactor_initial.csv` + `28` sequential runs = `40` total runs) and audit its out-of-sample predictive coverage across $200$ fresh noisy test points uniformly sampled over `models.REACTOR_BOUNDS`. Visualise the PIT histograms and reactor calibration curve in `sol17_diagnostic_audit`.
