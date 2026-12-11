# %% [markdown]
# # Solutions · 13 — Multi-Fidelity Optimization
#
# **Companion Chapter:** [Chapter 13](../notebooks/13_multi_fidelity_optimisation.ipynb)  
# **Scope:** Quantitative solutions for Exercises 1–3 with self-verifying assertions and publication visuals.
#
# ---
#
# ## Exercise 1: Uninformative White-Noise Low-Fidelity Safeguard
#
# ### Mathematical Strategy
# When the cheap proxy is uncorrelated white noise $y_L(x) \sim \mathcal{N}(0, 1)$, two complementary mechanisms in `multifidelity.TwoFidelityGP` and `multifidelity.cost_aware_step` prevent budget waste:
# 1. `self.low` fits a near-constant latent mean with noise variance $\sigma_{\varepsilon,L}^2 \approx \operatorname{Var}(\mathbf{y}_L)$, while the scale-matched Gaussian prior $\rho \sim \mathcal{N}(0, \tau_\rho^2)$ regularizes the unidentifiable flat likelihood ridge toward $\hat{\rho} \approx 0$.
# 2. Even if small finite-sample fluctuations produce a non-zero $\hat{\rho}$, $\operatorname{Var}(y_L(x) \mid \mathcal{D}) = \operatorname{Var}(f_L(x) \mid \mathcal{D}) + \sigma_{\varepsilon,L}^2$ is dominated by $\sigma_{\varepsilon,L}^2$ while $\operatorname{Cov}(f_H(x), f_L(x) \mid \mathcal{D}) \approx 0$, keeping $\gamma(x) = \operatorname{Corr}^2(f_H(x), y_L(x) \mid \mathcal{D}) \ll c_L / c_H = 0.10$ so sequential budget flows to high-fidelity evaluations.

# %%
from engbayesopt import benchmarks as bm, gp, kernels as kn, multifidelity as mf

f_star = bm.CATALOG["forrester"]["fmin"]
ex1_rows = []
noise_runs = []

for s_idx in (2, 3):
    rng_noise = R(80 + s_idx)
    f_white = lambda x, g=rng_noise: float(g.normal(0.0, 1.0))
    res_n = mf.optimize_two_fidelity(
        f_white, bm.forrester, [(0.0, 1.0)],
        costs=(1.0, 10.0), budget=70.0, n_init=(10, 4), rng=R(s_idx),
    )
    noise_runs.append(res_n)
    n_low_seq = sum(h["fidelity"] == "low" for h in res_n["history"])
    n_high_seq = sum(h["fidelity"].startswith("high") for h in res_n["history"])
    seq_str = "".join("L" if h["fidelity"] == "low" else "H" for h in res_n["history"])
    high_cost_share = (10.0 * n_high_seq) / max(1.0 * n_low_seq + 10.0 * n_high_seq, 1e-9)
    last_rho = float(res_n["history"][-1]["rho"])
    ex1_rows.append((s_idx, seq_str, n_low_seq, n_high_seq, high_cost_share, last_rho, res_n["best_y"] - f_star))

table(
    ex1_rows,
    ["seed", "seq fidelities", "seq low", "seq high", "high cost share", "final rho", "final regret"],
    fmt="%.4f",
)

med_reg_noise = float(np.median([r[6] for r in ex1_rows]))
assert all(r[4] >= 0.80 for r in ex1_rows)  # >80% of sequential expenditure routed to high fidelity
assert all(r[6] < 0.05 for r in ex1_rows) and med_reg_noise < 0.05

# %% [markdown]
# ### Interpretation of Exercise 1
# Across both seeds (`R(2)` and `R(3)`), `optimize_two_fidelity` routes $100\%$ of the 20-unit incremental sequential budget directly into high-fidelity evaluations: seed `2` executes two high-fidelity runs (sequence `"HH"` with $0.0400$ final regret, even though finite-sample noise produces $\hat{\rho} = -0.6183$ spuriously), and seed `3` likewise executes two high-fidelity runs (sequence `"HH"` with $\hat{\rho} = 0.0000$ and $0.0247$ final regret). Because `TwoFidelityGP` absorbs white-noise scatter into $\sigma_{\varepsilon,L}^2$, the conditional variance-reduction factor $\gamma(x)$ stays below $c_L / c_H = 0.10$ and prevents wasting the incremental budget on uninformative cheap runs.
#
# ---
#
# ## Exercise 2: OLS vs. Conditional Marginal Likelihood Estimation of $\rho$
#
# ### Mathematical Strategy
# On $f_L(x) = 0.5 f_H(x) + 10(x - 0.5) - 5$, the exact autoregressive relation is $f_H(x) = 2.0 f_L(x) + \delta(x)$ with $\delta(x) = -20(x - 0.5) + 10$. Ordinary least squares solves $\min_{\rho, b} \lVert \mathbf{y}_H - \rho \boldsymbol{\mu}_{L\mid L}(\mathbf{X}_H) - b\mathbf{1} \rVert_2^2$, treating the spatially smooth linear discrepancy $\delta(\mathbf{X}_H)$ as i.i.d. white noise and suffering omitted-variable bias whenever $\delta(\mathbf{X}_H)$ correlates with $f_L(\mathbf{X}_H)$. By contrast, profiling the conditional GP log marginal likelihood $\ln p(\mathbf{y}_H \mid \mathbf{y}_L, \rho) + \ln p(\rho)$ models $\delta(x)$ with a smooth Matérn covariance matrix $K_{\text{eff}}$ and isolates $\rho = 2.0$.

# %%
Xl = np.linspace(0.0, 1.0, 11)[:, None]
Xh = np.array([[0.10], [0.40], [0.70], [0.90]])
yl = np.array([bm.forrester_low(x) for x in Xl])
yh = np.array([bm.forrester(x) for x in Xh])

# Step 1: Fit low-fidelity GP and compute OLS estimate of rho
low_gp = gp.GP(kn.Matern(0.3, 1.0, 2.5), noise=1e-6).fit(Xl, yl, rng=R(0))
fl_at_h = low_gp.predict(Xh)["mean"]
rho_ols, intercept_ols = np.linalg.lstsq(np.column_stack([fl_at_h, np.ones(len(Xh))]), yh, rcond=None)[0]

k_eff_ols = mf._ConditionalDiscrepancyKernel(kn.Matern(0.3, 1.0, 2.5), low_gp, float(rho_ols))
delta_ols = gp.GP(k_eff_ols, noise=1e-6).fit(Xh, yh - rho_ols * fl_at_h, rng=R(1))

# Step 2: Compare against TwoFidelityGP conditional marginal-likelihood estimate and profile curve (reusing m_ml.low)
m_ml = mf.TwoFidelityGP().fit(Xl, yl, Xh, yh, R(0))
fl_ml = m_ml.low.predict(Xh)["mean"]
rho_grid = np.linspace(-0.5, 3.5, 17)
profile_scores = []
for rv in rho_grid:
    k_eff_r = mf._ConditionalDiscrepancyKernel(kn.Matern(0.3, 1.0, 2.5), m_ml.low, float(rv))
    resid_r = yh - float(rv) * fl_ml
    d_bnds = mf.TwoFidelityGP._scaled_bounds(kn.Matern(0.3, 1.0, 2.5), resid_r if np.var(resid_r) > 1e-9 else yh, True, 1e-10)
    m_d = gp.GP(k_eff_r, noise=1e-6, mean="constant", fit_noise=True).fit(Xh, resid_r, rng=R(0), n_starts=2, bounds=d_bnds)
    profile_scores.append(m_d.log_marginal_likelihood())
profile_scores = np.array(profile_scores)

xt = np.linspace(0.02, 0.98, 50)[:, None]
truth_t = np.array([bm.forrester(x) for x in xt])
pred_ols = rho_ols * low_gp.predict(xt)["mean"] + delta_ols.predict(xt)["mean"]
pred_ml = m_ml.predict(xt, "high")["mean"]

rmse_ols = float(np.sqrt(np.mean((pred_ols - truth_t) ** 2)))
rmse_ml = float(np.sqrt(np.mean((pred_ml - truth_t) ** 2)))

assert abs(m_ml.rho - 2.0) < 0.05
assert abs(rho_ols - 2.0) > 0.40  # OLS severely biased by omitted linear discrepancy trend
assert rmse_ml < 0.10 * rmse_ols

print(
    f"OLS estimate: rho_OLS = {rho_ols:.4f} (|error| = {abs(rho_ols - 2.0):.4f}), 50-pt test RMSE = {rmse_ols:.4f}"
)
print(
    f"Marginal-likelihood estimate: rho_ML = {m_ml.rho:.4f} (|error| = {abs(m_ml.rho - 2.0):.4f}), 50-pt test RMSE = {rmse_ml:.4f}"
)

# %% [markdown]
# ### Interpretation of Exercise 2
# Because $\delta(x) = -20(x - 0.5) + 10$ decreases strongly across $[0, 1]$ while $f_L(x)$ rises across $[0, 1]$, OLS confounds the negative slope of $\delta$ with $f_L$, underestimating $\hat{\rho}_{\text{OLS}} = 0.6501$ substantially below $2.0$ (with $2.9711$ test RMSE) and inflating high-fidelity test error by more than an order of magnitude compared to the conditional marginal-likelihood estimator (which recovers $\hat{\rho}_{\text{ML}} = 1.9969$ with $0.1800$ test RMSE across 50 points).
#
# ---
#
# ## Exercise 3: Cost-Ratio Sensitivity (`1 : 3` vs. `1 : 30`)
#
# ### Mathematical Strategy
# Under `multifidelity.cost_aware_step`, a low-fidelity candidate wins over the best high-fidelity candidate whenever
#
# $$\max_{\mathbf{x}} \left[\operatorname{EI}_H(\mathbf{x}) \gamma(\mathbf{x})\right] > \frac{c_L}{c_H} \max_{\mathbf{x}} \operatorname{EI}_H(\mathbf{x})$$
#
# Lowering the relative cheap-to-expensive cost threshold $c_L / c_H$ tenfold from $1/3 \approx 0.333$ to $1/30 \approx 0.033$ makes cheap exploration profitable down to tenfold smaller variance-reduction fractions $\gamma(\mathbf{x})$. Setting incremental sequential budgets of $15$ units at $1:3$ (total budget $32$ units) and $38$ units at $1:30$ (total budget $136$ units) beyond the $(8L, 3H)$ initial design directly contrasts query allocation when high-fidelity runs are moderately priced versus thirty times more expensive.

# %%
ex3_rows = []
ratio_histories = {}
inc_budgets = {3.0: 15.0, 30.0: 38.0}

for ratio in (3.0, 30.0):
    budget_val = 8.0 + 3.0 * ratio + inc_budgets[ratio]
    res_r = mf.optimize_two_fidelity(
        bm.forrester_low, bm.forrester, [(0.0, 1.0)],
        costs=(1.0, ratio), budget=budget_val, n_init=(8, 3), rng=R(2),
    )
    n_low_q = sum(h["fidelity"] == "low" for h in res_r["history"])
    n_high_q = sum(h["fidelity"].startswith("high") for h in res_r["history"])
    low_share = n_low_q / max(n_low_q + n_high_q, 1)
    reg_r = res_r["best_y"] - f_star
    ratio_histories[int(ratio)] = (n_low_q, n_high_q)
    ex3_rows.append((f"1 : {int(ratio)}", budget_val, res_r["spent"], n_low_q, n_high_q, low_share, reg_r))

table(
    ex3_rows,
    ["cost ratio", "target budget", "spent", "seq low runs", "seq high runs", "low query share", "final regret"],
    fmt="%.4f",
)

# Verify decisive shift from high-fidelity queries at 1:3 to predominantly low-fidelity queries at 1:30
assert ex3_rows[0][3] == 0 and ex3_rows[0][4] == 5
assert ex3_rows[1][3] == 8 and ex3_rows[1][4] == 1
assert ex3_rows[0][5] < ex3_rows[1][5]

fig, axes = figure(1, 2, width=7.1, height=3.0)

# Panel (a): Exercise 2 conditional log marginal likelihood profile over rho
axes[0].plot(rho_grid, profile_scores, "-", color=COLORS["cobalt"], lw=1.8, label="Discrepancy log-ML")
axes[0].axvline(2.0, color="black", ls=":", lw=1.3, label=r"Exact $\rho = 2.0$")
axes[0].axvline(m_ml.rho, color=COLORS["carmine"], ls="--", lw=1.5, label=rf"ML $\hat{{\rho}} = {m_ml.rho:.2f}$")
axes[0].axvline(rho_ols, color=COLORS["coral"], ls="-.", lw=1.5, label=rf"OLS $\hat{{\rho}} = {rho_ols:.2f}$")
axes[0].set_xlabel(r"Autoregressive scale factor $\rho$")
axes[0].set_ylabel("Conditional log marginal likelihood")
axes[0].set_title("Ex. 2: Profile Likelihood vs. OLS Bias")
axes[0].legend(loc="lower left", fontsize=7.4)
panel_label(axes[0], "(a)")

# Panel (b): Exercise 3 sequential low vs high query allocation across cost ratios 1:3 and 1:30
labels_r = ["1 : 3", "1 : 30"]
x_pos = np.arange(len(labels_r))
low_counts = [r[3] for r in ex3_rows]
high_counts = [r[4] for r in ex3_rows]
w_bar = 0.32
axes[1].bar(x_pos - 0.5 * w_bar, low_counts, width=w_bar, color=COLORS["cerulean"], edgecolor="black", lw=0.7, label="Sequential low-fid. queries")
axes[1].bar(x_pos + 0.5 * w_bar, high_counts, width=w_bar, color=COLORS["carmine"], edgecolor="black", lw=0.7, label="Sequential high-fid. queries")
axes[1].set_ylim(0.0, 11.8)
axes[1].set_xticks(x_pos)
axes[1].set_xticklabels(labels_r)
axes[1].set_xlabel(r"Cost ratio $c_L : c_H$")
axes[1].set_ylabel("Sequential query count")
axes[1].set_title("Ex. 3: Query Mix (1:3 vs. 1:30)")
axes[1].legend(loc="upper left", bbox_to_anchor=(0.01, 0.89), fontsize=7.6)
panel_label(axes[1], "(b)")

show_figure(fig, "sol13_multifidelity_diagnostics")

# %% [markdown]
# ### Interpretation of Exercise 3
# Raising the cost ratio from $1:3$ to $1:30$ completely reverses the sequential query mix (Panel **(b)**): at $1:3$ $(c_L / c_H = 0.333)$, the initial 8-point low-fidelity design already resolves enough of $f_L$ that $\gamma(x) < 1/3$ across the domain, so the loop executes $0$ sequential low-fidelity runs and spends all $15$ incremental units on $5$ sequential high-fidelity runs (giving a $0.0\%$ low-fidelity share). At $1:30$ $(c_L / c_H = 0.0333)$, cheap variance reduction easily clears the $1/30$ threshold, driving $8$ sequential low-fidelity runs followed by $1$ high-fidelity evaluation (reaching an $88.9\%$ low-fidelity query share and spending $136.0$ total units). Note that under this tight incremental budget on seed `R(2)` (whose $3$ initial high-fidelity points fall outside the $x^{\ast} = 0.757$ global trough), both short runs settle inside Forrester's secondary local basin (around $f_H(0.14) \approx -0.98$, giving simple regret $5.0394$ at $1:3$ and $5.4931$ at $1:30$ ratios), illustrating why multi-modal landscapes still require sufficient high-fidelity confirmation budget once low-fidelity screening finishes.
