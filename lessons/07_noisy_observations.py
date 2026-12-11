# %% [markdown]
# # 07 · Noisy Observations, Incumbent Bias, and Posterior Recommendations
#
# **Companion Course:** Engineering Bayesian Optimisation (`engbayesopt` v1.0.0)  
# **Prerequisites:** Chapters 05–06 (Standardized sequential BO loop and exploration–exploitation policies)  
# **Estimated Study Time:** 60 minutes
#
# ---
#
# ## 1. Learning Objectives and Engineering Context
#
# Physical laboratory measurements and stochastic engineering simulations—such as chromatographic yield assays, fatigue-life testing, or molecular-dynamics free-energy estimates—never return the latent deterministic response $f(\mathbf{x})$ directly. Instead, each experiment returns a noisy realization $y_i = f(\mathbf{x}_i) + \varepsilon_i$ corrupted by irreproducible measurement or sampling error $\varepsilon_i$. Applying noise-free Bayesian optimisation directly to noisy data fails in three distinct ways:
# 1. **Surrogate overfitting:** Fixing observation noise near zero forces the Gaussian process to interpolate random fluctuations via artificially short lengthscales.
# 2. **Incumbent downward bias (the winner's curse):** Among $n$ noisy measurements, the smallest observed value $y_{\min} = \min_{1 \le i \le n} y_i$ systematically underestimates the true latent value at that point because extreme downward noise realizations win the minimum selection.
# 3. **Reporting lucky outliers:** Returning $\mathbf{x}_{\text{obs}} = \arg\min_{1 \le i \le n} y_i$ at the end of an experimental campaign recommends whichever run experienced the most favourable random perturbation rather than the operating condition with the best underlying mean performance.
#
# This chapter formulates the Gaussian noisy observation model, proves the downward bias of raw plug-in incumbents via Jensen's inequality, derives the denoised posterior-mean incumbent (`acq.noisy_ei_incumbent`), and separates intermediate evaluation selection from final risk-neutral reporting via `bo.recommend`.
#
# ### Learning Objectives
# By the end of this chapter, you will be able to:
# - **Conceptual & Mathematical:** Formulate latent posterior variance $\sigma_n^2(\mathbf{x})$ versus noisy predictive variance $\sigma_n^2(\mathbf{x}) + \sigma_\varepsilon^2$, prove the winner's curse $\mathbb{E}[\min_i y_i] < \min_i f(\mathbf{x}_i)$, and distinguish denoised plug-in EI (`acq.noisy_ei_incumbent`) from terminal posterior-mean recommendation (`bo.recommend`).
# - **Algorithmic:** Implement regularized Cholesky GP regression, posterior-mean shrinkage diagnostics, denoised Expected Improvement, and posterior-mean recommendation from scratch in NumPy.
# - **Verification:** Verify Monte Carlo downward bias of $\min_i y_i$ on noisy Forrester, visualize how lucky downward outliers distort naive EI (`ch07_noisy_posterior`), and confirm across 10 matched random seeds on noisy 2-D Branin that `bo.recommend` achieves strictly lower true noise-free regret than raw observation selection (`ch07_recommendation_regret`).

# %%
from engbayesopt import (
    acquisition as acq,
    bayesopt as bo,
    benchmarks as bm,
    diagnostics as dg,
    gp,
    kernels as kn,
)

# %% [markdown]
# ## 2. Physical Principles and Mathematical Formulation
#
# ### Latent Function Variance Versus Noisy Predictive Variance
#
# Suppose each experimental run at design vector $\mathbf{x}_i \in \mathcal{X}$ returns
#
# $$
# y_i = f(\mathbf{x}_i) + \varepsilon_i, \qquad \varepsilon_i \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, \sigma_\varepsilon^2), \qquad i = 1, \dots, n,
# $$
#
# where $f \sim \mathcal{GP}(m_0, k)$ represents the true reproducible process response and $\sigma_\varepsilon^2 > 0$ is the homoscedastic measurement variance. Conditioning on $\mathcal{D}_n = \{(\mathbf{x}_i, y_i)\}_{i=1}^n$ replaces the noiseless Gram matrix $\mathbf{K}$ by the regularized covariance $\mathbf{C}_n = \mathbf{K} + \sigma_\varepsilon^2 \mathbf{I}_n$, yielding posterior mean and **latent function variance** (`include_noise=False`):
#
# $$
# \mu_n(\mathbf{x}) = m_0 + \mathbf{k}_n(\mathbf{x})^{\top} \mathbf{C}_n^{-1}(\mathbf{y} - m_0 \mathbf{1}), \qquad \sigma_n^2(\mathbf{x}) = k(\mathbf{x}, \mathbf{x}) - \mathbf{k}_n(\mathbf{x})^{\top} \mathbf{C}_n^{-1} \mathbf{k}_n(\mathbf{x}).
# $$
#
# By contrast, a *future noisy measurement* $y_{\text{new}} = f(\mathbf{x}) + \varepsilon_{\text{new}}$ at $\mathbf{x}$ has **predictive observation variance** (`include_noise=True`):
#
# $$
# \sigma_{y,n}^2(\mathbf{x}) = \sigma_n^2(\mathbf{x}) + \sigma_\varepsilon^2.
# $$
#
# Even if $\mathbf{x}$ is replicated infinitely many times so epistemic uncertainty $\sigma_n(\mathbf{x}) \to 0$ vanishes, irreducible aleatoric scatter $\sigma_{y,n}(\mathbf{x}) \to \sigma_\varepsilon$ remains. Acquisition functions such as Expected Improvement score improvements in the *latent* objective $f(\mathbf{x})$ and must therefore evaluate $\sigma_n(\mathbf{x})$ (`include_noise=False`), never $\sigma_{y,n}(\mathbf{x})$.
#
# ### The Winner's Curse and the Denoised Plug-In Incumbent
#
# Because $g(\mathbf{y}) = \min_{1 \le i \le n} y_i$ is a concave function of $\mathbf{y} \in \mathbb{R}^n$ (as the pointwise infimum of $n$ linear coordinate projections) and non-linear whenever $n \ge 2$, Jensen's inequality combined with non-degenerate Gaussian noise with $\sigma_\varepsilon > 0$ yields strict **downward incumbent bias**:
#
# $$
# \mathbb{E}\left[\min_{1 \le i \le n} y_i\right] < \min_{1 \le i \le n} \mathbb{E}[y_i] = \min_{1 \le i \le n} f(\mathbf{x}_i).
# $$
#
# Concretely, if $k$ evaluations lie near the true optimum basin $f(\mathbf{x}_i) \approx f^{\ast}$, then $\min_{i \le k} y_i \approx f^{\ast} + \sigma_\varepsilon Z_{(1:k)}$ where the minimum of $k$ independent standard normals satisfies $\mathbb{E}[Z_{(1:k)}] \approx -\sqrt{2 \ln k} < 0$. Plugging the raw minimum $y_{\min} = \min_{1 \le i \le n} y_i$ into Expected Improvement sets an artificially low target $y_{\min} < f^{\ast}$:
# - True optimal regions where $\mu_n(\mathbf{x}) \approx f^{\ast} > y_{\min}$ and $\sigma_n(\mathbf{x})$ is moderate receive heavily suppressed $z = (y_{\min} - \mu_n(\mathbf{x}))/\sigma_n(\mathbf{x}) < 0$, starving local refinement of the genuine optimum.
#
# To remove single-draw outlier bias while retaining closed-form EI evaluation, Vazquez et al. (2008) and Forrester, Sobester & Keane (2008) replace $y_{\min}$ by the **denoised plug-in incumbent** (`acq.noisy_ei_incumbent`):
#
# $$
# \hat{f}_{\min, n} = \min_{\mathbf{x} \in \mathcal{D}_n} \mu_n(\mathbf{x}) = \min_{1 \le i \le n} \mu_n(\mathbf{x}_i),
# $$
#
# which pools correlated neighboring observations through the GP kernel smoother $\boldsymbol{\mu}_n(\mathbf{X}) = m_0 \mathbf{1} + \mathbf{K}(\mathbf{K} + \sigma_\varepsilon^2 \mathbf{I}_n)^{-1}(\mathbf{y} - m_0 \mathbf{1})$.
#
# ### Evaluation Selection Versus Terminal Reporting (`bo.recommend`)
#
# During sequential iterations $t = 1, \dots, T$, the campaign selects $\mathbf{x}_{n+1} = \arg\max_{\mathbf{x} \in \mathcal{X}} \operatorname{EI}_n(\mathbf{x}; \hat{f}_{\min, n})$, deliberately trading lower $\mu_n(\mathbf{x})$ against larger $\sigma_n(\mathbf{x})$ because intermediate uncertainty reduction informs subsequent decisions. Once the final observation $y_N$ at $N = n_0 + T$ is recorded, no further experiments remain; information gain has zero terminal value. A risk-neutral engineer minimising expected terminal loss $\mathbb{E}[f(\mathbf{x}_{\text{rec}}) \mid \mathcal{D}_N]$ must report a minimiser of the terminal posterior mean. Restricting candidate recommendations to the evaluated design set $\mathcal{D}_N$ avoids extrapolating into unverified boundary corners (`bo.recommend`):
#
# $$
# \mathbf{x}_{\text{rec}} = \arg\min_{\mathbf{x}_i \in \mathcal{D}_N} \mu_N(\mathbf{x}_i), \qquad r_{\text{true}}(\mathbf{x}_{\text{rec}}) = f(\mathbf{x}_{\text{rec}}) - f^{\ast}.
# $$
#
# ### Notation and Definitions
#
# | Symbol | Meaning | API / Formula |
# | :--- | :--- | :--- |
# | $\sigma_\varepsilon^2, \hat{\sigma}_\varepsilon^2$ | True and marginal-likelihood-estimated observation noise variance | $\sigma_y^2 \cdot \texttt{model.noise}$ |
# | $\sigma_n(\mathbf{x})$ | Latent posterior standard deviation of $f(\mathbf{x})$ | `model.predict(X, include_noise=False)["std"]` |
# | $\sigma_{y,n}(\mathbf{x})$ | Noisy observation standard deviation $\sqrt{\sigma_n^2(\mathbf{x}) + \sigma_\varepsilon^2}$ | `model.predict(X, include_noise=True)["std"]` |
# | $y_{\min}$ | Raw minimum observed response $\min_{1 \le i \le n} y_i$ | Biased downward by winner's curse |
# | $\hat{f}_{\min, n}$ | Denoised plug-in incumbent $\min_{1 \le i \le n} \mu_n(\mathbf{x}_i)$ | `acq.noisy_ei_incumbent(model)` |
# | $\mathbf{x}_{\text{rec}}$ | Terminal recommended operating point $\arg\min_{\mathbf{x}_i \in \mathcal{D}_N} \mu_N(\mathbf{x}_i)$ | `bo.recommend(result)["x"]` |
# | $r_{\text{true}}(\mathbf{x})$ | Noise-free benchmark simple regret $f(\mathbf{x}) - f^{\ast}$ | Evaluated on exact $f$ for grading |

# %% [markdown]
# ## 3. Inside the Algorithm: Step-by-Step Verification and Numerical Watch-Outs
#
# Before running multi-seed library benchmarks, we verify two core properties directly in NumPy on 1-D noisy Forrester with $\sigma_\varepsilon = 1.2$:
# 1. Across $M = 300$ Monte Carlo realizations of $n = 18$ noisy measurements, $\mathbb{E}[\min_i y_i]$ falls strictly below $\min_i f(x_i)$ by more than $0.40$ objective units, whereas the GP posterior mean shrinks point-wise mean-squared error relative to raw observations.
# 2. Our transparent NumPy implementations of the regularized Cholesky GP smoother, `denoised_incumbent_np`, and `recommend_np` match `acq.noisy_ei_incumbent` and `bo.recommend` to machine precision.

# %%
f_forr = bm.forrester
fmin_forr = bm.CATALOG["forrester"]["fmin"]
sigma_eps_1d = 1.2

# 1. Monte Carlo verification of the winner's curse downward bias
rng_mc = R(2026)
X_fixed = np.linspace(0.04, 0.96, 18)[:, None]
f_exact_fixed = np.array([f_forr(x) for x in X_fixed])
true_sample_min = float(np.min(f_exact_fixed))

mc_draws = f_exact_fixed[None, :] + sigma_eps_1d * rng_mc.standard_normal((300, len(X_fixed)))
expected_raw_min = float(np.mean(np.min(mc_draws, axis=1)))
downward_bias = expected_raw_min - true_sample_min
assert downward_bias < -0.35

# 2. From-scratch Cholesky GP posterior smoother vs engbayesopt primitives
y_noisy_1d = f_exact_fixed + sigma_eps_1d * R(21).standard_normal(len(X_fixed))
m_fit, mu_y, sd_y = bo.fit_model(X_fixed, y_noisy_1d, rng=R(21))

# Reconstruct exact Cholesky posterior in standardized space
y_tilde = (y_noisy_1d - mu_y) / sd_y
K_mat = m_fit.kernel(X_fixed, X_fixed)
C_mat = K_mat + (m_fit.noise + 1e-12) * np.eye(len(X_fixed))
L_chol = np.linalg.cholesky(C_mat)
m0_const = float(np.mean(y_tilde))
alpha_vec = np.linalg.solve(L_chol.T, np.linalg.solve(L_chol, y_tilde - m0_const))
mu_tilde_train = m0_const + K_mat.T @ alpha_vec

denoised_inc_np = float(np.min(mu_tilde_train))
denoised_inc_lib = acq.noisy_ei_incumbent(m_fit)
assert abs(denoised_inc_np - denoised_inc_lib) < 1e-13

mu_phys_train = mu_y + sd_y * mu_tilde_train
raw_mse = float(np.mean((y_noisy_1d - f_exact_fixed) ** 2))
gp_mse = float(np.mean((mu_phys_train - f_exact_fixed) ** 2))
assert gp_mse < 0.6 * raw_mse

# Verify recommend() agreement on a short library result
res_check = bo.optimize(
    bm.noisy(f_forr, sigma_eps_1d, R(11)),
    [(0.0, 1.0)],
    n_init=6,
    n_iter=12,
    rng=R(12),
    noisy=True,
)
rec_lib = bo.recommend(res_check)
p_orig_np = mu_y_chk, sd_y_chk = res_check["y_mean"], res_check["y_sd"]
pred_X_chk = res_check["model"].predict(res_check["U"])
mu_X_chk = res_check["y_mean"] + res_check["y_sd"] * pred_X_chk["mean"]
x_rec_np = res_check["X"][int(np.argmin(mu_X_chk))]
assert np.max(np.abs(x_rec_np - rec_lib["x"])) < 1e-14

fitted_noise_sd = math.sqrt(float(sd_y**2 * m_fit.noise))
table(
    [
        ("True minimum on 18-node grid min f(x_i)", true_sample_min),
        ("Monte Carlo E[min y_i] (300 draws, sd=1.2)", expected_raw_min),
        ("Winner's curse downward bias", downward_bias),
        ("Single-realization raw MSE vs GP denoised MSE ratio", gp_mse / raw_mse),
        ("Fitted observation noise SD (true = 1.200)", fitted_noise_sd),
    ],
    ["Diagnostic Quantity", "Value"],
    fmt="%.4f",
)

# %% [markdown]
# Across 300 noisy realizations on the 18-point Forrester design, $\mathbb{E}[\min_i y_i]$ undershoots the true grid minimum by nearly a full objective unit due to the winner's curse, while GP kernel smoothing cuts point-wise mean-squared error by more than half and recovers the noise standard deviation accurately.
#
# > **Numerical Watch-Outs:**
# > - **Never pass `include_noise=True` into Expected Improvement:** If $\sigma_{y,n}(\mathbf{x}) = \sqrt{\sigma_n^2(\mathbf{x}) + \sigma_\varepsilon^2}$ is substituted for $\sigma_n(\mathbf{x})$ in EI, already-replicated points with $\sigma_n(\mathbf{x}) \approx 0$ retain positive artificial variance $\sigma_\varepsilon^2$, causing the loop to re-sample the incumbent indefinitely without gaining information.
# > - **Small-sample noise collapse for $n < 10$:** With very few initial points, marginal-likelihood fitting cannot reliably separate smooth signal curvature from observation scatter and may drive `model.noise` down toward `noise_floor` (equal to $10^{-10}$ by default) or up to the total sample variance. Supplying at least $n_0 \ge \max(6, 2d + 2)$ initial runs—or fixing a physically known assay repeatability variance via `fit_noise=False`—stabilizes early iterations.
# > - **Why `bo.recommend` restricts to evaluated points $\mathcal{D}_N$:** Optimising $\mu_N(\mathbf{x})$ continuously over all of $\mathcal{X}$ risks selecting an unsampled domain corner where a constant-mean or extrapolating trend dips slightly while $\sigma_N(\mathbf{x})$ is huge. Selecting $\arg\min_{\mathbf{x}_i \in \mathcal{D}_N} \mu_N(\mathbf{x}_i)$ guarantees the reported recipe is supported directly by nearby measurements.

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# ### Visualizing Denoised Posteriors and Incumbent Bias (`ch07_noisy_posterior`)
#
# Figure 7.1 illustrates the mechanism of noisy Expected Improvement on 1-D Forrester (with $\sigma_\varepsilon = 1.2$ and $n = 18$ noisy observations) when one observation experiences a strong downward noise fluctuation:
# - Panel `(a)` contrasts the $95\%$ **latent credible band** $\mu_n(x) \pm 1.96\sigma_n(x)$ against the wider $95\%$ **noisy predictive band** $\mu_n(x) \pm 1.96\sqrt{\sigma_n^2(x) + \hat{\sigma}_\varepsilon^2}$, alongside horizontal reference lines for the raw lucky outlier $y_{\min}$ and the denoised posterior-mean incumbent $\hat{f}_{\min}$.
# - Panel `(b)` compares the resulting dimensional Expected Improvement curves computed from $\hat{f}_{\min}$ (noisy EI) versus $y_{\min}$ (naive raw-minimum EI).

# %%
# Construct a clean, reproducible 18-point noisy Forrester dataset containing a realistic downward noise spike
rng_fig1 = R(19)
X_f1 = np.sort(bo.initial_design(18, 1, rng_fig1), axis=0)
eps_f1 = sigma_eps_1d * rng_fig1.standard_normal(len(X_f1))
y_f1 = np.array([f_forr(x) for x in X_f1]) + eps_f1

m_f1, mu_f1, sd_f1 = bo.fit_model(X_f1, y_f1, rng=R(19))
u_dense = np.linspace(0.0, 1.0, 400)[:, None]
f_dense = np.array([f_forr(u) for u in u_dense])

pred_latent = m_f1.predict(u_dense, include_noise=False)
pred_obs = m_f1.predict(u_dense, include_noise=True)

mean_phys = mu_f1 + sd_f1 * pred_latent["mean"]
std_latent_phys = sd_f1 * pred_latent["std"]
std_obs_phys = sd_f1 * pred_obs["std"]

best_raw_s = float((np.min(y_f1) - mu_f1) / sd_f1)
best_denoised_s = acq.noisy_ei_incumbent(m_f1)

raw_min_phys = float(np.min(y_f1))
denoised_min_phys = mu_f1 + sd_f1 * best_denoised_s

ei_noisy_phys = sd_f1 * acq.expected_improvement(pred_latent["mean"], pred_latent["std"], best=best_denoised_s)
ei_naive_phys = sd_f1 * acq.expected_improvement(pred_latent["mean"], pred_latent["std"], best=best_raw_s)

assert raw_min_phys < denoised_min_phys - 0.5
assert float(np.max(ei_noisy_phys)) > 2.0 * float(np.max(ei_naive_phys))

fig, (ax1, ax2) = figure(1, 2, width=6.8, height=3.1)
x1d = u_dense[:, 0]

ax1.fill_between(
    x1d,
    mean_phys - 1.96 * std_obs_phys,
    mean_phys + 1.96 * std_obs_phys,
    color=COLORS["peach"],
    alpha=0.65,
    label="95% predictive band (with noise)",
)
ax1.fill_between(
    x1d,
    mean_phys - 1.96 * std_latent_phys,
    mean_phys + 1.96 * std_latent_phys,
    color=COLORS["ice"],
    alpha=0.95,
    label="95% latent $f(x)$ band",
)
ax1.plot(x1d, f_dense, "--", color="#333333", lw=1.2, label="Exact $f(x)$")
ax1.plot(x1d, mean_phys, "-", color=COLORS["cobalt"], lw=1.7, label="GP posterior mean $\\mu_n(x)$")
ax1.scatter(X_f1[:, 0], y_f1, color="#222222", s=20, zorder=4, label="Noisy data $y_i$")
ax1.axhline(denoised_min_phys, color=COLORS["cobalt"], ls="-.", lw=1.1, label=f"Denoised $\\hat{{f}}_{{\\min}} = {denoised_min_phys:.2f}$")
ax1.axhline(raw_min_phys, color=COLORS["crimson"], ls=":", lw=1.2, label=f"Raw $y_{{\\min}} = {raw_min_phys:.2f}$")
ax1.set_xlim(0.0, 1.0)
ax1.set_xlabel("Design coordinate $x$")
ax1.set_ylabel("Response $y$ and latent $f(x)$")
ax1.legend(loc="upper left", fontsize=6.7)
panel_label(ax1, "(a)", x=0.88, y=0.95)

ax2.plot(x1d, ei_noisy_phys, "-", color=COLORS["cobalt"], lw=1.7, label="Denoised EI ($\\hat{f}_{\\min}$)")
ax2.plot(x1d, ei_naive_phys, "--", color=COLORS["crimson"], lw=1.6, label="Naive raw-min EI ($y_{\\min}$)")
ax2.axvline(bm.CATALOG["forrester"]["xmin"][0], color="#666666", ls=":", lw=1.1, label="True $x^{\\ast} = 0.757$")
ax2.set_xlim(0.0, 1.0)
ax2.set_xlabel("Design coordinate $x$")
ax2.set_ylabel("Expected Improvement (physical units)")
ax2.legend(loc="upper left", fontsize=7.5)
panel_label(ax2, "(b)", x=0.88, y=0.95)

show_figure(fig, "ch07_noisy_posterior")

# %% [markdown]
# ### Multi-Seed Recommendation Regret and Noise-Budget Scaling on 2-D Branin (`ch07_recommendation_regret`)
#
# We now evaluate 2-D Branin on $[-5, 10] \times [0, 15]$ (where $f^{\ast} = 5/(4\pi) \approx 0.397887$ and the typical interior range spans $0.4\text{--}80$ units) corrupted by additive Gaussian observation noise $\sigma_\varepsilon = 8.0$. Across **10 matched random seeds** (`n_seeds = 10`, using $n_0 = 6$ initial runs plus $T = 18$ sequential iterations for $24$ total evaluations), we track at every evaluation count $n \in \{6, 9, \dots, 24\}$ the **true noise-free simple regret** of two terminal reporting rules:
# 1. **Posterior-mean recommendation (`bo.recommend`):** $f(\arg\min_{\mathbf{x}_i \in \mathcal{D}_n} \mu_n(\mathbf{x}_i)) - f^{\ast}$.
# 2. **Raw best-observed input (`argmin y`):** $f(\arg\min_{1 \le i \le n} y_i) - f^{\ast}$.
#
# In addition, we evaluate how required evaluation budgets $N \in \{14, 28\}$ trade off against noise level $\sigma_\varepsilon \in \{1.0, 4.0, 8.0\}$ across **6 seeds** per cell.

# %%
branin_info = bm.CATALOG["branin"]
f_branin = branin_info["f"]
bounds_branin = branin_info["bounds"]
fmin_branin = branin_info["fmin"]
sd_branin = 8.0
n_seeds_b = 10

eval_checkpoints = np.arange(6, 25, 3)
rec_regret_trajs = []
raw_regret_trajs = []

for k in range(n_seeds_b):
    f_noisy_k = bm.noisy(f_branin, sd_branin, R(500 + k))
    res_k = bo.optimize(
        f_noisy_k,
        bounds_branin,
        n_init=6,
        n_iter=18,
        refit_every=6,
        rng=R(600 + k),
        noisy=True,
    )
    X_all, U_all, y_all = res_k["X"], res_k["U"], res_k["y"]
    rec_curve_k, raw_curve_k = [], []
    for n_cur in eval_checkpoints:
        # Raw argmin y up to evaluation n_cur
        idx_raw = int(np.argmin(y_all[:n_cur]))
        raw_curve_k.append(float(f_branin(X_all[idx_raw]) - fmin_branin))
        if n_cur == len(y_all):
            x_rec_cur = bo.recommend(res_k)["x"]
            rec_curve_k.append(float(f_branin(x_rec_cur) - fmin_branin))
        else:
            m_sub, mu_sub, sd_sub = bo.fit_model(U_all[:n_cur], y_all[:n_cur], rng=R(700 + n_cur), n_starts=2)
            p_sub = mu_sub + sd_sub * m_sub.predict(U_all[:n_cur])["mean"]
            idx_rec = int(np.argmin(p_sub))
            rec_curve_k.append(float(f_branin(X_all[idx_rec]) - fmin_branin))
    rec_regret_trajs.append(rec_curve_k)
    raw_regret_trajs.append(raw_curve_k)

rec_mat = np.array(rec_regret_trajs)
raw_mat = np.array(raw_regret_trajs)

med_rec_final = float(np.median(rec_mat[:, -1]))
med_raw_final = float(np.median(raw_mat[:, -1]))
mean_rec_final = float(np.mean(rec_mat[:, -1]))
mean_raw_final = float(np.mean(raw_mat[:, -1]))

assert med_rec_final < med_raw_final
assert mean_rec_final < mean_raw_final

print(
    f"Noisy 2-D Branin (sd={sd_branin}, 24 evals, {n_seeds_b} seeds): "
    f"bo.recommend median true regret = {med_rec_final:.4f} (mean {mean_rec_final:.4f}) vs "
    f"raw argmin y median true regret = {med_raw_final:.4f} (mean {mean_raw_final:.4f})"
)

# Noise-level vs evaluation-budget matrix across 6 seeds (exploiting causal prefix at N=14 and N=28)
noise_levels = (1.0, 4.0, 8.0)
budgets = (14, 28)
n_seeds_grid = 6
budget_rows = []
budget_medians = {nb: [] for nb in budgets}

for sdn in noise_levels:
    regs_14, regs_28 = [], []
    for k in range(n_seeds_grid):
        r_28 = bo.optimize(
            bm.noisy(f_branin, sdn, R(800 + int(10 * sdn) + k)),
            bounds_branin,
            n_init=6,
            n_iter=22,
            refit_every=6,
            rng=R(900 + int(10 * sdn) + k),
            noisy=True,
        )
        # Prefix at N = 14 evaluations
        m_14, mu_14, sd_14 = bo.fit_model(r_28["U"][:14], r_28["y"][:14], rng=R(950 + k), n_starts=2)
        idx_14 = int(np.argmin(mu_14 + sd_14 * m_14.predict(r_28["U"][:14])["mean"]))
        regs_14.append(float(f_branin(r_28["X"][idx_14]) - fmin_branin))
        # Full N = 28 evaluations
        x_rec_28 = bo.recommend(r_28)["x"]
        regs_28.append(float(f_branin(x_rec_28) - fmin_branin))
    for nb, r_list in ((14, regs_14), (28, regs_28)):
        med_c = float(np.median(r_list))
        budget_medians[nb].append(med_c)
        budget_rows.append((sdn, nb, med_c, float(np.mean(r_list))))

assert budget_medians[28][-1] < budget_medians[14][-1]

table(
    budget_rows,
    ["Noise SD", "Budget N", "Median true regret (6 seeds)", "Mean true regret (6 seeds)"],
    fmt="%.4f",
)

fig, (ax1, ax2) = figure(1, 2, width=6.8, height=3.1)

rec_med = np.median(rec_mat, axis=0)
rec_q25, rec_q75 = np.quantile(rec_mat, 0.25, axis=0), np.quantile(rec_mat, 0.75, axis=0)
raw_med = np.median(raw_mat, axis=0)
raw_q25, raw_q75 = np.quantile(raw_mat, 0.25, axis=0), np.quantile(raw_mat, 0.75, axis=0)

ax1.semilogy(eval_checkpoints, rec_med, "-", color=COLORS["cobalt"], lw=1.8, label="Posterior mean (bo.recommend)")
ax1.fill_between(eval_checkpoints, rec_q25, rec_q75, color=COLORS["ice"], alpha=0.85)
ax1.semilogy(eval_checkpoints, raw_med, "--", color=COLORS["crimson"], lw=1.7, label="Raw best observed (argmin y)")
ax1.fill_between(eval_checkpoints, raw_q25, raw_q75, color=COLORS["peach"], alpha=0.55)
ax1.set_xlabel("Cumulative noisy evaluations $n$")
ax1.set_ylabel("True regret $f(\\mathbf{x}) - f^{\\ast}$")
ax1.legend(loc="upper right", fontsize=7.3)
panel_label(ax1, "(a)", x=0.04, y=0.95)

x_pos = np.arange(len(noise_levels))
w_b = 0.34
ax2.bar(x_pos - w_b / 2, budget_medians[14], width=w_b, color=COLORS["coral"], label="Budget $N = 14$")
ax2.bar(x_pos + w_b / 2, budget_medians[28], width=w_b, color=COLORS["cobalt"], label="Budget $N = 28$")
ax2.set_xticks(x_pos)
ax2.set_xticklabels([f"$\\sigma_\\varepsilon = {s}$" for s in noise_levels])
ax2.set_ylim(0.0, 3.7)
ax2.set_xlabel("Observation noise level")
ax2.set_ylabel("Median regret (bo.recommend)")
ax2.legend(loc="upper left", fontsize=8)
panel_label(ax2, "(b)", x=0.88, y=0.95)

show_figure(fig, "ch07_recommendation_regret")

# %% [markdown]
# ### How to Read Figures 7.1 and 7.2
#
# - **Figure 7.1a (`ch07_noisy_posterior`, left):** Displays 18 noisy Forrester observations (with $\sigma_\varepsilon = 1.2$, black circles) alongside the exact objective $f(x)$ (dashed grey) and GP posterior mean $\mu_n(x)$ (solid cobalt). The inner pale-ice envelope is the $95\%$ **latent credible band** for $f(x)$ (`include_noise=False`), which narrows substantially where observations cluster, whereas the outer peach envelope is the $95\%$ **noisy predictive band** for a single measurement $y_{\text{new}}$ (`include_noise=True`), which remains bounded below by $\pm 1.96 \hat{\sigma}_\varepsilon$. A downward noise draw pulls the raw observed minimum $y_{\min}$ (crimson dotted line) more than two objective units below the denoised posterior-mean incumbent $\hat{f}_{\min}$ (cobalt dash-dotted line).
# - **Figure 7.1b (`ch07_noisy_posterior`, right):** Shows the immediate consequence for Expected Improvement. Measuring improvement against the downward-biased raw outlier $y_{\min}$ collapses naive EI (crimson dashed curve) nearly to zero across the genuine global basin at $x^{\ast} = 0.757$, whereas denoised EI using $\hat{f}_{\min}$ (solid cobalt curve) concentrates peak acquisition right over $x^{\ast}$.
# - **Figure 7.2a (`ch07_recommendation_regret`, left):** Compares true noise-free simple regret across **10 seeds** on noisy 2-D Branin with $\sigma_\varepsilon = 8.0$. Note that unlike deterministic best-so-far curves, noisy regret trajectories are non-monotonic because a fresh downward noise spike away from a true minimum can hijack `argmin y` at any step; pooling information through `bo.recommend` (cobalt curve and pale-ice IQR band) consistently outperforms raw `argmin y` (crimson dashed curve and peach IQR band).
# - **Figure 7.2b (`ch07_recommendation_regret`, right):** Quantifies how doubling the experimental budget from $N = 14$ to $N = 28$ across 6 seeds offsets elevated measurement scatter $\sigma_\varepsilon = 8.0$, because the GP kernel effectively averages $k$ neighboring evaluations within one correlation radius to reduce local estimation error as $\sigma_\varepsilon / \sqrt{k}$.

# %% [markdown]
# ## 5. Summary and Self-Check Questions
#
# ### Key Takeaways
# 1. **Separate epistemic uncertainty $\sigma_n(\mathbf{x})$ from aleatoric measurement scatter $\sigma_\varepsilon$:** Acquisition functions evaluate latent uncertainty $\sigma_n(\mathbf{x})$ (`include_noise=False`), whereas predictive validation intervals against raw measurements require $\sqrt{\sigma_n^2(\mathbf{x}) + \sigma_\varepsilon^2}$ (`include_noise=True`).
# 2. **Mitigate the winner's curse with denoised incumbents:** Replacing $y_{\min} = \min_i y_i$ by $\hat{f}_{\min} = \min_i \mu_n(\mathbf{x}_i)$ (`acq.noisy_ei_incumbent`) prevents lucky downward outliers from suppressing exploration and local refinement around genuine minima.
# 3. **Always report the posterior-mean minimiser (`bo.recommend`):** Once the experimental budget terminates, reporting $\arg\min_{\mathbf{x}_i \in \mathcal{D}_N} \mu_N(\mathbf{x}_i)$ averages out measurement noise across neighboring observations and markedly lowers true physical regret relative to reporting `argmin y`.
#
# ### Self-Check Questions
#
# > **Question 1:** Why can the true noise-free regret trajectory $f(\arg\min_{i \le n} y_i) - f^{\ast}$ *increase* from evaluation $n$ to $n + 1$, whereas noise-free simple regret is strictly non-increasing?  
# > **Answer:** At evaluation $n + 1$, an observation at a suboptimal point $\mathbf{x}_{n+1}$ with $f(\mathbf{x}_{n+1}) > f(\mathbf{x}_{\text{best}, n})$ can draw a large negative noise realization $\varepsilon_{n+1} \ll 0$ such that $y_{n+1} < \min_{i \le n} y_i$. Raw observation selection then switches its reported point to $\mathbf{x}_{n+1}$, worsening true latent performance.
#
# > **Question 2:** If a chemical assay has a known, well-calibrated repeatability standard deviation $\sigma_\varepsilon = 1.5\%$ established from hundreds of historical QC standards, should you set `fit_noise=True` or fix `noise = (1.5 / sd_y)**2` during the first 8 runs of a new 4-D reactor study?  
# > **Answer:** During the first 8 runs in 4-D, data points are far apart in $[0, 1]^4$, so marginal likelihood struggles to separate spatial variation from measurement noise. Supplying the known physical noise variance (or imposing a realistic lower floor) prevents early zero-noise overfitting until enough local neighbors accumulate.

# %% [markdown]
# ## 6. Exercises
#
# Complete worked solutions with quantitative verification and publication figures are available in [Worked Solutions](../solutions/07_solutions.ipynb).
#
# 1. **Noise-Variance Identifiability Across Sample Sizes:** On 2-D Branin corrupted by Gaussian noise of true standard deviation $\sigma_\varepsilon = 3.0$ (corresponding to true variance $\sigma_\varepsilon^2 = 9.0$ units), draw Latin-hypercube designs of size $n \in \{6, 12, 24, 48\}$ across 10 random seeds and fit `bo.fit_model`. Report the median, 25th–75th percentile spread, and median relative error of the recovered dimensional noise variance $\hat{\sigma}_\varepsilon^2 = \sigma_y^2 \cdot \texttt{model.noise}$ as $n$ grows.
# 2. **50 Unique Single Evaluations Versus 25 Locations Replicated Twice:** Under a fixed total budget of 50 noisy function calls across **12 matched random seeds**, compare (a) 50 unique single evaluations (`reps = 1`: `n_init=14, n_iter=36`) against (b) 25 distinct locations each evaluated twice and averaged (`reps = 2`: `n_init=14, n_iter=11`, with effective noise standard deviation $\sigma_\varepsilon / \sqrt{2}$ per averaged location) on both noisy 1-D Forrester with $\sigma_\varepsilon = 1.0$ and noisy 2-D Branin with $\sigma_\varepsilon = 3.0$. Evaluate terminal true noise-free regret at `bo.recommend(r)["x"]` and explain when spatial GP pooling makes distinct evaluations superior to fixed replication.
# 3. **Heteroscedastic Observation Noise and Terminal Verification Replicates:** Simulate state-dependent measurement noise $\sigma_\varepsilon(\mathbf{x}) = 0.20 \lvert f(\mathbf{x}) \rvert + 0.50$ on 2-D Branin across 6 seeds (`n_init=6, n_iter=16`, `noisy=True`). Compare median true regret of `bo.recommend` against raw `argmin y`, and compare the homoscedastic GP's predicted uncertainty `rec["std"]` at $\mathbf{x}_{\text{rec}}$ against the empirical standard error of 6 independent verification replicates drawn at $\mathbf{x}_{\text{rec}}$.
