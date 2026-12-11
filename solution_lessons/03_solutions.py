# %% [markdown]
# # Solutions · 03 — Fitting Hyperparameters: Marginal Likelihood, Occam's Razor, and Failure Modes
#
# Worked quantitative solutions to the exercises in [Chapter 03](../notebooks/03_fitting_hyperparameters.ipynb).

# %%
from engbayesopt import gp
from engbayesopt import kernels as kn
from engbayesopt import optim

# %% [markdown]
# ## Exercise 1
#
# **Problem restatement:** Evaluate $\log p(\mathbf{y} \mid \mathbf{X}, \boldsymbol{\theta})$ over a $60 \times 60$ grid of $(\log_{10}\ell, \log_{10}\sigma_n^2) \in [-2, 0.5] \times [-4.5, 0]$ for the 20-point dataset `X20, y20` of Chapter 03 (holding $\sigma_f^2 = 1.0$ ), locate the interior maximum, and then refit the GP with `noise=1e-6, fit_noise=False` to quantify how forcing zero-noise interpolation alters the fitted lengthscale and posterior roughness.

# %%
rng0 = R(0)
X20 = rng0.random((20, 1))
y20 = np.sin(2.0 * np.pi * X20[:, 0]) + 0.20 * rng0.normal(size=20)

gp_base = gp.GP(kn.RBF(0.30, 1.0), noise=0.04, mean="zero").fit(X20, y20, optimize=False)
ls_grid = np.logspace(-2.0, 0.5, 60)
ns_grid = np.logspace(-4.5, 0.0, 60)
Z_slice = np.array(
    [[-gp_base.lml_and_grad(np.array([math.log(lv), 0.0, math.log(nv)]))[0] for lv in ls_grid] for nv in ns_grid]
)
i_pk, j_pk = np.unravel_index(int(np.argmax(Z_slice)), Z_slice.shape)
ell_grid_opt, sn2_grid_opt, lml_grid_opt = float(ls_grid[j_pk]), float(ns_grid[i_pk]), float(Z_slice[i_pk, j_pk])

# Refit forcing near-zero observation noise (fit_noise=False, noise=1e-6) vs free noise
gp_free = gp.GP(kn.RBF(0.30, 1.0), noise=0.04, mean="zero", fit_noise=True).fit(X20, y20, n_starts=6, rng=R(1))
gp_forced = gp.GP(kn.RBF(0.30, 1.0), noise=1e-6, mean="zero", fit_noise=False).fit(X20, y20, n_starts=6, rng=R(1))

xx_eval = np.linspace(0.0, 1.0, 300)[:, None]
y_clean = np.sin(2.0 * np.pi * xx_eval[:, 0])
rmse_free = float(np.sqrt(np.mean((gp_free.predict(xx_eval)["mean"] - y_clean) ** 2)))
rmse_forced = float(np.sqrt(np.mean((gp_forced.predict(xx_eval)["mean"] - y_clean) ** 2)))

h_free, h_forced = gp_free.hyperparameters(), gp_forced.hyperparameters()
ex1_rows = [
    ("2-D grid slice (sf2 = 1 fixed)", ell_grid_opt, 1.0, sn2_grid_opt, lml_grid_opt, float("nan")),
    ("Joint fit (fit_noise=True)", h_free["lengthscale"], h_free["variance"], h_free["noise"], gp_free.log_marginal_likelihood(), rmse_free),
    ("Forced interpolation (sn2 = 1e-6)", h_forced["lengthscale"], h_forced["variance"], h_forced["noise"], gp_forced.log_marginal_likelihood(), rmse_forced),
]
table(ex1_rows, ["Configuration", "Lengthscale ell", "Signal var sf2", "Noise var sn2", "Log marg. lik.", "Latent RMSE"], fmt="%.4f")

assert h_forced["lengthscale"] < 0.25 * h_free["lengthscale"], "Forced interpolation must collapse lengthscale > 4x"
assert gp_free.log_marginal_likelihood() > gp_forced.log_marginal_likelihood() + 20.0, "Free-noise LML must strongly exceed forced interpolation"
assert rmse_free < rmse_forced, "Free-noise fit must recover true sin(2 pi x) more accurately"

# %% [markdown]
# **Interpretation:** With $\sigma_f^2 = 1.0$ fixed, the $60 \times 60$ likelihood slice peaks smoothly at $\ell = 0.2502$, $\sigma_n^2 = 0.0148$, $\log p = +1.9113$ (close to the three-parameter joint optimum $\ell = 0.2505$, $\sigma_f^2 = 0.8434$, $\sigma_n^2 = 0.0139$, $\log p = +1.9649$ ). When we instead lock $\sigma_n^2 = 10^{-6}$ (`fit_noise=False`), the GP is prohibited from attributing $\pm 0.2$ scatter to measurement error: to avoid overflowing ${-\frac{1}{2}\mathbf{y}^{\top}\mathbf{K}_y^{-1}\mathbf{y}}$, it collapses its lengthscale hundredfold onto the lower bound $\ell = e^{-6} = 0.0025$, driving the log marginal likelihood down to $\log p = -26.2973$ and inflating latent RMSE from $0.1165$ to $0.6809$.

# %% [markdown]
# ## Exercise 2
#
# **Problem restatement:** On 20 noisy sinusoidal observations generated with `R(1)` and `R(2)` ( $y = \sin(2\pi x) + 0.2\varepsilon$ ), initialize an RBF GP at a poor short-lengthscale, tiny-noise starting guess ( $\ell_0 = 0.01$, $\sigma_{f,0}^2 = 0.50$, $\sigma_{n,0}^2 = 10^{-5}$, `mean="zero"` ). Compare single-start fitting (`n_starts=1`) against multi-start fitting (`n_starts=8`, `rng=R(4)`), explain physically why `n_starts=1` becomes trapped in a degenerate uncorrelated-draws local optimum while `n_starts=8` recovers the smooth signal and noise variance, and plot both the 2-D LML contour surface and resulting posteriors.

# %%
multistart_rows = []
saved_runs = {}

for seed_data in (1, 2):
    g_d = R(seed_data)
    X_d = g_d.random((20, 1))
    y_d = np.sin(2.0 * np.pi * X_d[:, 0]) + 0.20 * g_d.normal(size=20)

    m_single = gp.GP(kn.RBF(0.01, 0.50), noise=1e-5, mean="zero").fit(X_d, y_d, n_starts=1, rng=R(4))
    m_multi = gp.GP(kn.RBF(0.01, 0.50), noise=1e-5, mean="zero").fit(X_d, y_d, n_starts=8, rng=R(4))

    for tag, m_obj in (("n_starts = 1", m_single), ("n_starts = 8", m_multi)):
        hd = m_obj.hyperparameters()
        multistart_rows.append((seed_data, tag, hd["lengthscale"], hd["variance"], hd["noise"], m_obj.log_marginal_likelihood()))
    saved_runs[seed_data] = (X_d, y_d, m_single, m_multi)

table(
    multistart_rows,
    ["Dataset seed", "Optimizer", "Fitted ell", "Fitted sf2", "Fitted sn2", "Log marg. lik."],
    fmt="%.5f",
)

for seed_data in (1, 2):
    _, _, m1, m8 = saved_runs[seed_data]
    assert m8.log_marginal_likelihood() > m1.log_marginal_likelihood() + 10.0, (
        f"Multi-start must gain > 10 LML nats over trapped single-start on seed {seed_data}"
    )
    assert m1.hyperparameters()["lengthscale"] < 0.02, "Single-start must remain trapped in short-lengthscale basin"
    assert 0.15 < m8.hyperparameters()["lengthscale"] < 0.35, "Multi-start must recover smooth lengthscale ~0.22"
    assert 0.02 < m8.hyperparameters()["noise"] < 0.08, "Multi-start must recover true noise variance ~0.04"

# %%
# Publication figure for seed = 1: (a) 2-D LML contour surface showing trapped vs global optima; (b) posterior fits
X_s1, y_s1, m1_s1, m8_s1 = saved_runs[1]
sf2_ref = m8_s1.hyperparameters()["variance"]
probe_s1 = gp.GP(kn.RBF(0.20, sf2_ref), noise=0.04, mean="zero").fit(X_s1, y_s1, optimize=False)

log10_ls = np.linspace(-2.6, 0.3, 65)
log10_ns = np.linspace(-5.2, -0.3, 65)
LML_s1 = np.array(
    [
        [-probe_s1.lml_and_grad(np.array([math.log(10.0**lx), math.log(sf2_ref), math.log(10.0**ny)]))[0] for lx in log10_ls]
        for ny in log10_ns
    ]
)
LML_clipped = np.maximum(LML_s1, float(np.max(LML_s1)) - 25.0)

fig, (ax1, ax2) = figure(1, 2, width=6.8, height=3.0)

cf = ax1.contourf(log10_ls, log10_ns, LML_clipped, levels=18, cmap=JOSEY_CMAP)
ax1.contour(log10_ls, log10_ns, LML_clipped, levels=18, colors="#333333", linewidths=0.35, alpha=0.5)
cbar = fig.colorbar(cf, ax=ax1, pad=0.02)
cbar.set_label("Log marg. lik. (nats)", fontsize=8.3)

ax1.plot(math.log10(0.01), math.log10(1e-5), "o", color="#111111", ms=5.5, label="Initial guess")
ax1.plot(
    math.log10(m1_s1.hyperparameters()["lengthscale"]),
    math.log10(m1_s1.hyperparameters()["noise"]),
    "X",
    color=COLORS["crimson"],
    ms=7.0,
    markeredgecolor="#ffffff",
    markeredgewidth=0.6,
    label="n_starts = 1 (trapped)",
)
ax1.plot(
    math.log10(m8_s1.hyperparameters()["lengthscale"]),
    math.log10(m8_s1.hyperparameters()["noise"]),
    "*",
    color="#111111",
    ms=8.5,
    markeredgecolor="#ffffff",
    markeredgewidth=0.6,
    label="n_starts = 8 (global)",
)
ax1.set_xlabel(r"$\log_{10} \ell$ (-)")
ax1.set_ylabel(r"$\log_{10} \sigma_n^2$ (-)")
ax1.legend(loc="upper left", fontsize=7.2)
panel_label(ax1, "(a)", x=0.86, y=0.95)

p1_grid = m1_s1.predict(xx_eval)
p8_grid = m8_s1.predict(xx_eval)
ax2.plot(xx_eval[:, 0], y_clean, "--", color="#555555", lw=1.0, label=r"True $\sin(2\pi x)$")
ax2.fill_between(
    xx_eval[:, 0],
    p8_grid["mean"] - 2.0 * p8_grid["std"],
    p8_grid["mean"] + 2.0 * p8_grid["std"],
    color=COLORS["ice"],
    alpha=0.95,
)
ax2.plot(xx_eval[:, 0], p1_grid["mean"], "-", color=COLORS["crimson"], lw=1.2, label=r"n_starts = 1 ($\ell = 0.0077$)")
ax2.plot(xx_eval[:, 0], p8_grid["mean"], "-", color=COLORS["cobalt"], lw=1.8, label=r"n_starts = 8 ($\ell = 0.222$)")
ax2.scatter(X_s1[:, 0], y_s1, color="#111111", s=16, zorder=5)
ax2.set_xlabel(r"Input coordinate $x$ (-)")
ax2.set_ylabel(r"Response $y$ (-)")
ax2.set_xlim(0.0, 1.0)
ax2.set_ylim(-1.8, 1.8)
ax2.legend(loc="lower left", fontsize=7.3)
panel_label(ax2, "(b)")

show_figure(fig, "sol03_multistart_escape")

# %% [markdown]
# **Interpretation of Exercise 2 and Figure 1:** The printed table and contour plot demonstrate why single-start local optimization is unsafe on Gaussian-process marginal likelihoods:
#
# - **Why `n_starts=1` gets trapped:** Starting at $\ell_0 = 0.01$ and $\sigma_{n,0}^2 = 10^{-5}$, off-diagonal covariances $\exp(-\frac{1}{2}(\Delta x / 0.01)^2)$ already vanish between almost all pairs of points in the 20-point sample, so $\mathbf{K}_y \approx (\sigma_f^2 + \sigma_n^2)\mathbf{I}_{20}$ acts like pure uncorrelated white noise. On dataset seed `1`, L-BFGS climbs locally to $\ell = 0.00770$, $\sigma_f^2 = 0.41829$, $\sigma_n^2 = 10^{-5}$ with $\log p = -17.4662$ (producing needle-like spikes at each data point and reverting to zero everywhere between them in Figure 1b, crimson curve). On dataset seed `2`, `n_starts=1` slides all the way onto the lower adaptive box bound $\ell = e^{\log 0.01 - 2} = 0.00135$ ( $\sigma_f^2 = 0.60207$, $\log p = -22.5132$ ). A likelihood ridge separates this short-lengthscale diagonal regime from the smooth basin, preventing local gradient ascent from crossing over.
# - **How `n_starts=8` escapes:** Sampling seven additional random initializations across the adaptive log-hyperparameter box drops multiple starts directly into the broad upper-right smooth basin of Figure 1(a). L-BFGS then converges cleanly to the global maximum: $\ell = 0.22241$, $\sigma_f^2 = 0.35619$, $\sigma_n^2 = 0.04756$, $\log p = -5.2752$ on seed `1` (a gain of $+12.19$ nats), and $\ell = 0.22919$, $\sigma_f^2 = 0.55929$, $\sigma_n^2 = 0.05156$, $\log p = -6.7269$ on seed `2` (a gain of $+15.79$ nats), accurately recovering the true generating noise variance $0.20^2 = 0.04$.

# %% [markdown]
# ## Exercise 3
#
# **Problem restatement:** Implement fixed-step gradient ascent on $\log p(\mathbf{y} \mid \mathbf{X}, \boldsymbol{\theta})$ in pure Python/NumPy starting from $[\log(0.5), \log(1.0), \log(0.01)]^{\top}$ on `X20, y20`, and compare iteration count, final gradient norm, and maximized LML against `optim.lbfgs`.

# %%
p_start = np.array([math.log(0.50), math.log(1.00), math.log(0.01)])
p_ga = p_start.copy()
step_lr = 0.015

for it_ga in range(1, 2501):
    nlml_val, nlml_grad = gp_base.lml_and_grad(p_ga)
    p_ga = p_ga - step_lr * nlml_grad
    if float(np.linalg.norm(nlml_grad)) < 1e-6:
        break

nlml_final_ga, grad_final_ga = gp_base.lml_and_grad(p_ga)
res_lbfgs = optim.lbfgs(gp_base.lml_and_grad, p_start)

opt_rows = [
    (
        "Fixed-step gradient ascent (lr = 0.015)",
        it_ga,
        math.exp(p_ga[0]),
        math.exp(p_ga[1]),
        math.exp(p_ga[2]),
        float(np.linalg.norm(grad_final_ga)),
        -nlml_final_ga,
    ),
    (
        "Quasi-Newton L-BFGS",
        res_lbfgs["iterations"],
        math.exp(res_lbfgs["x"][0]),
        math.exp(res_lbfgs["x"][1]),
        math.exp(res_lbfgs["x"][2]),
        float(np.linalg.norm(res_lbfgs["grad"])),
        -res_lbfgs["fun"],
    ),
]
table(opt_rows, ["Method", "Iterations", "Fitted ell", "Fitted sf2", "Fitted sn2", "Final |grad|", "Max LML"], fmt="%.5f")

assert abs((-nlml_final_ga) - (-res_lbfgs["fun"])) < 1e-8, "Both optimizers must reach the identical LML optimum"
assert float(np.max(np.abs(np.exp(p_ga) - np.exp(res_lbfgs["x"])))) < 1e-4, "Hyperparameters must agree to < 1e-4"
assert res_lbfgs["iterations"] < 0.05 * it_ga, f"L-BFGS ({res_lbfgs['iterations']}) should take < 5% of gradient ascent steps ({it_ga})"

# %% [markdown]
# **Interpretation:** With step size $\eta = 0.015$ chosen safely below the curvature stability limit $2/\lambda_{\max}$ along the stiff $\log \sigma_n^2$ direction (larger fixed steps such as $\eta = 0.05$ oscillate persistently across the narrow noise canyon), both methods converge to the identical optimum ( $\ell = 0.25048$, $\sigma_f^2 = 0.84340$, $\sigma_n^2 = 0.01391$, $\log p = +1.96485$ ). Fixed-step gradient ascent requires $647$ iterations whereas L-BFGS approximates the inverse Hessian from secant pairs and converges in just $17$ iterations ( $38\times$ fewer gradient evaluations).
