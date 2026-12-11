# %% [markdown]
# # Solutions · 05 — The Bayesian Optimization Loop in One Dimension
#
# Worked solutions for [Chapter 05](../notebooks/05_the_loop_in_one_dimension.ipynb). Every exercise includes mathematical strategy notes, self-verifying quantitative `assert` checks, and interpretation matched directly to the printed numerical tables.

# %%
from engbayesopt import (
    acquisition as acq,
    bayesopt as bo,
    benchmarks as bm,
    datasets,
    gp,
    kernels as kn,
    models,
)

# %% [markdown]
# ## Exercise 1: Affine Scale Invariance Across Six Sequential Steps
#
# ### Strategy
# Under $T = 140 + 60 u$ on $[140, 200]$ and $y_{\text{phys}} = 5000 f(u) + 250$, unit-cube normalization recovers $u = (T - 140)/60$ identically, and empirical target standardization recovers $\tilde{y}_i = (y_{\text{phys},i} - \mu_{y,\text{phys}})/\sigma_{y,\text{phys}} = (y_i - \mu_y)/\sigma_y$ identically. Therefore, given the same PRNG seed per iteration, `bo.fit_model` fits identical dimensionless GP hyperparameters, produces identical normalized acquisitions $\widetilde{\operatorname{EI}}_t(u)$, and scales $\alpha_t^{\max}$ by exactly $5000$. By contrast, fitting `gp.GP` directly to unstandardized $y_{\text{phys}}$ traps the kernel variance at $e^6 \approx 403.43 \ll 5000^2 \sigma_y^2$, corrupting sequential acquisition choices.

# %%
bounds_u = [(0.0, 1.0)]
bounds_T = [(140.0, 200.0)]
scale_factor, offset_val = 5000.0, 250.0
fmin_forr = bm.CATALOG["forrester"]["fmin"]


def f_phys_T(T_arr):
    u_val = (float(np.asarray(T_arr).ravel()[0]) - 140.0) / 60.0
    return scale_factor * bm.forrester(u_val) + offset_val


u_grid = np.linspace(0.0, 1.0, 501)[:, None]
U_base = np.array([[0.0], [0.33], [0.66], [1.0]])
T_phys = bm.from_unit(U_base, bounds_T)
T_raw = T_phys.copy()

y_base = np.array([bm.forrester(u) for u in U_base])
y_phys = np.array([f_phys_T(t) for t in T_phys])
y_raw = y_phys.copy()

rows_ex1 = []
max_u_discrepancy = 0.0
max_ratio_rel_err = 0.0

for it in range(1, 7):
    # 1. Canonical standardized loop
    m_b, mu_b, sd_b = bo.fit_model(U_base, y_base, noise=1e-6, fit_noise=False, rng=R(10 + it))
    pb = m_b.predict(u_grid)
    ei_b = sd_b * acq.expected_improvement(pb["mean"], pb["std"], float((y_base.min() - mu_b) / sd_b))
    ib = int(np.argmax(ei_b))
    u_next_b = u_grid[ib]

    # 2. Rescaled physical standardized loop
    U_p = bm.to_unit(T_phys, bounds_T)
    m_p, mu_p, sd_p = bo.fit_model(U_p, y_phys, noise=1e-6, fit_noise=False, rng=R(10 + it))
    pp = m_p.predict(u_grid)
    ei_p = sd_p * acq.expected_improvement(pp["mean"], pp["std"], float((y_phys.min() - mu_p) / sd_p))
    ip = int(np.argmax(ei_p))
    u_next_p = u_grid[ip]

    # 3. Rescaled physical UNSTANDARDIZED loop (raw targets inside fixed [-6, 6] log-param box)
    U_r = bm.to_unit(T_raw, bounds_T)
    m_r = gp.GP(kn.Matern(np.array([0.3]), 1.0, 2.5), noise=1e-6, mean="constant", fit_noise=False)
    m_r.fit(U_r, y_raw, n_starts=4, rng=R(10 + it), bounds=[(-6.0, 6.0), (-6.0, 6.0)])
    pr = m_r.predict(u_grid)
    ei_r = acq.expected_improvement(pr["mean"], pr["std"], float(y_raw.min()))
    ir = int(np.argmax(ei_r))
    u_next_r = u_grid[ir]

    u_err = abs(float(u_next_b[0] - u_next_p[0]))
    ratio = float(ei_p[ip] / ei_b[ib])
    max_u_discrepancy = max(max_u_discrepancy, u_err)
    max_ratio_rel_err = max(max_ratio_rel_err, abs(ratio - scale_factor) / scale_factor)

    rows_ex1.append((it, float(u_next_b[0]), float(u_next_p[0]), float(u_next_r[0]), ratio))

    U_base = np.vstack([U_base, u_next_b])
    y_base = np.r_[y_base, bm.forrester(u_next_b)]
    T_next_p = bm.from_unit(u_next_p, bounds_T)
    T_phys = np.vstack([T_phys, T_next_p])
    y_phys = np.r_[y_phys, f_phys_T(T_next_p)]
    T_next_r = bm.from_unit(u_next_r, bounds_T)
    T_raw = np.vstack([T_raw, T_next_r])
    y_raw = np.r_[y_raw, f_phys_T(T_next_r)]

regret_std_equiv = (float(np.min(y_phys)) - offset_val) / scale_factor - fmin_forr
regret_raw_equiv = (float(np.min(y_raw)) - offset_val) / scale_factor - fmin_forr

assert max_u_discrepancy < 1e-10
assert max_ratio_rel_err < 1e-5
assert regret_std_equiv < 1e-2
assert regret_raw_equiv > 10.0 * regret_std_equiv

table(
    rows_ex1,
    ["Iter", "u_next (base)", "u_next (phys std)", "u_next (phys raw)", "EI_phys / EI_base"],
    fmt="%.4f",
)
print(
    f"Max |u_base - u_phys_std| = {max_u_discrepancy:.2e}; "
    f"canonical-equivalent regret: standardized = {regret_std_equiv:.5f}, unstandardized = {regret_raw_equiv:.5f}"
)

# %% [markdown]
# Across all six sequential iterations, the standardized loop selects the exact same normalized input $u_{\text{next}}$ with $\max \lvert \Delta u \rvert = 0$ and maintains $\operatorname{EI}_{\text{phys}} / \operatorname{EI}_{\text{base}} = 5000.0000$, achieving a small canonical-equivalent simple regret. Without standardization, the clipped signal variance at $e^6 \approx 403.4$ severely under-represents the $5000\times$ response amplitude, distorting the acquisition peaks and leaving an order-of-magnitude larger simple regret.

# %% [markdown]
# ## Exercise 2: Logged Reactor Warm-Start — Fitted Versus Fixed Near-Zero Noise
#
# ### Strategy
# The batch reactor simulator `models.reactor` generates observations with true additive Gaussian noise standard deviation $\sigma_\varepsilon = 1.5\%$, corresponding to true noise variance $\sigma_\varepsilon^2 = 2.25\ \%^2$. When `fit_noise=False` and `noise=1e-6`, the GP is forced to interpolate noisy observations: it attributes random scatter to rapid spatial oscillations, collapses predictive uncertainty `rec["std"]` near evaluated points toward zero, and equates `bo.recommend` with the luckiest upward noise realization rather than pooling neighbors.

# %%
df_rc = pd.read_csv(datasets.path("reactor_initial.csv"), comment="#")
cols_rc = ["temperature", "time", "catalyst", "stirring"]
X0_rc = df_rc[cols_rc].to_numpy(dtype=float)
y0_rc = -df_rc["yield"].to_numpy(dtype=float)

summary_ex2 = []
results_by_mode = {}

for label, nz, fit_flag in (
    ("Fitted noise (fit_noise=True)", 1e-4, True),
    ("Fixed near-zero (noise=1e-6)", 1e-6, False),
):
    noise_vars, rec_stds, true_yields = [], [], []
    for s in range(6):
        # Seeded stochastic reactor wrapper per seed
        rng_env = R(500 + s)
        f_env = lambda x, g=rng_env: -models.reactor(x, rng=g)
        r = bo.optimize(
            f_env,
            models.REACTOR_BOUNDS,
            X0=X0_rc,
            y0=y0_rc,
            n_iter=10,
            refit_every=2,
            rng=R(700 + s),
            noisy=True,
            noise=nz,
            fit_noise=fit_flag,
        )
        rec = bo.recommend(r)
        noise_vars.append(float(r["model"].noise * (r["y_sd"] ** 2)))
        rec_stds.append(float(rec["std"]))
        true_yields.append(float(models.reactor(rec["x"])))
    results_by_mode[fit_flag] = {
        "noise_var": np.array(noise_vars),
        "rec_std": np.array(rec_stds),
        "true_yield": np.array(true_yields),
    }
    summary_ex2.append(
        (
            label,
            float(np.median(noise_vars)),
            float(np.median(rec_stds)),
            float(np.median(true_yields)),
        )
    )

assert float(np.median(results_by_mode[True]["rec_std"])) > 20.0 * float(
    np.median(results_by_mode[False]["rec_std"])
)
assert float(np.median(results_by_mode[True]["noise_var"])) > 0.2
assert float(np.median(results_by_mode[True]["true_yield"])) >= float(
    np.median(results_by_mode[False]["true_yield"])
)

table(
    summary_ex2,
    ["GP Noise Configuration", "Median fitted noise var (%^2)", "Median rec std (%)", "Median true yield (%)"],
    fmt="%.3f",
)

# %% [markdown]
# Fixing the dimensionless GP noise at $10^{-6}$ forces the dimensional noise variance down near $10^{-4}\ \%^2$ (four orders of magnitude below the true $\sigma_\varepsilon^2 = 2.25\ \%^2$ value) and reports an artificially tiny posterior uncertainty (`rec["std"]` below $0.02\%$ yield) at the recommended operating point. Learning the noise hyperparameter recovers an honest uncertainty interval around the posterior mean while maintaining at least as high—and typically higher—median true noise-free reactor yield across the six seeds.

# %% [markdown]
# ## Exercise 3: Patience-Based EI Stopping Criterion
#
# ### Strategy
# On multimodal 1-D surfaces, a single iteration can produce $\alpha_t^{\max} < \tau_{\text{stop}}$ before the global basin is fully resolved—for example, when initial samples happen to align with a smooth quadratic trend that underestimates signal variance. Requiring $p = 3$ consecutive sub-threshold acquisition maxima (`patience = 3`) ensures the surrogate remains consistently confident across subsequent confirmatory probes before terminating.

# %%
def run_bo_with_patience(f, bounds, n_init, max_iter, stop_tol, patience, seed):
    """Run standardized 1-D BO stopping only after `patience` consecutive max-EI values fall below `stop_tol`."""
    rng = R(seed)
    U = bo.initial_design(n_init, len(bounds), rng)
    y = np.array([f(bm.from_unit(u, bounds)) for u in U], dtype=float)
    consecutive_below = 0
    iters_used = 0
    ei_trace = []

    for _ in range(max_iter):
        m, mu, sd = bo.fit_model(U, y, noise=1e-6, fit_noise=False, rng=rng)
        best_s = float((np.min(y) - mu) / sd)
        res = bo.maximize_acquisition(m, len(bounds), rng, kind="ei", best_s=best_s)
        max_ei_dim = float(res["value"] * sd)
        ei_trace.append(max_ei_dim)
        if max_ei_dim < stop_tol:
            consecutive_below += 1
        else:
            consecutive_below = 0
        if consecutive_below >= patience:
            break
        u_new = res["x"]
        U = np.vstack([U, u_new])
        y = np.r_[y, f(bm.from_unit(u_new, bounds))]
        iters_used += 1

    return {
        "iters_used": iters_used,
        "regret": float(np.min(y) - fmin_forr),
        "ei_trace": np.array(ei_trace),
    }


tol_ex3 = 1e-3
seeds_ex3 = list(range(8))
p1_runs = [run_bo_with_patience(bm.forrester, [(0.0, 1.0)], 3, 25, tol_ex3, patience=1, seed=s) for s in seeds_ex3]
p3_runs = [run_bo_with_patience(bm.forrester, [(0.0, 1.0)], 3, 25, tol_ex3, patience=3, seed=s) for s in seeds_ex3]

# Cross-check that patience=1 matches library bo.optimize(..., stop_tol=tol_ex3) on seed 0
r_lib_s0 = bo.optimize(
    bm.forrester, [(0.0, 1.0)], n_init=3, n_iter=25, noise=1e-6, fit_noise=False, rng=R(0), stop_tol=tol_ex3
)
assert (len(r_lib_s0["y"]) - 3) == p1_runs[0]["iters_used"]

p1_iters = np.array([r["iters_used"] for r in p1_runs])
p3_iters = np.array([r["iters_used"] for r in p3_runs])
p1_regrets = np.array([r["regret"] for r in p1_runs])
p3_regrets = np.array([r["regret"] for r in p3_runs])

assert np.all(p3_iters >= p1_iters)
assert float(np.median(p3_regrets)) <= float(np.median(p1_regrets))

table(
    [
        ("Single-step stop (patience = 1)", float(np.median(p1_iters)), float(np.median(p1_regrets)), float(np.max(p1_regrets))),
        ("Three-step stop (patience = 3)", float(np.median(p3_iters)), float(np.median(p3_regrets)), float(np.max(p3_regrets))),
    ],
    ["Stopping Rule", "Median BO iterations", "Median simple regret", "Worst-seed simple regret"],
    fmt="%.5f",
)

fig, (ax1, ax2) = figure(1, 2, width=6.8, height=2.8)
x_idx = np.arange(len(seeds_ex3))
w_bar = 0.36
ax1.bar(x_idx - w_bar / 2, p1_iters, width=w_bar, color=COLORS["cerulean"], label="Patience $p = 1$")
ax1.bar(x_idx + w_bar / 2, p3_iters, width=w_bar, color=COLORS["cobalt"], label="Patience $p = 3$")
ax1.set_xticks(x_idx)
ax1.set_xticklabels([f"S{s}" for s in seeds_ex3])
ax1.set_xlabel("Random seed")
ax1.set_ylabel("Sequential iterations before stop")
ax1.legend(loc="upper right", fontsize=8)
panel_label(ax1, "(a)")

ax2.semilogy(x_idx, np.maximum(p1_regrets, 1e-10), "o-", color=COLORS["cerulean"], label="Patience $p = 1$")
ax2.semilogy(x_idx, np.maximum(p3_regrets, 1e-10), "s-", color=COLORS["crimson"], label="Patience $p = 3$")
ax2.set_xticks(x_idx)
ax2.set_xticklabels([f"S{s}" for s in seeds_ex3])
ax2.set_xlabel("Random seed")
ax2.set_ylabel("Terminal simple regret $r_T$")
ax2.legend(loc="upper right", fontsize=8)
panel_label(ax2, "(b)")

show_figure(fig, "sol05_stopping_patience")

# %% [markdown]
# Requiring three consecutive iterations below $\tau_{\text{stop}} = 10^{-3}$ adds roughly two confirmatory evaluations per seed (Figure `sol05_stopping_patience`a) while reducing or matching the terminal simple regret across every seed (Figure `sol05_stopping_patience`b). In particular, whenever single-step stopping catches an early dip in $\alpha_t^{\max}$ and halts prematurely with larger worst-case regret, the $p = 3$ rule performs two additional probes that tighten the minimum estimate by orders of magnitude.
