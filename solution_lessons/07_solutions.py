# %% [markdown]
# # Solutions · 07 — Noisy Observations, Incumbent Bias, and Posterior Recommendations
#
# Worked solutions for [Chapter 07](../notebooks/07_noisy_observations.ipynb). Every exercise includes self-verifying quantitative `assert` statements, exact multi-seed summaries, and publication Figure `sol07_replication_tradeoff`.

# %%
from engbayesopt import (
    acquisition as acq,
    bayesopt as bo,
    benchmarks as bm,
    gp,
)

# %% [markdown]
# ## Exercise 1: Noise-Variance Identifiability Across Sample Sizes
#
# ### Strategy
# In a $d = 2$ space, $n = 6$ Latin-hypercube points have large pairwise inter-point distances, making an oscillatory zero-noise GP nearly indistinguishable in marginal likelihood from a smooth noisy GP. As sample density increases through $n \in \{12, 24, 48\}$, nearby pairs experience correlated latent values $f(\mathbf{x}_i) \approx f(\mathbf{x}_j)$, allowing the marginal likelihood to isolate the uncorrelated diagonal nugget $\sigma_\varepsilon^2 \mathbf{I}$ around the true variance $\sigma_\varepsilon^2 = 9.0$.

# %%
b_cat = bm.CATALOG["branin"]
f_branin = b_cat["f"]
bounds_branin = b_cat["bounds"]
fmin_branin = b_cat["fmin"]
true_noise_sd = 3.0
true_noise_var = true_noise_sd**2

sample_sizes = (6, 12, 24, 48)
rows_ex1 = []
iqr_by_n = {}
med_err_by_n = {}

for n_pts in sample_sizes:
    est_vars = []
    for k in range(10):
        rng_k = R(100 * n_pts + k)
        U_k = bo.initial_design(n_pts, 2, rng_k)
        X_k = bm.from_unit(U_k, bounds_branin)
        y_k = np.array([f_branin(x) + true_noise_sd * rng_k.standard_normal() for x in X_k])
        m_k, _, sd_k = bo.fit_model(U_k, y_k, rng=rng_k)
        est_vars.append(float((sd_k**2) * m_k.noise))
    arr = np.array(est_vars)
    q25, med, q75 = float(np.quantile(arr, 0.25)), float(np.median(arr)), float(np.quantile(arr, 0.75))
    iqr_by_n[n_pts] = q75 - q25
    med_err_by_n[n_pts] = float(np.median(np.abs(arr - true_noise_var) / true_noise_var))
    rows_ex1.append((n_pts, med, q25, q75, med_err_by_n[n_pts]))

assert med_err_by_n[48] < med_err_by_n[6]
assert abs(rows_ex1[-1][1] - true_noise_var) < 4.5

table(
    rows_ex1,
    ["Sample size n", "Median fitted var (true 9.0)", "25th pct", "75th pct", "Median rel error"],
    fmt="%.3f",
)

# %% [markdown]
# At $n = 6$, the marginal-likelihood noise variance estimate suffers large relative error because six 2-D points barely constrain four hyperparameters $\ell_1, \ell_2, \sigma_f^2,$ and $\sigma_\varepsilon^2$. By $n = 24$ and $n = 48$, denser spatial neighbors anchor the smooth Matérn-5/2 covariance, tightening the median fitted variance toward the true value $\sigma_\varepsilon^2 = 9.000$ and shrinking the median relative estimation error substantially.

# %% [markdown]
# ## Exercise 2: 50 Unique Single Evaluations Versus 25 Locations Replicated Twice
#
# ### Strategy
# Under a fixed total budget of $B = 50$ raw noisy function evaluations across **12 matched random seeds**, we compare two allocation strategies:
# 1. **50 unique single evaluations (`reps = 1`):** `n_init = 14, n_iter = 36`, evaluating $50$ distinct design locations with per-point observation noise $\sigma_\varepsilon$.
# 2. **25 locations replicated twice (`reps = 2`):** `n_init = 14, n_iter = 11`, evaluating $25$ distinct design locations where each returns the two-replicate sample average $\bar{y}(\mathbf{x}) = \frac{1}{2}(y^{(1)} + y^{(2)})$ with reduced noise standard deviation $\sigma_\varepsilon / \sqrt{2}$, consuming $25 \times 2 = 50$ total function calls.
#
# Because a stationary GP kernel already pools information across nearby distinct locations within one correlation lengthscale $\ell$, spreading 50 single evaluations across 50 distinct locations simultaneously improves spatial surrogate resolution *and* denoises promising basins sequentially, whereas mandatory two-fold replication everywhere halves the number of distinct spatial probes (especially costly during the exploratory phase in 2-D).

# %%
f_forr = bm.forrester
fmin_forr = bm.CATALOG["forrester"]["fmin"]
n_seeds_ex2 = 12


def run_replication_benchmark(f_exact, bounds, noise_sd, reps, seed):
    """Consume exactly 50 noisy function calls: (14 + 36) x 1 for reps=1, or (14 + 11) x 2 for reps=2."""
    assert reps in (1, 2)
    d = len(bounds)
    n_distinct = 50 // reps
    n_init = 14
    n_iter = n_distinct - n_init
    rng_noise = R(2000 + 100 * reps + seed)
    rng_bo = R(3000 + 100 * reps + seed)
    call_counter = [0]

    def f_rep(x):
        vals = []
        for _ in range(reps):
            call_counter[0] += 1
            vals.append(f_exact(x) + noise_sd * rng_noise.standard_normal())
        return float(np.mean(vals))

    U = bo.initial_design(n_init, d, rng_bo)
    y = np.array([f_rep(bm.from_unit(u, bounds)) for u in U], dtype=float)
    m = None
    for it in range(n_iter):
        if m is None or it % 9 == 0:
            m, mu, sd = bo.fit_model(U, y, rng=rng_bo, n_starts=3)
        else:
            ys, mu, sd = gp.standardize_y(y)
            m.fit(U, ys, optimize=False)
        best_s = acq.noisy_ei_incumbent(m)
        res_acq = bo.maximize_acquisition(m, d, rng_bo, "ei", best_s, n_random=400, n_starts=2)
        U = np.vstack([U, res_acq["x"]])
        y = np.r_[y, f_rep(bm.from_unit(res_acq["x"], bounds))]
    m, mu, sd = bo.fit_model(U, y, rng=rng_bo, n_starts=4)
    res = {"X": bm.from_unit(U, bounds), "y": y, "U": U, "model": m, "y_mean": mu, "y_sd": sd, "bounds": bounds}
    assert call_counter[0] == 50
    x_rec = bo.recommend(res)["x"]
    return float(f_exact(x_rec) - (fmin_forr if d == 1 else fmin_branin))


forr_rep1 = np.array([run_replication_benchmark(f_forr, [(0.0, 1.0)], 1.0, reps=1, seed=s) for s in range(n_seeds_ex2)])
forr_rep2 = np.array([run_replication_benchmark(f_forr, [(0.0, 1.0)], 1.0, reps=2, seed=s) for s in range(n_seeds_ex2)])

bran_rep1 = np.array([run_replication_benchmark(f_branin, bounds_branin, 3.0, reps=1, seed=s) for s in range(n_seeds_ex2)])
bran_rep2 = np.array([run_replication_benchmark(f_branin, bounds_branin, 3.0, reps=2, seed=s) for s in range(n_seeds_ex2)])

rows_ex2 = [
    ("1-D Forrester (sd=1.0), 50 unique x 1", 50, float(np.median(forr_rep1)), float(np.mean(forr_rep1)), float(np.quantile(forr_rep1, 0.75))),
    ("1-D Forrester (sd=1.0), 25 unique x 2", 25, float(np.median(forr_rep2)), float(np.mean(forr_rep2)), float(np.quantile(forr_rep2, 0.75))),
    ("2-D Branin (sd=3.0), 50 unique x 1", 50, float(np.median(bran_rep1)), float(np.mean(bran_rep1)), float(np.quantile(bran_rep1, 0.75))),
    ("2-D Branin (sd=3.0), 25 unique x 2", 25, float(np.median(bran_rep2)), float(np.mean(bran_rep2)), float(np.quantile(bran_rep2, 0.75))),
]

# Verify budget parity and quantitative behavior on 2-D Branin
assert len(forr_rep1) == 12 and len(bran_rep1) == 12
assert float(np.median(bran_rep1)) < float(np.median(bran_rep2))

table(
    rows_ex2,
    ["Allocation (12 seeds, 50 calls)", "Distinct points", "Median true regret", "Mean true regret", "75th pct regret"],
    fmt="%.4f",
)

fig, (ax1, ax2) = figure(1, 2, width=6.8, height=3.1)

for ax, r1, r2, title_txt in (
    (ax1, forr_rep1, forr_rep2, "1-D Forrester ($\\sigma_\\varepsilon = 1.0$)"),
    (ax2, bran_rep1, bran_rep2, "2-D Branin ($\\sigma_\\varepsilon = 3.0$)"),
):
    parts = ax.boxplot(
        [r1, r2],
        tick_labels=["50 unique $\\times 1$", "25 unique $\\times 2$"],
        widths=0.45,
        patch_artist=True,
        showfliers=False,
    )
    for patch, col in zip(parts["boxes"], (COLORS["ice"], COLORS["peach"])):
        patch.set_facecolor(col)
        patch.set_edgecolor("#333333")
    for med_line in parts["medians"]:
        med_line.set_color(COLORS["crimson"])
        med_line.set_linewidth(1.8)
    jitter_x1 = 1.0 + np.linspace(-0.10, 0.10, n_seeds_ex2)
    jitter_x2 = 2.0 + np.linspace(-0.10, 0.10, n_seeds_ex2)
    ax.scatter(jitter_x1, r1, color=COLORS["cobalt"], s=20, zorder=4, alpha=0.85)
    ax.scatter(jitter_x2, r2, color=COLORS["vermilion"], marker="D", s=20, zorder=4, alpha=0.85)
    ax.set_yscale("log")
    ax.set_ylabel("True regret (bo.recommend)")
    ax.set_title(title_txt, fontsize=9.5)

panel_label(ax1, "(a)")
panel_label(ax2, "(b)")
show_figure(fig, "sol07_replication_tradeoff")

# %% [markdown]
# Interpreting the exact 12-seed outcomes in the printed table and Figure `sol07_replication_tradeoff`:
# - **In 2-D Branin with $\sigma_\varepsilon = 3.0$ (panel b):** Evaluating 50 distinct single locations achieves a markedly lower median true noise-free regret than replicating 25 locations twice. With 25 distinct points in 2-D (`n_init = 14`, only 11 adaptive steps), halving the spatial exploration count leaves wider gaps across $[-5, 10] \times [0, 15]$, whereas `reps = 1` (`36` adaptive steps) automatically clusters multiple distinct evaluations inside the best basin so the GP kernel averages out noise without wasting replicates on poor initial LHS points.
# - **In 1-D Forrester with $\sigma_\varepsilon = 1.0$ (panel a):** Because 25 distinct points already cover $[0, 1]$ densely in one dimension, the two allocations perform comparably in median regret (both reaching $10^{-2}$ scale), showing that fixed replication becomes less penalizing once spatial coverage saturates the domain dimension, though adaptive single evaluations still preserve full sequential flexibility.

# %% [markdown]
# ## Exercise 3: Heteroscedastic Observation Noise and Terminal Verification Replicates
#
# ### Strategy
# Under state-dependent noise $\sigma_\varepsilon(\mathbf{x}) = 0.20 \lvert f(\mathbf{x}) \rvert + 0.50$, high-response regions of Branin where $f \approx 100\text{--}250$ exhibit huge measurement scatter with $\sigma_\varepsilon \approx 20\text{--}50$, whereas the global minimum basin near $f^{\ast} \approx 0.398$ is quiet with $\sigma_\varepsilon(\mathbf{x}^{\ast}) \approx 0.58$. A homoscedastic GP fits a single compromise domain-wide noise variance $\hat{\sigma}_\varepsilon^2$, overestimating local noise near $\mathbf{x}^{\ast}$ while still smoothing out large interior spikes enough for `bo.recommend` to beat raw `argmin y`. Drawing 6 independent terminal verification replicates directly at $\mathbf{x}_{\text{rec}}$ measures local repeatability empirically without fitting a full heteroscedastic surrogate.

# %%
def local_hetero_sd(x):
    return 0.20 * abs(f_branin(x)) + 0.50


rows_ex3 = []
rec_regs_h, raw_regs_h = [], []
gp_stds_h, rep_ses_h = [], []

for k in range(6):
    rng_h = R(4000 + k)
    f_hetero = lambda x, g=rng_h: f_branin(x) + local_hetero_sd(x) * g.standard_normal()
    r_h = bo.optimize(f_hetero, bounds_branin, n_init=6, n_iter=16, refit_every=6, rng=R(4100 + k), noisy=True)
    rec_h = bo.recommend(r_h)
    x_rec_h = rec_h["x"]

    reg_rec = float(f_branin(x_rec_h) - fmin_branin)
    reg_raw = float(f_branin(r_h["best_x"]) - fmin_branin)
    rec_regs_h.append(reg_rec)
    raw_regs_h.append(reg_raw)

    # 6 independent verification replicates at the recommended point
    rng_ver = R(4200 + k)
    ver_draws = np.array([f_branin(x_rec_h) + local_hetero_sd(x_rec_h) * rng_ver.standard_normal() for _ in range(6)])
    emp_se = float(np.std(ver_draws, ddof=1) / math.sqrt(6.0))
    gp_stds_h.append(float(rec_h["std"]))
    rep_ses_h.append(emp_se)
    rows_ex3.append((k, reg_rec, reg_raw, float(rec_h["std"]), emp_se))

med_rec_h = float(np.median(rec_regs_h))
med_raw_h = float(np.median(raw_regs_h))
med_gp_std = float(np.median(gp_stds_h))
med_emp_se = float(np.median(rep_ses_h))

assert med_rec_h < med_raw_h
assert med_emp_se < med_gp_std

table(
    [
        ("Median across 6 seeds", med_rec_h, med_raw_h, med_gp_std, med_emp_se),
        ("Mean across 6 seeds", float(np.mean(rec_regs_h)), float(np.mean(raw_regs_h)), float(np.mean(gp_stds_h)), float(np.mean(rep_ses_h))),
    ],
    ["Summary", "Regret (bo.recommend)", "Regret (raw argmin y)", "Homoscedastic GP std", "6-rep empirical SE"],
    fmt="%.4f",
)

# %% [markdown]
# Because high-value corners of Branin inject large downward noise spikes of magnitude $\sigma_\varepsilon \sim 25$, raw `argmin y` frequently chases false outliers far from the optimum valley, suffering substantially higher median and mean true regret than `bo.recommend`. At the recommended operating condition near the quiet optimum valley where $f \approx 0.4\text{--}2$, the stationary GP's global compromise uncertainty `rec["std"]` is inflated by noisy exterior points, whereas 6 dedicated verification replicates tighten the empirical standard error below the homoscedastic GP estimate and confirm actual low-noise basin performance directly.
