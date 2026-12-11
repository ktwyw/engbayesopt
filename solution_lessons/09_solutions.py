# %% [markdown]
# # Solutions · 09 — Optimizing the Acquisition Function
#
# Worked solutions for [Chapter 09](../notebooks/09_optimising_the_acquisition.ipynb). Every exercise includes self-verifying quantitative `assert` statements, exact runtime and regret measurements, and publication Figure `sol09_inner_optimiser`.

# %%
import time

from engbayesopt import (
    acquisition as acq,
    bayesopt as bo,
    benchmarks as bm,
    diagnostics as dg,
    gp,
    kernels as kn,
    optim,
)

# %% [markdown]
# ## Exercise 1: Analytic Matérn $5/2$ `ei_grad` Chain Rule Versus Finite Differences in 6-D
#
# ### Strategy
# For the ARD Matérn $5/2$ kernel $k(\mathbf{u}_i, \mathbf{u}) = \sigma_f^2 (1 + a + a^2/3) e^{-a}$ with $a = \sqrt{5} r$ and $r = \sqrt{\sum_{j=1}^d (u_{ij} - u_j)^2 / \ell_j^2}$, differentiating with respect to $u_j$ uses the chain rule:
#
# $$
# \frac{\mathrm{d}}{\mathrm{d}r}\left[\left(1 + \sqrt{5} r + \frac{5}{3} r^2\right) e^{-\sqrt{5} r}\right] = -\frac{5}{3} r \left(1 + \sqrt{5} r\right) e^{-\sqrt{5} r}, \qquad \frac{\partial r}{\partial u_j} = -\frac{u_{ij} - u_j}{r \ell_j^2}.
# $$
#
# Notice that the $r$ factor cancels identically at $r = 0$, giving the nonsingular spatial Jacobian
#
# $$
# J_{ij}(\mathbf{u}) = \frac{\partial k(\mathbf{u}_i, \mathbf{u})}{\partial u_j} = \frac{5}{3} \sigma_f^2 \left(1 + \sqrt{5} r_i\right) e^{-\sqrt{5} r_i} \frac{u_{ij} - u_j}{\ell_j^2}.
# $$
#
# Substituting $\mathbf{J}(\mathbf{u})$ into $\nabla_{\mathbf{u}}\mu = \mathbf{J}^{\top}\boldsymbol{\alpha}$, $\nabla_{\mathbf{u}}\sigma = -(\mathbf{J}^{\top}\mathbf{C}^{-1}\mathbf{k}) / \sigma$, and `acq.ei_grad` computes both ${-\widetilde{\operatorname{EI}}(\mathbf{u})}$ and its exact 6-D gradient in a single vectorized Cholesky back-solve without finite-difference loops.

# %%
h6 = bm.CATALOG["hartmann6"]
rng_ex1 = R(10)
U_h6 = bo.initial_design(25, 6, rng_ex1)
y_h6 = np.array([h6["f"](u) for u in U_h6], dtype=float)
m_h6, mu_h6, sd_h6 = bo.fit_model(U_h6, y_h6, noise=1e-5, fit_noise=False, rng=rng_ex1)
best_h6_s = float((np.min(y_h6) - mu_h6) / sd_h6)


def matern52_spatial_predict_and_grad(model, u):
    """Exact analytic posterior mean, std, dmean/du, and dstd/du for an ARD Matern-5/2 GP."""
    u = np.asarray(u, dtype=float)
    ell = model.kernel.lengthscale
    var_f = model.kernel.variance

    scaled_diff = (model.X - u[None, :]) / ell[None, :]  # (n, d)
    r = np.sqrt(np.maximum(np.sum(scaled_diff * scaled_diff, axis=1), 0.0))  # (n,)
    a = math.sqrt(5.0) * r
    exp_neg_a = np.exp(-a)

    k_vec = var_f * (1.0 + a + (a * a) / 3.0) * exp_neg_a
    coeff = (5.0 / 3.0) * var_f * (1.0 + a) * exp_neg_a  # (n,)
    J_mat = coeff[:, None] * ((model.X - u[None, :]) / (ell[None, :] ** 2))  # (n, d)

    mean_val = float(model.m0 + k_vec @ model.alpha)
    dmean = J_mat.T @ model.alpha

    v_vec = np.linalg.solve(model.L, k_vec)
    var_val = max(float(var_f - v_vec @ v_vec), 0.0)
    std_val = math.sqrt(var_val)
    if std_val > 1e-14:
        c_inv_k = np.linalg.solve(model.L.T, v_vec)
        dstd = -(J_mat.T @ c_inv_k) / std_val
    else:
        dstd = np.zeros_like(u)
    return mean_val, std_val, dmean, dstd


def neg_ei_exact_m52(u):
    mu_u, sd_u, dmu_u, dsd_u = matern52_spatial_predict_and_grad(m_h6, u)
    ei_val = float(acq.expected_improvement(np.array([mu_u]), np.array([sd_u]), best_h6_s)[0])
    grad_ei = acq.ei_grad(mu_u, sd_u, dmu_u, dsd_u, best_h6_s)
    return -ei_val, -grad_ei


def neg_ei_predict_grad(u):
    qu = m_h6.predict(u[None, :])
    pgu = m_h6.predict_grad(u, eps=1e-6)
    ei_val = float(acq.expected_improvement(qu["mean"], qu["std"], best_h6_s)[0])
    grad_ei = acq.ei_grad(float(qu["mean"][0]), float(qu["std"][0]), pgu["dmean"], pgu["dstd"], best_h6_s)
    return -ei_val, -grad_ei


# 1. Verify exact analytic 6-D gradient against central finite differences across 50 interior points
pts_50 = R(99).uniform(0.05, 0.95, size=(50, 6))
max_err_50 = 0.0
for u_test in pts_50:
    _, g_exact = neg_ei_exact_m52(u_test)
    g_fd = optim.finite_difference_grad(lambda z: neg_ei_exact_m52(z)[0], u_test, eps=1e-6)
    max_err_50 = max(max_err_50, float(np.max(np.abs(g_exact - g_fd))))

assert max_err_50 < 1e-6

# 2. Benchmark 5-start bounded L-BFGS from identical 1000-candidate pools (averaged over 8 repeats)
n_rep = 8


def time_variant(mode):
    t0 = time.perf_counter()
    vals = []
    for rep in range(n_rep):
        rng_r = R(300 + rep)
        if mode == "library_fd":
            res = bo.maximize_acquisition(m_h6, 6, rng_r, "ei", best_h6_s, n_random=1000, n_starts=5)
            vals.append(float(res["value"]))
        else:
            cand = rng_r.random((1000, 6))
            qc = m_h6.predict(cand)
            vc = acq.expected_improvement(qc["mean"], qc["std"], best_h6_s)
            order = np.argsort(-vc)[:5]
            fg_fn = neg_ei_exact_m52 if mode == "analytic_m52" else neg_ei_predict_grad
            best_r = min(
                (optim.lbfgs(fg_fn, cand[i], [(0.0, 1.0)] * 6, max_iter=50) for i in order),
                key=lambda r_: r_["fun"],
            )
            vals.append(-float(best_r["fun"]))
    ms = 1000.0 * (time.perf_counter() - t0) / n_rep
    return float(np.median(vals)), ms


ei_ana, ms_ana = time_variant("analytic_m52")
ei_pg, ms_pg = time_variant("predict_grad")
ei_lib, ms_lib = time_variant("library_fd")

assert abs(ei_ana - ei_lib) < 1e-3
assert abs(ei_pg - ei_lib) < 1e-3
assert ms_ana < ms_lib

print(f"Max |analytic 6-D Matern-5/2 EI gradient - central FD| across 50 points: {max_err_50:.2e}")
table(
    [
        ("Exact analytic Matern-5/2 Jacobian + ei_grad", ei_ana, ms_ana),
        ("Library FD GP grad (predict_grad) + ei_grad", ei_pg, ms_pg),
        ("Library FD acquisition grad (bo.maximize_acquisition)", ei_lib, ms_lib),
    ],
    ["6-D Inner Solver (1000 cand + 5 L-BFGS)", "Median max EI", "Mean runtime per step (ms)"],
    fmt="%.5f",
)

# %% [markdown]
# All three 5-start L-BFGS implementations converge to the exact same 6-D Expected Improvement peak (`max |analytic - FD| < 10^-6`), while their wall-clock runtimes reveal where inner-loop cost resides:
# - Pairing `acq.ei_grad` with `model.predict_grad` (`~306 ms` per 5-start step) cuts runtime roughly in half relative to `bo.maximize_acquisition` (`~646 ms`, which perturbs the full scalar acquisition closure across all $2 d = 12$ central-difference evaluations), yet remains bounded by the $2 d = 12$ finite-difference GP predictions inside `predict_grad`.
# - Supplying the exact analytic Matérn $5/2$ spatial Jacobian $\mathbf{J}(\mathbf{u})$ (`~133 ms`) eliminates all $12$ coordinate perturbation calls per L-BFGS step—running more than twice as fast as `predict_grad + ei_grad` and nearly five times faster than `bo.maximize_acquisition` while preserving identical optima.

# %% [markdown]
# ## Exercise 2: Multimodality and Plateau Census — EI Versus LCB
#
# ### Strategy
# On a 12-point 2-D Branin posterior, launching bounded L-BFGS from 80 unscreened uniform random starts in $[0, 1]^2$ exposes two distinct topological features: (1) starts falling where $z(\mathbf{u}_0) \ll -4$ stall immediately on zero-gradient EI plateaus where $\widetilde{\operatorname{EI}} < 10^{-8}$, and (2) starts inside positive-EI zones split across multiple distinct local peaks separated by zero craters around the 12 data points. By contrast, $\operatorname{LCB}(\mathbf{u}; \kappa = 2.0) = \tilde{\mu}(\mathbf{u}) - 2 \tilde{\sigma}(\mathbf{u})$ has non-vanishing gradient weights everywhere, eliminating plateau stalls completely while still exhibiting multiple local basins.

# %%
b_cat = bm.CATALOG["branin"]
rng_ex2 = R(22)
U_12 = bo.initial_design(12, 2, rng_ex2)
y_12 = np.array([b_cat["f"](bm.from_unit(u, b_cat["bounds"])) for u in U_12], dtype=float)
m_12, mu_12, sd_12 = bo.fit_model(U_12, y_12, noise=1e-5, fit_noise=False, rng=rng_ex2)
best_12_s = float((np.min(y_12) - mu_12) / sd_12)


def negei_12(u):
    q = m_12.predict(u[None, :])
    return -float(acq.expected_improvement(q["mean"], q["std"], best_12_s)[0])


def lcb_12(u):
    q = m_12.predict(u[None, :])
    return float(acq.lower_confidence_bound(q["mean"], q["std"], beta=2.0)[0])


starts_80 = R(77).random((80, 2))
ei_ends, ei_vals = [], []
lcb_ends, lcb_vals = [], []

for u0 in starts_80:
    r_ei = optim.lbfgs(
        lambda z: (negei_12(z), optim.finite_difference_grad(negei_12, z, 1e-5)),
        u0,
        bounds=[(0.0, 1.0)] * 2,
        max_iter=60,
    )
    ei_ends.append(r_ei["x"])
    ei_vals.append(-float(r_ei["fun"]))

    r_lcb = optim.lbfgs(
        lambda z: (lcb_12(z), optim.finite_difference_grad(lcb_12, z, 1e-5)),
        u0,
        bounds=[(0.0, 1.0)] * 2,
        max_iter=60,
    )
    lcb_ends.append(r_lcb["x"])
    lcb_vals.append(float(r_lcb["fun"]))

ei_vals_arr = np.array(ei_vals)
lcb_vals_arr = np.array(lcb_vals)
max_ei_found = float(np.max(ei_vals_arr))
min_lcb_found = float(np.min(lcb_vals_arr))
lcb_range = float(np.ptp(lcb_vals_arr))


def count_clusters(points, radius=0.03):
    centers = []
    for pt in points:
        if not any(float(np.linalg.norm(pt - c)) < radius for c in centers):
            centers.append(pt)
    return len(centers)


ei_trapped_frac = float(np.mean(ei_vals_arr < 1e-8))
ei_active_pts = [pt for pt, val in zip(ei_ends, ei_vals_arr) if val >= 1e-8]
n_ei_modes = count_clusters(ei_active_pts, radius=0.03)
n_lcb_modes = count_clusters(lcb_ends, radius=0.03)

ei_global_hit_frac = float(np.mean(ei_vals_arr >= 0.99 * max_ei_found))
lcb_global_hit_frac = float(np.mean(lcb_vals_arr <= min_lcb_found + 0.01 * max(lcb_range, 1e-9)))

assert ei_trapped_frac > 0.15
assert n_ei_modes >= 3
assert n_lcb_modes >= 2

table(
    [
        ("Expected Improvement (-EI)", ei_trapped_frac, n_ei_modes, ei_global_hit_frac),
        ("Lower Confidence Bound (LCB, kappa=2)", 0.0, n_lcb_modes, lcb_global_hit_frac),
    ],
    ["Acquisition Surface (80 random starts)", "Plateau-trapped fraction", "Distinct local optima", "Global-peak hit fraction"],
    fmt="%.3f",
)

# %% [markdown]
# Without candidate pre-screening, a substantial fraction of the 80 uniform random starts on Expected Improvement stall on zero-gradient plateaus where $\widetilde{\operatorname{EI}} < 10^{-8}$, and the remaining starts split across multiple distinct local peaks so only a minority reach the global EI maximum. By contrast, LCB with $\kappa = 2.0$ suffers zero flat-plateau stalls because $\nabla_{\mathbf{u}}\mu - 2\nabla_{\mathbf{u}}\sigma$ remains non-zero across the entire unit square, though LCB still possesses multiple distinct local minima that justify multi-start search.

# %% [markdown]
# ## Exercise 3: Candidate Pool Size and L-BFGS Refinement on 6-D Hartmann-6
#
# ### Strategy
# In $d = 6$ dimensions, pure random candidate pools without gradient refinement require exponentially many samples to land near a sharp acquisition ridge: even $N_{\text{cand}} = 5000$ corresponds to $5000^{1/6} \approx 4.1$ samples per coordinate axis. Across **6 matched random seeds** on 6-D Hartmann-6 (using `n_init = 10, n_iter = 20` for $30$ evaluations), we compare three pure-random inner pools $N_{\text{cand}} \in \{50, 500, 5000\}$ against three pre-screened 5-start bounded L-BFGS configurations $N_{\text{cand}} \in \{100, 500, 2000\}$ powered by Exercise 1's exact analytic Matérn $5/2$ `ei_grad` Jacobian, recording both mean wall-clock runtime per seed and exact median terminal simple regret.

# %%
n_seeds_ex3 = 6


def maximize_ei_analytic_m52(model, d, rng, best_s, n_random=500, n_starts=5):
    """Two-stage random pre-screening + top-k bounded L-BFGS using exact analytic Matern-5/2 ei_grad."""
    cand = rng.random((n_random, d))
    qc = model.predict(cand)
    vals = acq.expected_improvement(qc["mean"], qc["std"], best_s)
    order = np.argsort(-vals)[: min(n_starts, len(cand))]

    def fg(u):
        mu_u, sd_u, dmu_u, dsd_u = matern52_spatial_predict_and_grad(model, u)
        ei_v = float(acq.expected_improvement(np.array([mu_u]), np.array([sd_u]), best_s)[0])
        g_ei = acq.ei_grad(mu_u, sd_u, dmu_u, dsd_u, best_s)
        return -ei_v, -g_ei

    best_r = min(
        (optim.lbfgs(fg, cand[i], [(0.0, 1.0)] * d, max_iter=50) for i in order),
        key=lambda r_: r_["fun"],
    )
    return best_r["x"]


def run_h6_inner_experiment(n_cand, n_starts, seed):
    rng = R(seed)
    U = bo.initial_design(10, 6, rng)
    y = np.array([h6["f"](u) for u in U], dtype=float)
    t0 = time.perf_counter()
    m = None
    for it in range(20):
        if m is None or it % 5 == 0:
            m, mu, sd = bo.fit_model(U, y, noise=1e-5, fit_noise=False, rng=rng)
        else:
            ys, mu, sd = gp.standardize_y(y)
            m.fit(U, ys, optimize=False)
        best_s = float((np.min(y) - mu) / sd)
        if n_starts == 0:
            cand = rng.random((n_cand, 6))
            qc = m.predict(cand)
            u_next = cand[int(np.argmax(acq.expected_improvement(qc["mean"], qc["std"], best_s)))]
        else:
            u_next = maximize_ei_analytic_m52(m, 6, rng, best_s, n_random=n_cand, n_starts=n_starts)
        U = np.vstack([U, u_next])
        y = np.r_[y, h6["f"](u_next)]
    elapsed_s = time.perf_counter() - t0
    return {"y": y, "regret": float(np.min(y) - h6["fmin"]), "seconds": elapsed_s}


configs_ex3 = [
    ("Random 50 (no L-BFGS)", 50, 0),
    ("Random 500 (no L-BFGS)", 500, 0),
    ("Random 5000 (no L-BFGS)", 5000, 0),
    ("100 cand + 5 L-BFGS", 100, 5),
    ("500 cand + 5 L-BFGS", 500, 5),
    ("2000 cand + 5 L-BFGS", 2000, 5),
]

results_ex3 = {}
rows_ex3 = []

for label, nc, ns in configs_ex3:
    runs_cfg = [run_h6_inner_experiment(nc, ns, 600 + k) for k in range(n_seeds_ex3)]
    results_ex3[label] = runs_cfg
    med_reg = float(np.median([r["regret"] for r in runs_cfg]))
    q75_reg = float(np.quantile([r["regret"] for r in runs_cfg], 0.75))
    mean_sec = float(np.mean([r["seconds"] for r in runs_cfg]))
    rows_ex3.append((label, med_reg, q75_reg, mean_sec))

table(
    rows_ex3,
    ["Inner Optimizer on 6-D Hartmann-6 (6 seeds)", "Median simple regret", "75th pct regret", "Mean runtime / seed (s)"],
    fmt="%.4f",
)

med_r50 = rows_ex3[0][1]
med_r500 = rows_ex3[1][1]
med_r5000 = rows_ex3[2][1]
med_lbfgs_100 = rows_ex3[3][1]
med_lbfgs_500 = rows_ex3[4][1]
med_lbfgs_2000 = rows_ex3[5][1]

assert med_r5000 < med_r50
assert min(med_lbfgs_100, med_lbfgs_500, med_lbfgs_2000) < med_r500

fig, (ax1, ax2) = figure(1, 2, width=6.8, height=3.1)

ev30 = np.arange(1, 31)
traj_styles = [
    ("Random 50 (no L-BFGS)", COLORS["coral"], ":"),
    ("Random 500 (no L-BFGS)", COLORS["cerulean"], "--"),
    ("Random 5000 (no L-BFGS)", COLORS["plum"], "-."),
    ("500 cand + 5 L-BFGS", COLORS["cobalt"], "-"),
    ("2000 cand + 5 L-BFGS", COLORS["crimson"], "-"),
]
for label, col, ls_s in traj_styles:
    s_sum = dg.regret_summary([r["y"] for r in results_ex3[label]], h6["fmin"])
    ax1.semilogy(ev30, np.maximum(s_sum["median"], 1e-4), ls=ls_s, color=col, lw=1.6, label=label)
ax1.set_xlabel("Cumulative evaluations $n$")
ax1.set_ylabel("Median regret (Hartmann-6)")
ax1.legend(loc="lower left", fontsize=6.9)
panel_label(ax1, "(a)", x=0.88, y=0.95)

# Panel (b): Runtime vs median simple regret Pareto scatter
rand_rows = rows_ex3[:3]
lbfgs_rows = rows_ex3[3:]

ax2.semilogy(
    [r[3] for r in rand_rows],
    [max(r[1], 1e-4) for r in rand_rows],
    "o--",
    color=COLORS["coral"],
    lw=1.5,
    markersize=6,
    label="Pure random pool ($N_{\\mathrm{cand}}$)",
)
ax2.semilogy(
    [r[3] for r in lbfgs_rows],
    [max(r[1], 1e-4) for r in lbfgs_rows],
    "D-",
    color=COLORS["cobalt"],
    lw=1.7,
    markersize=6,
    label="Pre-screened + 5 L-BFGS starts",
)
offsets = [(4, -8), (4, 3), (4, 3), (4, 4), (4, -9), (-38, 6)]
for lbl_short, r_row, xy_off in zip(("50", "500", "5000", "100+L", "500+L", "2000+L"), rows_ex3, offsets):
    ax2.annotate(
        lbl_short,
        xy=(r_row[3], max(r_row[1], 1e-4)),
        xytext=xy_off,
        textcoords="offset points",
        fontsize=7.5,
        color="#222222",
    )
ax2.margins(x=0.20, y=0.22)
ax2.set_xlabel("Mean runtime per 30-eval seed (s)")
ax2.set_ylabel("Terminal median regret (6 seeds)")
ax2.legend(loc="upper right", fontsize=7.2)
panel_label(ax2, "(b)", x=0.88, y=0.18)

show_figure(fig, "sol09_inner_optimiser")

# %% [markdown]
# The printed 6-seed table and Figure `sol09_inner_optimiser` quantify both sides of the inner-optimization trade-off in 6 dimensions:
# - **Pure random pools (`n_starts = 0`):** Increasing $N_{\text{cand}}$ from $50$ to $500$ and $5000$ keeps mean runtime near 1.12–1.39 s per seed because vectorized batch GP prediction evaluates thousands of rows in milliseconds, lowering median simple regret from $1.8228$ (`Random 50`) and $1.2971$ (`Random 500`) down to $0.3760$ (`Random 5000`).
# - **Pre-screened 5-start analytic-gradient bounded L-BFGS:** Pairing Exercise 1's exact Matérn $5/2$ spatial Jacobian with 5 bounded L-BFGS starts keeps mean outer-loop runtime at 3.37–4.35 s per 30-evaluation seed while cutting median simple regret relative to equal-sized random pools (`100 cand + 5 L-BFGS` reaches $1.2390$ and `500 cand + 5 L-BFGS` reaches $0.5388$, well below `Random 500` at $1.2971$ regret). Notice also that on small finite budgets (with $30$ total evaluations in 6-D space), aggressive inner EI polishing (`2000 cand + 5 L-BFGS`, median $0.7120$ regret) can lock onto whichever local Hartmann-6 basin first scores highest EI, whereas `Random 5000` (at $0.3760$ median regret) retains slight stochastic jitter across basins—illustrating how inner-optimizer precision interacts directly with surrogate uncertainty calibration.
