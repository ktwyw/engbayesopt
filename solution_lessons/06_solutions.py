# %% [markdown]
# # Solutions · 06 — Exploration Versus Exploitation Across Acquisition Policies
#
# Worked solutions for [Chapter 06](../notebooks/06_exploration_versus_exploitation.ipynb). Every exercise is evaluated across **10 matched random seeds** with quantitative `assert` checks and consolidated into publication Figure `sol06_acquisition_regret`.

# %%
from engbayesopt import (
    acquisition as acq,
    bayesopt as bo,
    benchmarks as bm,
    diagnostics as dg,
    gp,
)

# %% [markdown]
# ## Exercise 1: Srinivas $\beta_t$ Versus $\kappa_t = \sqrt{\beta_t}$ Schedule Audit
#
# ### Strategy
# Under Srinivas et al. (2010, Theorem 1), $\beta_t = 2\ln(\lvert \mathcal{D} \rvert t^2 \pi^2 / (6\delta))$ enters the lower confidence bound through its square root $\kappa_t = \sqrt{\beta_t}$. For $\lvert \mathcal{D} \rvert = 200$ and $\delta = 0.1$, $\kappa_t$ rises modestly from $4.02$ at $t = 1$ to $5.31$ at $t = 20$, whereas $\beta_t$ rises from $16.20$ to $28.18$. Passing $\beta_t$ directly into `acq.lower_confidence_bound` over-weights $\sigma_n(x)$ by a factor of $4\text{--}5\times$, driving sequential evaluations repeatedly toward maximum-uncertainty intervals and inflating both simple and cumulative regret.

# %%
f_forr = bm.forrester
fmin_forr = bm.CATALOG["forrester"]["fmin"]
xmin_forr = bm.CATALOG["forrester"]["xmin"][0]
n_seeds = 10
seeds_10 = [200 + k for k in range(n_seeds)]


def run_lcb_schedule_forrester(mode, seed, n_init=3, n_iter=20, domain_size=200):
    rng = R(seed)
    U = bo.initial_design(n_init, 1, rng)
    y = np.array([f_forr(u) for u in U], dtype=float)
    m = None
    for t in range(1, n_iter + 1):
        if m is None or (t - 1) % 5 == 0:
            m, _, _ = bo.fit_model(U, y, noise=1e-6, fit_noise=False, rng=rng, n_starts=3)
        else:
            ys, _, _ = gp.standardize_y(y)
            m.fit(U, ys, optimize=False)
        if mode == "kappa_t":
            weight = acq.ucb_kappa(t, domain_size=domain_size, delta=0.1)
        elif mode == "beta_t_mistake":
            weight = acq.ucb_beta(t, domain_size, delta=0.1)
        elif mode == "fixed_2":
            weight = 2.0
        else:
            raise ValueError(f"Unknown mode {mode}")
        res = bo.maximize_acquisition(m, 1, rng, kind="lcb", beta=weight, n_random=300, n_starts=2)
        U = np.vstack([U, res["x"]])
        y = np.r_[y, f_forr(res["x"])]
    return y


runs_ex1 = {
    "Fixed LCB (kappa = 2.0)": [run_lcb_schedule_forrester("fixed_2", s) for s in seeds_10],
    "Srinivas exact (kappa_t = sqrt(beta_t))": [run_lcb_schedule_forrester("kappa_t", s) for s in seeds_10],
    "Mistaken un-rooted (beta_t)": [run_lcb_schedule_forrester("beta_t_mistake", s) for s in seeds_10],
}

rows_ex1 = []
stats_ex1 = {}
for label, ys in runs_ex1.items():
    simp = np.array([float(np.min(y) - fmin_forr) for y in ys])
    cum = np.array([float(dg.cumulative_regret(y, fmin_forr)[-1]) for y in ys])
    stats_ex1[label] = (float(np.median(simp)), float(np.median(cum)))
    rows_ex1.append((label, float(np.median(simp)), float(np.median(cum))))

assert stats_ex1["Srinivas exact (kappa_t = sqrt(beta_t))"][0] < stats_ex1["Mistaken un-rooted (beta_t)"][0]
assert stats_ex1["Srinivas exact (kappa_t = sqrt(beta_t))"][1] < stats_ex1["Mistaken un-rooted (beta_t)"][1]
assert stats_ex1["Srinivas exact (kappa_t = sqrt(beta_t))"][0] < stats_ex1["Fixed LCB (kappa = 2.0)"][0]

table(
    rows_ex1,
    ["LCB Schedule (10 seeds, 23 evals)", "Median simple regret", "Median cumulative regret"],
    fmt="%.5f",
)

# %% [markdown]
# Passing the exact standard-deviation multiplier $\kappa_t = \sqrt{\beta_t}$ (`acq.ucb_kappa`) yields orders-of-magnitude smaller simple regret and lower cumulative regret across the 10 seeds than mistakenly passing un-square-rooted $\beta_t$ (`acq.ucb_beta`). Notably, the constant multiplier $\kappa = 2.0$ gets trapped in Forrester's deceptive left local minimum near $x \approx 0.10$ on half of the seeds (inflating its median simple regret above $2.5$ units), whereas the theoretical schedule $\kappa_t = \sqrt{\beta_t} \approx 4.0\text{--}5.3$ supplies enough early exploration to escape the local well across the 10-seed ensemble without the severe over-exploration penalty of un-rooted $\beta_t \approx 16.2\text{--}28.2$.

# %% [markdown]
# ## Exercise 2: Discrete-Grid Thompson Sampling Versus Continuous L-BFGS EI
#
# ### Strategy
# Discrete-grid Thompson sampling evaluates `model.sample(grid, 1, rng)` over a uniform grid $x_m = m / (G - 1)$ for $m = 0, \dots, G - 1$, which requires an $\mathcal{O}(G^3)$ Cholesky factorisation of the $G \times G$ predictive covariance matrix at every iteration and restricts selections strictly to grid nodes. For $G = 200$, the grid spacing is $\Delta x = 1 / 199 \approx 0.005025$, which is approximately $1/200 = 0.005$. For Forrester's global minimum at $x^{\ast} = 0.757249$, the closest node on `np.linspace(0, 1, 200)` lies at distance $\delta x_{\text{grid}} = \min_m \lvert x_m - x^{\ast} \rvert \approx 0.001545$, imposing a deterministic discretization floor $f(x_{\text{grid}}) - f^{\ast} = \frac{1}{2} f''(x^{\ast}) \delta x_{\text{grid}}^2 + \mathcal{O}(\delta x_{\text{grid}}^3) \approx 1.281 \times 10^{-3}$ even if the true optimum node is hit, plus stochastic variance across posterior draws that spreads picks across neighboring grid nodes within $\Delta x \approx 0.005$. Continuous multi-start L-BFGS EI refines coordinates continuously inside $[0, 1]$ without a grid floor.

# %%
def run_ts_grid_forrester(grid_size, seed, n_init=4, n_iter=20):
    rng = R(seed)
    grid = np.linspace(0.0, 1.0, grid_size)[:, None]
    U = bo.initial_design(n_init, 1, rng)
    y = np.array([f_forr(u) for u in U], dtype=float)
    m = None
    for it in range(n_iter):
        if m is None or it % 5 == 0:
            m, _, _ = bo.fit_model(U, y, noise=1e-6, fit_noise=False, rng=rng, n_starts=3)
        else:
            ys, _, _ = gp.standardize_y(y)
            m.fit(U, ys, optimize=False)
        idx = acq.thompson_sample(m, grid, rng)
        u_next = grid[idx]
        U = np.vstack([U, u_next])
        y = np.r_[y, f_forr(u_next)]
    best_idx = int(np.argmin(y))
    return {"y": y, "best_x": float(U[best_idx, 0]), "best_y": float(y[best_idx])}


grid_200 = np.linspace(0.0, 1.0, 200)
grid_200_floor_dx = float(np.min(np.abs(grid_200 - xmin_forr)))
grid_200_floor_df = float(np.min([f_forr(g) for g in grid_200]) - fmin_forr)

def run_cont_ei_forrester(seed, n_init=4, n_iter=20):
    rng = R(seed)
    U = bo.initial_design(n_init, 1, rng)
    y = np.array([f_forr(u) for u in U], dtype=float)
    m = None
    for it in range(n_iter):
        if m is None or it % 5 == 0:
            m, mu, sd = bo.fit_model(U, y, noise=1e-6, fit_noise=False, rng=rng, n_starts=3)
        else:
            ys, mu, sd = gp.standardize_y(y)
            m.fit(U, ys, optimize=False)
        u_next = bo.maximize_acquisition(m, 1, rng, kind="ei", best_s=float((np.min(y) - mu) / sd), n_random=300, n_starts=2)["x"]
        U = np.vstack([U, u_next])
        y = np.r_[y, f_forr(u_next)]
    best_idx = int(np.argmin(y))
    return {"y": y, "best_x": np.array([float(U[best_idx, 0])]), "best_y": float(y[best_idx])}


ts200_runs = [run_ts_grid_forrester(200, s) for s in seeds_10]
ts1200_runs = [run_ts_grid_forrester(1200, s) for s in seeds_10]
ei_cont_runs = [run_cont_ei_forrester(s) for s in seeds_10]

dx_ts200 = float(np.median([abs(r["best_x"] - xmin_forr) for r in ts200_runs]))
dx_ts1200 = float(np.median([abs(r["best_x"] - xmin_forr) for r in ts1200_runs]))
dx_ei = float(np.median([abs(float(r["best_x"][0]) - xmin_forr) for r in ei_cont_runs]))

reg_ts200 = float(np.median([r["best_y"] - fmin_forr for r in ts200_runs]))
reg_ts1200 = float(np.median([r["best_y"] - fmin_forr for r in ts1200_runs]))
reg_ei = float(np.median([r["best_y"] - fmin_forr for r in ei_cont_runs]))

assert reg_ts200 >= grid_200_floor_df - 1e-12
assert reg_ts1200 < reg_ts200
assert reg_ei < reg_ts200
assert dx_ei < dx_ts200

table(
    [
        ("Thompson (200-pt grid, dx=0.00503)", dx_ts200, reg_ts200),
        ("Thompson (1200-pt grid, dx=0.00083)", dx_ts1200, reg_ts1200),
        ("Continuous L-BFGS EI", dx_ei, reg_ei),
    ],
    ["Policy (10 seeds, 24 evals)", "Median |x_best - x*|", "Median simple regret"],
    fmt="%.6f",
)
print(
    f"200-point grid resolution ceiling: nearest grid node to x*={xmin_forr:.6f} has "
    f"|x_grid - x*| = {grid_200_floor_dx:.6f} and irreducible regret floor = {grid_200_floor_df:.6f}"
)

# %% [markdown]
# The numerical audit isolates the discretization bottleneck cleanly: on `np.linspace(0, 1, 200)` with spacing $\Delta x \approx 1/200 = 0.00503$, no candidate node comes closer than $\lvert x_{\text{grid}} - x^{\ast} \rvert = 0.001545$ to Forrester's true minimiser, creating an irreducible objective floor of $0.001281$ before accounting for posterior draw fluctuations across adjacent grid nodes. Refining the Thompson grid to $G = 1200$ with $\Delta x \approx 0.00083$ lowers both coordinate error and simple regret by three orders of magnitude—at the price of $(1200/200)^3 = 216\times$ costlier dense Cholesky sampling—matching continuous multi-start L-BFGS EI, which converges inside $[0, 1]$ without any grid floor.

# %% [markdown]
# ## Exercise 3: $\varepsilon$-Greedy Expected Improvement Exploration Trade-Off
#
# ### Strategy
# On the deceptive two-basin `trap(x)` function from Chapter 06, pure greedy EI with $\xi = 0$ and $\varepsilon = 0$ frequently remains trapped in the broad local well at $x \approx 0.24$ whenever the three initial points miss the narrow global basin $[0.72, 0.88]$ of width $\approx 0.16$. Over $T = 20$ steps, injecting uniform random probes at rate $\varepsilon = 0.15$ averages only $3$ random draws (giving $1 - 0.84^3 \approx 0.41$ basin-hit probability from random probes), whereas $\varepsilon = 0.40$ averages $8$ random draws (raising random basin-hit probability to $1 - 0.84^8 \approx 0.75$ chance) while still leaving roughly $12$ continuous L-BFGS EI steps to polish the narrow global well in 1-D.

# %%
def trap_ex3(x):
    xv = float(np.asarray(x, dtype=float).ravel()[0])
    return (
        -0.80 * math.exp(-(((xv - 0.25) / 0.12) ** 2))
        - 1.05 * math.exp(-(((xv - 0.80) / 0.048) ** 2))
        + 0.08 * math.sin(12.0 * xv)
    )


x_ref = np.linspace(0.0, 1.0, 4001)
fmin_trap = float(np.min([trap_ex3(x) for x in x_ref]))


def run_eps_greedy_ei(eps, seed, n_init=3, n_iter=20):
    rng = R(seed)
    U = bo.initial_design(n_init, 1, rng)
    y = np.array([trap_ex3(u) for u in U], dtype=float)
    m = None
    for it in range(n_iter):
        if rng.random() < eps:
            u_next = rng.random(1)
        else:
            if m is None or it % 5 == 0:
                m, mu, sd = bo.fit_model(U, y, noise=1e-5, fit_noise=False, rng=rng, n_starts=3)
            else:
                ys, mu, sd = gp.standardize_y(y)
                m.fit(U, ys, optimize=False)
            best_s = float((np.min(y) - mu) / sd)
            u_next = bo.maximize_acquisition(m, 1, rng, kind="ei", best_s=best_s, n_random=300, n_starts=2)["x"]
        U = np.vstack([U, u_next])
        y = np.r_[y, trap_ex3(u_next)]
    return y


eps_runs = {
    eps: [run_eps_greedy_ei(eps, 300 + k) for k in range(n_seeds)]
    for eps in (0.0, 0.15, 0.40)
}

rows_ex3 = []
for eps, ys in eps_runs.items():
    regs = np.array([float(np.min(y) - fmin_trap) for y in ys])
    rows_ex3.append(
        (
            f"epsilon = {eps:.2f}",
            float(np.median(regs)),
            float(np.mean(regs)),
            float(np.mean(regs < 0.05)),
        )
    )

table(
    rows_ex3,
    ["Policy (10 seeds, 23 evals)", "Median final regret", "Mean final regret", "Fraction finding global basin"],
    fmt="%.4f",
)

# Verify quantitative assertions across the 3 exercises and plot Figure sol06_acquisition_regret
hit_eps0 = float(np.mean([np.min(y) - fmin_trap < 0.05 for y in eps_runs[0.0]]))
hit_eps15 = float(np.mean([np.min(y) - fmin_trap < 0.05 for y in eps_runs[0.15]]))
hit_eps40 = float(np.mean([np.min(y) - fmin_trap < 0.05 for y in eps_runs[0.40]]))
mean_eps0 = float(np.mean([np.min(y) - fmin_trap for y in eps_runs[0.0]]))
mean_eps40 = float(np.mean([np.min(y) - fmin_trap for y in eps_runs[0.40]]))
assert hit_eps0 <= hit_eps15 < hit_eps40
assert mean_eps40 < mean_eps0

fig, (ax1, ax2) = figure(1, 2, width=6.8, height=3.1)

# Panel (a): Forrester regret curves (24 evals for EI & TS, 23 evals for LCB schedules)
ev24 = np.arange(1, 25)
ev23 = np.arange(1, 24)
ax1.semilogy(
    ev24,
    np.maximum(dg.regret_summary([r["y"] for r in ei_cont_runs], fmin_forr)["median"], 1e-9),
    "-",
    color=COLORS["cobalt"],
    label="Continuous L-BFGS EI",
)
ax1.semilogy(
    ev24,
    np.maximum(dg.regret_summary([r["y"] for r in ts200_runs], fmin_forr)["median"], 1e-9),
    "--",
    color=COLORS["coral"],
    label="Thompson (200-pt grid)",
)
ax1.semilogy(
    ev24,
    np.maximum(dg.regret_summary([r["y"] for r in ts1200_runs], fmin_forr)["median"], 1e-9),
    "-.",
    color=COLORS["cerulean"],
    label="Thompson (1200-pt grid)",
)
ax1.semilogy(
    ev23,
    np.maximum(dg.regret_summary(runs_ex1["Srinivas exact (kappa_t = sqrt(beta_t))"], fmin_forr)["median"], 1e-9),
    "-",
    color=COLORS["plum"],
    label=r"Srinivas LCB ($\kappa_t = \sqrt{\beta_t}$)",
)
ax1.semilogy(
    ev23,
    np.maximum(dg.regret_summary(runs_ex1["Mistaken un-rooted (beta_t)"], fmin_forr)["median"], 1e-9),
    ":",
    color=COLORS["crimson"],
    label=r"Mistaken LCB ($\beta_t$)",
)
ax1.axhline(grid_200_floor_df, color="#666666", ls=":", lw=1.0, label="200-grid floor")
ax1.set_xlabel("Cumulative evaluations $n$")
ax1.set_ylabel("Median regret on Forrester")
ax1.legend(loc="lower left", fontsize=6.9)
panel_label(ax1, "(a)", x=0.88, y=0.95)

# Panel (b): epsilon-greedy EI trajectories on trap(x) across 10 seeds
for (eps, col, ls_s) in ((0.0, COLORS["cobalt"], "-"), (0.15, COLORS["crimson"], "--"), (0.40, COLORS["plum"], "-.")):
    s_reg = dg.regret_summary(eps_runs[eps], fmin_trap)
    ax2.semilogy(
        ev23,
        np.maximum(s_reg["median"], 1e-6),
        ls=ls_s,
        color=col,
        lw=1.6,
        label=rf"$\varepsilon$-greedy EI ($\varepsilon = {eps:.2f}$)",
    )
ax2.set_xlabel("Cumulative evaluations $n$")
ax2.set_ylabel("Median regret on $f_{\\mathrm{trap}}$")
ax2.legend(loc="lower left", fontsize=7.5)
panel_label(ax2, "(b)", x=0.88, y=0.95)

show_figure(fig, "sol06_acquisition_regret")

# %% [markdown]
# Figure `sol06_acquisition_regret` synthesizes all three exercises across their 10-seed ensembles:
# - **Panel (a):** Continuous L-BFGS EI drives Forrester's median simple regret down to $3 \times 10^{-6}$, whereas 200-grid Thompson sampling plateaus right at the horizontal dotted 200-grid discretization floor of $1.281 \times 10^{-3}$, and passing un-square-rooted $\beta_t$ instead of $\kappa_t = \sqrt{\beta_t}$ degrades LCB convergence by two orders of magnitude.
# - **Panel (b):** On the deceptive two-basin `trap(x)` benchmark, global-basin discovery rises monotonically with $\varepsilon$ from $0.30$ at $\varepsilon = 0.00$ to $0.40$ at $\varepsilon = 0.15$ and $0.80$ at $\varepsilon = 0.40$: because the global well spans only $\sim 16\%$ of $[0, 1]$ and 1-D EI needs only a handful of steps to polish a bracketed well, $\varepsilon = 0.40$ supplies enough uniform probes to locate the narrow basin on 8 of 10 seeds before EI refines the median simple regret down to $10^{-5}$ scale.
