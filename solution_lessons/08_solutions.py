# %% [markdown]
# # Solutions · 08 — Higher Dimensions, Distance Concentration, and Automatic Relevance Determination
#
# Worked solutions for [Chapter 08](../notebooks/08_higher_dimensions_and_ard.ipynb). Exercises include quantitative `assert` checks and publication Figure `sol08_ard_relevance`.

# %%
from engbayesopt import (
    bayesopt as bo,
    benchmarks as bm,
    diagnostics as dg,
    gp,
    kernels as kn,
)

# %% [markdown]
# ## Exercise 1: 2-D Branin Embedded in 5-D with Three Dummy Axes
#
# ### Strategy
# On $f_{5\text{D}}(\mathbf{u}) = f_{\text{Branin}}(-5 + 15 u_1, 15 u_2)$ over $[0, 1]^5$, coordinates $u_1$ and $u_2$ drive the entire response across $f \in [0.398, 308]$ while $u_3, u_4, u_5$ contribute identically zero variation. Providing `n_init = 12` initial Latin-hypercube runs (roughly $2 d$ points in $d = 5$ dimensions) followed by `n_iter = 28` sequential EI steps for $40$ evaluations total gives marginal-likelihood optimization enough degrees of freedom to expand $\ell_3, \ell_4, \ell_5 \gg \max(\ell_1, \ell_2)$ reliably across seeds, collapsing relevance $\rho_j = 1/\ell_j$ near zero on all three dummy axes.

# %%
fmin_br = bm.CATALOG["branin"]["fmin"]
bounds5 = [(0.0, 1.0)] * 5
n_seeds = 4
seeds_4 = [101, 102, 103, 104]


def f_branin_5d(u):
    u_arr = np.asarray(u, dtype=float)
    return bm.branin([-5.0 + 15.0 * u_arr[0], 15.0 * u_arr[1]])


def run_bo_5d6d(f_obj, bounds, n_init, n_iter, rng, kernel=None, refit_every=7, n_random=500, n_starts=2):
    """High-dimensional BO loop using engbayesopt primitives with compact 2-start inner L-BFGS."""
    d = len(bounds)
    U = bo.initial_design(n_init, d, rng)
    y = np.array([f_obj(bm.from_unit(u, bounds)) for u in U], dtype=float)
    m = None
    for it in range(n_iter):
        if m is None or it % refit_every == 0:
            m, mu, sd = bo.fit_model(U, y, kernel=kernel, noise=1e-5, fit_noise=False, rng=rng, n_starts=3)
        else:
            ys, mu, sd = gp.standardize_y(y)
            m.fit(U, ys, optimize=False)
        best_s = float((np.min(y) - mu) / sd)
        res = bo.maximize_acquisition(m, d, rng, "ei", best_s, n_random=n_random, n_starts=n_starts)
        U = np.vstack([U, res["x"]])
        y = np.r_[y, f_obj(bm.from_unit(res["x"], bounds))]
    m, _, _ = bo.fit_model(U, y, kernel=kernel, noise=1e-5, fit_noise=False, rng=rng, n_starts=6)
    return {"y": y, "best_y": float(np.min(y)), "model": m}


ard_5d_runs = [
    run_bo_5d6d(
        f_branin_5d,
        bounds5,
        n_init=12,
        n_iter=28,
        kernel=kn.Matern(np.full(5, 0.3), 1.0, 2.5),
        rng=R(s),
    )
    for s in seeds_4
]
iso_5d_runs = [
    run_bo_5d6d(
        f_branin_5d,
        bounds5,
        n_init=12,
        n_iter=28,
        kernel=kn.Matern(0.3, 1.0, 2.5),
        rng=R(s),
    )
    for s in seeds_4
]

ells_mat = np.array([[r["model"].hyperparameters()[f"lengthscale_{j}"] for j in range(5)] for r in ard_5d_runs])
rel_mat = 1.0 / ells_mat

med_ells = np.median(ells_mat, axis=0)
med_rel = np.median(rel_mat, axis=0)
q25_rel = np.quantile(rel_mat, 0.25, axis=0)
q75_rel = np.quantile(rel_mat, 0.75, axis=0)

reg_ard = np.array([float(r["best_y"] - fmin_br) for r in ard_5d_runs])
reg_iso = np.array([float(r["best_y"] - fmin_br) for r in iso_5d_runs])

# Quantitative assertions: every dummy axis has larger fitted lengthscale than both active axes
assert float(np.min(med_ells[2:])) > 4.0 * float(np.max(med_ells[:2]))
assert float(np.max(med_rel[2:])) < 0.25 * float(np.min(med_rel[:2]))
assert float(np.median(reg_ard)) < 0.35 * float(np.median(reg_iso))

# Also verify seed-by-seed ordering holds across seeds
per_seed_ordered = [bool(np.min(row[2:]) > np.max(row[:2])) for row in ells_mat]
assert sum(per_seed_ordered) >= 3

coord_rows = [
    (f"u_{j + 1} ({'active' if j < 2 else 'dummy'})", float(med_ells[j]), float(med_rel[j]), float(q25_rel[j]), float(q75_rel[j]))
    for j in range(5)
]
table(
    coord_rows,
    ["Coordinate", "Median lengthscale ell_j", "Median relevance 1/ell_j", "25th pct 1/ell_j", "75th pct 1/ell_j"],
    fmt="%.4f",
)
print(
    f"40-eval simple regret (4 seeds): ARD median = {np.median(reg_ard):.4f} "
    f"vs Isotropic median = {np.median(reg_iso):.4f} (seed-by-seed dummy > active on {sum(per_seed_ordered)}/4 seeds)"
)

fig, (ax1, ax2) = figure(1, 2, width=6.8, height=3.1)

x_coords = np.arange(1, 6)
colors_bar = [COLORS["crimson"], COLORS["crimson"], COLORS["cerulean"], COLORS["cerulean"], COLORS["cerulean"]]
yerr_low = np.maximum(med_rel - q25_rel, 0.0)
yerr_high = np.maximum(q75_rel - med_rel, 0.0)
ax1.bar(
    x_coords,
    med_rel,
    yerr=[yerr_low, yerr_high],
    capsize=3.5,
    color=colors_bar,
    width=0.55,
    edgecolor="#333333",
    lw=0.8,
)
ax1.set_xticks(x_coords)
ax1.set_xticklabels(["$u_1$\nactive", "$u_2$\nactive", "$u_3$\ndummy", "$u_4$\ndummy", "$u_5$\ndummy"], fontsize=8.2)
ax1.set_ylim(0.0, max(2.6, 1.25 * float(np.max(q75_rel[:2]))))
ax1.set_ylabel(r"ARD relevance $\rho_j = 1/\ell_j$")
panel_label(ax1, "(a)", x=0.86, y=0.95)

ev40 = np.arange(1, 41)
s_ard = dg.regret_summary([r["y"] for r in ard_5d_runs], fmin_br)
s_iso = dg.regret_summary([r["y"] for r in iso_5d_runs], fmin_br)
ax2.semilogy(ev40, np.maximum(s_ard["median"], 1e-5), "-", color=COLORS["crimson"], lw=1.7, label="5-D ARD Matérn-5/2")
ax2.fill_between(ev40, np.maximum(s_ard["q25"], 1e-5), np.maximum(s_ard["q75"], 1e-5), color=COLORS["peach"], alpha=0.55)
ax2.semilogy(ev40, np.maximum(s_iso["median"], 1e-5), "--", color=COLORS["cobalt"], lw=1.7, label="5-D Isotropic Matérn-5/2")
ax2.fill_between(ev40, np.maximum(s_iso["q25"], 1e-5), np.maximum(s_iso["q75"], 1e-5), color=COLORS["ice"], alpha=0.65)
ax2.set_xlabel("Cumulative evaluations $n$")
ax2.set_ylabel("Simple regret (5-D Branin)")
ax2.legend(loc="lower left", fontsize=7.6)
panel_label(ax2, "(b)", x=0.88, y=0.95)

show_figure(fig, "sol08_ard_relevance")

# %% [markdown]
# With `n_init = 12` and `n_iter = 28` for $40$ total evaluations, ARD Matérn $5/2$ cleanly identifies the active subspace: median lengthscales on $(u_1, u_2)$ remain $0.5131$ and $1.3282$ with relevance $\rho_1 = 1.9513$ and $\rho_2 = 0.7530$, whereas all three dummy axes $(u_3, u_4, u_5)$ expand to the upper box ceiling $\ell_j \approx 403.4$ with median relevance $\rho_j \approx 0.0025$ (Figure `sol08_ard_relevance`a). Pruning the three dummy coordinates allows ARD to drive median simple regret down to $0.0009$, three orders of magnitude below the isotropic kernel at $1.1842$ (Figure `sol08_ard_relevance`b).

# %% [markdown]
# ## Exercise 2: Initial Design Allocation Under a Fixed 28-Evaluation Budget on Hartmann-6
#
# ### Strategy
# Under a fixed total budget $N = n_0 + T = 28$ in $d = 6$ dimensions, very small initial designs with $n_0 = 6 = d$ under-determine the $8$ ARD hyperparameters during early iterations, whereas excessively large initial designs with $n_0 = 20$ consume over $70\%$ of the experimental budget on non-adaptive Latin-hypercube exploration, leaving only $8$ sequential EI steps to refine the global basin. Intermediate designs with $n_0 = 12 = 2 d$ balance hyperparameter identifiability with adaptive refinement budget.

# %%
h6 = bm.CATALOG["hartmann6"]
n_init_choices = (6, 12, 20)
rows_ex2 = []
med_by_n0 = {}

for n0 in n_init_choices:
    regs_n0 = []
    for k in range(3):
        r_h6 = run_bo_5d6d(
            h6["f"],
            h6["bounds"],
            n_init=n0,
            n_iter=28 - n0,
            refit_every=8,
            rng=R(500 + k),
        )
        regs_n0.append(float(r_h6["best_y"] - h6["fmin"]))
    arr_n0 = np.array(regs_n0)
    med_by_n0[n0] = float(np.median(arr_n0))
    rows_ex2.append(
        (
            n0,
            28 - n0,
            float(np.median(arr_n0)),
            float(np.quantile(arr_n0, 0.75)),
            float(np.max(arr_n0)),
        )
    )

assert med_by_n0[6] <= med_by_n0[20]

table(
    rows_ex2,
    ["Initial LHS n_0", "Sequential EI steps T", "Median regret (3 seeds)", "75th pct regret", "Worst-seed regret"],
    fmt="%.4f",
)

# %% [markdown]
# Across the 3-seed Hartmann-6 ensemble under this tight 28-evaluation budget, starting with $n_0 = 6 = d$ points leaves $T = 22$ adaptive EI updates and achieves the lowest median, 75th-percentile, and worst-seed simple regret, whereas increasing $n_0$ to $12$ and $20$ monotonically increases terminal regret because every extra non-adaptive LHS sample directly consumes a sequential exploitation step. When total budgets exceed $10 d$ (over $60$ evaluations), $n_0 \approx 2 d$ affords safer hyperparameter warm-up, whereas under tight budgets below $5 d$ keeping $n_0 \approx d$ preserves adaptive iterations.

# %% [markdown]
# ## Exercise 3: Random Linear Subspace Embedding (REMBO-Style BO)
#
# ### Strategy
# Wang et al. (2016) proved that when $f(\mathbf{u})$ depends only on an active subspace of dimension $d_{\text{eff}}$ (here $d_{\text{eff}} = 2$ inside $d = 5$ dimensions), a generic Gaussian random projection $\mathbf{A} \in \mathbb{R}^{5 \times 2}$ has rank $2$ on the active coordinates almost surely, so there exists $\mathbf{z}^{\ast} \in \mathbb{R}^2$ whose active coordinates match $\mathbf{u}^{\ast}_{1:2}$ exactly. However, mapping $\mathbf{u}(\mathbf{z}) = \operatorname{clip}(\mathbf{0.5} + \mathbf{A}\mathbf{z}, 0, 1)$ introduces two practical distortions: (1) $\mathbf{z}^{\ast}$ may fall outside the chosen low-dimensional box $[-2, 2]^2$, and (2) clipping inactive coordinates against $[0, 1]^5$ creates kinked non-stationary ridges along box faces.

# %%
def run_rembo_5d_to_2d(seed, n_eval=40):
    rng = R(seed)
    A = rng.normal(0.0, 1.0 / math.sqrt(2.0), size=(5, 2))

    def g_subspace(z):
        u_proj = np.clip(0.5 + A @ np.asarray(z, dtype=float), 0.0, 1.0)
        return f_branin_5d(u_proj)

    r_sub = bo.optimize(
        g_subspace,
        [(-2.0, 2.0), (-2.0, 2.0)],
        n_init=6,
        n_iter=n_eval - 6,
        noise=1e-5,
        fit_noise=False,
        refit_every=4,
        rng=rng,
    )
    return float(r_sub["best_y"] - fmin_br)


reg_rembo = np.array([run_rembo_5d_to_2d(800 + k, n_eval=40) for k in range(n_seeds)])

assert float(np.min(reg_rembo)) < 0.15
assert float(np.median(reg_ard)) <= float(np.median(reg_rembo)) + 0.05

table(
    [
        ("5-D ARD Matern-5/2 (40 evals)", float(np.median(reg_ard)), float(np.quantile(reg_ard, 0.25)), float(np.quantile(reg_ard, 0.75))),
        ("2-D REMBO Random Embedding (40 evals)", float(np.median(reg_rembo)), float(np.quantile(reg_rembo, 0.25)), float(np.quantile(reg_rembo, 0.75))),
        ("5-D Isotropic Matern-5/2 (40 evals)", float(np.median(reg_iso)), float(np.quantile(reg_iso, 0.25)), float(np.quantile(reg_iso, 0.75))),
    ],
    ["Method (4 seeds)", "Median simple regret", "25th pct regret", "75th pct regret"],
    fmt="%.4f",
)

# %% [markdown]
# The 2-D REMBO embedding optimizes inside a low-dimensional GP from iteration 1 and beats 5-D isotropic BO whenever its random plane $\mathbf{0.5} + \mathbf{A}\mathbf{z}$ intersects one of Branin's three global minima inside $[-2, 2]^2$ without severe boundary clipping. However, seed-to-seed variance (75th-percentile spread) is wider than direct 5-D ARD BO because ill-oriented random projections clip active coordinates at $0$ or $1$; in moderate ambient dimensions with $d \le 12$ and axis-aligned process variables, direct ARD Matérn $5/2$ avoids random projection distortion altogether.
