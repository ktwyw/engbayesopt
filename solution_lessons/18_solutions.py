# %% [markdown]
# # Solutions · 18 — Comparing Optimisers Fairly
#
# Worked quantitative solutions to the three exercises in [Chapter 18](../notebooks/18_comparing_optimisers_fairly.ipynb), with self-verifying numerical assertions, exact non-parametric hypothesis tests, and the two-panel data-profile figure `sol18_data_profiles`.

# %%
from scipy import stats

from engbayesopt import (
    baselines,
    bayesopt as bo,
    benchmarks as bm,
    forest,
    gp,
)


def fast_bo_trace(
    f_obj, bounds, n_init: int = 5, n_iter: int = 20, rng=None, kind: str = "ei", beta: float = 2.0, X0=None, y0=None, refit_every: int = 5
) -> dict:
    """Fast wrapper around bo.fit_model and bo.maximize_acquisition (n_starts=1, n_random=500)."""
    rng = rng if rng is not None else R(0)
    d_dim = len(bounds)
    if X0 is None:
        U = bo.initial_design(n_init, d_dim, rng)
        y = np.array([f_obj(bm.from_unit(u, bounds)) for u in U], float)
    else:
        U = bm.to_unit(np.atleast_2d(np.asarray(X0, float)), bounds)
        y = np.asarray(y0, float).copy()
    model = None
    for it in range(n_iter):
        if model is None or it % refit_every == 0:
            model, mu_y, sd_y = bo.fit_model(U, y, rng=rng, n_starts=2)
        else:
            ys, mu_y, sd_y = gp.standardize_y(y)
            model.fit(U, ys, optimize=False)
        best_s = float(np.min((y - mu_y) / sd_y))
        pr = bo.maximize_acquisition(model, d_dim, rng, kind=kind, best_s=best_s, beta=beta, n_random=500, n_starts=1)
        u_next = pr["x"]
        U = np.vstack([U, u_next])
        y = np.r_[y, f_obj(bm.from_unit(u_next, bounds))]
    return {"y": y, "best_y": float(np.min(y))}

# %% [markdown]
# ## Exercise 1
#
# We compare `BO-EI` against exploratory `BO-LCB` with $\beta = 4.5$ on 2-D `branin` (budget $B = 26$ evaluations: 6 initial + 20 sequential) across $S = 8$ seeds (`0..7`). In the **paired** protocol, both policies share the exact same 6-point Latin-hypercube initial design `X0_s` on each seed $s$ and are compared via the exact paired Wilcoxon signed-rank test (`alternative="less"` testing $H_1: r_{\text{EI}} < r_{\text{LCB}}$ across paired seeds). In the **unpaired** protocol, `BO-LCB` draws independent initial designs on seeds `200..207` and is compared against `BO-EI` via the unpaired Mann-Whitney $U$ test.

# %%
b_br = bm.CATALOG["branin"]
n_seeds_1 = 8
budget_1 = 26

reg_ei_paired, reg_lcb_paired, reg_lcb_unpaired = [], [], []
for s in range(n_seeds_1):
    U0_s = bo.initial_design(6, 2, R(500 + s))
    X0_s = bm.from_unit(U0_s, b_br["bounds"])
    y0_s = np.array([b_br["f"](x) for x in X0_s], float)

    r_ei = fast_bo_trace(b_br["f"], b_br["bounds"], X0=X0_s, y0=y0_s, n_iter=budget_1 - 6, rng=R(s), refit_every=5)
    r_lcb_p = fast_bo_trace(
        b_br["f"], b_br["bounds"], X0=X0_s, y0=y0_s, n_iter=budget_1 - 6, rng=R(s), kind="lcb", beta=4.5, refit_every=5
    )
    r_lcb_u = fast_bo_trace(
        b_br["f"], b_br["bounds"], n_init=6, n_iter=budget_1 - 6, rng=R(200 + s), kind="lcb", beta=4.5, refit_every=5
    )

    reg_ei_paired.append(r_ei["best_y"] - b_br["fmin"])
    reg_lcb_paired.append(r_lcb_p["best_y"] - b_br["fmin"])
    reg_lcb_unpaired.append(r_lcb_u["best_y"] - b_br["fmin"])

reg_ei_paired = np.array(reg_ei_paired)
reg_lcb_paired = np.array(reg_lcb_paired)
reg_lcb_unpaired = np.array(reg_lcb_unpaired)

w_paired = stats.wilcoxon(reg_ei_paired, reg_lcb_paired, alternative="less", method="exact")
u_unpaired = stats.mannwhitneyu(reg_ei_paired, reg_lcb_unpaired, alternative="less", method="exact")

ex1_rows = [
    ("BO-EI (shared X0)", float(np.median(reg_ei_paired)), float(np.quantile(reg_ei_paired, 0.75)), float(np.max(reg_ei_paired))),
    ("BO-LCB beta=4.5 (shared X0, paired)", float(np.median(reg_lcb_paired)), float(np.quantile(reg_lcb_paired, 0.75)), float(np.max(reg_lcb_paired))),
    ("BO-LCB beta=4.5 (independent X0, unpaired)", float(np.median(reg_lcb_unpaired)), float(np.quantile(reg_lcb_unpaired, 0.75)), float(np.max(reg_lcb_unpaired))),
]
table(ex1_rows, ["policy & design protocol", "median regret", "q75 regret", "worst regret"], "%.5f")
print(
    f"Paired Wilcoxon signed-rank: W+ = {float(w_paired.statistic):.1f}, one-sided p = {float(w_paired.pvalue):.5f}; "
    f"median paired difference (LCB - EI) = {float(np.median(reg_lcb_paired - reg_ei_paired)):.5f}"
)
print(
    f"Unpaired Mann-Whitney U    : U  = {float(u_unpaired.statistic):.1f}, one-sided p = {float(u_unpaired.pvalue):.5f}"
)

assert np.median(reg_ei_paired) < np.median(reg_lcb_paired)
assert np.median(reg_ei_paired) < np.median(reg_lcb_unpaired)
assert float(w_paired.pvalue) < 0.01 and float(u_unpaired.pvalue) < 0.01

# %% [markdown]
# At $B = 26$ evaluations on `branin`, `BO-EI` reaches a median simple regret of `0.04465` (`q75 = 0.06526`, worst `0.09910`), outperforming over-exploratory `BO-LCB` with $\beta = 4.5$ under both shared initial designs (`0.29900` median, `0.42471` `q75`, `1.48074` worst; median paired difference `0.24407`) and independent initial designs (`0.20951` median, `0.36923` `q75`, `0.90355` worst). In the paired protocol, `BO-EI` wins all eight seeds (`W+ = 0.0`), attaining the discrete exact signed-rank floor $p = 2^{-8} = 0.00391$. In the unpaired protocol, the two 8-seed samples overlap on only two rank comparisons (`U = 2.0`), yielding exact one-sided Mann-Whitney $p = 0.00031$ because two-sample rank permutation across $\binom{16}{8} = 12870$ orderings resolves deeper tail probabilities than $2^8 = 256$ paired sign flips when separation is large, whereas pairing eliminates shared `X0` variance when comparing closely matched acquisitions.

# %% [markdown]
# ## Exercise 2
#
# Next we compare `BO-EI`, `Forest-BO` (`n_trees=10, n_cand=250`), `CMA-ES` with $\sigma_0 = 0.30$, and `Random Search` on `branin` and `hartmann3` across $S = 3$ seeds (`0..2`) at budgets $B = 25$ and $B = 55$. Running one 55-evaluation trajectory per seed (`n_init = 5` plus 50 sequential steps for GP-BO; `n_init = 7` plus 48 sequential steps for Forest-BO) allows exact paired extraction of both the $t = 25$ prefix simple regret and the $t = 55$ final simple regret.

# %%
ex2_rows = []
for fn_name in ("branin", "hartmann3"):
    bb = bm.CATALOG[fn_name]
    for m_label in ("BO-EI", "Forest-BO", "CMA-ES", "Random"):
        vals_25, vals_55 = [], []
        for s in range(3):
            if m_label == "BO-EI":
                y_tr = fast_bo_trace(bb["f"], bb["bounds"], n_init=5, n_iter=50, rng=R(s), refit_every=10)["y"]
            elif m_label == "Forest-BO":
                y_tr = forest.forest_bo(
                    bb["f"], bb["bounds"], n_init=7, n_iter=48, rng=R(s), n_cand=250, n_trees=10, max_depth=6
                )["y"]
            elif m_label == "CMA-ES":
                y_tr = baselines.cma_es(bb["f"], bb["bounds"], 55, R(s), sigma0=0.30)["y"]
            else:
                y_tr = baselines.random_search(bb["f"], bb["bounds"], 55, R(s))["y"]
            vals_25.append(float(np.min(y_tr[:25]) - bb["fmin"]))
            vals_55.append(float(np.min(y_tr[:55]) - bb["fmin"]))
        med_25 = float(np.median(vals_25))
        med_55 = float(np.median(vals_55))
        ratio_gain = med_25 / max(med_55, 1e-9)
        ex2_rows.append((fn_name, m_label, med_25, med_55, ratio_gain))

table(ex2_rows, ["problem", "method", "median regret @ 25", "median regret @ 55", "reduction factor (25/55)"], "%.5f")

cma_h3_row = [r for r in ex2_rows if r[0] == "hartmann3" and r[1] == "CMA-ES"][0]
assert cma_h3_row[3] < cma_h3_row[2], "CMA-ES improves substantially between 25 and 55 evaluations"

# %% [markdown]
# Extending the budget from $B = 25$ to $B = 55$ shifts relative gains strongly across algorithm families. On `branin`, `BO-EI` cuts median regret from `0.01658` to `0.00003` (`506.84x` reduction factor), while on `hartmann3` it drops from `0.03840` to `0.00012` (`316.92x`). Piecewise-constant `Forest-BO` gains `11.58x` on `hartmann3` (`0.59630` to `0.05150`) and `2.77x` on `branin` (`1.08000` to `0.38964`); `CMA-ES` roughly halves its regret as covariance adaptation warms up (`1.53163` to `0.70771`, or `2.16x`, on `branin`; `0.24016` to `0.11460`, or `2.10x`, on `hartmann3`), whereas `Random Search` improves `2.68x` on `branin` (`1.24297` to `0.46315`) and makes zero median progress between evaluations 25 and 55 on `hartmann3` (`0.24832` to `0.24832`, factor `1.00x`).

# %% [markdown]
# ## Exercise 3
#
# Finally, we build a general protocol and Moré-Wild data-profile harness across `branin` and `hartmann3` (with $S = 3$ seeds = `6` problem-seed instances, matched budget $B = 30$ evaluations) comparing three `BO-EI` initial-design sizes (`n_init` in $\{3, 8, 15\}$ initial points), `Forest-BO` (`n_init = 8`), and `Random Search`, plotting $d_a(\kappa; \tau)$ at $\tau = 10^{-1}$ and $\tau = 10^{-2}$ in `sol18_data_profiles`.

# %%
def run_data_profile_harness(func_list, method_runners: dict, n_seeds: int, budget: int, taus=(1e-1, 1e-2)):
    reg_curves = {fn: {mn: [] for mn in method_runners} for fn in func_list}
    for fn in func_list:
        bb = bm.CATALOG[fn]
        for mn, runner in method_runners.items():
            for s in range(n_seeds):
                y_seq = np.asarray(runner(bb, s, budget), float)[:budget]
                assert len(y_seq) == budget
                reg_curves[fn][mn].append(bo.simple_regret(y_seq, bb["fmin"]))

    kappa_axis = np.linspace(0.5, 12.0, 120)
    profiles = {}
    solved_table = []
    for tau in taus:
        profiles[tau] = {}
        for mn in method_runners:
            costs = []
            for fn in func_list:
                d_p = len(bm.CATALOG[fn]["bounds"])
                for curve in reg_curves[fn][mn]:
                    hits = np.where(curve <= tau)[0]
                    t_hit = float(hits[0] + 1) if len(hits) > 0 else math.inf
                    costs.append(t_hit / (d_p + 1.0))
            costs_arr = np.array(costs, float)
            profiles[tau][mn] = np.array([np.mean(costs_arr <= k) for k in kappa_axis], float)
            solved_table.append((tau, mn, float(np.mean(np.isfinite(costs_arr)))))
    return kappa_axis, profiles, solved_table, reg_curves


runners_ex3 = {
    "BO-EI (n_init=3)": lambda bb, s, B: fast_bo_trace(bb["f"], bb["bounds"], n_init=3, n_iter=B - 3, rng=R(s), refit_every=6)["y"],
    "BO-EI (n_init=8)": lambda bb, s, B: fast_bo_trace(bb["f"], bb["bounds"], n_init=8, n_iter=B - 8, rng=R(s), refit_every=6)["y"],
    "BO-EI (n_init=15)": lambda bb, s, B: fast_bo_trace(bb["f"], bb["bounds"], n_init=15, n_iter=B - 15, rng=R(s), refit_every=6)["y"],
    "Forest-BO (n_init=8)": lambda bb, s, B: forest.forest_bo(
        bb["f"], bb["bounds"], n_init=8, n_iter=B - 8, rng=R(s), n_cand=250, n_trees=10, max_depth=6
    )["y"],
    "Random Search": lambda bb, s, B: baselines.random_search(bb["f"], bb["bounds"], B, R(s))["y"],
}

kap_ex3, prof_ex3, solved_ex3, curves_ex3 = run_data_profile_harness(
    ["branin", "hartmann3"], runners_ex3, n_seeds=3, budget=30, taus=(1e-1, 1e-2)
)

ex3_summary = []
for mn in runners_ex3:
    s_1e1 = [r[2] for r in solved_ex3 if r[0] == 1e-1 and r[1] == mn][0]
    s_1e2 = [r[2] for r in solved_ex3 if r[0] == 1e-2 and r[1] == mn][0]
    med_all = float(np.median([c[-1] for fn in curves_ex3 for c in curves_ex3[fn][mn]]))
    ex3_summary.append((mn, s_1e1, s_1e2, med_all))

table(ex3_summary, ["method (B = 30, 6 instances)", "solved @ 1e-1", "solved @ 1e-2", "pooled median final regret"], "%.4f")

assert ex3_summary[1][2] >= ex3_summary[3][2] and ex3_summary[1][3] < ex3_summary[3][3], "GP-BO achieves lower regret than Forest-BO"
assert ex3_summary[1][2] > ex3_summary[4][2], "GP-BO solves substantially more instances to 1e-2 than Random Search"

fig, axes = figure(1, 2, width=10.2, height=3.6)
cols_ex3 = palette(5)
lstyles_ex3 = ("-", "--", "-.", ":", "-")
for idx_t, (tau_val, tau_lbl) in enumerate(((1e-1, "10^{-1}"), (1e-2, "10^{-2}"))):
    ax = axes[idx_t]
    for (mn, col), ls in zip(zip(runners_ex3.keys(), cols_ex3), lstyles_ex3):
        ax.step(kap_ex3, prof_ex3[tau_val][mn], where="post", color=col, ls=ls, lw=1.7, label=mn)
    ax.set_xlim(0.5, 12.0)
    ax.set_ylim(-0.03, 1.05)
    ax.set_xlabel("Simplex-equivalent budget $\\kappa = t / (d_p + 1)$ [-]")
    ax.set_ylabel(f"Data profile $d_a(\\kappa; \\tau = {tau_lbl})$ [-]")
    ax.legend(loc="lower right", fontsize=7.6)
    panel_label(ax, "(a)" if idx_t == 0 else "(b)", x=0.03, y=0.95)

show_figure(fig, "sol18_data_profiles")

# %% [markdown]
# Across the six `(problem, seed)` instances at $B = 30$, Figure `sol18_data_profiles` shows how initial-design allocation shapes convergence speed. At $\tau = 10^{-1}$ (panel **(a)**), all three `BO-EI` allocations (`n_init = 3, 8, 15`) reach a `1.0000` solved fraction (`6/6`), `Forest-BO` solves `0.5000`, and `Random Search` solves `0.0000`. At $\tau = 10^{-2}$ (panel **(b)**), the balanced `BO-EI (n_init=8)` allocation solves `1.0000` (`6/6`, pooled median final regret `0.0011`), outperforming both tiny initial designs (`n_init=3`, solved `0.6667`, median `0.0047`) and over-large initial designs (`n_init=15`, which leaves only 15 sequential steps and solves `0.6667`, median `0.0085`), while neither `Forest-BO` (`0.0000`, median `0.1060`) nor `Random Search` (`0.0000`, median `0.4662`) reaches $10^{-2}$ within 30 evaluations.
