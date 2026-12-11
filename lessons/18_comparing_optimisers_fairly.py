# %% [markdown]
# # 18 · Comparing Optimizers Fairly
#
# ## 1. Learning Objectives and Engineering Context
#
# Single-seed anecdotes and cherry-picked evaluation budgets routinely distort black-box optimisation claims. Because initial space-filling designs, stochastic baselines such as `CMA-ES`, and multi-start hyperparameter fits all depend on pseudo-random streams, two runs of the *same* algorithm on the *same* reactor or benchmark can differ by more than an order of magnitude in final simple regret. Furthermore, testing five competing algorithms across four test functions generates dozens of pairwise comparisons, inflating false-positive discoveries unless family-wise Type-I error is controlled.
#
# This chapter formulates a rigorous, pre-registered experimental benchmarking protocol: matched total evaluation budgets counting initial designs, paired seed control, non-parametric median and interquartile trajectories, Moré and Wild (2009) data profiles, Dolan and Moré (2002) performance profiles, Wilcoxon signed-rank and rank-sum inference, and Holm-Bonferroni (1979) step-down multiplicity adjustment.
#
# **Learning objectives**
#
# - **Conceptual:** Design fair matched-budget multi-seed benchmark studies, distinguish paired shared-design protocols from unpaired comparisons, and read data profiles and performance profiles accurately without overstating baseline failures.
# - **Algorithmic:** Implement exact sign-enumeration Wilcoxon signed-rank tests, Holm-Bonferroni step-down $p$ value adjustment, Moré-Wild data profiles $d_a(\kappa; \tau)$, and Dolan-Moré performance profiles $\rho_a(\alpha; \tau)$ from scratch in NumPy.
# - **Verification:** Cross-verify custom statistical routines against `scipy.stats`, execute an eight-seed three-problem benchmark (`24` problem-seed instances) comparing `BO-EI`, `BO-LCB`, `CMA-ES`, restarted `Nelder-Mead`, and `Random Search`, and report exact solved fractions truthfully across regret gates $\tau = 10^{-1}$ and $\tau = 10^{-2}$.
#
# **Prerequisites:** Chapters 05–08 and 17. **Estimated study time:** 60 min.

# %%
from scipy import stats

from engbayesopt import (
    baselines,
    bayesopt as bo,
    benchmarks as bm,
    diagnostics as dg,
    forest,
)

# %% [markdown]
# ## 2. Physical Principles and Mathematical Formulation
#
# ### Paired Multi-Seed Protocols and Simple-Regret Histories
#
# Let $\mathcal{A}$ be a set of black-box optimisers evaluated on a benchmark suite $\mathcal{P}$, where each problem $p \in \mathcal{P}$ has input dimension $d_p$, box domain $\mathcal{X}_p \subset \mathbb{R}^{d_p}$, and known global minimum $f_p^{\ast}$. Every run of algorithm $a \in \mathcal{A}$ on problem $p$ and seed $s \in \{0, \dots, S - 1\}$ is granted an **identical total evaluation budget** $B = n_{\text{init}} + n_{\text{iter}}$ and logs raw objective evaluations $y_{a,p,s,1}, \dots, y_{a,p,s,B}$, defining the simple-regret trajectory
#
# $$r_{a,p,s}(t) = \max\left(\min_{1 \le k \le t} y_{a,p,s,k} - f_p^{\ast}, 0\right), \qquad t = 1, \dots, B$$
#
# When comparing two surrogate or acquisition variants (such as `BO-EI` versus `BO-LCB`), **pairing** each seed $s$ on an identical initial Latin-hypercube design $\mathbf{X}_{0,p,s}$ eliminates initial-sample luck as a nuisance variance source, isolating sequential decision quality.
#
# ### Data Profiles and Performance Profiles
#
# Across all $M = \lvert \mathcal{P} \rvert S$ problem-seed instances $i = (p, s)$, fix a target simple-regret tolerance $\tau > 0$ and define the evaluation hitting time
#
# $$t_{a,i}(\tau) = \min\bigl\{1 \le t \le B : r_{a,i}(t) \le \tau\bigr\}, \qquad \text{with } t_{a,i}(\tau) = \infty \text{ if } r_{a,i}(B) > \tau$$
#
# 1. **Data profile (Moré and Wild 2009):** Expressing evaluation cost in dimension-normalised simplex units $\kappa = t / (d_p + 1)$ (the cost of one finite-difference simplex of $d_p + 1$ points), the data profile gives the empirical fraction of instances solved to tolerance $\tau$ within budget $\kappa(d_p + 1)$:
#
#    $$d_a(\kappa; \tau) = \frac{1}{M}\sum_{i=(p,s)} \mathbb{I}\left(\frac{t_{a,i}(\tau)}{d_p + 1} \le \kappa\right)$$
#
# 2. **Performance profile (Dolan and Moré 2002):** Defining the best hitting time on instance $i$ as $t_i^{\min}(\tau) = \min_{b \in \mathcal{A}} t_{b,i}(\tau)$ and the performance ratio $\alpha_{a,i}(\tau) = t_{a,i}(\tau) / t_i^{\min}(\tau) \in [1, \infty]$, the performance profile plots the fraction of instances on which algorithm $a$ is within a factor $\alpha \ge 1$ of the fastest method:
#
#    $$\rho_a(\alpha; \tau) = \frac{1}{M}\sum_{i=(p,s)} \mathbb{I}\bigl(\alpha_{a,i}(\tau) \le \alpha\bigr)$$
#
#    Notably, $\rho_a(1; \tau)$ is the fraction of instances on which algorithm $a$ ties for fastest, whereas $\lim_{\alpha \to \infty} \rho_a(\alpha; \tau)$ equals the overall solved fraction within budget $B$.
#
# ### Non-Parametric Rank Inference and Holm-Bonferroni Adjustment
#
# Final simple regrets span several orders of magnitude and violate Gaussian normality, requiring distribution-free rank tests:
#
# - **Paired Wilcoxon signed-rank test:** Given paired differences $\Delta_s = r_{A,p,s}(B) - r_{B,p,s}(B)$ across $S$ seeds (discarding exact $\Delta_s = 0$ ties to leave $S'$ non-zero differences), rank $\lvert \Delta_s \rvert$ in ascending order as $R_1, \dots, R_{S'}$ (averaging tied ranks) and compute
#
#   $$W^{+} = \sum_{s: \Delta_s > 0} R_s, \qquad W^{-} = \sum_{s: \Delta_s < 0} R_s, \qquad W^{+} + W^{-} = \frac{S'(S' + 1)}{2}$$
#
#   Under the symmetric null hypothesis $H_0$ that $\Delta_s$ is equally likely to be positive or negative, each of the $2^{S'}$ sign vectors has probability $2^{-S'}$. For directional alternative $H_1: r_A < r_B$ (so $\Delta_s < 0$ predominates and $W^{+}$ is small), the exact one-sided $p$ value is $\mathbb{P}_{H_0}(W^{+} \le w_{\text{obs}}^{+})$.
# - **Unpaired Wilcoxon rank-sum / Mann-Whitney $U$ test:** When runs cannot be paired by seed or initial design, pool all $S_A + S_B$ final regrets, assign joint ranks, and form $U_A = \sum_{s=1}^{S_A}\sum_{q=1}^{S_B} \mathbb{I}(r_{A,s} < r_{B,q}) + \frac{1}{2}\mathbb{I}(r_{A,s} = r_{B,q})$.
# - **Holm-Bonferroni step-down multiplicity correction (Holm 1979):** Given $m$ hypothesis tests with sorted raw $p$ values $p_{(1)} \le p_{(2)} \le \dots \le p_{(m)}$, the step-down adjusted $p$ values
#
#   $$\tilde{p}_{(k)} = \min\left(1, \max_{1 \le j \le k} (m - j + 1) p_{(j)}\right), \qquad k = 1, \dots, m$$
#
#   control the family-wise error rate $\mathbb{P}(\text{any false rejection}) \le \alpha_{\text{FWER}}$ under arbitrary dependence among tests while remaining uniformly more powerful than single-step Bonferroni $m p_{(k)}$.
#
# ### Notation Table
#
# | Symbol | Meaning | Units / Domain |
# |---|---|---|
# | $B, d_p, S, M$ | Total evaluation budget, problem dimension, seed count, instance count $\lvert \mathcal{P}\rvert S$ | $[-]$ |
# | $r_{a,p,s}(t)$ | Simple regret of algorithm $a$ on problem $p$, seed $s$ at evaluation $t$ | $\text{objective}$ |
# | $\tau, t_{a,i}(\tau)$ | Target simple-regret tolerance and evaluation hitting time on instance $i$ | $\text{objective}, [-]$ |
# | $\kappa = t / (d_p + 1)$ | Dimension-normalised evaluation budget in simplex gradients | $[-]$ |
# | $d_a(\kappa; \tau), \rho_a(\alpha; \tau)$ | Moré-Wild data profile and Dolan-Moré performance profile | $[0, 1]$ |
# | $W^{+}, U_A$ | Paired Wilcoxon signed-rank sum and unpaired Mann-Whitney statistic | $[-]$ |
# | $p_{(k)}, \tilde{p}_{(k)}$ | Ordered raw $p$ value and Holm-Bonferroni adjusted $p$ value across $m$ tests | $[0, 1]$ |

# %% [markdown]
# ## 3. Inside the Algorithm: Step-by-Step Verification and Numerical Watch-Outs
#
# Before launching the multi-optimiser suite, we implement exact sign-enumeration Wilcoxon signed-rank inference, Holm-Bonferroni step-down $p$ value adjustment, and Moré-Wild / Dolan-Moré profile builders in pure NumPy, verifying them against `scipy.stats.wilcoxon` and analytical profile identities.

# %%
def wilcoxon_signed_rank_exact(x_a, x_b, alternative: str = "less") -> dict:
    """Exact sign-enumeration paired Wilcoxon signed-rank test for Delta = x_a - x_b (S' <= 18)."""
    diffs = np.asarray(x_a, float) - np.asarray(x_b, float)
    nz = diffs[diffs != 0.0]
    n_eff = len(nz)
    if n_eff == 0:
        return {"w_plus": 0.0, "w_minus": 0.0, "pvalue": 1.0, "n_eff": 0}
    abs_d = np.abs(nz)
    # Average ranks for ties
    order = np.argsort(abs_d)
    ranks = np.empty(n_eff, float)
    i = 0
    while i < n_eff:
        j = i
        while j + 1 < n_eff and abs_d[order[j + 1]] == abs_d[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1

    w_plus = float(np.sum(ranks[nz > 0.0]))
    w_minus = float(np.sum(ranks[nz < 0.0]))
    bits = ((np.arange(1 << n_eff)[:, None] >> np.arange(n_eff)) & 1).astype(float)
    null_w_plus = bits @ ranks
    if alternative == "less":
        pval = float(np.mean(null_w_plus <= w_plus + 1e-12))
    elif alternative == "greater":
        pval = float(np.mean(null_w_plus >= w_plus - 1e-12))
    else:
        center = 0.25 * n_eff * (n_eff + 1.0)
        pval = float(np.mean(np.abs(null_w_plus - center) >= abs(w_plus - center) - 1e-12))
    return {"w_plus": w_plus, "w_minus": w_minus, "pvalue": pval, "n_eff": n_eff}


def holm_bonferroni(pvalues) -> np.ndarray:
    """Holm (1979) step-down FWER-adjusted p-values preserving original index order."""
    p_arr = np.asarray(pvalues, float)
    m_hyp = len(p_arr)
    order = np.argsort(p_arr)
    sorted_p = p_arr[order]
    scaled = (m_hyp - np.arange(m_hyp)) * sorted_p
    monotone = np.minimum(1.0, np.maximum.accumulate(scaled))
    out = np.empty(m_hyp, float)
    out[order] = monotone
    return out


def compute_profiles(suite_regrets: dict, dims_map: dict, methods: list[str], tau: float, kappa_grid, alpha_grid):
    """Compute More-Wild data profiles and Dolan-More performance profiles at regret tolerance tau."""
    hit_times = {m: [] for m in methods}
    inst_dims = []
    for fn_name, m_dict in suite_regrets.items():
        n_runs = len(m_dict[methods[0]])
        for s_idx in range(n_runs):
            inst_dims.append(dims_map[fn_name])
            for m in methods:
                curve = m_dict[m][s_idx]
                hits = np.where(curve <= tau)[0]
                hit_times[m].append(float(hits[0] + 1) if len(hits) > 0 else math.inf)

    inst_dims_arr = np.array(inst_dims, float)
    T_mat = np.column_stack([hit_times[m] for m in methods])
    t_min = np.min(T_mat, axis=1)

    data_prof, perf_prof, solved_frac = {}, {}, {}
    for j_m, m in enumerate(methods):
        t_col = T_mat[:, j_m]
        simp_cost = t_col / (inst_dims_arr + 1.0)
        data_prof[m] = np.array([np.mean(simp_cost <= kap) for kap in kappa_grid], float)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratios = np.where(np.isfinite(t_col), t_col / t_min, math.inf)
        perf_prof[m] = np.array([np.mean(ratios <= alp) for alp in alpha_grid], float)
        solved_frac[m] = float(np.mean(np.isfinite(t_col)))
    return data_prof, perf_prof, solved_frac


# Quantitative verification against scipy.stats.wilcoxon and hand-checked Holm-Bonferroni vector
sample_a = np.array([0.002, 0.009, 0.004, 0.031, 0.006, 0.012, 0.005, 0.018])
sample_b = np.array([0.045, 0.022, 0.003, 0.110, 0.050, 0.070, 0.019, 0.095])
w_mine = wilcoxon_signed_rank_exact(sample_a, sample_b, alternative="less")
w_scipy = stats.wilcoxon(sample_a, sample_b, alternative="less", method="exact")

raw_p_demo = [0.004, 0.019, 0.012, 0.220]
adj_p_demo = holm_bonferroni(raw_p_demo)
# Sorted raw: [0.004 (x4=0.016), 0.012 (x3=0.036), 0.019 (x2=0.038), 0.220 (x1=0.220)]
expected_holm = np.array([0.016, 0.038, 0.036, 0.220])

print(f"Exact Wilcoxon W+ = {w_mine['w_plus']:.1f}, one-sided p = {w_mine['pvalue']:.6f} (SciPy = {w_scipy.pvalue:.6f})")
print("Holm-Bonferroni adjusted p-values:", adj_p_demo.round(4).tolist())

assert abs(w_mine["w_plus"] - float(w_scipy.statistic)) < 1e-12
assert abs(w_mine["pvalue"] - float(w_scipy.pvalue)) < 1e-12
assert np.allclose(adj_p_demo, expected_holm, atol=1e-12)

# %% [markdown]
# ### Numerical Watch-Outs
#
# 1. **Counting initial design points inside total budget $B$:** Giving GP-BO `n_init = 10` plus `n_iter = 40` (`50` evaluations) while granting `Random Search` or `CMA-ES` only `40` evaluations leaks $25\text{ \%}$ extra information into the surrogate. Always enforce $n_{\text{init}} + n_{\text{iter}} \equiv B$.
# 2. **Restarting local baselines when they converge early:** Simplex methods such as `Nelder-Mead` can collapse onto a local minimum in $18$ evaluations out of a 36-evaluation budget; restarting from fresh random points until $B$ evaluations are spent gives local search a fair multi-basin opportunity.
# 3. **Sample-size floor for non-parametric rank tests:** With $S = 4$ seeds, the smallest possible two-sided exact Wilcoxon signed-rank $p$ value is $2 / 2^4 = 0.125 > 0.05$, making statistical significance mathematically impossible even when method $A$ wins every seed. At least $S \ge 6$ paired seeds (giving $1/2^6 = 0.0156$ one-sided and $0.0312$ two-sided) — and $S \ge 8$ when adjusting across $m \ge 3$ problems — are required for adequate power.
# 4. **Reading data-profile tails honestly:** Low-dimensional test functions (`d = 2`) occupy a substantial fraction of the domain volume within $30$ to $40$ uniform samples, so `Random Search` achieves a **non-zero** solved fraction at loose tolerances such as $\tau = 10^{-1}$; its weakness emerges sharply at tighter engineering tolerances such as $\tau = 10^{-2}$ and higher dimensions.

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# We execute a pre-registered benchmark across three test functions of differing geometry and dimensionality — `branin` in $d = 2$ (three global valleys), `six_hump_camel` in $d = 2$ (six local minima, two global), and `hartmann3` in $d = 3$ (four multimodal Gaussian wells) — over $S = 8$ seeds (`24` problem-seed instances) at a strictly matched budget of $B = 36$ evaluations:
#
# - `BO-EI` and `BO-LCB` with $\beta = 2.0$ share the exact same $n_{\text{init}} = 2 d_p + 1$ Latin-hypercube design on each `(problem, seed)` pair (`5` initial + `31` sequential in 2-D; `7` initial + `29` sequential in 3-D).
# - `CMA-ES` runs with fair unit-cube step size $\sigma_0 = 0.30$.
# - `Nelder-Mead` restarts automatically from fresh random starts whenever a simplex converges prior to $B = 36$ evaluations.
# - `Random Search` evaluates $B = 36$ uniform samples per seed.

# %%
def restarted_nelder_mead(f_obj, bounds, budget: int, rng) -> np.ndarray:
    """Run Nelder-Mead with random restarts so all budget evaluations are utilised fairly."""
    y_hist = []
    while len(y_hist) < budget:
        rem = budget - len(y_hist)
        r_nm = baselines.nelder_mead(f_obj, bounds, rng=rng, max_evals=rem)
        y_hist.extend(r_nm["y"].tolist())
        if len(r_nm["y"]) == 0:
            break
    return np.asarray(y_hist[:budget], float)


bench_funcs = ["branin", "six_hump_camel", "hartmann3"]
n_seeds_b = 8
budget_b = 36
method_names = ["BO-EI", "BO-LCB", "CMA-ES", "Nelder-Mead", "Random"]

suite_regrets = {fn: {mn: [] for mn in method_names} for fn in bench_funcs}
dims_lookup = {fn: len(bm.CATALOG[fn]["bounds"]) for fn in bench_funcs}

for fn in bench_funcs:
    bb = bm.CATALOG[fn]
    d_p = len(bb["bounds"])
    n0_p = 2 * d_p + 1
    for s in range(n_seeds_b):
        U0_shared = bo.initial_design(n0_p, d_p, R(1000 + 10 * s + d_p))
        X0_shared = bm.from_unit(U0_shared, bb["bounds"])
        y0_shared = np.array([bb["f"](x) for x in X0_shared], float)

        y_ei = bo.optimize(
            bb["f"], bb["bounds"], X0=X0_shared, y0=y0_shared, n_iter=budget_b - n0_p, rng=R(s), refit_every=3
        )["y"]
        y_lcb = bo.optimize(
            bb["f"],
            bb["bounds"],
            X0=X0_shared,
            y0=y0_shared,
            n_iter=budget_b - n0_p,
            rng=R(s),
            kind="lcb",
            beta=2.0,
            refit_every=3,
        )["y"]
        y_cma = baselines.cma_es(bb["f"], bb["bounds"], budget_b, R(s), sigma0=0.30)["y"]
        y_nm = restarted_nelder_mead(bb["f"], bb["bounds"], budget_b, R(s))
        y_rnd = baselines.random_search(bb["f"], bb["bounds"], budget_b, R(s))["y"]

        for mn, y_raw in (
            ("BO-EI", y_ei),
            ("BO-LCB", y_lcb),
            ("CMA-ES", y_cma),
            ("Nelder-Mead", y_nm),
            ("Random", y_rnd),
        ):
            assert len(y_raw) == budget_b
            suite_regrets[fn][mn].append(bo.simple_regret(y_raw, bb["fmin"]))

# Summary table of final simple regrets (median, quartiles, worst)
final_rows = []
for fn in bench_funcs:
    for mn in method_names:
        finals = np.array([c[-1] for c in suite_regrets[fn][mn]])
        final_rows.append(
            (fn, mn, float(np.median(finals)), float(np.quantile(finals, 0.25)), float(np.quantile(finals, 0.75)), float(np.max(finals)))
        )
table(final_rows, ["problem", "method", "median regret", "q25", "q75", "worst"], "%.4f")

# Paired Wilcoxon signed-rank tests (BO-EI < competitor) across the 3 problems with Holm-Bonferroni adjustment
stat_rows = []
for comp in ("CMA-ES", "Nelder-Mead", "Random", "BO-LCB"):
    raw_ps = []
    w_stats = []
    for fn in bench_funcs:
        fin_ei = np.array([c[-1] for c in suite_regrets[fn]["BO-EI"]])
        fin_cp = np.array([c[-1] for c in suite_regrets[fn][comp]])
        wt = wilcoxon_signed_rank_exact(fin_ei, fin_cp, alternative="less")
        raw_ps.append(wt["pvalue"])
        w_stats.append(wt["w_plus"])
    adj_ps = holm_bonferroni(raw_ps)
    for fn, wp, rp, ap in zip(bench_funcs, w_stats, raw_ps, adj_ps):
        stat_rows.append((f"BO-EI vs {comp}", fn, wp, rp, ap))

print("\nPaired Wilcoxon signed-rank tests (H1: BO-EI regret < competitor) with 3-problem Holm-Bonferroni FWER control:")
table(stat_rows, ["comparison", "problem", "W+", "raw p-value", "Holm-adjusted p"], "%.4f")

# Data profiles and performance profiles at tau = 1e-1 and tau = 1e-2 across all 24 instances
kappa_grid = np.linspace(0.5, 12.0, 120)
alpha_grid = np.linspace(1.0, 8.0, 120)
dp_1e1, pp_1e1, solved_1e1 = compute_profiles(suite_regrets, dims_lookup, method_names, 1e-1, kappa_grid, alpha_grid)
dp_1e2, pp_1e2, solved_1e2 = compute_profiles(suite_regrets, dims_lookup, method_names, 1e-2, kappa_grid, alpha_grid)

prof_rows = [(mn, solved_1e1[mn], solved_1e2[mn], float(pp_1e2[mn][0])) for mn in method_names]
print("\nSolved fractions across all 24 (problem, seed) instances at budget B = 36:")
table(prof_rows, ["method", "solved @ tau=1e-1", "solved @ tau=1e-2", "fastest tie @ tau=1e-2"], "%.3f")

assert solved_1e2["BO-EI"] > solved_1e2["CMA-ES"]
assert solved_1e2["BO-EI"] > solved_1e2["Random"]

fig, axes = figure(1, 2, width=7.2, height=3.1)
cols_5 = palette(5)
styles_5 = ("-", "--", "-.", ":", "-")
ev_axis = np.arange(1, budget_b + 1)
for panel_idx, (fn, ax) in enumerate(zip(("branin", "hartmann3"), axes)):
    for (mn, col), ls in zip(zip(method_names, cols_5), styles_5):
        mat = np.array(suite_regrets[fn][mn])
        med = np.median(mat, axis=0)
        q25 = np.quantile(mat, 0.25, axis=0)
        q75 = np.quantile(mat, 0.75, axis=0)
        ax.semilogy(ev_axis, np.maximum(med, 1e-6), color=col, ls=ls, lw=1.7, label=mn)
        if mn in ("BO-EI", "CMA-ES", "Random"):
            ax.fill_between(ev_axis, np.maximum(q25, 1e-6), np.maximum(q75, 1e-6), color=col, alpha=0.12)
    ax.set_xlabel("Cumulative evaluations $t$ [-]")
    ax.set_ylabel(f"Simple regret on {fn} [-]")
    ax.legend(loc="lower left", fontsize=7.2)
    panel_label(ax, "(a)" if panel_idx == 0 else "(b)", x=0.88, y=0.95)

show_figure(fig, "ch18_regret_trajectories")

fig, axes = figure(1, 2, width=7.2, height=3.1)
for (mn, col), ls in zip(zip(method_names, cols_5), styles_5):
    axes[0].step(kappa_grid, dp_1e2[mn], where="post", color=col, ls=ls, lw=1.7, label=mn)
    axes[1].step(alpha_grid, pp_1e2[mn], where="post", color=col, ls=ls, lw=1.7, label=mn)

axes[0].set_xlim(0.5, 12.0)
axes[0].set_ylim(-0.03, 1.05)
axes[0].set_xlabel("Simplex budget $\\kappa = t / (d_p + 1)$ [-]")
axes[0].set_ylabel("Solved fraction $d_a(\\kappa; 10^{-2})$ [-]")
axes[0].legend(loc="lower right", fontsize=7.2)
panel_label(axes[0], "(a)", x=0.04, y=0.95)

axes[1].set_xlim(1.0, 8.0)
axes[1].set_ylim(-0.03, 1.05)
axes[1].set_xlabel("Performance ratio $\\alpha = t_{a,i} / t_i^{\\min}$ [-]")
axes[1].set_ylabel("Performance profile $\\rho_a(\\alpha; 10^{-2})$ [-]")
axes[1].legend(loc="lower right", fontsize=7.2)
panel_label(axes[1], "(b)", x=0.04, y=0.95)

show_figure(fig, "ch18_data_and_performance_profiles")

# %% [markdown]
# ### How to Read Figures 1 and 2
#
# - **Figure 1 (`ch18_regret_trajectories`):** Panels **(a)** and **(b)** show eight-seed median simple-regret curves (with interquartile bands for `BO-EI`, `CMA-ES`, and `Random Search`) across 36 evaluations on 2-D `branin` and 3-D `hartmann3`. At $t = 36$, `BO-EI` reaches median simple regret `0.0002` on `branin` (`0.0531` on `six_hump_camel`) and `0.0001` on `hartmann3`, three to four orders of magnitude below `CMA-ES` (`1.3467` and `0.3200`) and `Random Search` (`1.3074` and `0.1993`). Restarted `Nelder-Mead` achieves low medians on 2-D `branin` (`0.0019`) and `six_hump_camel` (`0.0003`), yet its worst-seed regrets (`1.5453` on `branin`, `3.2288` on `hartmann3`) expose local-basin trapping. Under paired Wilcoxon signed-rank tests with 3-problem Holm-Bonferroni FWER control, `BO-EI` beats `Random Search` (`Holm-adjusted p = 0.0117, 0.0391, 0.0117`) and `CMA-ES` (`Holm-adjusted p = 0.0117, 0.0195, 0.0117`) on all three problems, and beats `Nelder-Mead` on `branin` (`W+ = 3.0`, raw `p = 0.0195`, Holm-adjusted `p = 0.0391`) and `hartmann3` (`W+ = 0.0`, raw `p = 0.0039`, Holm-adjusted `p = 0.0117`).
# - **Figure 2 (`ch18_data_and_performance_profiles`):** Across all 24 `(problem, seed)` instances at $B = 36$, the printed profile summary underscores why tolerances must be stated explicitly. At the coarse gate $\tau = 10^{-1}$, `BO-EI` solves `1.000` (`24/24` instances), `BO-LCB` solves `0.792`, `Nelder-Mead` solves `0.750`, `Random Search` achieves a non-zero solved fraction of `0.167` (`4/24` instances, hitting wide 2-D sublevel sets by uniform coverage), and `CMA-ES` solves `0.083` (`2/24` instances). Tightening the gate to $\tau = 10^{-2}$ — plotted in panels **(a)** and **(b)** — separates model-guided search decisively: `BO-EI` solves `0.708` (`17/24` instances, with $\rho_a(1) = 0.375$ intercept), `BO-LCB` solves `0.667` (`16/24` instances, with $\rho_a(1) = 0.208$ intercept), `Nelder-Mead` solves `0.542` (with $\rho_a(1) = 0.333$ intercept), and both `CMA-ES` and `Random Search` drop to `0.042` (`1/24` instances).

# %% [markdown]
# ## 5. Summary and Self-Check Questions
#
# **Key takeaways**
#
# 1. Fair black-box benchmark protocols fix the function suite, total evaluation budget $B = n_{\text{init}} + n_{\text{iter}}$, seed count $S$, baseline tuning (restarted `Nelder-Mead`, well-scaled `CMA-ES`), and statistical test *before* inspecting results.
# 2. Medians paired with interquartile bands $[q_{25}, q_{75}]$ and worst-seed outcomes expose basin-trapping risk that arithmetic means obscure.
# 3. Moré-Wild data profiles $d_a(\kappa; \tau)$ and Dolan-Moré performance profiles $\rho_a(\alpha; \tau)$ aggregate convergence speed and reliability across heterogeneous dimensions and objective scales without arbitrary weighting.
# 4. Paired Wilcoxon signed-rank tests combined with Holm-Bonferroni step-down adjustment protect multi-problem comparisons against inflated family-wise false-positive rates.
#
# **Self-check questions**
#
# - **Q1.** On a 2-D benchmark with $B = 36$ evaluations, why does `Random Search` solve a non-zero fraction of problem-seed instances at $\tau = 10^{-1}$ yet drop sharply at $\tau = 10^{-2}$?
#   - *Answer:* The sublevel set $\{x : f(x) - f^{\ast} \le 10^{-1}\}$ around smooth 2-D minima occupies roughly $1\text{ \%}$ to $3\text{ \%}$ of the box area, so 36 uniform draws hit it on several seeds by pure volume coverage $1 - (1 - p)^{36}$; shrinking $\tau$ to $10^{-2}$ contracts sublevel area roughly tenfold in 2-D (and far faster for $d \ge 3$ dimensions), where undirected sampling stalls.
# - **Q2.** What does the vertical intercept $\rho_a(1; \tau)$ versus the right-hand asymptote $\rho_a(\alpha_{\max}; \tau)$ measure on a Dolan-Moré performance profile?
#   - *Answer:* $\rho_a(1; \tau)$ measures pure winning speed (the fraction of instances on which solver $a$ reaches tolerance $\tau$ in the fewest evaluations), whereas the right-hand asymptote measures overall robustness (the total fraction of instances solved within total budget $B$ evaluations).
# - **Q3.** Why is Holm-Bonferroni preferred over classical Bonferroni $\tilde{p}_k = \min(1, m p_k)$ when comparing optimisers across $m$ test functions?
#   - *Answer:* Both guarantee $\text{FWER} \le \alpha$ without independence assumptions, but once the most significant hypothesis $p_{(1)} \le \alpha / m$ is rejected, Holm tests $p_{(2)}$ against $\alpha / (m - 1)$, $p_{(3)}$ against $\alpha / (m - 2)$, and so on, strictly increasing statistical power.

# %% [markdown]
# ## 6. Exercises
#
# Complete worked solutions with quantitative verification assertions and publication figures are available in [Worked Solutions](../solutions/18_solutions.ipynb).
#
# 1. **Paired shared-design versus unpaired experimental protocols:** Compare `BO-EI` against a strongly exploratory `BO-LCB` with $\beta = 4.5$ on 2-D `branin` at budget $B = 26$ (6 initial + 20 sequential evaluations) across $S = 8$ seeds under two designs: (a) a **paired** protocol where both acquisitions start from the exact same 6-point Latin hypercube on each seed $s$, tested with the paired Wilcoxon signed-rank test, and (b) an **unpaired** protocol where `BO-LCB` draws an independent initial Latin hypercube on distinct seeds, tested with the unpaired Mann-Whitney $U$ test. Report the median final regrets, test statistics, and $p$ values of both protocols accurately.
# 2. **Budget-horizon crossover and surrogate family comparison for $B = 25$ versus $B = 55$:** Benchmark `BO-EI`, `Forest-BO` (`forest.forest_bo` with `n_trees=10`), `CMA-ES` with $\sigma_0 = 0.30$, and `Random Search` on `branin` and `hartmann3` across $S = 3$ seeds at two budgets: $B = 25$ and $B = 55$ evaluations. Quantify which optimiser improves by the largest multiplicative factor from $B = 25$ to $B = 55$ and explain why ranking claims are always budget-conditional.
# 3. **Initial-design allocation and Moré-Wild data profiles (`sol18_data_profiles`):** Write a reusable benchmark harness evaluating `BO-EI` with three initial-design allocations (`n_init` in $\{3, 8, 15\}$ out of total budget $B = 30$ evaluations), `Forest-BO` (`n_init = 8`), and `Random Search` across `branin` and `hartmann3` over $S = 3$ seeds (`6` problem-seed instances). Compute and plot the Moré-Wild data profiles $d_a(\kappa; \tau)$ at both $\tau = 10^{-1}$ and $\tau = 10^{-2}$ in a two-panel publication figure `sol18_data_profiles`.
