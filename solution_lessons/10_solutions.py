# %% [markdown]
# # Solutions · 10 — Batch and Parallel Evaluations
#
# **Companion Chapter:** [Chapter 10](../notebooks/10_batch_and_parallel_evaluations.ipynb)  
# **Scope:** Quantitative solutions for Exercises 1–3 with self-verifying assertions and publication visuals.
#
# ---
#
# ## Exercise 1: Price of Parallelism on 3-D Hartmann
#
# ### Mathematical Strategy
# At a fixed evaluation budget $N = n_{\text{init}} + R_q q = 24$ (with $n_{\text{init}} = 8$ and $R_q = 16 / q$ rounds), increasing the synchronous batch size $q \in \{2, 4, 8\}$ reduces the number of sequential posterior feedback updates from $R_2 = 8$ down to $R_8 = 2$. Each point inside round $r$ must be chosen using only the $8 + (r - 1)q$ observations completed prior to round $r$. We measure the resulting information price of parallelism across 3 independent random seeds (`R(100)` through `R(102)`) using `refit_every=4`.

# %%
from engbayesopt import acquisition as acq, bayesopt as bo, benchmarks as bm, gp, kernels as kn

h3 = bm.CATALOG["hartmann3"]
ex1_rows = []
ex1_medians = {}

for q_val in (2, 4, 8):
    n_rounds = 16 // q_val
    curves = []
    for k_seed in range(3):
        res = bo.optimize(
            h3["f"], h3["bounds"],
            n_init=8, n_iter=n_rounds, rng=R(100 + k_seed), batch=q_val, refit_every=4,
        )
        curves.append(bo.simple_regret(res["y"], h3["fmin"]))
    arr_c = np.array(curves)
    finals = arr_c[:, -1]
    iqr_val = float(np.percentile(finals, 75) - np.percentile(finals, 25))
    ex1_medians[q_val] = np.median(arr_c, axis=0)
    ex1_rows.append((q_val, n_rounds, 24, float(np.median(finals)), iqr_val))

table(ex1_rows, ["batch q", "rounds", "total evals", "median regret", "IQR regret"], fmt="%.4f")

# Quantitative assertions: 8-round q=2 feedback outperforms 2-round q=8 batching
assert ex1_rows[0][3] <= ex1_rows[1][3] <= ex1_rows[2][3]
assert ex1_rows[0][3] < 0.05

# %% [markdown]
# ### Interpretation of Exercise 1
# Across the 3 seeds at fixed 24 evaluations, two-worker batching (with $q = 2$ and 8 feedback rounds) reaches a markedly smaller median simple regret than four-worker (with $q = 4$ and 4 rounds) and eight-worker (with $q = 8$ and only 2 feedback rounds) synchronous batching, confirming the monotonic information cost of delaying GP conditioning updates.
#
# ---
#
# ## Exercise 2: Constant Liar Variants (`min`, `mean`, `max`) Across 8 Seeds
#
# ### Mathematical Strategy
# Within a single batch round of size $q = 4$, sequential fantasization appends $(\mathbf{u}^{(j)}, \hat{y}^{(j)})$ for $j = 1, \dots, q - 1$ while holding the round's fitted kernel hyperparameters fixed (`optimize=False`) so artificial lies do not distort the empirical variance or lengthscales:
# - **Optimistic lie (`min`):** $\hat{y}^{(j)} = \min_{i} y_i$ depresses the local posterior mean to the best observed value, encouraging subsequent batch members to exploit the immediate basin around $\mathbf{u}^{(j)}$.
# - **Kriging Believer (`mean`):** $\hat{y}^{(j)} = \mu(\mathbf{u}^{(j)})$ preserves the posterior mean identically while collapsing $\sigma(\mathbf{u}^{(j)}) \to \sqrt{\sigma_{\varepsilon}^2}$, providing neutral uncertainty-driven diversification.
# - **Pessimistic lie (`max`):** $\hat{y}^{(j)} = \max_{i} y_i$ inserts an unfavorable high-objective spike at $\mathbf{u}^{(j)}$, repelling subsequent batch proposals far across the domain.

# %%
b2 = bm.CATALOG["branin"]


def run_constant_liar(seed: int, lie: str, n_init: int = 8, n_rounds: int = 4, q: int = 4):
    """Run 4 batch-of-4 rounds on 2-D Branin under Constant Liar ('min', 'mean', 'max')."""
    rng = R(seed)
    U_obs = bo.initial_design(n_init, 2, rng)
    y_obs = np.array([b2["f"](bm.from_unit(u, b2["bounds"])) for u in U_obs])
    min_dists = []

    for _ in range(n_rounds):
        m_base, _, _ = bo.fit_model(U_obs, y_obs, rng=rng, n_starts=1)
        Uf, yf, batch_u = U_obs.copy(), y_obs.copy(), []
        for _j in range(q):
            ys_f, muf, sdf = gp.standardize_y(yf)
            mf = gp.GP(m_base.kernel.copy(), noise=m_base.noise, mean="constant", fit_noise=False).fit(
                Uf, ys_f, optimize=False
            )
            bs = float((yf.min() - muf) / sdf)
            cand_f = rng.random((2500, 2))
            pf_cand = mf.predict(cand_f)
            ei_cand = acq.expected_improvement(pf_cand["mean"], pf_cand["std"], bs)
            u_next = cand_f[int(np.argmax(ei_cand))]
            batch_u.append(u_next)
            if lie == "min":
                y_lie = float(yf.min())
            elif lie == "max":
                y_lie = float(yf.max())
            else:
                y_lie = float(muf + sdf * mf.predict(u_next[None, :])["mean"][0])
            Uf = np.vstack([Uf, u_next])
            yf = np.r_[yf, y_lie]

        B_round = np.array(batch_u)
        min_dists.append(
            min(float(np.linalg.norm(B_round[a] - B_round[c])) for a in range(q) for c in range(a + 1, q))
        )
        y_new = np.array([b2["f"](bm.from_unit(u, b2["bounds"])) for u in B_round])
        U_obs = np.vstack([U_obs, B_round])
        y_obs = np.r_[y_obs, y_new]

    return float(y_obs.min() - b2["fmin"]), float(np.mean(min_dists))


ex2_stats = {}
ex2_rows = []
for lie_mode in ("min", "mean", "max"):
    out_arr = np.array([run_constant_liar(200 + s, lie_mode) for s in range(8)])
    med_reg = float(np.median(out_arr[:, 0]))
    iqr_reg = float(np.percentile(out_arr[:, 0], 75) - np.percentile(out_arr[:, 0], 25))
    mean_spread = float(np.mean(out_arr[:, 1]))
    ex2_stats[lie_mode] = {"regrets": out_arr[:, 0], "med": med_reg, "iqr": iqr_reg, "spread": mean_spread}
    ex2_rows.append((lie_mode, med_reg, iqr_reg, mean_spread))

table(ex2_rows, ["lie strategy", "median regret (8 seeds)", "IQR regret", "mean min pairwise dist"], fmt="%.4f")

# Verify monotone median regret ordering (min < mean < max) and strong pessimistic dispersion of max
assert ex2_stats["min"]["med"] < ex2_stats["mean"]["med"] < ex2_stats["max"]["med"]
assert ex2_stats["max"]["spread"] > 1.8 * max(ex2_stats["min"]["spread"], ex2_stats["mean"]["spread"])
assert ex2_stats["max"]["med"] > 3.0 * ex2_stats["mean"]["med"]

# %% [markdown]
# ### Interpretation of Exercise 2
# Across the 8 seeds (`R(200)`–`R(207)`), median final simple regret increases monotonically across the three lies: optimistic `min` achieves the lowest median regret $(0.0788)$, followed by Kriging Believer `mean` $(0.1232)$, while pessimistic `max` incurs substantially higher median regret $(0.6003)$. Both `min` and `mean` maintain comparable within-batch minimum pairwise separation (measuring $0.1082$ and $0.1014$ on the unit square), whereas pessimistic `max` erects tall artificial spikes at every pending point that more than double the mean minimum pairwise distance $(0.2344)$, over-exploring unfavorable regions of the domain at the expense of local basin refinement.
#
# ---
#
# ## Exercise 3: Joint Cholesky Monte Carlo $q\text{-EI}$ and Correlation Monotonicity
#
# ### Mathematical Strategy
# For a two-point batch $\mathbf{X}_{1:2} = [x^{(1)}, x^{(2)}]^{\top}$ on 1-D Forrester, let $\mathbf{f} \sim \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$ be the 2-D joint GP posterior. When $x^{(2)} = x^{(1)}$, $\operatorname{Corr}(f(x^{(1)}), f(x^{(2)})) = 1$ and $\min(f_1, f_2) = f_1$ almost surely, so $\operatorname{q-EI}(\{x^{(1)}, x^{(1)}\}) = \operatorname{EI}(x^{(1)})$. As $\lvert x^{(2)} - x^{(1)} \rvert$ exceeds the GP lengthscale $\ell$, posterior correlation decays toward zero and $\operatorname{q-EI}(\{x^{(1)}, x^{(2)}\})$ rises smoothly toward (while remaining bounded above by) $\operatorname{EI}(x^{(1)}) + \operatorname{EI}(x^{(2)})$.

# %%
X_1d = np.array([[0.08], [0.24], [0.45], [0.62], [0.92]])
y_1d = np.array([bm.forrester(x) for x in X_1d])
m_1d = gp.GP(kn.Matern(0.18, 10.0, 2.5), noise=1e-8, fit_noise=False).fit(X_1d, y_1d, optimize=False)
best_1d = float(y_1d.min())


def q_ei_2pt_scratch(model, x1_val: float, x2_val: float, best_val: float, rng, n_mc: int = 40000) -> float:
    """Two-point joint posterior Monte Carlo q-EI via explicit 2x2 Cholesky factorization."""
    Xb = np.array([[x1_val], [x2_val]], float)
    pred = model.predict(Xb, full_cov=True)
    L2 = np.linalg.cholesky(pred["cov"] + 1e-10 * np.eye(2))
    draws = pred["mean"] + (L2 @ rng.standard_normal((2, n_mc))).T
    return float(np.mean(np.maximum(best_val - np.min(draws, axis=1), 0.0)))


grid_1d = np.linspace(0.0, 1.0, 121)
p_grid = m_1d.predict(grid_1d[:, None])
ei_grid = acq.expected_improvement(p_grid["mean"], p_grid["std"], best_1d)
x_anchor = float(grid_1d[int(np.argmax(ei_grid))])
ei_anchor = float(ei_grid.max())

qei_sweep = np.array([q_ei_2pt_scratch(m_1d, x_anchor, float(xv), best_1d, R(300), n_mc=25000) for xv in grid_1d])
ei_sum = ei_anchor + ei_grid

# Verify exact coincidence limit q-EI({x1, x1}) == EI(x1) and subadditive upper bound
qei_at_anchor = q_ei_2pt_scratch(m_1d, x_anchor, x_anchor, best_1d, R(301), n_mc=60000)
qei_lib_check = acq.q_ei_mc(m_1d, np.array([[x_anchor], [0.80]]), best_1d, R(302), n_mc=40000)
qei_scr_check = q_ei_2pt_scratch(m_1d, x_anchor, 0.80, best_1d, R(302), n_mc=40000)

assert abs(qei_at_anchor - ei_anchor) < 1.5e-2
assert abs(qei_scr_check - qei_lib_check) < 1e-3
assert np.all(qei_sweep >= ei_anchor - 2e-2)
assert np.all(qei_sweep <= ei_sum + 2e-2)

fig, axes = figure(1, 2, width=7.0, height=2.9)
cols3 = palette(3)
for col, (q_val, curve) in zip(cols3, ex1_medians.items()):
    axes[0].semilogy(np.arange(1, 25), np.maximum(curve, 1e-5), lw=1.7, color=col, label=f"q = {q_val}")
axes[0].axvline(8.5, color="#666666", ls="--", lw=0.9)
axes[0].set_xlabel("Cumulative evaluations on Hartmann-3")
axes[0].set_ylabel(r"Median simple regret $y_{\min} - f^{\ast}$")
axes[0].set_title("Ex. 1: Parallelism Price (N = 24)")
axes[0].legend(loc="upper right", fontsize=8)
panel_label(axes[0], "(a)", x=0.04, y=0.14)

axes[1].plot(grid_1d, ei_sum, "--", color=COLORS["cerulean"], lw=1.4, label=r"Additive bound $\mathrm{EI}(x_1) + \mathrm{EI}(x_2)$")
axes[1].plot(grid_1d, qei_sweep, "-", color=COLORS["crimson"], lw=1.8, label=r"Joint $\mathrm{q\text{-}EI}(\{x_1, x_2\})$")
axes[1].axhline(ei_anchor, color=COLORS["indigo"], ls=":", lw=1.3, label=r"Single-point $\mathrm{EI}(x_1)$")
axes[1].axvline(x_anchor, color="#666666", ls="--", lw=0.9)
axes[1].set_xlabel(r"Second batch coordinate $x_2$")
axes[1].set_ylabel("Expected Improvement (Forrester units)")
axes[1].set_title(rf"Ex. 3: Two-Point q-EI Sweep ($x_1 = {x_anchor:.2f}$)")
axes[1].legend(loc="upper left", fontsize=7.6)
panel_label(axes[1], "(b)", x=0.96, y=0.95, ha="right")

show_figure(fig, "sol10_batch_diagnostics")
print(
    f"Anchor x1={x_anchor:.3f}: single EI={ei_anchor:.4f}, "
    f"coincident q-EI={{x1,x1}}={qei_at_anchor:.4f}, peak 2-point q-EI={qei_sweep.max():.4f}"
)

# %% [markdown]
# ### Interpretation of Exercise 3
# Panel **(a)** summarizes the 24-evaluation Hartmann-3 trajectories from Exercise 1, while Panel **(b)** directly visualizes submodular information redundancy in $q\text{-EI}$: when $x_2$ passes through the anchor $x_1$ (vertical dashed line), the joint $\operatorname{q-EI}(\{x_1, x_2\})$ curve dips cleanly onto the single-point horizontal dotted baseline $\operatorname{EI}(x_1)$ despite the additive upper bound $\operatorname{EI}(x_1) + \operatorname{EI}(x_2)$ reaching $2\operatorname{EI}(x_1)$ there. Only when $x_2$ moves into a distinct uncorrelated region $(x_2 \approx 0.17)$ does $\operatorname{q-EI}$ approach the additive sum.
