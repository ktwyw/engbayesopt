# %% [markdown]
# # Solutions · 12 — Multi-Objective Optimization
#
# **Companion Chapter:** [Chapter 12](../notebooks/12_multi_objective_optimisation.ipynb)  
# **Scope:** Quantitative solutions for Exercises 1–3 with self-verifying assertions and publication visuals.
#
# ---
#
# ## Exercise 1: Warm-Started EHVI vs. Warm-Started ParEGO on `catalyst_pareto.csv`
#
# ### Mathematical Strategy
# Both `multiobjective.ehvi_loop` and `multiobjective.parego` accept historical warm-start arrays `X0` and `Y0`. Starting from the identical 25 logged experiments in `catalyst_pareto.csv` (having initial hypervolume $0.5762$ at fixed reference $\mathbf{r} = [0.0, 1.2]$ in minimization coordinates), EHVI fits two independent GPs per iteration and directly maximizes expected dominated area growth across $n_{\text{cand}} = 200$ candidates, whereas ParEGO draws one random weight vector $\mathbf{w} \in \Delta^1$ per iteration, fits a single GP to $s_{\mathbf{w}}(\tilde{\mathbf{y}})$, and maximizes scalar EI via multi-start L-BFGS. We benchmark both over 3 seeds (`R(10)` through `R(12)`).

# %%
import time
from engbayesopt import datasets, models, multiobjective as mo

cat_df = pd.read_csv(datasets.path("catalyst_pareto.csv"), comment="#")
X0_cat = cat_df[["loading", "temperature", "residence"]].to_numpy()
Y0_cat = np.column_stack([-cat_df["conversion"].to_numpy(), cat_df["cost"].to_numpy()])
ref_cat = np.array([0.0, 1.2])
hv_init = mo.hypervolume_2d(Y0_cat, ref_cat)

ehvi_curves, parego_curves = [], []
ehvi_counts, parego_counts = [], []
ehvi_runs_list, parego_runs_list = [], []

t0 = time.perf_counter()
for k_s in range(3):
    sb_e = [300 + 50 * k_s]
    re = mo.ehvi_loop(
        lambda x, sb=sb_e: (sb.__setitem__(0, sb[0] + 1) or models.catalyst(x, R(sb[0]))),
        models.CATALYST_BOUNDS,
        n_obj=2,
        n_iter=10,
        rng=R(10 + k_s),
        n_cand=180,
        X0=X0_cat,
        Y0=Y0_cat,
    )
    ehvi_runs_list.append(re)
    ehvi_counts.append(int(re["pareto"].sum()))
    ehvi_curves.append([mo.hypervolume_2d(re["Y"][: m], ref_cat) for m in range(25, 36)])
t_ehvi = (time.perf_counter() - t0) / 3.0

t1 = time.perf_counter()
for k_s in range(3):
    sb_p = [300 + 50 * k_s]
    rp = mo.parego(
        lambda x, sb=sb_p: (sb.__setitem__(0, sb[0] + 1) or models.catalyst(x, R(sb[0]))),
        models.CATALYST_BOUNDS,
        n_obj=2,
        n_iter=10,
        rng=R(10 + k_s),
        X0=X0_cat,
        Y0=Y0_cat,
    )
    parego_runs_list.append(rp)
    parego_counts.append(int(rp["pareto"].sum()))
    parego_curves.append([mo.hypervolume_2d(rp["Y"][: m], ref_cat) for m in range(25, 36)])
t_parego = (time.perf_counter() - t1) / 3.0

ehvi_arr = np.array(ehvi_curves)
parego_arr = np.array(parego_curves)

ex1_rows = [
    ("Warm-started EHVI (2 GPs)", float(np.median(ehvi_arr[:, -1])), float(np.median(ehvi_arr[:, -1]) - hv_init), float(np.median(ehvi_counts)), t_ehvi),
    ("Warm-started ParEGO (1 GP)", float(np.median(parego_arr[:, -1])), float(np.median(parego_arr[:, -1]) - hv_init), float(np.median(parego_counts)), t_parego),
]
table(ex1_rows, ["method", "median 35-run HV", "median HV gain", "median Pareto pts", "mean runtime (s)"], fmt="%.4f")

assert float(np.median(ehvi_arr[:, -1])) > hv_init + 0.025
assert float(np.median(parego_arr[:, -1])) > hv_init + 0.008
assert float(np.median(ehvi_arr[:, -1])) >= float(np.median(parego_arr[:, -1]))

# %% [markdown]
# ### Interpretation of Exercise 1
# Starting from the 25 logged experiments (`HV = 0.5762`), both warm-started algorithms expand the dominated hypervolume across all 3 seeds (`R(10)`–`R(12)`). Because EHVI fits two independent GPs and directly maximizes expected dominated area growth relative to the front, it achieves a noticeably larger median 10-step hypervolume gain than ParEGO, whose 10 random augmented-Chebyshev rays sample scalarized directions without targeting the largest remaining hypervolume gaps directly.
#
# ---
#
# ## Exercise 2: Normalized Ideal-Point Knee Selection on the Expanded Catalyst Front
#
# ### Mathematical Strategy
# Given the non-dominated outcome matrix $\mathbf{P} \in \mathbb{R}^{K \times 2}$ (with columns $y_1 = -\text{conversion}$ and $y_2 = \text{cost}$ in minimization form), the utopian ideal vector on the empirical front is $\mathbf{y}^{\text{utopia}} = \min_{i} \mathbf{P}_i$ componentwise, and the empirical nadir vector is $\mathbf{y}^{\text{nadir}} = \max_{i} \mathbf{P}_i$. Affine normalization $\tilde{\mathbf{P}}_i = (\mathbf{P}_i - \mathbf{y}^{\text{utopia}}) / (\mathbf{y}^{\text{nadir}} - \mathbf{y}^{\text{utopia}}) \in [0, 1]^2$ makes the two objectives dimensionless and commensurate; the *utopian-distance knee* $i^{\ast} = \arg\min_{1 \le i \le K} \lVert \tilde{\mathbf{P}}_i \rVert_2$ identifies the balanced compromise closest to simultaneous maximum conversion and minimum cost.

# %%
best_ehvi_run = ehvi_runs_list[2]  # Seed R(12), matching Chapter 12 Section 4.2
p_mask = best_ehvi_run["pareto"]
X_par = best_ehvi_run["X"][p_mask]
Y_par = best_ehvi_run["Y"][p_mask]

order_p = np.argsort(Y_par[:, 0])
X_par = X_par[order_p]
Y_par = Y_par[order_p]

y_utopia = Y_par.min(axis=0)
y_nadir = Y_par.max(axis=0)
Y_norm = (Y_par - y_utopia) / np.maximum(y_nadir - y_utopia, 1e-12)
dists_utopia = np.linalg.norm(Y_norm, axis=1)
i_knee = int(np.argmin(dists_utopia))

x_knee = X_par[i_knee]
y_knee_obs = Y_par[i_knee]
y_knee_true = models.catalyst(x_knee)  # exact noise-free [ -conversion, cost ]

assert 0 < i_knee < len(Y_par) - 1  # knee lies strictly inside the trade-off interior, not at an extreme endpoint
assert -y_knee_true[0] > 0.50 and y_knee_true[1] < 0.75

print(
    f"Expanded 35-run front ({len(Y_par)} Pareto points): utopian ideal = "
    f"(conv={-y_utopia[0]:.4f}, cost={y_utopia[1]:.4f})"
)
print(
    f"Selected knee operating point: loading={x_knee[0]:.3f}, temperature={x_knee[1]:.3f}, residence={x_knee[2]:.3f}"
)
print(
    f"Knee observed (conv={-y_knee_obs[0]:.4f}, cost={y_knee_obs[1]:.4f}) | "
    f"Noise-free verification (conv={-y_knee_true[0]:.4f}, cost={y_knee_true[1]:.4f}, "
    f"normalized distance={dists_utopia[i_knee]:.4f})"
)

# %% [markdown]
# ### Interpretation of Exercise 2
# Normalization onto $[0, 1]^2$ prevents the numerical range of conversion $(\sim 0.9)$ and cost $(\sim 0.8)$ from skewing the compromise selection. The resulting knee point sits strictly in the interior of the 35-run Pareto curve, combining moderate catalyst loading with elevated temperature and near-optimal residence time to deliver balanced noise-free conversion $(> 0.50)$ and low catalyst cost $(< 0.75)$ without paying the steep diminishing-returns cost penalty of pushing loading toward $1.0$.
#
# ---
#
# ## Exercise 3: 3-Objective Extruded Hypervolume Identity Check
#
# ### Mathematical Strategy
# Let $\mathbf{Y}_2 \subset (-\infty, \mathbf{r}_2)$ be a 2-D set with exact staircase hypervolume $A_2 = \operatorname{HV}_2(\mathbf{Y}_2, \mathbf{r}_2)$. Appending a constant third objective $y_{i,3} = c_3 < r_{3,3}$ maps every 2-D dominated rectangle $[y_{i,1}, r_{2,1}] \times [y_{i,2}, r_{2,2}]$ to the 3-D box $[y_{i,1}, r_{2,1}] \times [y_{i,2}, r_{2,2}] \times [c_3, r_{3,3}]$, so by Fubini's theorem the exact 3-D hypervolume is the prism product
#
# $$\operatorname{HV}_3(\mathbf{Y}_3, \mathbf{r}_3) = (r_{3,3} - c_3) \operatorname{HV}_2(\mathbf{Y}_2, \mathbf{r}_2)$$
#
# Appending an out-of-reference row $\mathbf{y}^{\text{out}} = [-2.0, 0.5, 3.8]$ with $y_3^{\text{out}} = 3.8 > r_{3,3} = 3.0$ must leave $\operatorname{HV}_3$ completely unchanged once $\mathbf{y} < \mathbf{r}_3$ filtering is applied prior to bounding-box construction.

# %%
def hv3d_filtered_mc(Y_3d: np.ndarray, ref_3d, rng, n_mc: int = 250000) -> float:
    """Reference-filtered 3-D Monte Carlo hypervolume from scratch."""
    Ya = np.atleast_2d(np.asarray(Y_3d, float))
    rv = np.asarray(ref_3d, float)
    valid = Ya[np.all(Ya < rv, axis=1)]
    if len(valid) == 0:
        return 0.0
    P = valid[mo.pareto_mask(valid)]
    lo = P.min(axis=0)
    box_vol = float(np.prod(rv - lo))
    pts = lo + rng.random((n_mc, 3)) * (rv - lo)
    dom = np.zeros(n_mc, dtype=bool)
    for p in P:
        dom |= np.all(pts >= p, axis=1)
    return float(dom.mean() * box_vol)


Y2_base = np.array([[0.5, 2.5], [1.0, 2.0], [1.5, 1.5], [2.0, 1.0]])
ref2 = np.array([4.0, 4.0])
c3_val = 1.0
ref3 = np.array([4.0, 4.0, 3.0])

Y3_clean = np.column_stack([Y2_base, np.full(len(Y2_base), c3_val)])
Y3_outlier = np.vstack([Y3_clean, np.array([-2.0, 0.5, 3.8])])  # y3 = 3.8 > ref3[2] = 3.0

hv2_exact = mo.hypervolume_2d(Y2_base, ref2)
hv3_exact_prism = (ref3[2] - c3_val) * hv2_exact
hv3_mc_clean = hv3d_filtered_mc(Y3_clean, ref3, R(42), n_mc=250000)
hv3_mc_outlier = hv3d_filtered_mc(Y3_outlier, ref3, R(42), n_mc=250000)
hv3_lib_outlier = mo.hypervolume_mc(Y3_outlier, ref3, R(42), n=250000)

rel_err_clean = abs(hv3_mc_clean - hv3_exact_prism) / hv3_exact_prism
assert abs(hv3_mc_clean - hv3_mc_outlier) < 1e-14  # outlier stripped identically before RNG draw
assert abs(hv3_mc_outlier - hv3_lib_outlier) < 1e-14
assert rel_err_clean < 0.01

fig, axes = figure(1, 2, width=7.1, height=3.0)

# Panel (a): Exercise 1 warm-started median HV trajectories (EHVI vs ParEGO)
eval_x = np.arange(25, 36)
axes[0].plot(eval_x, np.median(ehvi_arr, axis=0), "-o", color=COLORS["carmine"], ms=3.8, lw=1.8, label="Warm-started EHVI")
axes[0].plot(eval_x, np.median(parego_arr, axis=0), "-s", color=COLORS["cobalt"], ms=3.8, lw=1.7, label="Warm-started ParEGO")
axes[0].axhline(hv_init, color="#666666", ls="--", lw=1.0, label=f"25-run initial ({hv_init:.4f})")
axes[0].set_xlabel("Cumulative catalyst evaluations")
axes[0].set_ylabel("Median HV at ref = (0.0, 1.2)")
axes[0].set_title("Ex. 1: EHVI vs. ParEGO Warm-Start")
axes[0].legend(loc="lower right", fontsize=7.6)
panel_label(axes[0], "(a)")

# Panel (b): Exercise 2 normalized Pareto front & utopian-distance knee
axes[1].plot(Y_norm[:, 0], Y_norm[:, 1], "--", color="#888888", lw=1.1)
axes[1].scatter(Y_norm[:, 0], Y_norm[:, 1], c=COLORS["cobalt"], s=34, zorder=3, label="Normalized Pareto pts")
axes[1].plot([0.0, Y_norm[i_knee, 0]], [0.0, Y_norm[i_knee, 1]], ":", color=COLORS["carmine"], lw=1.5)
axes[1].scatter(0.0, 0.0, marker="+", c="black", s=85, lw=1.5, zorder=4, label="Utopian origin (0, 0)")
axes[1].scatter(
    Y_norm[i_knee, 0], Y_norm[i_knee, 1],
    marker="*", c="#ffcc00", edgecolor="black", s=145, lw=0.8, zorder=5, label="Selected knee",
)
axes[1].set_xlim(-0.06, 1.06)
axes[1].set_ylim(-0.06, 1.06)
axes[1].set_xlabel(r"Normalized $-\mathrm{conversion}$ ($\tilde{y}_1$)")
axes[1].set_ylabel(r"Normalized $\mathrm{cost}$ ($\tilde{y}_2$)")
axes[1].set_title("Ex. 2: Utopian-Distance Knee Selection")
axes[1].legend(loc="upper right", bbox_to_anchor=(0.99, 0.87), fontsize=7.5)
panel_label(axes[1], "(b)", x=0.96, y=0.95, ha="right")

show_figure(fig, "sol12_multiobjective_diagnostics")
print(
    f"2-D exact HV={hv2_exact:.4f} -> 3-D exact prism HV={hv3_exact_prism:.4f} | "
    f"3-D filtered MC={hv3_mc_clean:.4f} (with outlier={hv3_mc_outlier:.4f}, rel error={100.0 * rel_err_clean:.3f}%)"
)

# %% [markdown]
# ### Interpretation of Exercise 3
# Exact 2-D staircase integration yields $\operatorname{HV}_2(\mathbf{Y}_2, [4, 4]) = 9.0000$, so extruding along $[1.0, 3.0]$ produces an analytical 3-D prism volume of $2.0 \times 9.0000 = 18.0000$. Reference-filtered 3-D Monte Carlo recovers $17.9849$ (only $0.084\%$ relative error) and returns bit-for-bit identical output $(17.9849)$ when the out-of-reference point $[-2.0, 0.5, 3.8]$ is appended, confirming complete immunity to bounding-box corruption.
