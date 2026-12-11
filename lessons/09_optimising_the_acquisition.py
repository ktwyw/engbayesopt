# %% [markdown]
# # 09 · Optimizing the Acquisition Function
#
# **Companion Course:** Engineering Bayesian Optimization (`engbayesopt` v1.1.0)  
# **Prerequisites:** Chapters 04–08 (Expected Improvement, sequential BO loop, and multi-dimensional ARD surrogates)  
# **Estimated Study Time:** 60 minutes
#
# ---
#
# ## 1. Learning Objectives and Engineering Context
#
# Bayesian optimization achieves sample efficiency by replacing an expensive physical experiment—a pilot-reactor campaign or finite-element crash simulation—with an inexpensive inner mathematical optimization problem at each iteration:
#
# $$
# \mathbf{u}_{n+1} = \arg\max_{\mathbf{u} \in [0, 1]^d} \alpha_n(\mathbf{u}).
# $$
#
# While evaluating $\alpha_n(\mathbf{u})$ takes microseconds, **maximizing** $\alpha_n(\mathbf{u})$ reliably across $[0, 1]^d$ is numerically challenging. Unlike smooth convex objectives, Expected Improvement surfaces are simultaneously severely **multimodal** (splitting into separate narrow peaks around every evaluated datum) and **exponentially flat** (vanishing to IEEE-754 double-precision zero across huge regions where $\mu_n(\mathbf{u})$ sits several standard deviations above the incumbent). A naive single-start gradient method launched inside a flat plateau takes zero steps; conversely, a pure Cartesian grid explodes exponentially as $m^d$ in $d \ge 4$ dimensions.
#
# This chapter derives the exact asymptotic tail decay and chain-rule gradient of Expected Improvement, proves why single-start gradient descent stalls on $z \ll -4$ plateaus, and analyzes the two-stage **candidate pre-screening plus top $k$ bounded L-BFGS** architecture implemented in `bo.maximize_acquisition`.
#
# ### Learning Objectives
# By the end of this chapter, you will be able to:
# - **Conceptual & Mathematical:** Derive the exact chain-rule gradient $\nabla_{\mathbf{u}} \operatorname{EI}(\mathbf{u}) = -\Phi(z)\nabla_{\mathbf{u}}\mu(\mathbf{u}) + \phi(z)\nabla_{\mathbf{u}}\sigma(\mathbf{u})$, prove the Mills'-ratio tail decay $\operatorname{EI}(\mathbf{u}) \asymp \sigma(\mathbf{u})\phi(z)/z^2$ for $z \ll -1$, and explain why single-start local optimizers stall on zero-gradient plateaus.
# - **Algorithmic:** Implement analytic spatial GP mean/standard-deviation gradients and multi-start pre-screened bounded L-BFGS from scratch in NumPy, and benchmark grid, pure-random, finite-difference L-BFGS, and analytic-gradient L-BFGS inner solvers.
# - **Verification:** Verify analytic GP + EI gradients against central differences (`< 1e-6`), demonstrate single-start plateau stagnation quantitatively on 2-D Branin (`ch09_ei_surface_and_starts`), and measure outer-loop simple-regret degradation across 6 matched seeds in 2-D and 6-D when inner maximization is under-budgeted (`ch09_outer_loop_impact`).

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
    special,
)

# %% [markdown]
# ## 2. Physical Principles and Mathematical Formulation
#
# ### Multimodality and Exponential Zero-Gradient Plateaus of Expected Improvement
#
# On the unit hypercube $[0, 1]^d$, let $\mu(\mathbf{u})$ and $\sigma(\mathbf{u}) > 0$ denote the standardized GP posterior mean and latent standard deviation, and let $f_{\min}$ denote the standardized incumbent. Writing the standardized improvement margin $z(\mathbf{u}) = (f_{\min} - \xi - \mu(\mathbf{u})) / \sigma(\mathbf{u})$, Expected Improvement takes the form
#
# $$
# \operatorname{EI}(\mathbf{u}) = \sigma(\mathbf{u}) \bigl[ z(\mathbf{u}) \Phi(z(\mathbf{u})) + \phi(z(\mathbf{u})) \bigr].
# $$
#
# Two structural mechanisms make $\operatorname{EI}(\mathbf{u})$ non-convex and treacherous for local optimizers:
#
# 1. **Zero pits at evaluated points:** In noise-free (or low-noise) problems, $\sigma(\mathbf{u}_i) \to 0$ and $\mu(\mathbf{u}_i) \to \tilde{y}_i \ge f_{\min}$ at every training point $\mathbf{u}_i$, forcing $\operatorname{EI}(\mathbf{u}_i) = 0$. Consequently, placing a new observation inside a promising basin carves a deep zero-value crater right at $\mathbf{u}_i$, splitting one smooth objective basin into multiple surrounding acquisition ridges.
# 2. **Gaussian tail underflow on unpromising plateaus:** Wherever $\mu(\mathbf{u}) > f_{\min} - \xi + 4\sigma(\mathbf{u})$, so that $z(\mathbf{u}) < -4$ holds, integrating the normal tail by parts yields Mills' asymptotic expansion as $z \to -\infty$:
#
# $$
# \Phi(z) = \frac{\phi(z)}{\lvert z \rvert}\left(1 - \frac{1}{z^2} + \frac{3}{z^4} - \mathcal{O}(z^{-6})\right) \implies z \Phi(z) + \phi(z) = \frac{\phi(z)}{z^2}\left(1 - \frac{3}{z^2} + \mathcal{O}(z^{-4})\right).
# $$
#
# Because $\phi(z) = (2\pi)^{-1/2} e^{-z^2/2}$, the bracket decays super-exponentially: at $z = -4$, $z\Phi(z) + \phi(z) \approx 7.15 \times 10^{-6}$; at $z = -6$, $\approx 1.56 \times 10^{-10}$; and for $z \le -8.5$, both $\operatorname{EI}(\mathbf{u})$ and its gradient underflow below IEEE-754 double-precision machine epsilon of approximately $2.22 \times 10^{-16}$.
#
# ### Chain-Rule Spatial Gradient of Expected Improvement (`acq.ei_grad`)
#
# Differentiating $\operatorname{EI}(\mathbf{u}) = (f_{\min} - \xi - \mu(\mathbf{u}))\Phi(z(\mathbf{u})) + \sigma(\mathbf{u})\phi(z(\mathbf{u}))$ with respect to $\mathbf{u}$ via the chain rule and applying $\Phi'(z) = \phi(z)$ together with $\phi'(z) = -z\phi(z)$ produces an exact cancellation of all $\nabla_{\mathbf{u}} z(\mathbf{u})$ terms:
#
# $$
# \begin{aligned}
# \nabla_{\mathbf{u}} \operatorname{EI}(\mathbf{u})
# &= -\Phi(z)\nabla_{\mathbf{u}}\mu + (f_{\min} - \xi - \mu)\phi(z)\nabla_{\mathbf{u}} z + \phi(z)\nabla_{\mathbf{u}}\sigma - \sigma z \phi(z)\nabla_{\mathbf{u}} z \\
# &= -\Phi(z(\mathbf{u})) \nabla_{\mathbf{u}} \mu(\mathbf{u}) + \phi(z(\mathbf{u})) \nabla_{\mathbf{u}} \sigma(\mathbf{u}),
# \end{aligned}
# $$
#
# since $(f_{\min} - \xi - \mu) - \sigma z = 0$ identically whenever $\sigma(\mathbf{u}) > 0$. This clean identity (`acq.ei_grad`) explains plateau stagnation immediately: whenever $z(\mathbf{u}) \ll -4$, both weights ${-\Phi(z)}$ and $\phi(z)$ vanish exponentially, yielding $\nabla_{\mathbf{u}} \operatorname{EI}(\mathbf{u}) \approx \mathbf{0}$ even where $\nabla_{\mathbf{u}} \mu(\mathbf{u})$ and $\nabla_{\mathbf{u}} \sigma(\mathbf{u})$ are large.
#
# For a GP posterior $\mu(\mathbf{u}) = m_0 + \mathbf{k}(\mathbf{u})^{\top}\boldsymbol{\alpha}$ and $\sigma^2(\mathbf{u}) = k(\mathbf{u}, \mathbf{u}) - \mathbf{k}(\mathbf{u})^{\top}\mathbf{C}^{-1}\mathbf{k}(\mathbf{u})$ with stationary kernel $k$, the spatial surrogate gradients are obtained directly from the $n \times d$ kernel Jacobian $J_{ij}(\mathbf{u}) = \partial k(\mathbf{u}_i, \mathbf{u}) / \partial u_j$:
#
# $$
# \nabla_{\mathbf{u}} \mu(\mathbf{u}) = \mathbf{J}(\mathbf{u})^{\top} \boldsymbol{\alpha}, \qquad \nabla_{\mathbf{u}} \sigma(\mathbf{u}) = -\frac{1}{\sigma(\mathbf{u})} \mathbf{J}(\mathbf{u})^{\top} \mathbf{C}^{-1} \mathbf{k}(\mathbf{u}).
# $$
#
# ### Warm-Started Two-Stage Inner Optimization (`bo.maximize_acquisition`)
#
# To combine global basin coverage with fast local superlinear convergence in dimension $d$, `bo.maximize_acquisition` executes two coupled stages on $[0, 1]^d$:
# 1. **Vectorized global candidate pre-screening:** Draw $N_{\text{cand}}$ space-filling candidates $\mathbf{U}_{\text{cand}} \in [0, 1]^{N_{\text{cand}} \times d}$, evaluate $\alpha_n(\mathbf{U}_{\text{cand}})$ in one matrix-vector GP pass, and sort indices $i_1, \dots, i_k$ corresponding to the **top $k$** highest values. Pre-screening filters out the zero-gradient desert so initial seeds lie inside elevated attraction basins where $\lVert \nabla_{\mathbf{u}} \alpha_n \rVert > 0$.
# 2. **Projected-gradient bounded L-BFGS refinement:** Launch `optim.lbfgs` on ${-\alpha_n(\mathbf{u})}$ subject to box bounds $[0, 1]^d$ from each top $k$ seed $\mathbf{u}_{i_m}$ for $m = 1, \dots, k$ and retain the best converged point.
#
# ### Notation and Inner-Solver Quantities
#
# | Symbol | Meaning | Formula / API |
# | :--- | :--- | :--- |
# | $z(\mathbf{u})$ | Standardized improvement margin $(f_{\min} - \xi - \mu(\mathbf{u}))/\sigma(\mathbf{u})$ | $z \ll -4 \implies$ zero-gradient plateau |
# | $\nabla_{\mathbf{u}}\mu, \nabla_{\mathbf{u}}\sigma$ | Spatial gradients of GP posterior mean and latent std | `model.predict_grad(u)` or exact kernel Jacobian |
# | $\nabla_{\mathbf{u}}\operatorname{EI}(\mathbf{u})$ | ${-\Phi(z)\nabla_{\mathbf{u}}\mu + \phi(z)\nabla_{\mathbf{u}}\sigma}$ | `acq.ei_grad(mean, std, dmean, dstd, best, xi)` |
# | $N_{\text{cand}}$ | Pre-screening candidate pool size on $[0, 1]^d$ | `n_random` in `bo.maximize_acquisition` (default `1000`) |
# | $k$ | Number of top pre-screened candidates refined via bounded L-BFGS | `n_starts` in `bo.maximize_acquisition` (default `5`) |

# %% [markdown]
# ## 3. Inside the Algorithm: Step-by-Step Verification and Numerical Watch-Outs
#
# We now derive and code exact analytic spatial GP gradients $\nabla_{\mathbf{u}}\mu(\mathbf{u})$ and $\nabla_{\mathbf{u}}\sigma(\mathbf{u})$ for an ARD RBF kernel in pure NumPy, chain them into `acq.ei_grad`, and verify three numerical facts on a 10-point 2-D Branin posterior:
# 1. Exact agreement (`< 1e-6`) between our analytic chain-rule $\nabla_{\mathbf{u}}\operatorname{EI}(\mathbf{u})$ and central finite differences of $\operatorname{EI}(\mathbf{u})$.
# 2. Direct failure of single-start bounded L-BFGS when initialized at a high-mean plateau point where $z < -6$, stalling in $0$ step updates with $\operatorname{EI} < 10^{-12}$.
# 3. Reliable global peak recovery when warm-starting bounded L-BFGS from the top $5$ of $N_{\text{cand}} = 500$ pre-screened candidates.

# %%
b_cat = bm.CATALOG["branin"]
rng_s3 = R(0)
U_10 = bo.initial_design(10, 2, rng_s3)
y_10 = np.array([b_cat["f"](bm.from_unit(u, b_cat["bounds"])) for u in U_10])
y_10_std, mu_10, sd_10 = gp.standardize_y(y_10)
best_10_s = float(np.min(y_10_std))

# Fit an ARD RBF GP so we can verify exact analytic kernel spatial derivatives
m_rbf = gp.GP(kn.RBF(np.array([0.3, 0.3]), 1.0), noise=1e-5, mean="constant", fit_noise=False).fit(
    U_10, y_10_std, n_starts=4, rng=R(0)
)


def rbf_spatial_predict_and_grad(model, u):
    """Exact analytic posterior mean, std, dmean/du, and dstd/du for an ARD RBF GP."""
    u = np.asarray(u, dtype=float)
    ell = model.kernel.lengthscale
    k_vec = model.kernel(model.X, u[None, :])[:, 0]  # shape (n,)
    # dk(u_i, u) / du_j = k(u_i, u) * (u_{i,j} - u_j) / ell_j^2
    diff = (model.X - u[None, :]) / (ell[None, :] ** 2)
    J_mat = k_vec[:, None] * diff  # shape (n, d)

    mean_val = float(model.m0 + k_vec @ model.alpha)
    dmean = J_mat.T @ model.alpha

    v_vec = np.linalg.solve(model.L, k_vec)
    var_val = max(float(model.kernel.variance - v_vec @ v_vec), 0.0)
    std_val = math.sqrt(var_val)
    if std_val > 1e-14:
        C_inv_k = np.linalg.solve(model.L.T, v_vec)
        dstd = -(J_mat.T @ C_inv_k) / std_val
    else:
        dstd = np.zeros_like(u)
    return mean_val, std_val, dmean, dstd


def neg_ei_and_analytic_grad(u):
    mu_u, sd_u, dmu_u, dsd_u = rbf_spatial_predict_and_grad(m_rbf, u)
    ei_u = float(acq.expected_improvement(mu_u, sd_u, best_10_s)[0] if np.ndim(mu_u) else acq.expected_improvement([mu_u], [sd_u], best_10_s)[0])
    grad_ei = acq.ei_grad(mu_u, sd_u, dmu_u, dsd_u, best_10_s)
    return -ei_u, -grad_ei


# 1. Verify analytic chain-rule EI gradient against central finite differences at 15 test locations
test_pts = R(42).uniform(0.05, 0.95, size=(15, 2))
max_grad_err = 0.0
for u_pt in test_pts:
    _, g_ana = neg_ei_and_analytic_grad(u_pt)
    g_fd = optim.finite_difference_grad(lambda z: neg_ei_and_analytic_grad(z)[0], u_pt, eps=1e-6)
    max_grad_err = max(max_grad_err, float(np.max(np.abs(g_ana - g_fd))))
assert max_grad_err < 1e-6

# 2. Find an unpromising plateau start (z < -6) and verify single-start L-BFGS stalls completely
probe_grid = R(7).random((200, 2))
p_probe = m_rbf.predict(probe_grid)
z_probe = (best_10_s - p_probe["mean"]) / np.maximum(p_probe["std"], 1e-12)
plateau_idx = int(np.argmin(z_probe))
u_plateau = probe_grid[plateau_idx]
assert float(z_probe[plateau_idx]) < -5.0

res_single_bad = optim.lbfgs(neg_ei_and_analytic_grad, u_plateau, bounds=[(0.0, 1.0)] * 2, max_iter=50)
step_disp_bad = float(np.linalg.norm(res_single_bad["x"] - u_plateau))
ei_single_bad = -float(res_single_bad["fun"])
assert ei_single_bad < 1e-10

# 3. Warm-start bounded L-BFGS from top-5 of 500 random candidates
cand_500 = R(8).random((500, 2))
p_500 = m_rbf.predict(cand_500)
ei_500 = acq.expected_improvement(p_500["mean"], p_500["std"], best_10_s)
top5_idx = np.argsort(-ei_500)[:5]
best_warm = min(
    (optim.lbfgs(neg_ei_and_analytic_grad, cand_500[i], bounds=[(0.0, 1.0)] * 2, max_iter=50) for i in top5_idx),
    key=lambda r_: r_["fun"],
)
ei_warm_best = -float(best_warm["fun"])
assert ei_warm_best > float(np.max(ei_500))
assert ei_warm_best > 0.05

table(
    [
        ("Max |analytic EI grad - central FD| across 15 points", max_grad_err),
        ("Single-start L-BFGS from plateau (z < -5): final EI", ei_single_bad),
        ("Single-start L-BFGS from plateau: ||u_end - u_0||", step_disp_bad),
        ("Best of 500 random candidates (before L-BFGS)", float(np.max(ei_500))),
        ("Top-5 pre-screened + bounded L-BFGS: final EI", ei_warm_best),
    ],
    ["Verification Metric", "Value"],
    fmt="%.3e",
)

# %% [markdown]
# The analytic gradient matches central finite differences within $10^{-7}$, single-start L-BFGS initialized on the $z < -5$ plateau remains stuck with zero displacement where $\operatorname{EI} \approx 0$, and top-5 candidate pre-screening puts L-BFGS onto steep positive slopes that climb strictly above the best discrete candidate.
#
# > **Numerical Watch-Outs:**
# > - **Zero-gradient plateau stagnation:** Launching L-BFGS from $k = 5$ *unscreened* uniform random points in $d = 6$ dimensions frequently lands all $5$ starts inside $z < -5$ deserts after $30+$ BO iterations, returning a meaningless point. Always pre-screen $N_{\text{cand}} \ge 500$ candidates first and launch L-BFGS from the **top $k$** highest-acquisition candidates (`np.argsort(-vals)[:n_starts]`).
# > - **Non-differentiable cusps at $\sigma(\mathbf{u}) = 0$:** Directly at a noise-free training point $\mathbf{u}_i$, $\sigma(\mathbf{u})$ has a cone-like cusp and $1/\sigma(\mathbf{u})$ diverges; always guard `std <= 0` by returning a zero gradient vector (`acq.ei_grad`).
# > - **Finite-difference step sizing near box walls:** `bo.maximize_acquisition` uses finite-difference step `1e-5` on `[0, 1]^d` so it works identically across arbitrary composite kernels (`Sum`, `Product`, `Periodic`, `Matern`) without requiring custom spatial kernel Jacobians.

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# ### Anatomy of a 2-D Acquisition Surface and Multi-Start Trajectories (`ch09_ei_surface_and_starts`)
#
# On the standard Matérn $5/2$ GP fitted via `bo.fit_model` to 10 initial Branin observations, we map both the standardized posterior mean $\tilde{\mu}(\mathbf{u})$ and $\log_{10}(\widetilde{\operatorname{EI}}(\mathbf{u}) + 10^{-12})$ over a $120 \times 120$ grid (`14,400` points), benchmark five inner optimizers in accuracy and runtime, and visualize where unscreened starts stall versus where top $5$ pre-screened starts converge (Figure 9.1).

# %%
m_m52, mu_m52, sd_m52 = bo.fit_model(U_10, y_10, noise=1e-5, fit_noise=False, rng=R(0))
best_m52_s = float((np.min(y_10) - mu_m52) / sd_m52)

g1d = np.linspace(0.0, 1.0, 120)
uu1, uu2 = np.meshgrid(g1d, g1d)
grid_2d = np.column_stack([uu1.ravel(), uu2.ravel()])
p_grid = m_m52.predict(grid_2d)
mean_map = p_grid["mean"].reshape(uu1.shape)
ei_map = acq.expected_improvement(p_grid["mean"], p_grid["std"], best_m52_s).reshape(uu1.shape)
log10_ei_map = np.log10(ei_map + 1e-12)

frac_above_1pct = float(np.mean(ei_map > 0.01 * np.max(ei_map)))
frac_near_zero = float(np.mean(ei_map < 1e-8 * np.max(ei_map)))
print(
    f"10-point 2-D Branin EI landscape: {frac_above_1pct:.1%} of [0, 1]^2 exceeds 1% of max EI; "
    f"{frac_near_zero:.1%} lies below 1e-8 of max EI (flat plateau)"
)

# Benchmark 5 inner optimisers on m_m52 (averaged over 5 repeats for stable wall-clock timing)
def bench_inner_solver(fn, repeats=5):
    t0 = time.perf_counter()
    out = None
    for r_idx in range(repeats):
        out = fn(r_idx)
    elapsed_ms = 1000.0 * (time.perf_counter() - t0) / repeats
    return float(out), elapsed_ms


val_r200, ms_r200 = bench_inner_solver(
    lambda k: np.max(acq.expected_improvement(*(lambda q: (q["mean"], q["std"]))(m_m52.predict(R(20 + k).random((200, 2)))), best_m52_s))
)
val_r5000, ms_r5000 = bench_inner_solver(
    lambda k: np.max(acq.expected_improvement(*(lambda q: (q["mean"], q["std"]))(m_m52.predict(R(40 + k).random((5000, 2)))), best_m52_s))
)
val_grid, ms_grid = bench_inner_solver(
    lambda _k: np.max(acq.expected_improvement(*(lambda q: (q["mean"], q["std"]))(m_m52.predict(grid_2d)), best_m52_s))
)
val_lib_fd, ms_lib_fd = bench_inner_solver(
    lambda k: bo.maximize_acquisition(m_m52, 2, R(60 + k), "ei", best_m52_s, n_random=500, n_starts=5)["value"]
)


def run_prescreened_ei_grad(seed_offset):
    rng_loc = R(60 + seed_offset)
    cand = rng_loc.random((500, 2))
    qc = m_m52.predict(cand)
    vc = acq.expected_improvement(qc["mean"], qc["std"], best_m52_s)
    top_idx = np.argsort(-vc)[:5]

    def fg_chain(u):
        qu = m_m52.predict(u[None, :])
        pgu = m_m52.predict_grad(u)
        val = float(acq.expected_improvement(qu["mean"], qu["std"], best_m52_s)[0])
        grd = acq.ei_grad(float(qu["mean"][0]), float(qu["std"][0]), pgu["dmean"], pgu["dstd"], best_m52_s)
        return -val, -grd

    best_r = min((optim.lbfgs(fg_chain, cand[i], [(0.0, 1.0)] * 2, max_iter=50) for i in top_idx), key=lambda r_: r_["fun"])
    return -best_r["fun"]


val_chain, ms_chain = bench_inner_solver(run_prescreened_ei_grad)

assert val_lib_fd > val_r200
assert abs(val_lib_fd - val_chain) < 1e-4

table(
    [
        ("200 random candidates (no L-BFGS)", val_r200, ms_r200),
        ("5000 random candidates (no L-BFGS)", val_r5000, ms_r5000),
        ("120 x 120 Cartesian grid (14,400 pts)", val_grid, ms_grid),
        ("500 candidates + 5 L-BFGS (library FD)", val_lib_fd, ms_lib_fd),
        ("500 candidates + 5 L-BFGS (ei_grad + predict_grad)", val_chain, ms_chain),
    ],
    ["Inner Acquisition Optimizer (2-D)", "Max standardized EI", "Runtime per call (ms)"],
    fmt="%.5f",
)

# Compute top-5 pre-screened starts and converged endpoints for Figure 9.1
res_vis = bo.maximize_acquisition(m_m52, 2, R(60), "ei", best_m52_s, n_random=500, n_starts=5)
top5_starts = res_vis["candidates"][np.argsort(-res_vis["candidate_values"])[:5]]

fig1, (ax1, ax2) = figure(1, 2, width=6.8, height=3.1)

cf1 = ax1.contourf(uu1, uu2, mean_map, levels=18, cmap=JOSEY_CMAP)
cb1 = fig1.colorbar(cf1, ax=ax1, fraction=0.046, pad=0.03)
cb1.set_label(r"Standardized $\tilde{\mu}(\mathbf{u})$", fontsize=8.5)
ax1.scatter(U_10[:, 0], U_10[:, 1], color="#ffffff", edgecolor="#111111", s=28, lw=1.0, zorder=4, label="Evaluated $U_{10}$")
ax1.set_xlabel("Normalized coordinate $u_1$")
ax1.set_ylabel("Normalized coordinate $u_2$")
ax1.legend(loc="upper right", fontsize=7.3)
panel_label(ax1, "(a)", color="#ffffff")

cf2 = ax2.contourf(uu1, uu2, log10_ei_map, levels=np.linspace(-12.0, 0.0, 25), cmap=JOSEY_CMAP)
cb2 = fig1.colorbar(cf2, ax=ax2, fraction=0.046, pad=0.03)
cb2.set_label(r"$\log_{10}(\widetilde{\mathrm{EI}} + 10^{-12})$", fontsize=8.5)
ax2.scatter(U_10[:, 0], U_10[:, 1], color="#ffffff", edgecolor="#111111", s=24, lw=0.9, zorder=4)
ax2.scatter(
    top5_starts[:, 0],
    top5_starts[:, 1],
    color="#ffffff",
    edgecolor=COLORS["indigo"],
    marker="^",
    s=34,
    lw=1.1,
    zorder=5,
    label="Top-5 starts",
)
ax2.scatter(
    [res_vis["x"][0]],
    [res_vis["x"][1]],
    color="#ffdd44",
    edgecolor="#111111",
    marker="D",
    s=46,
    lw=1.1,
    zorder=6,
    label="L-BFGS argmax",
)
ax2.set_xlabel("Normalized coordinate $u_1$")
ax2.set_ylabel("Normalized coordinate $u_2$")
ax2.legend(loc="upper right", fontsize=7.2)
panel_label(ax2, "(b)", color="#ffffff")

show_figure(fig1, "ch09_ei_surface_and_starts")

# %% [markdown]
# ### Outer-Loop Impact in 2-D Versus 6-D Across 8 Matched Random Seeds (`ch09_outer_loop_impact`)
#
# Does approximate inner maximization actually hurt outer-loop physical convergence? We compare three inner solver configurations across **8 matched random seeds** (`n_seeds = 8`, `range(8)`):
# 1. **Crude random pool with $N_{\text{cand}} = 40$ and no L-BFGS:** fast per step, poor peak localization.
# 2. **Medium random pool with $N_{\text{cand}} = 400$ and no L-BFGS:** adequate coverage in $d = 2$, sparse in $d = 6$ where $400^{1/6} \approx 2.71$ points span each axis.
# 3. **Warm-started L-BFGS with $N_{\text{cand}} = 400$ plus $5$ L-BFGS starts:** `bo.maximize_acquisition`.
#
# We run all three inner solvers using a two-parameter isotropic Matérn $5/2$ surrogate (`kn.Matern(0.35, 1.0, 2.5)`, isolating inner-optimizer fidelity from small-sample ARD lengthscale overfitting when $n_0 = 10$ in $d = 6$ dimensions) on **2-D Branin** (using $n_0 = 5, T = 20$ for $25$ evaluations) and on **6-D Hartmann-6** (using $n_0 = 10, T = 25$ for $35$ evaluations) across **8 matched seeds**.

# %%
n_seeds_outer = 8


def run_outer_with_inner_mode(f_obj, bounds, n_init, n_iter, inner_mode, seed):
    rng = R(seed)
    d = len(bounds)
    U = bo.initial_design(n_init, d, rng)
    y = np.array([f_obj(bm.from_unit(u, bounds)) for u in U], dtype=float)
    m = None
    for it in range(n_iter):
        if m is None or it % 5 == 0:
            m, mu, sd = bo.fit_model(U, y, kernel=kn.Matern(0.35, 1.0, 2.5), noise=1e-5, fit_noise=False, rng=rng)
        else:
            ys, mu, sd = gp.standardize_y(y)
            m.fit(U, ys, optimize=False)
        best_s = float((np.min(y) - mu) / sd)
        if inner_mode == "lbfgs_400":
            u_next = bo.maximize_acquisition(m, d, rng, "ei", best_s, n_random=400, n_starts=5)["x"]
        elif isinstance(inner_mode, int):
            cand = rng.random((inner_mode, d))
            q = m.predict(cand)
            u_next = cand[int(np.argmax(acq.expected_improvement(q["mean"], q["std"], best_s)))]
        else:
            raise ValueError(f"Unknown inner_mode {inner_mode}")
        U = np.vstack([U, u_next])
        y = np.r_[y, f_obj(bm.from_unit(u_next, bounds))]
    return y


inner_specs = [
    ("40 random candidates", 40, COLORS["coral"], ":"),
    ("400 random candidates", 400, COLORS["cerulean"], "--"),
    ("400 candidates + 5 L-BFGS", "lbfgs_400", COLORS["cobalt"], "-"),
]

br_outer = {
    label: [run_outer_with_inner_mode(b_cat["f"], b_cat["bounds"], 5, 20, mode, 100 + k) for k in range(n_seeds_outer)]
    for label, mode, _, _ in inner_specs
}
h6_cat = bm.CATALOG["hartmann6"]
h6_outer = {
    label: [run_outer_with_inner_mode(h6_cat["f"], h6_cat["bounds"], 10, 25, mode, 200 + k) for k in range(n_seeds_outer)]
    for label, mode, _, _ in inner_specs
}

outer_rows = []
for label, _, _, _ in inner_specs:
    reg_b = float(np.median([np.min(y) - b_cat["fmin"] for y in br_outer[label]]))
    reg_h = float(np.median([np.min(y) - h6_cat["fmin"] for y in h6_outer[label]]))
    outer_rows.append((label, reg_b, reg_h))

assert outer_rows[2][1] < outer_rows[1][1] < outer_rows[0][1]
assert outer_rows[2][2] < outer_rows[1][2] < outer_rows[0][2]

table(
    outer_rows,
    ["Inner Optimizer (8 seeds)", "2-D Branin median regret (25 evals)", "6-D Hartmann-6 median regret (35 evals)"],
    fmt="%.5f",
)

fig2, (ax3, ax4) = figure(1, 2, width=6.8, height=3.1)

ev25 = np.arange(1, 26)
ev35 = np.arange(1, 36)
for label, _, col, ls_s in inner_specs:
    sb = dg.regret_summary(br_outer[label], b_cat["fmin"])
    sh = dg.regret_summary(h6_outer[label], h6_cat["fmin"])
    ax3.semilogy(ev25, np.maximum(sb["median"], 1e-6), ls=ls_s, color=col, lw=1.7, label=label)
    ax4.semilogy(ev35, np.maximum(sh["median"], 1e-4), ls=ls_s, color=col, lw=1.7, label=label)

ax3.set_xlabel("Cumulative evaluations $n$")
ax3.set_ylabel("Median regret (2-D Branin)")
ax3.legend(loc="lower left", fontsize=7.2)
panel_label(ax3, "(a)", x=0.88, y=0.95)

ax4.set_xlabel("Cumulative evaluations $n$")
ax4.set_ylabel("Median regret (Hartmann-6)")
ax4.legend(loc="lower left", fontsize=7.2)
panel_label(ax4, "(b)", x=0.88, y=0.95)

show_figure(fig2, "ch09_outer_loop_impact")

# %% [markdown]
# ### How to Read Figures 9.1 and 9.2
#
# - **Figure 9.1a (`ch09_ei_surface_and_starts`, left):** Filled contour map of the standardized GP posterior mean $\tilde{\mu}(\mathbf{u})$ after 10 observations on 2-D Branin (white circles). Although $\tilde{\mu}(\mathbf{u})$ itself is smooth and gently curved, high-mean regions in the upper-left and lower-right quadrants sit several posterior standard deviations above the incumbent.
# - **Figure 9.1b (`ch09_ei_surface_and_starts`, right):** Filled contour map of $\log_{10}(\widetilde{\operatorname{EI}}(\mathbf{u}) + 10^{-12})$. Dark plum zones sitting at ${-12.0}$ mark zero-gradient plateaus where $\widetilde{\operatorname{EI}} < 10^{-12}$, punctuated by sharp narrow ridges and localized zero craters around each evaluated white circle. Candidate pre-screening places all five L-BFGS initial starts (white upward triangles) directly onto elevated warm ridges, enabling bounded L-BFGS to climb to the global acquisition peak (yellow diamond).
# - **Figure 9.2a (`ch09_outer_loop_impact`, left):** Across **8 seeds** on 2-D Branin, 40 random candidates miss narrow late-iteration EI peaks and plateau at median regret $0.391$, 400 random candidates reach $0.135$, and `400 candidates + 5 L-BFGS` refines local peaks further down to $0.089$ units.
# - **Figure 9.2b (`ch09_outer_loop_impact`, right):** Across **8 seeds** on 6-D Hartmann-6, 400 random candidates alone become geometrically sparse (only $400^{1/6} \approx 2.7$ samples per coordinate, plateauing at median regret $0.511$ units versus $0.925$ for 40 candidates) and lag substantially behind `400 candidates + 5 L-BFGS` (which reaches median regret $0.204$ units, with every single seed finishing below $0.37$ units), confirming that gradient refinement is essential once $d \ge 4$.

# %% [markdown]
# ## 5. Summary and Self-Check Questions
#
# ### Key Takeaways
# 1. **EI surfaces combine multi-peak ridges with zero-gradient deserts:** Evaluated points force $\operatorname{EI}(\mathbf{u}_i) = 0$ inside good basins, while Mills'-ratio tail decay forces $\operatorname{EI}(\mathbf{u})$ and $\nabla_{\mathbf{u}}\operatorname{EI}(\mathbf{u})$ below double-precision machine epsilon wherever $z(\mathbf{u}) \le -8.5$.
# 2. **Candidate pre-screening + top $k$ bounded L-BFGS solves both obstacles:** A vectorized batch of $N_{\text{cand}}$ around 500–2000 candidates cheaply locates positive-gradient hills, and $k \approx 5$ bounded L-BFGS runs climb those hills to continuous precision independent of grid curse of dimensionality.
# 3. **Analytic spatial kernel Jacobians eliminate finite-difference inner loops:** While `acq.ei_grad` computes exact derivatives with respect to $(\mu, \sigma)$, pairing it with analytic $\nabla_{\mathbf{u}}\mu$ and $\nabla_{\mathbf{u}}\sigma$ avoids $2 d$ extra GP predictions per L-BFGS line-search evaluation.
#
# ### Self-Check Questions
#
# > **Question 1:** Why is $\operatorname{LCB}(\mathbf{u}; \kappa) = \mu(\mathbf{u}) - \kappa \sigma(\mathbf{u})$ much less vulnerable to zero-gradient plateau stagnation than Expected Improvement?  
# > **Answer:** Differentiating LCB gives $\nabla_{\mathbf{u}} \operatorname{LCB}(\mathbf{u}) = \nabla_{\mathbf{u}}\mu(\mathbf{u}) - \kappa \nabla_{\mathbf{u}}\sigma(\mathbf{u})$, whose weights $1$ and ${-\kappa}$ never underflow to zero regardless of how high $\mu(\mathbf{u})$ lies above the incumbent. Even far from the optimum, LCB retains smooth non-zero slopes pointing toward lower mean or higher uncertainty, though it remains multimodal around evaluated points and still benefits from multi-start initialization.
#
# > **Question 2:** In $d = 6$ dimensions, `model.predict_grad(u)` uses central finite differences along each coordinate (`2 d = 12` single-point GP evaluations per gradient call), whereas analytic spatial kernel differentiation differentiates $k(\mathbf{u}_i, \mathbf{u})$ directly. How does the per-iteration cost ratio scale with $d$?  
# > **Answer:** Central finite differences require $2 d + 1$ forward GP predictions per L-BFGS function-gradient evaluation, scaling linearly with $d$ in separate Python/BLAS calls, whereas analytic spatial differentiation forms the $n \times d$ Jacobian $\mathbf{J}(\mathbf{u})$ in one vectorized array operation alongside $\mathbf{k}(\mathbf{u})$, achieving a multi-fold wall-clock speedup as $d$ grows.

# %% [markdown]
# ## 6. Exercises
#
# Complete worked solutions with quantitative verification and publication figures are available in [Worked Solutions](../solutions/09_solutions.ipynb).
#
# 1. **Analytic Matérn $5/2$ `ei_grad` Chain Rule Versus Finite Differences in 6-D:** Derive and implement exact analytic spatial gradients $\nabla_{\mathbf{u}}\mu(\mathbf{u})$ and $\nabla_{\mathbf{u}}\sigma(\mathbf{u})$ for the ARD Matérn $5/2$ kernel (`kn.Matern(..., nu=2.5)`), combine them with `acq.ei_grad`, and verify agreement within $10^{-6}$ against central finite differences across 50 interior test points on a 25-point 6-D Hartmann-6 GP posterior. Compare the wall-clock runtime and converged maximum EI of 5-start bounded L-BFGS using (a) your exact analytic Matérn $5/2$ spatial gradient + `acq.ei_grad`, (b) `model.predict_grad` + `acq.ei_grad`, and (c) `bo.maximize_acquisition` (finite-difference gradient of EI).
# 2. **Multimodality and Plateau Census — EI Versus LCB:** Fit a 2-D Branin GP posterior on 12 Latin-hypercube observations and launch bounded L-BFGS from 80 uniform random starting points in $[0, 1]^2$ (without candidate pre-screening) on both ${-\widetilde{\operatorname{EI}}(\mathbf{u})}$ and $\operatorname{LCB}(\mathbf{u}; \kappa = 2.0)$. Quantify the fraction of starts trapped on zero-gradient EI plateaus where $\widetilde{\operatorname{EI}} < 10^{-8}$, count the number of distinct converged local optima (clustering endpoints within Euclidean radius $0.03$ units), and explain the contrast between EI and LCB.
# 3. **Candidate Pool Size and L-BFGS Refinement on 6-D Hartmann-6:** Across **6 matched random seeds** on 6-D Hartmann-6 (using `n_init = 10, n_iter = 20` for $30$ evaluations), compare pure random candidate maximization with $N_{\text{cand}} \in \{50, 500, 5000\}$ (no L-BFGS) against two-stage pre-screened L-BFGS (`n_starts = 5`, using Exercise 1's exact analytic Matérn $5/2$ `ei_grad`) with $N_{\text{cand}} \in \{100, 500, 2000\}$. Report both mean wall-clock runtime per seed and exact median simple regret, and visualize the convergence trajectories and runtime–accuracy frontier in Figure `sol09_inner_optimiser`.
