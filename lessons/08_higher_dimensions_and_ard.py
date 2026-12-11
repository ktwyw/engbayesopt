# %% [markdown]
# # 08 · Higher Dimensions, Distance Concentration, and Automatic Relevance Determination
#
# **Companion Course:** Engineering Bayesian Optimization (`engbayesopt` v1.1.0)  
# **Prerequisites:** Chapters 05–07 (Sequential BO loop, acquisition policies, and marginal-likelihood fitting)  
# **Estimated Study Time:** 75 minutes
#
# ---
#
# ## 1. Learning Objectives and Engineering Context
#
# Industrial formulation and process-design problems rarely involve a single knob. An extrusion-coating line or multi-component alloy synthesis routinely presents $d = 6$ to $12$ candidate process variables—temperatures across zones, feed ratios, annealing durations, gas flow rates, and additive concentrations—under an experimental budget of $40$ to $80$ trials. As ambient dimension $d$ grows, isotropic kernel surrogates encounter a fundamental geometric barrier: pairwise Euclidean distances in the unit hypercube $[0, 1]^d$ grow as $\sqrt{d/6}$ and concentrate tightly around their mean, pushing almost all candidate points outside the correlation radius of sparse observations and turning posterior variance nearly uniform across the interior.
#
# Fortunately, many engineering systems obey a **sparsity-of-effects** principle: out of eight or ten candidate inputs, two or three primary variables govern the dominant physical variation while secondary variables exert weak or negligible influence. **Automatic Relevance Determination (ARD)** equips stationary kernels with an independent lengthscale $\ell_j$ along each coordinate $j = 1, \dots, d$. Maximizing the GP log marginal likelihood automatically expands $\ell_j \gg 1$ along inactive axes—pruning irrelevant coordinates from the distance metric—and focuses the finite experimental budget on the active low-dimensional subspace.
#
# ### Learning Objectives
# By the end of this chapter, you will be able to:
# - **Conceptual & Mathematical:** Derive the exact mean $\mathbb{E}[\lVert \mathbf{u} - \mathbf{u}' \rVert^2] = d/6$ and variance $7d/180$ of squared pairwise distances in $[0, 1]^d$, formulate ARD Mahalanobis distances $r^2(\mathbf{u}, \mathbf{u}') = \sum_{j=1}^d (u_j - u_j')^2 / \ell_j^2$, and explain why log-marginal-likelihood maximization drives $\ell_j \to \infty$ along inert dimensions.
# - **Algorithmic:** Implement ARD distance matrices and analytic log-lengthscale kernel gradients in NumPy, benchmark ARD BO against isotropic BO, random search, and CMA-ES across matched random seeds, and diagnose when full-dimensional roughness (5-D Ackley) limits surrogate efficiency.
# - **Verification:** Verify exact Monte Carlo convergence to $\mathbb{E}[\lVert \mathbf{u} - \mathbf{u}' \rVert^2] = d/6$, confirm analytic ARD kernel gradients against central differences (`< 1e-10`), and validate multi-seed performance on 6-D Hartmann-6 (6 seeds), 5-D embedded Branin (4 seeds), and 5-D Ackley (4 seeds).

# %%
from engbayesopt import (
    baselines,
    bayesopt as bo,
    benchmarks as bm,
    diagnostics as dg,
    gp,
    kernels as kn,
)

# %% [markdown]
# ## 2. Physical Principles and Mathematical Formulation
#
# ### Geometry and Distance Concentration in the Unit Hypercube $[0, 1]^d$
#
# Let $\mathbf{u}, \mathbf{u}' \sim \operatorname{Uniform}([0, 1]^d)$ be drawn independently. For each coordinate $j \in \{1, \dots, d\}$, $U_j$ and $U_j'$ are independent $\operatorname{Uniform}(0, 1)$ random variables with $\mathbb{E}[U_j] = 1/2$, $\mathbb{E}[U_j^2] = 1/3$, and fourth-order difference moments obtained by elementary integration over $[0, 1]^2$:
#
# $$
# \mathbb{E}\bigl[(U_j - U_j')^2\bigr] = \int_0^1 \int_0^1 (u - u')^2 \mathrm{d}u \mathrm{d}u' = \frac{1}{6}, \qquad \mathbb{E}\bigl[(U_j - U_j')^4\bigr] = \int_0^1 \int_0^1 (u - u')^4 \mathrm{d}u \mathrm{d}u' = \frac{1}{15}.
# $$
#
# Consequently, $\operatorname{Var}\bigl((U_j - U_j')^2\bigr) = \frac{1}{15} - \left(\frac{1}{6}\right)^2 = \frac{7}{180}$. Summing over $d$ independent coordinates gives the exact mean, variance, and coefficient of variation of squared Euclidean distance in $[0, 1]^d$:
#
# $$
# \mathbb{E}\bigl[\lVert \mathbf{u} - \mathbf{u}' \rVert^2\bigr] = \frac{d}{6}, \qquad \operatorname{Var}\bigl(\lVert \mathbf{u} - \mathbf{u}' \rVert^2\bigr) = \frac{7 d}{180}, \qquad \frac{\operatorname{SD}\bigl(\lVert \mathbf{u} - \mathbf{u}' \rVert^2\bigr)}{\mathbb{E}\bigl[\lVert \mathbf{u} - \mathbf{u}' \rVert^2\bigr]} = \sqrt{\frac{7}{5 d}}.
# $$
#
# Two geometric consequences govern surrogate modeling as $d$ increases:
# 1. **Correlation decay under fixed isotropic lengthscales:** An isotropic RBF kernel $k(\mathbf{u}, \mathbf{u}') = \sigma_f^2 \exp\bigl(-\lVert \mathbf{u} - \mathbf{u}' \rVert^2 / (2\ell^2)\bigr)$ with $\ell = 0.3$ produces typical off-diagonal correlation $\exp(-d / (12 \times 0.09)) \approx 0.40$ in $d = 1$, $0.0039$ in $d = 6$, and $1.5 \times 10^{-5}$ in $d = 12$. Unless $\ell$ grows as $\mathcal{O}(\sqrt{d})$ — or prunes inactive coordinates — every interior point looks uncorrelated with all observations.
# 2. **Boundary shell dominance:** The interior sub-cube $[\delta, 1 - \delta]^d$ excluded by a margin $\delta = 0.05$ from every wall has volume $(1 - 2\delta)^d = 0.9^d$, leaving $47\%$ of $[0, 1]^6$ and $72\%$ of $[0, 1]^{12}$ inside the outer $\delta = 0.05$ boundary shell where predictive uncertainty is largest.
#
# ### Automatic Relevance Determination (ARD) and Marginal-Likelihood Pruning
#
# An ARD stationary kernel replaces scalar $\ell$ by a coordinate lengthscale vector $\boldsymbol{\ell} = (\ell_1, \dots, \ell_d)^{\top} \in (0, \infty)^d$ inside the scaled squared distance
#
# $$
# r^2(\mathbf{x}, \mathbf{x}') = \sum_{j=1}^d \frac{(x_j - x_j')^2}{\ell_j^2}, \qquad k_{\text{M52}}(\mathbf{x}, \mathbf{x}') = \sigma_f^2 \left(1 + \sqrt{5} r + \frac{5}{3} r^2\right)\exp\bigl(-\sqrt{5} r\bigr),
# $$
#
# defining the **coordinate relevance** $\rho_j = 1 / \ell_j$ on unit-normalized coordinates $\mathbf{u} \in [0, 1]^d$. Because lengthscales are stored on the log scale $\theta_j = \ln \ell_j$, differentiating $r^2$ gives $\partial (r^2) / \partial (\ln \ell_j) = -2 (u_j - u_j')^2 / \ell_j^2$, so for an RBF kernel $K_{ab} = \sigma_f^2 \exp(-r_{ab}^2 / 2)$,
#
# $$
# \frac{\partial K_{ab}}{\partial (\ln \ell_j)} = K_{ab} \frac{(u_{aj} - u_{bj})^2}{\ell_j^2} \ge 0.
# $$
#
# Why does maximizing the log marginal likelihood
#
# $$
# \mathcal{L}(\boldsymbol{\theta}) = -\frac{1}{2} \tilde{\mathbf{y}}^{\top} \mathbf{C}_{\boldsymbol{\theta}}^{-1} \tilde{\mathbf{y}} - \frac{1}{2} \ln \det \mathbf{C}_{\boldsymbol{\theta}} - \frac{n}{2} \ln(2\pi), \qquad \mathbf{C}_{\boldsymbol{\theta}} = \mathbf{K}_{\boldsymbol{\theta}} + \sigma_\varepsilon^2 \mathbf{I}_n,
# $$
#
# automatically send $\ell_j \to \infty$ so $\rho_j \to 0$ when $f(\mathbf{u})$ does not depend on coordinate $u_j$? Consider two points $\mathbf{u}_a, \mathbf{u}_b$ that share nearly identical active coordinates (with $u_{a,1:k} \approx u_{b,1:k}$, hence $\tilde{y}_a \approx \tilde{y}_b$ closely) while differing substantially along an inert axis $j > k$ where $u_{aj} \ne u_{bj}$. A small lengthscale $\ell_j \sim 0.3$ attenuates $K_{ab}$ toward zero, preventing the GP from exploiting the true correlation $\tilde{y}_a \approx \tilde{y}_b$: both the complexity determinant $\frac{1}{2}\ln\det\mathbf{C}_{\boldsymbol{\theta}}$ (closer to diagonal $\sigma_f^2 \mathbf{I}_n$ structure) and the data-fit penalty $\frac{1}{2}\tilde{\mathbf{y}}^{\top}\mathbf{C}_{\boldsymbol{\theta}}^{-1}\tilde{\mathbf{y}}$ worsen compared with sending $\ell_j \gg 1$, where $(u_{aj} - u_{bj})^2 / \ell_j^2 \to 0$ collapses $\mathbf{K}_{\boldsymbol{\theta}}$ onto the informative active subspace of dimension $k$.
#
# ### Notation and Definitions
#
# | Symbol | Meaning | Formula / Value |
# | :--- | :--- | :--- |
# | $d, d_{\text{eff}}$ | Ambient input dimension and active effective subspace dimension | $1 \le d_{\text{eff}} \le d$ |
# | $\lVert \mathbf{u} - \mathbf{u}' \rVert^2$ | Squared Euclidean distance in $[0, 1]^d$ | Mean $d/6$, variance $7d/180$ |
# | $\boldsymbol{\ell} = (\ell_1, \dots, \ell_d)^{\top}$ | Coordinate lengthscales in ARD kernel | `kn.Matern(np.full(d, 0.3), 1.0, 2.5)` |
# | $r^2(\mathbf{u}, \mathbf{u}')$ | ARD Mahalanobis squared distance $\sum_{j=1}^d (u_j - u_j')^2 / \ell_j^2$ | `kn.sqdist(U1, U2, lengthscale)` |
# | $\rho_j = 1 / \ell_j$ | Dimensionless coordinate relevance on $[0, 1]^d$ | $\rho_j \ll 1$ indicates pruned inert axis |

# %% [markdown]
# ## 3. Inside the Algorithm: Step-by-Step Verification and Numerical Watch-Outs
#
# We verify three mathematical results from scratch in NumPy before invoking `bo.optimize`:
# 1. Exact Monte Carlo agreement with $\mathbb{E}[\lVert \mathbf{u} - \mathbf{u}' \rVert^2] = d/6$ and $\operatorname{Var}(\lVert \mathbf{u} - \mathbf{u}' \rVert^2) = 7d/180$ across $d \in \{1, 2, 6, 12, 24\}$.
# 2. Exact agreement between our NumPy ARD distance matrix and analytic log-lengthscale kernel derivative $\partial \mathbf{K} / \partial (\ln \ell_j)$ versus `kn.sqdist`, `kn.RBF.grads`, and central finite differences.
# 3. Monotonic increase of the GP log marginal likelihood as dummy-coordinate lengthscales $\ell_3, \ell_4$ expand from $0.25$ to $50.0$ on a 4-D dataset with 2 active and 2 inert coordinates.

# %%
# 1. Verify distance concentration moments in [0, 1]^d
rng_geom = R(2026)
geom_rows = []
dist_samples_by_d = {}

for d_test in (1, 2, 6, 12, 24):
    U1 = rng_geom.random((40000, d_test))
    U2 = rng_geom.random((40000, d_test))
    sq_d = np.sum((U1 - U2) ** 2, axis=1)
    if d_test in (2, 6, 24):
        dist_samples_by_d[d_test] = sq_d / (d_test / 6.0)
    emp_mean, th_mean = float(np.mean(sq_d)), d_test / 6.0
    emp_var, th_var = float(np.var(sq_d)), 7.0 * d_test / 180.0
    assert abs(emp_mean - th_mean) / th_mean < 0.015
    assert abs(emp_var - th_var) / th_var < 0.025
    geom_rows.append((d_test, emp_mean, th_mean, emp_var, th_var, math.sqrt(7.0 / (5.0 * d_test))))

table(
    geom_rows,
    ["Dimension d", "MC mean ||u-u'||^2", "Exact d/6", "MC var", "Exact 7d/180", "Exact CV sqrt(7/(5d))"],
    fmt="%.4f",
)

# 2. Verify ARD squared distance and analytic log-lengthscale RBF gradient
def ard_sqdist_np(U1, U2, ell):
    A = np.asarray(U1, float) / np.asarray(ell, float)
    B = np.asarray(U2, float) / np.asarray(ell, float)
    return np.maximum(np.sum(A * A, axis=1)[:, None] + np.sum(B * B, axis=1)[None, :] - 2.0 * (A @ B.T), 0.0)


U_chk = R(9).random((14, 4))
ell_chk = np.array([0.22, 0.45, 1.80, 5.50])
var_chk = 1.4
assert np.max(np.abs(ard_sqdist_np(U_chk, U_chk, ell_chk) - kn.sqdist(U_chk, U_chk, ell_chk))) < 1e-13

k_ard = kn.RBF(lengthscale=ell_chk, variance=var_chk)
K_base = k_ard(U_chk, U_chk)
grads_lib = k_ard.grads(U_chk)
for j in range(4):
    dK_dlog_ell_np = K_base * (((U_chk[:, j : j + 1] - U_chk[:, j : j + 1].T) / ell_chk[j]) ** 2)
    assert np.max(np.abs(dK_dlog_ell_np - grads_lib[j])) < 1e-13
assert kn.check_gradients(kn.Matern(ell_chk, var_chk, nu=2.5), U_chk) < 1e-8

# 3. Verify marginal-likelihood pruning along inert axes (u_3, u_4 unused)
U_4d = bo.initial_design(24, 4, R(14))
y_4d = np.array([bm.branin([-5.0 + 15.0 * u[0], 15.0 * u[1]]) for u in U_4d])
y_4d_std, _, _ = gp.standardize_y(y_4d)

lml_vals = []
for ell_inert in (0.25, 0.60, 2.0, 10.0, 50.0):
    k_probe = kn.Matern(np.array([0.28, 0.35, ell_inert, ell_inert]), variance=1.0, nu=2.5)
    m_probe = gp.GP(k_probe, noise=1e-4, mean="constant", fit_noise=False).fit(U_4d, y_4d_std, optimize=False)
    lml_vals.append((ell_inert, m_probe.log_marginal_likelihood()))

assert all(lml_vals[i][1] < lml_vals[i + 1][1] for i in range(len(lml_vals) - 1))
print(
    "Log marginal likelihood vs dummy-axis lengthscale (ell_3 = ell_4):",
    [(ell_v, round(val, 3)) for ell_v, val in lml_vals],
)

# %% [markdown]
# As $\ell_3 = \ell_4$ expands from $0.25$ to $50.0$ on the 2-active / 2-inert dataset, the exact GP log marginal likelihood increases strictly monotonically at every step—confirming analytically why L-BFGS hyperparameter optimization pushes dummy lengthscales toward the upper box boundary $e^6 \approx 403.4$.
#
# > **Numerical Watch-Outs:**
# > - **Hyperparameter degrees of freedom require adequate $n_0$:** An ARD Matérn kernel with fitted noise estimates $d + 2$ hyperparameters, namely $\ell_1, \dots, \ell_d, \sigma_f^2,$ and $\sigma_\varepsilon^2$. Starting with fewer than $n_0 \approx \max(6, 2 d)$ space-filling points leaves individual coordinate gradients under-determined, risking false pruning of a genuinely active variable before any variation along it is resolved.
# > - **Upper box ceiling $\ell_j \le e^6 \approx 403.4$:** Because `GP.optimize_hyperparameters` bounds $\ln \ell_j \in [-6, 6]$, pruned lengthscales saturate at $e^6 \approx 403.4$ rather than $\infty$. On $[0, 1]$, $\ell_j = 403.4$ restricts $(u_j - u_j')^2 / \ell_j^2 \le 6.1 \times 10^{-6}$, which is already completely flat numerically; inspect inverse lengthscales $\rho_j = 1/\ell_j < 0.2$ rather than expecting unbounded numbers.
# > - **ARD cannot compress genuinely full-dimensional rough landscapes:** When every coordinate oscillates strongly across the entire box (such as 5-D Ackley), no $\ell_j$ is large, distance concentration remains active in all $d$ coordinates, and modest budgets of $N = 60$ evaluations yield gradual rather than exponential regret reduction.

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# ### Benchmarking 6-D Hartmann-6, 5-D Embedded Branin, and 5-D Ackley
#
# We now evaluate three complementary high-dimensional benchmarks:
# 1. **6-D Hartmann-6 across 6 matched random seeds** (with $d = 6$, all 6 coordinates active with heterogeneous curvatures, global minimum $f^{\ast} = -3.322368$, and budget $N = 30$ evaluations split as $n_0 = 12, T = 18$ steps): comparing ARD Bayesian optimization (`bo.optimize`, whose default kernel is ARD Matérn $5/2$ covariance), CMA-ES (`baselines.cma_es`), and uniform random search (`baselines.random_search`) across **6 seeds**.
# 2. **5-D Embedded Branin across 4 matched random seeds** (with $d = 5$, active effective dimension $d_{\text{eff}} = 2$ on $(u_1, u_2)$ and 3 completely inert axes $(u_3, u_4, u_5)$, $f^{\ast} = 0.397887$, and budget $N = 28$ evaluations split as $n_0 = 10, T = 18$ steps): comparing ARD Matérn $5/2$ (`kn.Matern(np.full(5, 0.3), 1.0, 2.5)`), isotropic Matérn $5/2$ (`kn.Matern(0.3, 1.0, 2.5)`), and uniform random search across **4 seeds**.
# 3. **5-D Ackley across 4 matched random seeds** (with $d = 5$, all 5 coordinates multimodal around a narrow central funnel at $\mathbf{x}^{\ast} = \mathbf{0}$, $f^{\ast} = 0$, and budget $N = 25$ evaluations split as $n_0 = 10, T = 15$ steps) across **4 seeds**.

# %%
n_seeds_h6 = 6
seeds_h6 = list(range(n_seeds_h6))
seeds_4 = list(range(4))


def run_bo_highd(f_obj, bounds, n_init, n_iter, rng, kernel=None, refit_every=6, n_random=500, n_starts=2):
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
    m, _, _ = bo.fit_model(U, y, kernel=kernel, noise=1e-5, fit_noise=False, rng=rng, n_starts=4)
    return {"y": y, "best_y": float(np.min(y)), "model": m}


# 1. 6-D Hartmann-6 across 6 matched seeds (30 evaluations)
h6 = bm.CATALOG["hartmann6"]
h6_runs = {
    "BO (EI, ARD Matern)": [
        run_bo_highd(h6["f"], h6["bounds"], n_init=12, n_iter=18, rng=R(100 + k))["y"]
        for k in seeds_h6
    ],
    "CMA-ES": [
        baselines.cma_es(h6["f"], h6["bounds"], 30, R(200 + k))["y"]
        for k in seeds_h6
    ],
    "Random search": [
        baselines.random_search(h6["f"], h6["bounds"], 30, R(300 + k))["y"]
        for k in seeds_h6
    ],
}

h6_table = []
for nm, ys in h6_runs.items():
    regs = np.array([float(np.min(y) - h6["fmin"]) for y in ys])
    h6_table.append((nm, float(np.median(regs)), float(np.quantile(regs, 0.25)), float(np.quantile(regs, 0.75))))

med_h6_bo = h6_table[0][1]
med_h6_cma = h6_table[1][1]
med_h6_rnd = h6_table[2][1]
assert med_h6_bo < med_h6_cma
assert med_h6_bo < med_h6_rnd

print("6-D Hartmann-6 (30 evaluations, 6 seeds per method):")
table(h6_table, ["Method", "Median simple regret", "25th pct", "75th pct"], fmt="%.4f")

# 2. 5-D Embedded Branin (2 active + 3 inert) across 4 matched seeds (28 evaluations)
fmin_br = bm.CATALOG["branin"]["fmin"]


def f_branin_embedded5(u):
    u_arr = np.asarray(u, dtype=float)
    return bm.branin([-5.0 + 15.0 * u_arr[0], 15.0 * u_arr[1]])


bounds5 = [(0.0, 1.0)] * 5
emb6_ard_results = [
    run_bo_highd(
        f_branin_embedded5,
        bounds5,
        n_init=10,
        n_iter=18,
        kernel=kn.Matern(np.full(5, 0.3), 1.0, 2.5),
        rng=R(400 + k),
    )
    for k in seeds_4
]
emb6_iso_results = [
    run_bo_highd(
        f_branin_embedded5,
        bounds5,
        n_init=10,
        n_iter=18,
        kernel=kn.Matern(0.3, 1.0, 2.5),
        rng=R(400 + k),
    )
    for k in seeds_4
]
emb6_rnd_ys = [baselines.random_search(f_branin_embedded5, bounds5, 28, R(500 + k))["y"] for k in seeds_4]

emb8_runs = {
    "ARD Matern-5/2": [r["y"] for r in emb6_ard_results],
    "Isotropic Matern-5/2": [r["y"] for r in emb6_iso_results],
    "Random search": emb6_rnd_ys,
}

emb8_table = []
for nm, ys in emb8_runs.items():
    regs = np.array([float(np.min(y) - fmin_br) for y in ys])
    emb8_table.append((nm, float(np.median(regs)), float(np.mean(regs))))

assert emb8_table[0][1] < emb8_table[1][1]
print("\n5-D Embedded Branin (2 active + 3 inert, 28 evaluations, 4 seeds per method):")
table(emb8_table, ["Surrogate / Method", "Median simple regret", "Mean simple regret"], fmt="%.4f")

# Extract median coordinate relevance rho_j = 1 / ell_j across the 4 ARD seeds
ard_ells_6d = np.array(
    [[r["model"].hyperparameters()[f"lengthscale_{j}"] for j in range(5)] for r in emb6_ard_results]
)
med_relevance_6d = np.median(1.0 / ard_ells_6d, axis=0)
assert float(np.min(med_relevance_6d[:2])) > 2.0 * float(np.max(med_relevance_6d[2:]))

# 3. 5-D Ackley (all 5 axes active and multimodal) across 4 matched seeds (25 evaluations)
ack5 = bm.CATALOG["ackley5"]
ack5_bo = [
    run_bo_highd(ack5["f"], ack5["bounds"], n_init=10, n_iter=15, refit_every=5, rng=R(600 + k))
    for k in seeds_4
]
ack5_cma = [baselines.cma_es(ack5["f"], ack5["bounds"], 25, R(700 + k)) for k in seeds_4]
ack5_rnd = [baselines.random_search(ack5["f"], ack5["bounds"], 25, R(800 + k)) for k in seeds_4]

ack5_table = [
    ("BO (EI, ARD Matern)", float(np.median([r["best_y"] for r in ack5_bo])), float(np.min([r["best_y"] for r in ack5_bo]))),
    ("CMA-ES", float(np.median([r["best_y"] for r in ack5_cma])), float(np.min([r["best_y"] for r in ack5_cma]))),
    ("Random search", float(np.median([r["best_y"] for r in ack5_rnd])), float(np.min([r["best_y"] for r in ack5_rnd]))),
]
assert ack5_table[0][1] < ack5_table[2][1]

print("\n5-D Ackley (all 5 axes active and rough, 25 evaluations, 4 seeds per method):")
table(ack5_table, ["Method", "Median best value (f* = 0)", "Best across 4 seeds"], fmt="%.4f")

# %% [markdown]
# We now render two complementary two-panel publication figures:
# - **Figure 8.1 (`ch08_distance_and_relevance`):** `(a)` Probability density concentration of normalized squared distance $\lVert \mathbf{u} - \mathbf{u}' \rVert^2 / (d/6)$ around $1$ as dimension grows from $d = 2$ to $24$; `(b)` Median fitted ARD relevance $\rho_j = 1/\ell_j$ across the **4 seeds** on 5-D embedded Branin, separating active inputs $(u_1, u_2)$ cleanly from inert inputs $(u_3, u_4, u_5)$.
# - **Figure 8.2 (`ch08_hartmann6_and_ard`):** `(a)` 6-seed simple regret trajectories (median + IQR) on 6-D Hartmann-6; `(b)` 4-seed simple regret trajectories (median + IQR) on 5-D embedded Branin for ARD versus isotropic Matérn $5/2$.

# %%
fig1, (ax1, ax2) = figure(1, 2, width=6.8, height=3.1)

for (d_val, col, ls_s) in ((2, COLORS["cerulean"], "--"), (6, COLORS["cobalt"], "-"), (24, COLORS["crimson"], "-")):
    bins = np.linspace(0.0, 2.8, 55)
    hist_vals, edges = np.histogram(dist_samples_by_d[d_val], bins=bins, density=True)
    centers = 0.5 * (edges[:-1] + edges[1:])
    ax1.plot(centers, hist_vals, ls=ls_s, color=col, lw=1.6, label=f"$d = {d_val}$")
ax1.axvline(1.0, color="#555555", ls=":", lw=1.1)
ax1.set_xlabel(r"Normalized squared distance $\|\mathbf{u} - \mathbf{u}'\|^2 / (d/6)$")
ax1.set_ylabel("Probability density")
ax1.legend(loc="upper right", fontsize=8)
panel_label(ax1, "(a)")

coord_idx = np.arange(1, 6)
bar_cols = [COLORS["crimson"] if j < 2 else COLORS["cerulean"] for j in range(5)]
ax2.bar(coord_idx, med_relevance_6d, color=bar_cols, width=0.55, edgecolor="#333333", lw=0.7)
ax2.set_xticks(coord_idx)
ax2.set_xticklabels([f"$u_{j}$" for j in coord_idx])
ax2.set_xlabel("5-D embedded Branin coordinate")
ax2.set_ylabel(r"Median relevance $\rho_j = 1/\ell_j$")
panel_label(ax2, "(b)", x=0.88, y=0.95)

show_figure(fig1, "ch08_distance_and_relevance")

fig2, (ax3, ax4) = figure(1, 2, width=6.8, height=3.1)

ev30 = np.arange(1, 31)
for nm, col, fill_c, ls_s in (
    ("BO (EI, ARD Matern)", COLORS["cobalt"], COLORS["ice"], "-"),
    ("CMA-ES", COLORS["plum"], COLORS["peach"], "--"),
    ("Random search", "#666666", None, ":"),
):
    s_h6 = dg.regret_summary(h6_runs[nm], h6["fmin"])
    ax3.semilogy(ev30, np.maximum(s_h6["median"], 1e-4), ls=ls_s, color=col, lw=1.7, label=nm)
    if fill_c is not None:
        ax3.fill_between(ev30, np.maximum(s_h6["q25"], 1e-4), np.maximum(s_h6["q75"], 1e-4), color=fill_c, alpha=0.55)
ax3.set_xlabel("Cumulative evaluations $n$")
ax3.set_ylabel("Simple regret (Hartmann-6)")
ax3.legend(loc="lower left", fontsize=7.2)
panel_label(ax3, "(a)", x=0.88, y=0.95)

ev28 = np.arange(1, 29)
for nm, col, fill_c, ls_s in (
    ("ARD Matern-5/2", COLORS["crimson"], COLORS["peach"], "-"),
    ("Isotropic Matern-5/2", COLORS["cobalt"], COLORS["ice"], "--"),
    ("Random search", "#666666", None, ":"),
):
    s_e8 = dg.regret_summary(emb8_runs[nm], fmin_br)
    ax4.semilogy(ev28, np.maximum(s_e8["median"], 1e-4), ls=ls_s, color=col, lw=1.7, label=nm)
    if fill_c is not None:
        ax4.fill_between(ev28, np.maximum(s_e8["q25"], 1e-4), np.maximum(s_e8["q75"], 1e-4), color=fill_c, alpha=0.55)
ax4.set_xlabel("Cumulative evaluations $n$")
ax4.set_ylabel("Simple regret (5-D Branin)")
ax4.legend(loc="lower left", fontsize=7.2)
panel_label(ax4, "(b)", x=0.88, y=0.95)

show_figure(fig2, "ch08_hartmann6_and_ard")

# %% [markdown]
# ### How to Read Figures 8.1 and 8.2
#
# - **Figure 8.1a (`ch08_distance_and_relevance`, left):** Plots empirical probability densities of $\lVert \mathbf{u} - \mathbf{u}' \rVert^2 / (d/6)$ for $40{,}000$ independent random pairs in $[0, 1]^d$. In $d = 2$ (cerulean dashed), pairwise distances frequently visit near-zero values where points correlate strongly. By $d = 24$ (crimson solid), the distribution sharpens around $1$ with $\text{CV} = \sqrt{7/(5 \times 24)} \approx 0.242$, illustrating why unpruned high-dimensional Euclidean spaces lack close neighbors under sparse sampling.
# - **Figure 8.1b (`ch08_distance_and_relevance`, right):** Shows the median fitted coordinate relevance $\rho_j = 1/\ell_j$ across **4 seeds** after 28 evaluations on 5-D embedded Branin. Marginal-likelihood maximization assigns high relevance with $\rho_1 \approx 1.33$ and $\rho_2 \approx 0.47$ to the two active Branin inputs (crimson bars) while collapsing $\rho_3, \rho_4, \rho_5$ near $0.0025$ (cerulean bars), recovering the 2-D active subspace automatically.
# - **Figure 8.2a (`ch08_hartmann6_and_ard`, left):** Tracks median simple regret and interquartile bands across **6 seeds** on 6-D Hartmann-6 over 30 evaluations. ARD Bayesian optimization drops well below both random search and CMA-ES (which requires hundreds of evaluations per covariance update generation to outperform surrogate methods).
# - **Figure 8.2b (`ch08_hartmann6_and_ard`, right):** Demonstrates the dramatic effect of ARD when inert variables are present: isotropic Matérn $5/2$ wastes evaluations across 3 dummy coordinates and improves only modestly over random search, whereas ARD Matérn $5/2$ prunes the dummy coordinates and converges almost as sharply as native 2-D Branin.

# %% [markdown]
# ## 5. Summary and Self-Check Questions
#
# ### Key Takeaways
# 1. **High-dimensional distance concentration degrades isotropic kernels:** In $[0, 1]^d$, $\mathbb{E}[\lVert \mathbf{u} - \mathbf{u}' \rVert^2] = d/6$ with relative spread $\sqrt{7/(5d)}$, starving fixed-lengthscale surrogates of local neighbors as $d$ exceeds 6–10.
# 2. **ARD exploits low effective dimensionality via marginal likelihood:** Assigning per-axis lengthscales $\ell_1, \dots, \ell_d$ allows marginal-likelihood maximization to silence inactive axes where $\ell_j \gg 1$ and $\rho_j = 1/\ell_j \to 0$ without manual feature screening.
# 3. **Budget planning depends on effective feature complexity, not ambient $d$ alone:** Smooth problems with $d_{\text{eff}} \le 6$ typically reach practical engineering accuracy within $10 d$ to $15 d$ evaluations under ARD, whereas full-dimensional oscillatory landscapes (5-D Ackley) require larger budgets or trust-region methods.
#
# ### Self-Check Questions
#
# > **Question 1:** After fitting an ARD Matérn $5/2$ GP on unit-normalized $[0, 1]^5$ data, you inspect `model.hyperparameters()` and find lengthscales $(\ell_1, \ell_2, \ell_3, \ell_4, \ell_5) = (0.28, 125.0, 0.41, 403.4, 0.35)$. Which process variables drive the objective, and why do $\ell_2$ and $\ell_4$ differ numerically if both are inactive?  
# > **Answer:** Variables $1, 3,$ and $5$ are active (having $\ell_j$ around 0.3–0.4, meaning substantial variation across $[0, 1]$ range), while variables $2$ and $4$ are inactive (having $\rho_2 = 0.008$ and $\rho_4 = 0.0025$ values). Once $\ell_j \gtrsim 10$ on $[0, 1]$, $(u_j - u_j')^2 / \ell_j^2 < 0.01$ everywhere, making the log-marginal-likelihood surface virtually flat for $\ln \ell_j \in [4, 6]$; L-BFGS stops wherever the projected gradient tolerance is satisfied inside that flat plateau.
#
# > **Question 2:** Why is an initial Latin-hypercube design of $n_0 = 3$ points unsafe when starting ARD Bayesian optimization in $d = 8$ dimensions?  
# > **Answer:** Fitting $8$ coordinate lengthscales plus signal variance and noise (totaling $10$ hyperparameters) to $3$ scalar observations is severely under-determined: two points that happen to differ slightly along an active axis while differing more along a dummy axis can cause L-BFGS to shrink the dummy lengthscale and prune the genuinely active axis during early iterations. Using $n_0 \approx 2 d$ space-filling initial runs prevents premature hyperparameter collapse.

# %% [markdown]
# ## 6. Exercises
#
# Complete worked solutions with quantitative verification and publication figures are available in [Worked Solutions](../solutions/08_solutions.ipynb).
#
# 1. **2-D Branin Embedded in 5-D with Three Dummy Axes:** Define $f_{5\text{D}}(\mathbf{u}) = f_{\text{Branin}}(-5 + 15 u_1, 15 u_2)$ on $[0, 1]^5$ so that coordinates $(u_3, u_4, u_5)$ are completely inert dummy axes. Using `n_init = 12, n_iter = 28` for $40$ total evaluations across 4 matched random seeds, compare ARD Matérn $5/2$ (`kn.Matern(np.full(5, 0.3), 1.0, 2.5)`) against isotropic Matérn $5/2$ (`kn.Matern(0.3, 1.0, 2.5)`). Verify quantitatively that ARD assigns strictly larger median lengthscales to all three dummy axes than to both active axes, satisfying $\min(\ell_3, \ell_4, \ell_5) > \max(\ell_1, \ell_2)$, and plot the fitted inverse lengthscales $\rho_j = 1/\ell_j$ (`sol08_ard_relevance`).
# 2. **Initial Design Allocation Under a Fixed 28-Evaluation Budget on Hartmann-6:** Across 3 matched random seeds on 6-D Hartmann-6 with total budget $N = 28$, compare three splits between initial Latin-hypercube exploration $n_0 \in \{6, 12, 20\}$ and sequential ARD EI iterations $T = 28 - n_0$. Report median and 75th-percentile simple regrets to determine the sweet spot between surrogate warm-up and sequential adaptation.
# 3. **Random Linear Subspace Embedding (REMBO-Style BO):** On the 5-D embedded Branin problem from Exercise 1 (`n_eval = 40`), draw a random $5 \times 2$ embedding matrix $\mathbf{A}$ with entries $A_{ij} \sim \mathcal{N}(0, 1/2)$ and optimize $g(\mathbf{z}) = f_{5\text{D}}(\operatorname{clip}(\mathbf{0.5} + \mathbf{A}\mathbf{z}, 0, 1))$ over $\mathbf{z} \in [-2.0, 2.0]^2$ using 2-D BO (`n_init = 6, n_iter = 34`) across 4 seeds. Compare its median regret and seed-to-seed variance against direct 5-D ARD BO and isotropic 5-D BO.
