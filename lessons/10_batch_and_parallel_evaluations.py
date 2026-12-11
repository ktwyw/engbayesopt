# %% [markdown]
# # 10 · Batch and Parallel Evaluations
#
# **Course:** *Bayesian Optimization from Scratch in Python* — Part III: Scaling Up  
# **Prerequisites:** [Chapter 05 (The Loop in One Dimension)](05_the_loop_in_one_dimension.ipynb), Gaussian process posterior covariance, Expected Improvement  
# **Estimated Study Time:** 65 minutes
#
# ---
#
# ## 1. Learning Objectives and Engineering Context
#
# High-throughput synthesis rigs run four or eight reactors concurrently, finite-element clusters evaluate a dozen candidate geometries across parallel compute nodes, and hyperparameter sweeps allocate multi-GPU worker pools simultaneously. Standard sequential Bayesian optimisation maximizes a deterministic acquisition function $\alpha(\mathbf{x} \mid \mathcal{D}_n)$ to propose a single point $\mathbf{x}_{n+1}$. Evaluating the deterministic argmax $q$ times in parallel wastes $q - 1$ workers on identical or near-identical inputs, because the acquisition surface does not change until new observations return and collapse the local posterior uncertainty.
#
# Designing an informative batch $\mathbf{X}_{1:q} = \{\mathbf{x}^{(1)}, \dots, \mathbf{x}^{(q)}\}$ requires replacing pointwise utility with a joint or sequentially conditioned utility that accounts for the epistemic uncertainty reduction each pending worker will deliver. Furthermore, when parallel workers have variable runtimes, synchronous barrier waiting leaves fast workers idle; an asynchronous queue must propose a new experiment as soon as one worker finishes while respecting all experiments still in flight.
#
# ### Learning Objectives
# By the end of this chapter, you will be able to:
# - **Conceptual & Mathematical:** Formulate multipoint Expected Improvement $(q\text{-EI})$, sequential GP fantasization (Kriging Believer and Constant Liar), and Lipschitz Local Penalization, including the below-incumbent bound $m_{\min}$ and the softplus positivity map required for signed acquisitions such as LCB.
# - **Algorithmic:** Implement joint Cholesky Monte Carlo $q\text{-EI}$ and González local penalization from scratch in NumPy and verify them against closed-form single-point limits and `engbayesopt.acquisition`.
# - **Verification & Engineering Application:** Construct well-conditioned 2-D batch acquisition maps on the Branin benchmark without ARD lengthscale collapse, quantify the information price of synchronous parallelism $(q \in \{1, 2, 4\})$, and simulate an asynchronous multi-worker queue in wall-clock time.

# %% [markdown]
# ## 2. Physical Principles and Mathematical Formulation
#
# ### 2.1 Multipoint Expected Improvement (q-EI)
# Suppose $n$ observations $\mathcal{D}_n = \{(\mathbf{x}_i, y_i)\}_{i=1}^n$ have been collected for a minimization objective $f : \mathcal{X} \subset \mathbb{R}^d \to \mathbb{R}$, with incumbent best value $f_{\min} = \min_{1 \le i \le n} y_i$ (or the minimum posterior mean under observation noise). When $q$ workers evaluate a candidate batch $\mathbf{X}_{1:q} = [\mathbf{x}^{(1)}, \dots, \mathbf{x}^{(q)}]^{\top} \in \mathbb{R}^{q \times d}$ concurrently, only the best outcome among the $q$ parallel runs improves upon the incumbent. Taking the expectation over the joint Gaussian posterior of dimension $q$, $\mathbf{f}(\mathbf{X}_{1:q}) \mid \mathcal{D}_n \sim \mathcal{N}(\boldsymbol{\mu}_n(\mathbf{X}_{1:q}), \boldsymbol{\Sigma}_n(\mathbf{X}_{1:q}))$, yields multipoint Expected Improvement (Ginsbourger, Le Riche & Carraro 2010):
#
# $$\operatorname{q-EI}(\mathbf{X}_{1:q}) = \mathbb{E}\left[\max\left(0, f_{\min} - \min_{j \in \{1,\dots,q\}} f(\mathbf{x}^{(j)})\right) \mid \mathcal{D}_n\right]$$
#
# Writing $\boldsymbol{\Sigma}_n(\mathbf{X}_{1:q}) + \varepsilon s \mathbf{I}_q = \mathbf{L}\mathbf{L}^{\top}$ via Cholesky factorization (with small scale-matched diagonal jitter $\varepsilon \approx 10^{-9}$ and $s = \max(1, \max_j k(\mathbf{x}^{(j)}, \mathbf{x}^{(j)}))$ for numerical positive definiteness when candidates approach one another), $M$ joint posterior draws $\mathbf{f}^{(m)} = \boldsymbol{\mu}_n(\mathbf{X}_{1:q}) + \mathbf{L}\mathbf{z}^{(m)}$ with $\mathbf{z}^{(m)} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_q)$ provide the unbiased Monte Carlo estimator
#
# $$\widehat{\operatorname{q-EI}}_M(\mathbf{X}_{1:q}) = \frac{1}{M}\sum_{m=1}^M \max\left(0, f_{\min} - \min_{1 \le j \le q} f_j^{(m)}\right)$$
#
# Because $\max(0, f_{\min} - \min_j f_j) = \max_j \max(0, f_{\min} - f_j)$, $q\text{-EI}$ is monotone non-decreasing and submodular-like in batch size: for any batch,
#
# $$\max_{1 \le j \le q} \operatorname{EI}(\mathbf{x}^{(j)}) \le \operatorname{q-EI}(\mathbf{X}_{1:q}) \le \sum_{j=1}^q \operatorname{EI}(\mathbf{x}^{(j)})$$
#
# Equality on the left holds when all $q$ points coincide $(\mathbf{x}^{(1)} = \dots = \mathbf{x}^{(q)})$, proving that $q$ identical copies of the EI peak yield zero marginal expected gain beyond a single evaluation.
#
# ### 2.2 Sequential Fantasization: Kriging Believer and Constant Liar
# Optimizing $\operatorname{q-EI}$ jointly over $\mathcal{X}^q \subset \mathbb{R}^{qd}$ scales poorly in dimension $qd$. Sequential greedy batch construction selects $\mathbf{x}^{(1)}, \dots, \mathbf{x}^{(q)}$ one at a time by augmenting the dataset with a fantasized target $\hat{y}^{(j)}$ after each choice $\mathbf{x}^{(j)}$:
# - **Kriging Believer (KB):** sets $\hat{y}^{(j)} = \mu_{n+j-1}(\mathbf{x}^{(j)})$, leaving the posterior mean surface unchanged while collapsing the predictive variance around $\mathbf{x}^{(j)}$ via the Gaussian Schur complement $\sigma_{n+j}^2(\mathbf{x}) = \sigma_{n+j-1}^2(\mathbf{x}) - k_{n+j-1}(\mathbf{x}, \mathbf{x}^{(j)})^2 / (\sigma_{n+j-1}^2(\mathbf{x}^{(j)}) + \sigma_{\varepsilon}^2)$.
# - **Constant Liar (CL):** sets $\hat{y}^{(j)} = c$ for a fixed constant $c \in \{y_{\min}, \bar{y}, y_{\max}\}$. Under minimization, an optimistic lie $c = y_{\min}$ lowers the local posterior mean and attracts nearby exploitation, whereas a pessimistic lie $c = y_{\max}$ raises a repulsive ridge that disperses subsequent batch points more aggressively.
#
# ### 2.3 Local Penalization and Positivity Safeguards
# Refitting or re-factoring a GP $q$ times per round can still be costly for large batches or asynchronous worker pools. González, Dai, Hennig & Lawrence (2016) replace GP conditioning with a multiplicative exclusion factor derived from Lipschitz continuity. Suppose $f$ satisfies $\lvert f(\mathbf{x}) - f(\mathbf{x}') \rvert \le L \lVert \mathbf{x} - \mathbf{x}' \rVert_2$ with global lower bound $m_{\min} \le \min_{\mathbf{x}' \in \mathcal{X}} f(\mathbf{x}')$. For any candidate $\mathbf{x}$ to attain $f(\mathbf{x}) \le m_{\min}$, every pending point $\mathbf{x}^{(j)}$ must satisfy $f(\mathbf{x}^{(j)}) - L\lVert \mathbf{x} - \mathbf{x}^{(j)} \rVert_2 \le m_{\min}$, meaning $\mathbf{x}$ must lie outside the exclusion ball $B(\mathbf{x}^{(j)}, R_j)$ of random radius $R_j = (f(\mathbf{x}^{(j)}) - m_{\min})/L$. Under $f(\mathbf{x}^{(j)}) \mid \mathcal{D}_n \sim \mathcal{N}(\mu(\mathbf{x}^{(j)}), \sigma^2(\mathbf{x}^{(j)}))$, the probability $P(\lVert \mathbf{x} - \mathbf{x}^{(j)} \rVert_2 \ge R_j \mid \mathcal{D}_n)$ defines the local penalizer:
#
# $$\varphi(\mathbf{x}; \mathbf{x}^{(j)}) = \Phi\left(\frac{L\lVert \mathbf{x} - \mathbf{x}^{(j)} \rVert_2 - (\mu(\mathbf{x}^{(j)}) - m_{\min})}{\sigma(\mathbf{x}^{(j)})}\right), \qquad \widetilde{\alpha}(\mathbf{x}) = g(\alpha(\mathbf{x})) \prod_{j=1}^{k} \varphi(\mathbf{x}; \mathbf{x}^{(j)})$$
#
# where $\Phi$ is the standard normal cumulative distribution function. Two mathematical safeguards are essential for robustness:
# 1. **Strictly positive exclusion radii $(m_{\min} < \min_j \mu(\mathbf{x}^{(j)}))$:** The deterministic center radius is $r_j = (\mu(\mathbf{x}^{(j)}) - m_{\min})/L$. If $m_{\min}$ were set naively to the observed incumbent $y_{\min}$, any promising pending point with $\mu(\mathbf{x}^{(j)}) < y_{\min}$ would produce $\mu(\mathbf{x}^{(j)}) - m_{\min} \le 0$, collapsing $r_j \to 0$ and leaving $\varphi(\mathbf{x}^{(j)}; \mathbf{x}^{(j)}) = \Phi(0) = 0.5$. Setting $m_{\min}$ below both the observed minimum and the lower confidence bound $\mu(\mathbf{x}) - 2\max(\sigma(\mathbf{x}), 0.05)$ over observed and pending points guarantees $r_j > 0$.
# 2. **Monotone positivity mapping $g(\cdot)$ for real-valued acquisitions:** Because $\varphi(\mathbf{x}; \mathbf{x}^{(j)}) \in (0, 1]$, direct multiplication $\alpha(\mathbf{x})\varphi(\mathbf{x})$ only penalizes points where $\alpha(\mathbf{x}) > 0$. Acquisitions such as $\operatorname{EI}$ and $\operatorname{PI}$ are already non-negative $(g(u) = \max(u, 0))$, whereas negated Lower Confidence Bound $\alpha_{\text{LCB}}(\mathbf{x}) = -(\mu(\mathbf{x}) - \kappa\sigma(\mathbf{x}))$ takes negative values whenever $\mu(\mathbf{x}) > \kappa\sigma(\mathbf{x})$. Multiplying a negative value by $\varphi \ll 1$ shifts it *upward* toward zero, creating a spurious local maximum right on top of the pending point. Applying the smooth strictly positive softplus transform $g(u) = \ln(1 + e^u)$ preserves the exact unpenalized ordering while ensuring $g(\alpha_{\text{LCB}}(\mathbf{x})) > 0$ everywhere.
#
# | Symbol | Meaning | Units / Domain |
# | :--- | :--- | :--- |
# | $q$ | Synchronous batch size or active parallel worker count | Dimensionless integer $(q \ge 1)$ |
# | $\mathbf{X}_{1:q}$ | Candidate batch matrix $[\mathbf{x}^{(1)}, \dots, \mathbf{x}^{(q)}]^{\top}$ | $[0, 1]^{q \times d}$ (unit cube) or $\mathcal{X}^q$ |
# | $f_{\min}$ | Current incumbent objective value (standardized or physical) | Objective units |
# | $L$ | Estimated Lipschitz constant $\max_{\mathbf{u}} \lVert \nabla \mu_n(\mathbf{u}) \rVert_2$ | Standardized objective per unit-cube distance |
# | $m_{\min}$ | Conservative lower bound on $\min_{\mathbf{u}} f(\mathbf{u})$ ensuring $r_j > 0$ | Standardized objective units |
# | $r_j, s_j$ | Exclusion ball radius $(\mu(\mathbf{x}^{(j)}) - m_{\min})/L$ and boundary width $\sigma(\mathbf{x}^{(j)})/L$ | Unit-cube Euclidean distance |
# | $\varphi(\mathbf{x}; \mathbf{x}^{(j)})$ | Local penalizer factor in $(0, 1]$ around pending point $\mathbf{x}^{(j)}$ | Dimensionless probability |
# | $g(u)$ | Positivity map: $\max(u, 0)$ for EI/PI; $\ln(1 + e^u)$ for negated LCB | Strictly non-negative utility |

# %% [markdown]
# ## 3. Inside the Algorithm: Step-by-Step Verification and Numerical Watch-Outs
#
# Before invoking `bayesopt.maximize_acquisition` with `pending` points, we implement joint Cholesky Monte Carlo $q\text{-EI}$ and González local penalization directly in NumPy on a 12-point Latin hypercube GP fit of the 2-D Branin function. We verify three invariants:
# 1. For $q = 1$, Monte Carlo $q\text{-EI}$ converges to analytic single-point Expected Improvement within sampling error $O(M^{-1/2})$, and for $q = 4$ matches `acquisition.q_ei_mc` identically under a shared random seed.
# 2. Evaluating four near-duplicate copies of the EI peak adds negligible joint improvement compared to a diversified 4-point batch, while the diversified batch satisfies the submodular sandwich $\max_j \operatorname{EI}(\mathbf{x}^{(j)}) < \operatorname{q-EI}(\mathbf{X}_{1:4}) < \sum_j \operatorname{EI}(\mathbf{x}^{(j)})$.
# 3. Our from-scratch local penalizer matches `acquisition.local_penalizer` to machine precision $(< 10^{-12})$, and applying `np.logaddexp(0.0, u)` prevents the sign-inversion pathology when penalizing negative LCB utilities.
#
# > **Numerical Watch-Outs:**
# > - **ARD lengthscale collapse on very small initial designs:** Fitting an anisotropic 2-D Matérn-5/2 kernel on $n \le 8$ points can collapse one ARD lengthscale to $\ell_k \ll 0.05$ or stretch the other to $\ell_k \gg 5$, turning 2-D acquisition contours into 1-D stripes. Using $n_{\text{init}} \ge 12$ Latin hypercube points in 2-D stabilizes both ARD lengthscales.
# > - **Covariance singularity for near-duplicate batch points:** When two rows of $\mathbf{X}_{1:q}$ approach within $10^{-7}$, $\boldsymbol{\Sigma}_n(\mathbf{X}_{1:q})$ becomes numerically rank-deficient; symmetrizing $\boldsymbol{\Sigma}_n$ and adding scale-matched diagonal jitter $10^{-9} \max(1, \sigma_f^2) \mathbf{I}_q$ before `np.linalg.cholesky` prevents `LinAlgError`.
# > - **Signed acquisition inversion:** Never multiply raw negated LCB $\alpha_{\text{LCB}}(\mathbf{x}) = -\mu(\mathbf{x}) + \kappa\sigma(\mathbf{x})$ by $\varphi(\mathbf{x}) \in (0, 1]$ without first mapping $\mathbb{R} \to (0, \infty)$ via softplus `np.logaddexp(0.0, val)`.

# %%
from engbayesopt import acquisition as acq, bayesopt as bo, benchmarks as bm, special

branin_spec = bm.CATALOG["branin"]
U_init = bo.initial_design(12, 2, R(4))
X_init = bm.from_unit(U_init, branin_spec["bounds"])
y_init = np.array([branin_spec["f"](x) for x in X_init])

gp_model, y_mu, y_sd = bo.fit_model(U_init, y_init, rng=R(4))
hp = gp_model.hyperparameters()
best_s = float((y_init.min() - y_mu) / y_sd)

# Verify well-conditioned 2-D ARD lengthscales on the 12-point Latin hypercube
assert 0.15 < hp["lengthscale_0"] < 1.5 and 0.15 < hp["lengthscale_1"] < 1.5


def q_ei_scratch(model, U_batch, best_val, rng, n_mc=512, jitter=1e-9):
    """Joint posterior Cholesky Monte Carlo q-EI from scratch."""
    Ub = np.atleast_2d(np.asarray(U_batch, float))
    pred = model.predict(Ub, full_cov=True)
    cov = 0.5 * (pred["cov"] + pred["cov"].T)
    scale = max(1.0, float(np.max(model.kernel.diag(Ub))), float(np.max(np.diag(cov))))
    L_chol = np.linalg.cholesky(cov + (jitter * scale) * np.eye(len(Ub)))
    Z = rng.standard_normal((len(Ub), n_mc))
    draws = pred["mean"] + (L_chol @ Z).T
    return float(np.mean(np.maximum(best_val - np.min(draws, axis=1), 0.0)))


def local_penalizer_scratch(U_pending, u_cand, lipschitz, model, m_min):
    """Gonzalez et al. (2016) local penalizer from scratch."""
    Up = np.atleast_2d(np.asarray(U_pending, float))
    pred_p = model.predict(Up)
    L_safe = max(float(lipschitz), 1e-9)
    u_vec = np.asarray(u_cand, float).ravel()
    phi_prod = 1.0
    for uj, mj, sj in zip(Up, pred_p["mean"], pred_p["std"]):
        r_j = max(float(mj) - m_min, 0.0) / L_safe
        s_j = max(float(sj), 1e-6) / L_safe
        dist = float(np.linalg.norm(u_vec - uj.ravel()))
        phi_prod *= float(special.norm_cdf((dist - r_j) / max(s_j, 1e-9)))
    return float(phi_prod)


# 1. Verify q=1 MC q-EI against analytic EI and exact match with library q_ei_mc
U_pool = R(11).random((1500, 2))
p_pool = gp_model.predict(U_pool)
ei_pool = acq.expected_improvement(p_pool["mean"], p_pool["std"], best_s)
u_peak = U_pool[int(np.argmax(ei_pool))]

ei_exact_1 = float(ei_pool.max())
qei_mc_1 = q_ei_scratch(gp_model, u_peak[None, :], best_s, R(21), n_mc=30000)
assert abs(qei_mc_1 - ei_exact_1) < 5e-3

# Compare 4 near-duplicates at the EI peak vs a diversified 4-point batch
near_4 = U_pool[np.argsort(np.linalg.norm(U_pool - u_peak, axis=1))[:4]]
L_est = acq.estimate_lipschitz(gp_model, [(0.0, 1.0)] * 2, R(4))
batch_lp = []
for step_idx in range(4):
    pend_arr = np.array(batch_lp) if batch_lp else None
    step_res = bo.maximize_acquisition(
        gp_model, 2, R(10 + step_idx), "ei", best_s, pending=pend_arr, lipschitz=L_est
    )
    batch_lp.append(step_res["x"])
B_lp = np.array(batch_lp)

qei_near = q_ei_scratch(gp_model, near_4, best_s, R(99), n_mc=8192)
qei_div_scratch = q_ei_scratch(gp_model, B_lp, best_s, R(99), n_mc=8192)
qei_div_lib = acq.q_ei_mc(gp_model, B_lp, best_s, R(99), n_mc=8192)
ei_each = acq.expected_improvement(gp_model.predict(B_lp)["mean"], gp_model.predict(B_lp)["std"], best_s)

assert abs(qei_div_scratch - qei_div_lib) < 1e-12
assert qei_div_scratch > 1.25 * qei_near
assert float(np.max(ei_each)) < qei_div_scratch < float(np.sum(ei_each))

# 2. Verify local penalizer to machine precision and check softplus LCB safeguard
pt_obs = gp_model.predict(gp_model.X)
pt_pend = gp_model.predict(B_lp)
m_min_val = min(
    float(np.min(gp_model.y)),
    float(np.min(pt_obs["mean"] - 2.0 * np.maximum(pt_obs["std"], 0.05))),
    float(np.min(pt_pend["mean"] - 2.0 * np.maximum(pt_pend["std"], 0.05))),
)
max_lp_diff = max(
    abs(
        local_penalizer_scratch(B_lp, u_test, L_est, gp_model, m_min_val)
        - acq.local_penalizer(B_lp, u_test, L_est, gp_model, m_min=m_min_val)
    )
    for u_test in U_pool[:40]
)
assert max_lp_diff < 1e-12

# Demonstrate why negative negated-LCB values invert without softplus
u_bad = U_pool[int(np.argmax(p_pool["mean"] - 0.5 * p_pool["std"]))]
p_bad = gp_model.predict(u_bad[None, :])
neg_lcb_val = float(-acq.lower_confidence_bound(p_bad["mean"], p_bad["std"], beta=0.5)[0])
phi_at_bad = local_penalizer_scratch(u_bad[None, :], u_bad, L_est, gp_model, m_min_val)
assert neg_lcb_val < 0.0 and phi_at_bad < 0.5
assert neg_lcb_val * phi_at_bad > neg_lcb_val  # naive product artificially INCREASES negative utility
softplus_lcb = float(np.logaddexp(0.0, neg_lcb_val))
assert softplus_lcb * phi_at_bad < softplus_lcb  # softplus product strictly penalizes pending point

print(
    f"ARD lengthscales: l1={hp['lengthscale_0']:.3f}, l2={hp['lengthscale_1']:.3f} | "
    f"Lipschitz L={L_est:.2f}, m_min={m_min_val:.3f}"
)
print(
    f"q=1 EI exact={ei_exact_1:.4f} vs MC={qei_mc_1:.4f} | "
    f"q=4 near-copies q-EI={qei_near:.4f} vs Local-Penalization batch q-EI={qei_div_lib:.4f}"
)
print(f"Max |scratch - library| local penalizer discrepancy: {max_lp_diff:.2e}")

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# We now visualize how local penalization reshapes the 2-D Branin Expected Improvement landscape in physical coordinates $x_1 \in [-5, 10]$ and $x_2 \in [0, 15]$ across a batch of $q = 4$ proposals (Figure 1), and then compare synchronous batch execution $(q \in \{1, 2, 4\})$ against an asynchronous 3-worker discrete-event queue with heterogeneous worker runtimes $\Delta t \sim \mathcal{U}(0.5, 2.0)$ hours (Figure 2).

# %%
n_grid = 55
x1_vec = np.linspace(branin_spec["bounds"][0][0], branin_spec["bounds"][0][1], n_grid)
x2_vec = np.linspace(branin_spec["bounds"][1][0], branin_spec["bounds"][1][1], n_grid)
XX1, XX2 = np.meshgrid(x1_vec, x2_vec)
X_grid = np.column_stack([XX1.ravel(), XX2.ravel()])
U_grid = bm.to_unit(X_grid, branin_spec["bounds"])

pred_grid = gp_model.predict(U_grid)
ei_unpen = acq.expected_improvement(pred_grid["mean"], pred_grid["std"], best_s)
pen_grid = np.array([acq.local_penalizer(B_lp, u_g, L_est, gp_model, m_min=m_min_val) for u_g in U_grid])
ei_pen = ei_unpen * pen_grid

log_ei_unpen = np.log10(ei_unpen + 1e-8).reshape(XX1.shape)
log_ei_pen = np.log10(ei_pen + 1e-8).reshape(XX1.shape)
X_batch_phys = bm.from_unit(B_lp, branin_spec["bounds"])

levels = np.linspace(-6.0, 0.0, 19)
pill_bbox = {"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "none", "alpha": 0.86}
fig, axes = figure(1, 2, width=7.2, height=3.2)

cf0 = axes[0].contourf(XX1, XX2, log_ei_unpen, levels=levels, cmap=JOSEY_CMAP, extend="both")
axes[0].scatter(
    X_init[:, 0], X_init[:, 1], c="white", edgecolor="black", s=26, lw=0.8, zorder=3, clip_on=False, label="12 LHS obs."
)
axes[0].scatter(
    X_batch_phys[0, 0], X_batch_phys[0, 1], marker="*", c=COLORS["carmine"], edgecolor="white",
    s=120, lw=0.7, zorder=4, clip_on=False, label="Batch point 1",
)
cb0 = fig.colorbar(cf0, ax=axes[0], pad=0.02)
cb0.set_ticks([-6, -4, -2, 0])
cb0.set_label(r"$\log_{10}(\mathrm{EI} + 10^{-8})$")
axes[0].set_xlabel(r"$x_1$ (physical coordinate)")
axes[0].set_ylabel(r"$x_2$ (physical coordinate)")
axes[0].set_title("Unpenalized Expected Improvement")
axes[0].legend(loc="upper right", fontsize=7.8)
panel_label(axes[0], "(a)", bbox=pill_bbox)

cf1 = axes[1].contourf(XX1, XX2, log_ei_pen, levels=levels, cmap=JOSEY_CMAP, extend="both")
axes[1].scatter(
    X_init[:, 0], X_init[:, 1], c="white", edgecolor="black", s=26, lw=0.8, zorder=3, clip_on=False, label="12 LHS obs."
)
axes[1].scatter(
    X_batch_phys[:, 0], X_batch_phys[:, 1], marker="D", c=COLORS["carmine"], edgecolor="white",
    s=46, lw=0.8, zorder=4, clip_on=False, label="Pending batch (q=4)",
)
for idx_b, (bx, by) in enumerate(X_batch_phys, start=1):
    dx_off = -0.75 if bx > 8.0 else 0.35
    dy_off = 0.45 if by < 12.0 else -0.95
    axes[1].annotate(
        str(idx_b), (bx, by), xytext=(bx + dx_off, by + dy_off),
        fontsize=8.5, fontweight="bold", color="black",
    )
cb1 = fig.colorbar(cf1, ax=axes[1], pad=0.02)
cb1.set_ticks([-6, -4, -2, 0])
cb1.set_label(r"$\log_{10}(\widetilde{\mathrm{EI}} + 10^{-8})$")
axes[1].set_xlabel(r"$x_1$ (physical coordinate)")
axes[1].set_ylabel(r"$x_2$ (physical coordinate)")
axes[1].set_title("Penalized EI After Selecting q = 4")
axes[1].legend(loc="upper right", fontsize=7.8)
panel_label(axes[1], "(b)", bbox=pill_bbox)

show_figure(fig, "ch10_batch_penalization")

# %%
import heapq

# Synchronous parallelism price across 4 seeds at fixed 32 total evaluations (8 init + 24 BO)
sync_rows = []
sync_trajectories = {}
for q_size in (1, 2, 4):
    n_rounds = 24 // q_size
    regret_curves = []
    for s_idx in range(4):
        res_q = bo.optimize(
            branin_spec["f"], branin_spec["bounds"],
            n_init=8, n_iter=n_rounds, rng=R(100 + s_idx), batch=q_size, refit_every=4,
        )
        regret_curves.append(bo.simple_regret(res_q["y"], branin_spec["fmin"]))
    arr_reg = np.array(regret_curves)
    sync_trajectories[q_size] = np.median(arr_reg, axis=0)
    sync_rows.append((q_size, n_rounds, 8 + 24, float(np.median(arr_reg[:, -1])), float(np.percentile(arr_reg[:, -1], 75) - np.percentile(arr_reg[:, -1], 25))))

table(sync_rows, ["batch q", "rounds", "total evals", "median regret", "IQR regret"], fmt="%.4f")


def run_async_workers(seed, n_workers=3, n_init=8, n_evals_bo=24):
    """Discrete-event simulation of asynchronous multi-worker BO using local penalization."""
    rng = R(seed)
    U_obs = bo.initial_design(n_init, 2, rng)
    y_obs = np.array([branin_spec["f"](bm.from_unit(u, branin_spec["bounds"])) for u in U_obs])
    t_clock = 0.0
    event_q = []
    pending_u = []
    launched = 0
    wall_log = [(0.0, float(y_obs.min() - branin_spec["fmin"]))]

    m_cur, mu_cur, sd_cur = bo.fit_model(U_obs, y_obs, rng=rng, n_starts=2)
    while len(y_obs) < n_init + n_evals_bo:
        while len(event_q) < n_workers and launched < n_evals_bo:
            if launched % 3 == 0:
                m_cur, mu_cur, sd_cur = bo.fit_model(U_obs, y_obs, rng=rng, n_starts=2)
            else:
                ys_tmp, mu_cur, sd_cur = engbayesopt.gp.standardize_y(y_obs)
                m_cur.fit(U_obs, ys_tmp, optimize=False)
            bs_cur = float((y_obs.min() - mu_cur) / sd_cur)
            pend_arr = np.array(pending_u) if pending_u else None
            L_cur = acq.estimate_lipschitz(m_cur, [(0.0, 1.0)] * 2, rng, n=150) if pend_arr is not None else None
            prop = bo.maximize_acquisition(
                m_cur, 2, rng, "ei", bs_cur, n_random=250, n_starts=2, pending=pend_arr, lipschitz=L_cur
            )
            dur = float(rng.uniform(0.5, 2.0))
            heapq.heappush(event_q, (t_clock + dur, launched, prop["x"]))
            pending_u.append(prop["x"])
            launched += 1

        t_done, _, u_done = heapq.heappop(event_q)
        t_clock = t_done
        pending_u = [p for p in pending_u if not np.allclose(p, u_done)]
        y_new = branin_spec["f"](bm.from_unit(u_done, branin_spec["bounds"]))
        U_obs = np.vstack([U_obs, u_done])
        y_obs = np.r_[y_obs, y_new]
        wall_log.append((t_clock, float(y_obs.min() - branin_spec["fmin"])))
    return np.array(wall_log)


async_log = run_async_workers(seed=7, n_workers=3, n_init=8, n_evals_bo=24)
# Compare with sequential (1 worker) experiencing identical mean task duration 1.25 h
seq_rng = R(7)
seq_res = bo.optimize(branin_spec["f"], branin_spec["bounds"], n_init=8, n_iter=24, rng=R(100), batch=1, refit_every=4)
seq_times = np.cumsum(np.r_[0.0, seq_rng.uniform(0.5, 2.0, 24)])
seq_regret = bo.simple_regret(seq_res["y"][7:], branin_spec["fmin"])

assert async_log[-1, 0] < 0.45 * seq_times[-1]
assert async_log[-1, 1] < 0.05

fig, axes = figure(1, 2, width=7.0, height=2.9)
cols_q = palette(3)
eval_axis = np.arange(1, 33)
for col, (q_size, med_curve) in zip(cols_q, sync_trajectories.items()):
    axes[0].semilogy(eval_axis, np.maximum(med_curve, 1e-5), lw=1.8, color=col, label=f"Batch q = {q_size}")
axes[0].axvline(8.5, color="#666666", ls="--", lw=0.9)
axes[0].set_xlabel("Cumulative function evaluations")
axes[0].set_ylabel(r"Median simple regret $y_{\min} - f^{\ast}$")
axes[0].set_title("Information Price of Parallelism")
axes[0].legend(loc="upper right")
panel_label(axes[0], "(a)", x=0.04, y=0.14)

axes[1].step(seq_times, np.maximum(seq_regret, 1e-5), where="post", color=COLORS["cobalt"], lw=1.7, label="Sequential (1 worker)")
axes[1].step(async_log[:, 0], np.maximum(async_log[:, 1], 1e-5), where="post", color=COLORS["crimson"], lw=1.8, label="Asynchronous (3 workers)")
axes[1].set_yscale("log")
axes[1].set_ylim(1e-3, 40.0)
axes[1].set_xlabel("Wall-clock time (h)")
axes[1].set_ylabel(r"Simple regret $y_{\min} - f^{\ast}$")
axes[1].set_title("Wall-Clock Speedup Under Asynchrony")
axes[1].legend(loc="upper right")
panel_label(axes[1], "(b)", x=0.04, y=0.14)

show_figure(fig, "ch10_parallel_regret")
print(
    f"Asynchronous 3-worker wall-clock completion: {async_log[-1, 0]:.2f} h "
    f"(vs {seq_times[-1]:.2f} h sequential), final regret = {async_log[-1, 1]:.4f}"
)

# %% [markdown]
# ### How to Read Figures 1 and 2
# - **Figure 1 (`ch10_batch_penalization`):** Both panels show exact 2-D GP acquisition contours over physical Branin coordinates $x_1 \in [-5, 10]$ and $x_2 \in [0, 15]$ fitted to the same 12-point Latin hypercube (open white circles). Panel **(a)** plots $\log_{10}(\operatorname{EI}(\mathbf{x}) + 10^{-8})$ prior to batch penalization, with the red star marking the first batch proposal $\mathbf{x}^{(1)}$. Panel **(b)** plots $\log_{10}(\widetilde{\operatorname{EI}}(\mathbf{x}) + 10^{-8})$ after multiplying by $\prod_{j=1}^4 \varphi(\mathbf{x}; \mathbf{x}^{(j)})$ for all four chosen batch points (numbered diamonds 1–4): each pending candidate carves a smooth low-acquisition exclusion basin of radius $r_j = (\mu(\mathbf{x}^{(j)}) - m_{\min})/L$, forcing subsequent proposals into distinct Branin valleys rather than piling onto point 1.
# - **Figure 2 (`ch10_parallel_regret`):** Panel **(a)** plots median simple regret across 4 random seeds against *evaluation count* after the 8-point initial design (vertical dashed line): at fixed evaluation count, $q = 1$ achieves slightly lower regret per evaluation than $q = 4$ because every sequential query benefits from the immediate posterior update of its predecessor. Panel **(b)** plots simple regret against *wall-clock hours* when evaluation durations vary randomly over $[0.5, 2.0]\text{ h}$: three asynchronous workers guided by local penalization finish 24 sequential queries in less than 45% of the single-worker wall-clock time while reaching $< 10^{-2}$ simple regret.

# %% [markdown]
# ## 5. Summary and Self-Check Questions
#
# ### Key Takeaways
# 1. **Redundancy vs. joint utility:** Selecting the top $q$ points of a single acquisition surface clusters evaluations inside a single correlation length $\ell$. True parallel expected improvement $\operatorname{q-EI}(\mathbf{X}_{1:q})$ rewards batches whose joint posterior distribution maximizes $\mathbb{E}[\max(0, f_{\min} - \min_j f(\mathbf{x}^{(j)}))]$.
# 2. **Fantasization vs. local penalization:** Kriging Believer and Constant Liar update the GP Cholesky factor with fantasized targets $\hat{y}^{(j)}$, whereas González local penalization avoids GP refits altogether by multiplying a strictly positive utility by $\varphi(\mathbf{x}; \mathbf{x}^{(j)}) = \Phi((L\lVert \mathbf{x} - \mathbf{x}^{(j)}\rVert_2 - (\mu(\mathbf{x}^{(j)}) - m_{\min}))/\sigma(\mathbf{x}^{(j)}))$.
# 3. **Asynchronous scalability:** Conditioning local penalization on the currently active worker set `pending` naturally handles variable evaluation times without barrier synchronization stalls.
#
# ### Self-Check Questions
# > **Question 1:** Why does setting $m_{\min} = y_{\min}$ fail when a pending point $\mathbf{x}^{(j)}$ has predictive mean $\mu(\mathbf{x}^{(j)}) < y_{\min}$ and small predictive uncertainty $\sigma(\mathbf{x}^{(j)})$?  
# > **Answer:** When $\mu(\mathbf{x}^{(j)}) \le m_{\min}$, the exclusion radius $r_j = \max(\mu(\mathbf{x}^{(j)}) - m_{\min}, 0)/L$ vanishes. At $\mathbf{x} = \mathbf{x}^{(j)}$, $\varphi(\mathbf{x}^{(j)}; \mathbf{x}^{(j)}) = \Phi(0) = 0.5$, and for any $\lVert \mathbf{x} - \mathbf{x}^{(j)} \rVert_2$ slightly larger than $\sigma(\mathbf{x}^{(j)})/L$, $\varphi$ rebounds rapidly toward $1$, allowing the next worker in the same batch to re-select virtually the same point. Setting $m_{\min}$ below the lower confidence envelope keeps $\mu(\mathbf{x}^{(j)}) - m_{\min} > 0$ and $r_j > 0$.
#
# > **Question 2:** Why does negated LCB $\alpha(\mathbf{x}) = -\mu(\mathbf{x}) + \kappa\sigma(\mathbf{x})$ require the softplus map $g(u) = \ln(1 + e^u)$ prior to multiplying by $\varphi(\mathbf{x}) \in (0, 1]$, whereas $\operatorname{EI}(\mathbf{x})$ does not?  
# > **Answer:** $\operatorname{EI}(\mathbf{x}) \ge 0$ everywhere, so multiplying by $\varphi \in (0, 1]$ monotonically lowers utility near pending points. By contrast, $\alpha_{\text{LCB}}(\mathbf{x}) = -\mu(\mathbf{x}) + \kappa\sigma(\mathbf{x})$ can be negative across much of the domain; multiplying a negative number such as ${-2.0}$ by $\varphi = 0.01$ produces ${-0.02 > -2.0}$, turning the penalized exclusion zone into an artificial local maximum. Softplus maps $\mathbb{R} \to (0, \infty)$ monotonically, restoring valid multiplicative suppression.

# %% [markdown]
# ## 6. Exercises
#
# Complete worked solutions with self-verifying assertions and figures are provided in [Worked Solutions](../solutions/10_solutions.ipynb).
#
# 1. **Price of Parallelism on 3-D Hartmann:** Run `bayesopt.optimize` (`refit_every=4`) on `benchmarks.CATALOG["hartmann3"]` at fixed total budget $N = 24$ evaluations (using $n_{\text{init}} = 8$ plus $16 / q$ feedback rounds) for batch sizes $q \in \{2, 4, 8\}$ across 3 random seeds (`R(100)` through `R(102)`). Quantify how median simple regret scales with $q$ vs. number of feedback rounds $16 / q$.
# 2. **Constant Liar Variants (`min`, `mean`, `max`):** Implement a batch-of-4 sequential fantasizer on 2-D Branin (with $n_{\text{init}} = 8$, 4 rounds of $q = 4$, and 24 total evaluations) comparing optimistic Constant Liar $(\hat{y} = y_{\min})$, Kriging Believer $(\hat{y} = \mu(\mathbf{x}^{(j)}))$, and pessimistic Constant Liar $(\hat{y} = y_{\max})$ across 8 seeds (`R(200)` through `R(207)`), keeping kernel hyperparameters fixed within each inner fantasy round (`optimize=False`). Compare median final regret and mean within-batch minimum pairwise distance.
# 3. **Joint Cholesky Monte Carlo $q\text{-EI}$ and Correlation Monotonicity:** Implement joint posterior Monte Carlo $q\text{-EI}$ from scratch for a two-point batch $\mathbf{X}_{1:2} = [\mathbf{x}^{(1)}, \mathbf{x}^{(2)}]^{\top}$ on a fitted 1-D Forrester GP. Sweep $\mathbf{x}^{(2)}$ through $\mathbf{x}^{(1)}$ and verify quantitatively that $\operatorname{q-EI}(\{\mathbf{x}^{(1)}, \mathbf{x}^{(1)}\}) = \operatorname{EI}(\mathbf{x}^{(1)})$ when the two points coincide and approaches $\operatorname{EI}(\mathbf{x}^{(1)}) + \operatorname{EI}(\mathbf{x}^{(2)})$ only when posterior correlation vanishes and improvement events rarely overlap.
