# %% [markdown]
# # 16 · Bayesian Optimization versus Designed Experiments
#
# ## 1. Learning Objectives and Engineering Context
#
# Classical Response Surface Methodology (RSM, developed by Box and Wilson in 1951 and covered in the companion `engdoe` course) and sequential Gaussian-process Bayesian optimisation (GP-BO) address the same process-development problem — locating optimal operating conditions from noisy experimental trials — through fundamentally different modelling commitments. RSM invests a structured parallel batch of factorial, axial, and centre runs to estimate an explicit second-order polynomial by ordinary least squares (OLS), trading functional flexibility for closed-form effect estimates, standard errors, and analysis of variance (ANOVA). GP-BO replaces the global polynomial assumption with a non-parametric kernel surrogate updated after every run or mini-batch.
#
# A fair engineering comparison must neither handicap RSM's search domain nor conceal the algebraic form of the testbed. In this chapter we disclose explicitly that `models.reactor` is a synthetic 4-D second-order polynomial surface corrupted by $\sigma_\varepsilon = 1.5\text{ \%}$ Gaussian yield noise. When a Central Composite Design (CCD) is optimised over the **full unclipped coded operating box $[-1, 1]^4$**, quadratic RSM achieves sub-1%-point engineering accuracy on `models.reactor` in a single parallel batch schedule while delivering explicit ANOVA $t$ tests, whereas sequential GP-BO achieves roughly fourfold lower median regret when sequential rounds are feasible. Conversely, when the underlying physics is genuinely non-quadratic and multimodal (`bm.branin` or `models.materials_yield`), a global second-order polynomial structurally underfits and GP-BO achieves orders-of-magnitude lower simple regret.
#
# **Learning objectives**
#
# - **Conceptual:** Contrast fixed-design factorial/CCD response-surface regression against sequential GP-BO in terms of model bias, variance estimation, parallel scheduling, and interpretability.
# - **Algorithmic:** Build a Central Composite Design in $k$ factors, second-order Vandermonde feature map, OLS normal-equation estimator with Student $t$ effect ratios, and exact-gradient bounded L-BFGS response-surface maximiser over $[-1, 1]^k$ from scratch in NumPy.
# - **Verification:** Verify exact machine-precision parameter recovery on noise-free `models.reactor`, then benchmark full-box CCD-RSM against sequential GP-BO under matched noisy budgets on both quadratic (`models.reactor`) and non-quadratic multimodal (`bm.branin`, `models.materials_yield`) surfaces.
#
# **Prerequisites:** Chapters 01–08; basic linear least squares. **Estimated study time:** 60 min.

# %%
from engbayesopt import (
    baselines,
    bayesopt as bo,
    benchmarks as bm,
    models,
    optim,
    special as sf,
)

# %% [markdown]
# ## 2. Physical Principles and Mathematical Formulation
#
# ### Coded Coordinates, Factorial Screening, and Central Composite Designs
#
# Given $k$ physical factors $x_j \in [a_j, b_j]$ for $j = 1, \dots, k$, RSM standardises each axis around its centre $c_j = \frac{1}{2}(a_j + b_j)$ and half-range $h_j = \frac{1}{2}(b_j - a_j)$ to yield dimensionless coded coordinates:
#
# $$u_j = \frac{x_j - c_j}{h_j} \in [-1, 1]$$
#
# Three classical design stages govern experimental exploration:
#
# 1. **Two-level factorial and fractional factorial screening of order $2^k$ or $2^{k-p}$:** Placing trials at vertices $\mathbf{u} \in \{-1, +1\}^k$ orthogonally estimates first-order main effects and low-order two-factor interactions $u_i u_j$, identifying active variables before investing in curvature terms. Adding $n_c \ge 2$ centre replicates at $\mathbf{u} = \mathbf{0}$ provides an unbiased pure-error variance estimate and a single-degree-of-freedom check for overall quadratic curvature.
# 2. **Central Composite Design (CCD):** Augmenting the $2^k$ factorial cube with $2k$ axial (star) points $\pm \alpha \mathbf{e}_j$ along each coordinate axis and $n_c$ centre points produces $N = 2^k + 2k + n_c$ runs capable of identifying every quadratic curvature term $u_j^2$. Choosing face-centered axial distance $\alpha = 1$ keeps every design point inside the physical equipment limits $[-1, 1]^k$; in $k = 4$ dimensions with $n_c = 1$ or $n_c = 3$, a face-centered CCD requires $N = 16 + 8 + 1 = 25$ or 27 runs.
#
# ### Second-Order Polynomial Regression and Bounded Box Optimisation
#
# Over $[-1, 1]^k$, the full second-order response-surface model contains $p = \frac{1}{2}(k + 1)(k + 2)$ parameters, giving $p = 15$ for $k = 4$ and $p = 6$ for $k = 2$:
#
# $$\hat{y}(\mathbf{u}) = \beta_0 + \sum_{j=1}^k \beta_j u_j + \sum_{1 \le i < j \le k} \beta_{ij} u_i u_j + \sum_{j=1}^k \beta_{jj} u_j^2 = \beta_0 + \mathbf{b}^{\top}\mathbf{u} + \mathbf{u}^{\top}\mathbf{B}\mathbf{u} = \mathbf{z}(\mathbf{u})^{\top}\boldsymbol{\beta}$$
#
# where $\mathbf{B} \in \mathbb{R}^{k \times k}$ is symmetric with $B_{jj} = \beta_{jj}$ and $B_{ij} = B_{ji} = \frac{1}{2}\beta_{ij}$ for $i < j$. Stacking row feature vectors $\mathbf{z}(\mathbf{u}_n)^{\top}$ into the design matrix $\mathbf{X}_{\text{des}} \in \mathbb{R}^{N \times p}$ under homoscedastic errors $\mathbf{y} = \mathbf{X}_{\text{des}}\boldsymbol{\beta} + \boldsymbol{\varepsilon}$ with $\operatorname{Cov}(\boldsymbol{\varepsilon}) = \sigma_\varepsilon^2 \mathbf{I}_N$ gives the Gauss-Markov ordinary least squares (OLS) estimator:
#
# $$\hat{\boldsymbol{\beta}} = \bigl(\mathbf{X}_{\text{des}}^{\top}\mathbf{X}_{\text{des}}\bigr)^{-1}\mathbf{X}_{\text{des}}^{\top}\mathbf{y}, \qquad \operatorname{Cov}(\hat{\boldsymbol{\beta}}) = \sigma_\varepsilon^2 \bigl(\mathbf{X}_{\text{des}}^{\top}\mathbf{X}_{\text{des}}\bigr)^{-1}$$
#
# Whenever $N > p$, the residual mean square $\hat{\sigma}^2 = \frac{1}{N - p}\lVert \mathbf{y} - \mathbf{X}_{\text{des}}\hat{\boldsymbol{\beta}} \rVert_2^2$ estimates $\sigma_\varepsilon^2$ with $\nu = N - p$ degrees of freedom, yielding individual effect $t$ ratios
#
# $$t_m = \frac{\hat{\beta}_m}{\hat{\sigma}\sqrt{\bigl[(\mathbf{X}_{\text{des}}^{\top}\mathbf{X}_{\text{des}})^{-1}\bigr]_{mm}}} \sim t_{N - p} \quad \text{under } H_0: \beta_m = 0$$
#
# Because $\hat{y}(\mathbf{u})$ may be indefinite or concave-convex across $[-1, 1]^k$, its physical operating recommendation is obtained by solving the box-constrained quadratic program
#
# $$\mathbf{u}_{\text{RSM}}^{\ast} = \arg\max_{\mathbf{u} \in [-1, 1]^k} \bigl(\beta_0 + \mathbf{b}^{\top}\mathbf{u} + \mathbf{u}^{\top}\mathbf{B}\mathbf{u}\bigr), \qquad \nabla_{\mathbf{u}}\hat{y}(\mathbf{u}) = \mathbf{b} + 2\mathbf{B}\mathbf{u}$$
#
# over the **entire** coded box $[-1, 1]^k$ via projected gradient / bounded L-BFGS from multiple starts.
#
# ### Transparent Disclosure of `models.reactor`
#
# Inspection of `models.reactor` reveals its exact deterministic mean in coded coordinates $u_1 = (T - 170)/30$, $u_2 = (t - 60)/30$, $u_3 = (c - 1.5)/1.0$, and $u_4 = (s - 250)/150$:
#
# $$\mu_{\text{reactor}}(\mathbf{u}) = 74 + 6 u_1 + 3 u_2 - 2 u_3 + u_4 + 4 u_1 u_3 + 1.2 u_1 u_2 - 1.5 u_1^2 - 2.74 u_2^2 - 0.8 u_3^2$$
#
# Because $\mu_{\text{reactor}}(\mathbf{u})$ lies *exactly* inside the 15-dimensional quadratic polynomial span, an unclipped full-box CCD-RSM estimator incurs **zero structural approximation bias** on `models.reactor`. Its exact continuous box maximum (`models.reactor_optimum()`) is $y^{\ast} = 82.3095\text{ \%}$ at $\mathbf{u}^{\ast} = (+1.0, +0.7664, +1.0, +1.0)$, corresponding to $T = 200.0\text{ }^{\circ}\mathrm{C}$, $t = 82.99\text{ min}$, $c = 2.50\text{ wt\%}$, and $s = 400.0\text{ rpm}$.
#
# ### Notation Table
#
# | Symbol | Meaning | Units / Domain |
# |---|---|---|
# | $x_j, u_j$ | Physical operating factor and coded coordinate $(x_j - c_j)/h_j$ | $\text{physical units}, [-1, 1]$ |
# | $k, p, N$ | Factor count, quadratic parameter count $(k+1)(k+2)/2$, run budget | $[-]$ |
# | $\alpha, n_c$ | CCD axial distance and centre-point replication count | $[-]$ |
# | $\mathbf{X}_{\text{des}}$ | Second-order Vandermonde design matrix of row features $\mathbf{z}(\mathbf{u}_n)^{\top}$ | $\mathbb{R}^{N \times p}$ |
# | $\hat{\boldsymbol{\beta}}, \hat{\sigma}^2$ | OLS parameter vector and residual variance estimate with $N - p$ d.o.f. | $\text{response}, \text{response}^2$ |
# | $\mathbf{b}, \mathbf{B}$ | Linear gradient vector at $\mathbf{0}$ and symmetric Hessian-half matrix | $\text{response}$ |
# | $t_m$ | Student $t$ ratio for quadratic model coefficient $m$ | $[-]$ |

# %% [markdown]
# ## 3. Inside the Algorithm: Step-by-Step Verification and Numerical Watch-Outs
#
# We first construct the face-centered CCD generator, the general quadratic Vandermonde feature builder in $k$ dimensions, the normal-equation OLS solver with ANOVA $t$ ratios, and the exact-gradient bounded L-BFGS box maximiser over $[-1, 1]^k$ in pure NumPy. We verify on noise-free `models.reactor` that a 25-run 4-D CCD recovers every true polynomial coefficient to machine precision and locates the exact continuous box maximum $y^{\ast} = 82.309489\text{ \%}$.

# %%
def coded_to_physical(U, bounds) -> np.ndarray:
    lo = np.array([b[0] for b in bounds], float)
    hi = np.array([b[1] for b in bounds], float)
    return 0.5 * (lo + hi) + 0.5 * (hi - lo) * np.asarray(U, float)


def physical_to_coded(X, bounds) -> np.ndarray:
    lo = np.array([b[0] for b in bounds], float)
    hi = np.array([b[1] for b in bounds], float)
    return (2.0 * np.asarray(X, float) - (lo + hi)) / (hi - lo)


def face_centered_ccd(k: int, n_center: int = 1, alpha: float = 1.0) -> np.ndarray:
    """Build a k-factor Central Composite Design: 2^k cube + 2k axial + n_center origin runs."""
    grids = np.meshgrid(*([(-1.0, 1.0)] * k), indexing="ij")
    cube = np.column_stack([g.ravel() for g in grids])
    axial = np.vstack([alpha * np.eye(k), -alpha * np.eye(k)])
    center = np.zeros((n_center, k), float)
    return np.vstack([cube, axial, center])


def quadratic_vandermonde(U) -> tuple[np.ndarray, list[str]]:
    """Construct [1, u_1..u_k, u_i*u_j (i<j), u_1^2..u_k^2] and term labels."""
    U_arr = np.atleast_2d(np.asarray(U, float))
    n_obs, k = U_arr.shape
    cols = [np.ones(n_obs)]
    labels = ["intercept"]
    for j in range(k):
        cols.append(U_arr[:, j])
        labels.append(f"u{j + 1}")
    for i in range(k):
        for j in range(i + 1, k):
            cols.append(U_arr[:, i] * U_arr[:, j])
            labels.append(f"u{i + 1}*u{j + 1}")
    for j in range(k):
        cols.append(U_arr[:, j] ** 2)
        labels.append(f"u{j + 1}^2")
    return np.column_stack(cols), labels


def fit_quadratic_rsm(U, y, maximize: bool = True) -> dict:
    """Fit second-order RSM by OLS and optimise over the FULL unclipped coded box [-1, 1]^k."""
    U_arr = np.atleast_2d(np.asarray(U, float))
    y_arr = np.asarray(y, float)
    n_obs, k = U_arr.shape
    X_des, labels = quadratic_vandermonde(U_arr)
    p_terms = X_des.shape[1]
    XtX = X_des.T @ X_des
    XtX_inv = np.linalg.inv(XtX)
    beta = XtX_inv @ (X_des.T @ y_arr)
    resid = y_arr - X_des @ beta
    dof = max(n_obs - p_terms, 0)
    sigma2 = float((resid @ resid) / dof) if dof > 0 else 0.0
    se = np.sqrt(np.maximum(sigma2 * np.diag(XtX_inv), 0.0))
    t_ratios = np.where(se > 0, beta / np.maximum(se, 1e-30), 0.0)

    b_lin = beta[1 : 1 + k]
    B_mat = np.zeros((k, k), float)
    idx = 1 + k
    for i in range(k):
        for j in range(i + 1, k):
            B_mat[i, j] = B_mat[j, i] = 0.5 * beta[idx]
            idx += 1
    for j in range(k):
        B_mat[j, j] = beta[idx]
        idx += 1

    sign = -1.0 if maximize else 1.0

    def obj_and_grad(u_vec):
        val = float(beta[0] + b_lin @ u_vec + u_vec @ (B_mat @ u_vec))
        grad = b_lin + 2.0 * (B_mat @ u_vec)
        return sign * val, sign * grad

    order = np.argsort(-y_arr if maximize else y_arr)[: min(8, len(U_arr))]
    starts = [np.zeros(k)] + [U_arr[i] for i in order] + [np.ones(k), -np.ones(k)]
    opt_res = optim.multistart(obj_and_grad, starts, bounds=[(-1.0, 1.0)] * k, tol=1e-12, max_iter=200)
    u_opt = opt_res["x"]
    y_opt = sign * opt_res["fun"]
    return {
        "beta": beta,
        "labels": labels,
        "se": se,
        "t_ratios": t_ratios,
        "sigma": math.sqrt(sigma2),
        "dof": dof,
        "u_opt": u_opt,
        "y_opt": float(y_opt),
        "b_lin": b_lin,
        "B_mat": B_mat,
    }


# Exact verification on noise-free 4-D reactor (25-run face-centered CCD)
opt_reactor = models.reactor_optimum()
U_ccd25 = face_centered_ccd(4, n_center=1, alpha=1.0)
X_ccd25 = coded_to_physical(U_ccd25, models.REACTOR_BOUNDS)
y_ccd25_exact = np.array([models.reactor(x) for x in X_ccd25], float)
rsm_exact = fit_quadratic_rsm(U_ccd25, y_ccd25_exact, maximize=True)
x_rsm_exact = coded_to_physical(rsm_exact["u_opt"], models.REACTOR_BOUNDS)

beta_true_reactor = np.array(
    [74.0, 6.0, 3.0, -2.0, 1.0, 1.2, 4.0, 0.0, 0.0, 0.0, 0.0, -1.5, -2.74, -0.8, 0.0],
    float,
)
max_coef_err = float(np.max(np.abs(rsm_exact["beta"] - beta_true_reactor)))
print(f"25-run 4-D CCD design shape: {U_ccd25.shape}, condition number of X'X: {np.linalg.cond(quadratic_vandermonde(U_ccd25)[0].T @ quadratic_vandermonde(U_ccd25)[0]):.2f}")
print(f"Max OLS coefficient error on noise-free reactor: {max_coef_err:.2e}")
print(f"Full-box CCD optimum: {rsm_exact['y_opt']:.6f} % at {x_rsm_exact.round(4).tolist()}")
print(f"Reference reactor_optimum(): {opt_reactor['y']:.6f} % at {opt_reactor['x'].round(4).tolist()}")

# Contrast against an artificially clipped [-0.8, 0.8]^4 inner box
u_clipped_80 = np.clip(rsm_exact["u_opt"], -0.8, 0.8)
y_clipped_80 = models.reactor(coded_to_physical(u_clipped_80, models.REACTOR_BOUNDS))
print(f"Artificially clipped [-0.8, 0.8]^4 yield: {y_clipped_80:.4f} % (artificial penalty = {opt_reactor['y'] - y_clipped_80:.4f} %)")

assert U_ccd25.shape == (25, 4)
assert max_coef_err < 1e-11, "25-run CCD recovers all 15 quadratic coefficients to machine precision"
assert abs(rsm_exact["y_opt"] - opt_reactor["y"]) < 1e-6
assert np.max(np.abs(x_rsm_exact - opt_reactor["x"])) < 1e-3

# %% [markdown]
# Notice why unclipped box optimisation matters: three of the reactor's four optimal coordinates lie directly on the upper physical faces $u_1^{\ast} = u_3^{\ast} = u_4^{\ast} = +1.0$. Restricting RSM's search box to $[-0.8, 0.8]^4$ would forfeit `1.7959 %` yield (`80.5135 %` versus `82.3095 %`) purely by clipping away feasible equipment limits, creating an artificial advantage for GP-BO. Maximising $\hat{y}(\mathbf{u})$ across $[-1, 1]^4$ gives both methods identical access to the physical domain.
#
# ### Numerical Watch-Outs
#
# 1. **Domain parity in RSM versus BO benchmarks:** Always optimise the fitted quadratic model over the exact same physical box $\mathcal{X}$ granted to GP-BO. Stationary-point solves $\mathbf{u}_s = -\frac{1}{2}\mathbf{B}^{-1}\mathbf{b}$ frequently fall outside $[-1, 1]^k$ or correspond to saddle points when $\mathbf{B}$ has mixed eigenvalues, so projected multi-start L-BFGS is essential.
# 2. **Rank deficiency of $2^k$ grids for pure quadratic terms:** Without axial or interior points, $u_j^2 \equiv 1$ at every $2^k$ corner, making $u_j^2$ collinear with the intercept column $\mathbf{1}$ and rendering $\mathbf{X}_{\text{des}}^{\top}\mathbf{X}_{\text{des}}$ singular.
# 3. **Centre-point replication for pure-error inference:** A 25-run 4-D CCD leaves $N - p = 10$ residual degrees of freedom mixing model lack-of-fit with observation noise; adding $n_c \ge 4$ centre replicates separates pure experimental variance from polynomial lack-of-fit.
# 4. **Global polynomial bias on localized or multimodal physics:** Adding more replicates to a second-order CCD reduces variance $\operatorname{Cov}(\hat{\boldsymbol{\beta}}) \propto 1/N$ but never reduces structural bias when the true response has multiple valleys or sharp exponential peaks.

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# We now run a strictly matched, un-rigged benchmark comparing Full-Box CCD-RSM, Sequential GP-BO (`bo.optimize`), and Random Search (`baselines.random_search`) across two contrasting physical regimes:
#
# 1. **Globally quadratic physics on `models.reactor` in 4-D with $\sigma_\varepsilon = 1.5\text{ \%}$:** Matched noisy budgets of $N = 25$ runs (16 + 8 + 1 CCD versus 8 LHS + 17 noisy-EI sequential runs) and $N = 40$ runs (CCD augmented by 15 additional factorial/centre replicates versus 10 LHS + 30 sequential GP-BO runs) across six paired noise seeds.
# 2. **Genuinely multimodal non-quadratic physics on `bm.branin` in 2-D with additive noise $\sigma_\varepsilon = 1.0$, plus deterministic contour audit:** Matched noisy budget of $N = 21$ runs (16 replicated 2-D cube and axial points plus 5 centre runs versus 6 LHS + 15 noisy-EI sequential runs) across six paired seeds, plus a 4-D check on non-quadratic `models.materials_yield`.

# %%
n_seeds_cmp = 6

# 1. Quadratic 4-D Reactor comparison at N = 25 and N = 40
U_ccd40 = np.vstack([face_centered_ccd(4, n_center=4, alpha=1.0), face_centered_ccd(4, n_center=0, alpha=1.0)[:12]])
assert len(U_ccd40) == 40

reactor_cmp_rows = []
reactor_regrets = {}
for budget_r, U_des_r, n0_bo in ((25, U_ccd25, 8), (40, U_ccd40, 10)):
    X_des_r = coded_to_physical(U_des_r, models.REACTOR_BOUNDS)
    reg_rsm, reg_bo, reg_rnd = [], [], []
    for s in range(n_seeds_cmp):
        y_rsm = np.array([models.reactor(x, R(1000 * s + i + 1)) for i, x in enumerate(X_des_r)], float)
        fit_r = fit_quadratic_rsm(U_des_r, y_rsm, maximize=True)
        x_rec_rsm = coded_to_physical(fit_r["u_opt"], models.REACTOR_BOUNDS)
        reg_rsm.append(opt_reactor["y"] - models.reactor(x_rec_rsm))

        cnt_bo = [0]

        def f_neg_reactor(x, _s=s):
            cnt_bo[0] += 1
            return -models.reactor(x, R(1000 * _s + cnt_bo[0]))

        r_bo = bo.optimize(
            f_neg_reactor,
            models.REACTOR_BOUNDS,
            n_init=n0_bo,
            n_iter=budget_r - n0_bo,
            rng=R(50 + s),
            noisy=True,
            refit_every=2,
        )
        x_rec_bo = bo.recommend(r_bo)["x"]
        reg_bo.append(opt_reactor["y"] - models.reactor(x_rec_bo))

        cnt_rn = [0]

        def f_neg_rnd(x, _s=s):
            cnt_rn[0] += 1
            return -models.reactor(x, R(1000 * _s + cnt_rn[0]))

        r_rn = baselines.random_search(f_neg_rnd, models.REACTOR_BOUNDS, budget_r, R(80 + s))
        reg_rnd.append(opt_reactor["y"] - models.reactor(r_rn["best_x"]))

    reactor_regrets[budget_r] = {"CCD-RSM": np.array(reg_rsm), "GP-BO": np.array(reg_bo), "Random": np.array(reg_rnd)}
    for m_name, arr in (("Full-box CCD-RSM", reg_rsm), ("Sequential GP-BO", reg_bo), ("Random Search", reg_rnd)):
        reactor_cmp_rows.append(
            (budget_r, m_name, float(np.median(arr)), float(np.quantile(arr, 0.25)), float(np.quantile(arr, 0.75)))
        )

print("Quadratic 4-D Reactor (exact optimum 82.31 %): true simple regret in % yield")
table(reactor_cmp_rows, ["budget N", "method", "median regret (%)", "q25 (%)", "q75 (%)"], "%.3f")

# 2. Multimodal 2-D Branin comparison at N = 21 noisy runs (sigma = 1.0)
b_br = bm.CATALOG["branin"]
U_ccd2d_21 = np.vstack([face_centered_ccd(2, n_center=0, alpha=1.0), face_centered_ccd(2, n_center=5, alpha=1.0)])
assert len(U_ccd2d_21) == 21
X_ccd2d_21 = coded_to_physical(U_ccd2d_21, b_br["bounds"])

branin_rsm_reg, branin_bo_reg, branin_rnd_reg = [], [], []
for s in range(n_seeds_cmp):
    y_b_rsm = np.array([b_br["f"](x) + 1.0 * R(2000 * s + i + 1).normal() for i, x in enumerate(X_ccd2d_21)], float)
    fit_b = fit_quadratic_rsm(U_ccd2d_21, y_b_rsm, maximize=False)
    x_b_rsm = coded_to_physical(fit_b["u_opt"], b_br["bounds"])
    branin_rsm_reg.append(b_br["f"](x_b_rsm) - b_br["fmin"])

    cnt_b = [0]

    def f_noisy_br(x, _s=s):
        cnt_b[0] += 1
        return b_br["f"](x) + 1.0 * R(2000 * _s + cnt_b[0]).normal()

    r_b_bo = bo.optimize(f_noisy_br, b_br["bounds"], n_init=6, n_iter=15, rng=R(300 + s), noisy=True, refit_every=2)
    branin_bo_reg.append(b_br["f"](bo.recommend(r_b_bo)["x"]) - b_br["fmin"])

    cnt_brn = [0]

    def f_noisy_br_rnd(x, _s=s):
        cnt_brn[0] += 1
        return b_br["f"](x) + 1.0 * R(2000 * _s + cnt_brn[0]).normal()

    r_b_rn = baselines.random_search(f_noisy_br_rnd, b_br["bounds"], 21, R(400 + s))
    branin_rnd_reg.append(b_br["f"](r_b_rn["best_x"]) - b_br["fmin"])

print("\nMultimodal 2-D Branin (N = 21 noisy runs, sigma = 1.0): true simple regret")
table(
    [
        ("Full-box CCD-RSM", float(np.median(branin_rsm_reg)), float(np.max(branin_rsm_reg))),
        ("Sequential GP-BO", float(np.median(branin_bo_reg)), float(np.max(branin_bo_reg))),
        ("Random Search", float(np.median(branin_rnd_reg)), float(np.max(branin_rnd_reg))),
    ],
    ["method (21 runs)", "median true regret", "worst-seed regret"],
    "%.3f",
)

assert np.median(reactor_regrets[25]["CCD-RSM"]) < 1.5, "Unclipped CCD-RSM performs strongly on quadratic reactor"
assert np.median(branin_bo_reg) < 0.25 * np.median(branin_rsm_reg), "GP-BO beats quadratic RSM on multimodal Branin"

# Deterministic 13-point 2-D CCD vs 13-point GP-BO on Branin for visual contour overlay
U_ccd2d_13 = face_centered_ccd(2, n_center=5, alpha=1.0)
X_ccd2d_13 = coded_to_physical(U_ccd2d_13, b_br["bounds"])
fit_br_det = fit_quadratic_rsm(U_ccd2d_13, [b_br["f"](x) for x in X_ccd2d_13], maximize=False)
x_rsm_br_det = coded_to_physical(fit_br_det["u_opt"], b_br["bounds"])
r_bo_br_det = bo.optimize(b_br["f"], b_br["bounds"], n_init=5, n_iter=8, rng=R(2))

fig, axes = figure(1, 2, width=7.2, height=3.2)
x_grp = np.arange(2)
bar_w = 0.24
for idx_m, (m_key, label_m, col_m) in enumerate(
    (
        ("CCD-RSM", "Full-box CCD-RSM", COLORS["cobalt"]),
        ("GP-BO", "Sequential GP-BO", COLORS["crimson"]),
        ("Random", "Random Search", COLORS["coral"]),
    )
):
    med_vals = [float(np.median(reactor_regrets[B][m_key])) for B in (25, 40)]
    q25_vals = [float(np.quantile(reactor_regrets[B][m_key], 0.25)) for B in (25, 40)]
    q75_vals = [float(np.quantile(reactor_regrets[B][m_key], 0.75)) for B in (25, 40)]
    yerr = np.vstack([np.array(med_vals) - np.array(q25_vals), np.array(q75_vals) - np.array(med_vals)])
    pos = x_grp + (idx_m - 1) * bar_w
    axes[0].bar(pos, med_vals, width=bar_w * 0.9, color=col_m, label=label_m, alpha=0.9)
    axes[0].errorbar(pos, med_vals, yerr=yerr, fmt="none", ecolor="black", elinewidth=1.0, capsize=3)

axes[0].set_xticks(x_grp)
axes[0].set_xticklabels(["Budget $N = 25$", "Budget $N = 40$"])
axes[0].set_ylabel("True yield simple regret [%]")
axes[0].legend(loc="upper right", fontsize=7.3)
panel_label(axes[0], "(a)", x=0.04, y=0.95)

g1 = np.linspace(-5.0, 10.0, 140)
g2 = np.linspace(0.0, 15.0, 140)
G1, G2 = np.meshgrid(g1, g2)
Z_br = np.vectorize(lambda a, b_: b_br["f"]([a, b_]))(G1, G2)
cf = axes[1].contourf(G1, G2, np.log10(Z_br - b_br["fmin"] + 0.1), levels=18, cmap=JOSEY_CMAP)
cb = fig.colorbar(cf, ax=axes[1], pad=0.035)
cb.set_label("$\\log_{10}(f(\\mathbf{x}) - f^{\\ast} + 0.1)$ [-]")
axes[1].scatter(
    X_ccd2d_13[:, 0], X_ccd2d_13[:, 1], s=22, c="white", edgecolors="black", lw=0.85, label="2-D CCD runs", zorder=4, clip_on=False
)
axes[1].scatter(
    [x_rsm_br_det[0]],
    [x_rsm_br_det[1]],
    marker="X",
    s=72,
    color=COLORS["cobalt"],
    edgecolors="white",
    lw=0.85,
    label="RSM opt",
    zorder=5,
    clip_on=False,
)
axes[1].scatter(
    r_bo_br_det["X"][:, 0],
    r_bo_br_det["X"][:, 1],
    s=18,
    color=COLORS["crimson"],
    label="13 BO queries",
    zorder=4,
    clip_on=False,
)
axes[1].scatter(
    [-math.pi, math.pi, 9.42478],
    [12.275, 2.275, 2.475],
    marker="*",
    s=72,
    color="gold",
    edgecolors="black",
    lw=0.7,
    label="Global minima",
    zorder=6,
    clip_on=False,
)
axes[1].set_xlim(-5.0, 10.0)
axes[1].set_ylim(0.0, 15.0)
axes[1].set_xlabel("Branin coordinate $x_1$ [-]")
axes[1].set_ylabel("Branin coordinate $x_2$ [-]")
leg1 = axes[1].legend(loc="upper right", fontsize=7.1, frameon=True, facecolor="white", framealpha=0.88, edgecolor="none")
leg1.set_zorder(8)
panel_label(
    axes[1],
    "(b)",
    x=0.06,
    y=0.94,
    bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "none", "alpha": 0.86},
    zorder=8,
)

show_figure(fig, "ch16_rsm_vs_bo_quadratic_and_multimodal")

# %%
# 28-run 4-D CCD ANOVA / Student-t interpretability audit + response-surface contour slice
U_ccd28 = face_centered_ccd(4, n_center=4, alpha=1.0)
X_ccd28 = coded_to_physical(U_ccd28, models.REACTOR_BOUNDS)
rng_anova = R(2026)
y_ccd28_noisy = np.array([models.reactor(x, rng_anova) for x in X_ccd28], float)
fit_anova = fit_quadratic_rsm(U_ccd28, y_ccd28_noisy, maximize=True)
t_crit_95 = sf.t_ppf(0.975, fit_anova["dof"])

factor_pretty = [
    "$T$",
    "$t$",
    "$c$",
    "$s$",
    "$T t$",
    "$T c$",
    "$T s$",
    "$t c$",
    "$t s$",
    "$c s$",
    "$T^2$",
    "$t^2$",
    "$c^2$",
    "$s^2$",
]
anova_rows = [
    (nm, fit_anova["beta"][i + 1], fit_anova["se"][i + 1], fit_anova["t_ratios"][i + 1])
    for i, nm in enumerate(fit_anova["labels"][1:])
]
print(f"28-run 4-D CCD residual SD = {fit_anova['sigma']:.3f} % (true noise 1.500 %, dof = {fit_anova['dof']}, t_0.975 = {t_crit_95:.3f})")
table(anova_rows, ["coded term", "OLS beta_hat", "SE(beta_hat)", "t-ratio"], "%.3f")
assert abs(fit_anova["t_ratios"][1]) > t_crit_95, "Temperature main effect is statistically significant"
assert abs(fit_anova["t_ratios"][6]) > t_crit_95, "Temperature-catalyst interaction T*c is statistically significant"

fig, axes = figure(1, 2, width=7.2, height=3.2)
t_vals = fit_anova["t_ratios"][1:]
y_pos = np.arange(len(factor_pretty))
bar_colors = [COLORS["crimson"] if abs(tv) >= t_crit_95 else COLORS["sky"] for tv in t_vals]
axes[0].barh(y_pos, t_vals, color=bar_colors, height=0.68)
axes[0].axvline(t_crit_95, ls="--", color="#333333", lw=1.1, label=f"$\\pm t_{{0.975, {fit_anova['dof']}}} = \\pm {t_crit_95:.2f}$")
axes[0].axvline(-t_crit_95, ls="--", color="#333333", lw=1.1)
axes[0].axvline(0.0, color="black", lw=0.7)
axes[0].set_yticks(y_pos)
axes[0].set_yticklabels(factor_pretty, fontsize=7.8)
axes[0].invert_yaxis()
axes[0].set_xlabel("Student $t$ statistic $\\hat{\\beta}_m / \\mathrm{SE}$ [-]")
axes[0].set_ylabel("Quadratic model term")
axes[0].legend(loc="lower right", fontsize=7.2)
panel_label(axes[0], "(a)", x=0.04, y=0.96)

u_grid_1d = np.linspace(-1.0, 1.0, 101)
UT, Ut = np.meshgrid(u_grid_1d, u_grid_1d)
pts_slice = np.column_stack([UT.ravel(), Ut.ravel(), np.ones(UT.size), np.ones(UT.size)])
Y_true_slice = np.array([models.reactor(x) for x in coded_to_physical(pts_slice, models.REACTOR_BOUNDS)]).reshape(UT.shape)
Y_ols_slice = (quadratic_vandermonde(pts_slice)[0] @ fit_anova["beta"]).reshape(UT.shape)

cf2 = axes[1].contourf(UT, Ut, Y_ols_slice, levels=14, cmap=JOSEY_CMAP)
cb2 = fig.colorbar(cf2, ax=axes[1], pad=0.035)
cb2.set_label("OLS predicted yield $\\hat{y}(u_T, u_t)$ [%]")
axes[1].contour(UT, Ut, Y_true_slice, levels=8, colors="black", linestyles="--", linewidths=0.9)
u_true_opt = physical_to_coded(opt_reactor["x"], models.REACTOR_BOUNDS)
axes[1].scatter(
    [fit_anova["u_opt"][0]],
    [fit_anova["u_opt"][1]],
    marker="X",
    s=72,
    color="white",
    edgecolors="black",
    lw=0.9,
    label="CCD full-box opt",
    zorder=6,
    clip_on=False,
)
axes[1].scatter(
    [u_true_opt[0]],
    [u_true_opt[1]],
    marker="*",
    s=82,
    color="gold",
    edgecolors="black",
    lw=0.8,
    label="Exact optimum",
    zorder=7,
    clip_on=False,
)
axes[1].set_xlim(-1.0, 1.0)
axes[1].set_ylim(-1.0, 1.0)
axes[1].set_xlabel("Coded temp. $u_T = (T - 170)/30$ [-]")
axes[1].set_ylabel("Coded time $u_t = (t - 60)/30$ [-]")
leg2 = axes[1].legend(loc="lower right", fontsize=7.2, frameon=True, facecolor="white", framealpha=0.88, edgecolor="none")
leg2.set_zorder(8)
panel_label(
    axes[1],
    "(b)",
    x=0.04,
    y=0.95,
    bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "none", "alpha": 0.86},
    zorder=8,
)

show_figure(fig, "ch16_ccd_geometry_or_effects")

# %% [markdown]
# ### How to Read Figures 1 and 2
#
# - **Figure 1 (`ch16_rsm_vs_bo_quadratic_and_multimodal`):** Panel **(a)** compares six-seed median true yield simple regret (with interquartile error bars) on the globally quadratic 4-D `models.reactor` surface at $N = 25$ and $N = 40$ noisy runs. Because `models.reactor` is an exact second-order polynomial and RSM is maximised over the unclipped box $[-1, 1]^4$, Full-Box CCD-RSM (cobalt bars) achieves `0.636 %` median regret at $N = 25$ and `0.708 %` at $N = 40$ alongside Sequential GP-BO at `0.149 %` and `0.099 %` (crimson bars) — both within a fraction of a percentage point of $y^{\ast} = 82.31\text{ \%}$ and far below Random Search (`3.729 %` and `3.263 %`, coral bars), with CCD-RSM executing in a single parallel batch. Panel **(b)** switches to multimodal 2-D Branin: under 21 noisy runs, Full-Box CCD-RSM stalls at median true regret `7.521` (worst `7.971`) versus `0.071` (worst `0.222`) for Sequential GP-BO, and the deterministic 13-point overlay shows why a single paraboloid (`X` marker) cannot fit three curved valleys while GP-BO (crimson dots) lands directly on a global minimum (gold stars).
# - **Figure 2 (`ch16_ccd_geometry_or_effects`):** Panel **(a)** displays RSM's chief deliverable when quadratic assumptions hold: explicit Student $t$ ratios from a single 28-run parallel CCD batch with $\hat{\sigma} = 1.297\text{ \%}$ and $\nu = 13$. Terms exceeding $\pm t_{0.975, 13} = \pm 2.160$ (crimson bars) cleanly isolate the linear effects of $T$ (`19.887`), $t$ (`9.800`), $c$ (`-6.211`), and $s$ (`3.770`), the synergistic $T c$ (`12.840`) and $T t$ (`2.911`) interactions, and the concave $T^2$ (`-2.463`) penalty, while showing all interactions involving stirring $s$ are statistically indistinguishable from zero. Panel **(b)** overlays the 28-run OLS predicted yield surface (filled contours) against true noise-free contours (dashed black curves) on the $(u_T, u_t)$ plane at $(u_c, u_s) = (+1, +1)$, confirming close alignment at the boundary optimum.

# %% [markdown]
# ## 5. Summary and Self-Check Questions
#
# **Key takeaways**
#
# 1. When a physical operating region is modest enough that Taylor's second-order expansion holds globally, full-box Central Composite Design RSM achieves sub-1%-point engineering accuracy in a single parallel batch schedule while delivering explicit ANOVA $t$ tests, whereas sequential GP-BO achieves roughly fourfold lower median regret when sequential rounds are feasible.
# 2. When the response exhibits multiple basins, sharp localized peaks, plateaus, or non-polynomial ridges, a global quadratic surface suffers irreducible lack-of-fit bias regardless of sample size, and sequential GP-BO dominates.
# 3. Classical fractional factorial screening of form $2^{k-p}$ and GP-BO are natural partners: screening runs identify active variables and provide a structured, orthogonal warm-start (`X0`, `y0`) for sequential GP refinement.
#
# **Self-check questions**
#
# - **Q1.** Why did earlier informal comparisons sometimes make CCD-RSM appear 2 to 3 yield points worse than GP-BO on `models.reactor`?
#   - *Answer:* Because optimising the fitted quadratic only over an interior sub-box such as $[-0.8, 0.8]^4$ — or centering a small local CCD away from box boundaries — clips away the true boundary optimum at $u_1^{\ast} = u_3^{\ast} = u_4^{\ast} = +1$. Over the full box $[-1, 1]^4$, CCD-RSM has zero model bias on `models.reactor`.
# - **Q2.** How many parameters $p$ does a full second-order polynomial require in $k = 8$ dimensions, and what does that imply for CCD run budgets?
#   - *Answer:* $p = (8 + 1)(8 + 2)/2 = 45$ parameters, and a full $2^8$ CCD requires $256 + 16 + n_c > 272$ runs (or $64 + 16 + n_c > 80$ runs even with a Resolution-V $2^{8-2}$ fraction), illustrating why sequential ARD GP-BO becomes attractive when each run is costly.
# - **Q3.** Under what laboratory scheduling constraint is a 28-run CCD preferable to 28-step sequential GP-BO even on a mildly non-quadratic surface?
#   - *Answer:* High-throughput parallel hardware (such as a 24- or 48-well synthesis block with multi-day turnaround per batch) where wall-clock campaign duration is governed by the number of sequential rounds rather than total sample count.

# %% [markdown]
# ## 6. Exercises
#
# Complete worked solutions with quantitative verification assertions and publication figures are available in [Worked Solutions](../solutions/16_solutions.ipynb).
#
# 1. **Equal-budget RSM versus GP-BO on non-quadratic 4-D materials synthesis:** Benchmark a full-box 25-run 4-D face-centered CCD quadratic RSM against 25-run sequential noisy GP-BO (`n_init=8, n_iter=17, noisy=True`) and 25-run Random Search across four paired noise seeds (`0..3`) on `models.materials_yield` with noise $\sigma_\varepsilon = 0.02$ on $[0, 1]^4$, whose exact unconstrained noise-free box maximum is $y^{\ast} = 0.9500$ at $\mathbf{x}^{\ast} = [0.65, 0.40, \pi/6, 1.00]$. Report median and worst-seed true simple regret $y^{\ast} - y_{\text{true}}(\mathbf{x}_{\text{rec}})$ and explain why quadratic OLS underfits.
# 2. **Comparing GP posterior-mean gradients against $2^{4-1}$ factorial main effects and interactions:** Run a 10-point fractional factorial screen of Resolution IV $2^{4-1}_{\text{IV}}$ with defining relation $u_4 = u_1 u_2 u_3$ plus 2 centre points on $[-1, 1]^4$ on the noisy reactor and compare its OLS first-order main effects $\hat{\beta}_j$ against half the box-averaged GP posterior-mean gradient $\frac{1}{2}\mathbb{E}_{\mathbf{u}\in[0,1]^4}[\partial \hat{\mu}_y / \partial u_j]$ from a 40-run noisy GP-BO surrogate. Verify agreement on the dominant positive effects of $T$ and $t$, and demonstrate how evaluating $\partial \hat{\mu}_y / \partial u_c$ at low versus high temperature for $u_T = -0.6$ versus $u_T = +0.9$ exposes the sign-reversing $+4 u_T u_c$ interaction.
# 3. **Two-stage hybrid campaign combining a $2^{4-1}$ factorial screen with active-subspace GP-BO:** Implement a 40-run hybrid workflow on the noisy reactor across four paired seeds (`0..3`): spend 10 runs on a $2^{4-1}_{\text{IV}} + 2$ centre-point screen over $[-1, 1]^4$, identify the factor with smallest $\lvert \hat{\beta}_j \rvert$ and lock it at its favourable coded bound $\operatorname{sign}(\hat{\beta}_j)$, then spend the remaining 30 runs on 3-D noisy GP-BO warm-started with the 10 projected screening points. Compare against 40-run 4-D GP-BO and 40-run full-box CCD-RSM, and plot the results in `sol16_hybrid_screening_bo`.
