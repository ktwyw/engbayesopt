# %% [markdown]
# # 13 · Multi-Fidelity Optimization
#
# **Course:** *Bayesian Optimization from Scratch in Python* — Part IV: Engineering Extensions  
# **Prerequisites:** [Chapter 01 (Gaussian Processes from Scratch)](01_gaussian_processes_from_scratch.ipynb), [Chapter 05 (The Loop in One Dimension)](05_the_loop_in_one_dimension.ipynb), block Gaussian conditioning (Schur complements)  
# **Estimated Study Time:** 65 minutes
#
# ---
#
# ## 1. Learning Objectives and Engineering Context
#
# High-accuracy engineering evaluations are rarely isolated from cheaper approximations: a Reynolds-averaged Navier–Stokes CFD solve (costing $c_H = 10$ CPU-hours) sits alongside a coarse-mesh panel method (costing $c_L = 1$ CPU-hour); a full-scale pilot reactor trial sits alongside a benchtop micro-reactor screen; a 100-epoch neural architecture training run sits alongside a 5-epoch learning-curve probe. Low-fidelity approximations frequently exhibit systematic scale distortion and location shift — their raw minimum can lie far from the true high-fidelity optimum — yet their global shape often correlates strongly with the expensive physics.
#
# Multi-fidelity Bayesian optimisation fuses cheap and expensive observations inside an autoregressive co-kriging model and chooses *both* the next design coordinate $\mathbf{x}$ and the evaluation fidelity $s \in \{L, H\}$ by maximizing expected high-fidelity improvement per unit cost. Equally important, the surrogate must degrade safely when a cheap proxy turns out to be uninformative noise, allocating remaining budget to the high-fidelity source rather than buying useless cheap runs.
#
# ### Learning Objectives
# By the end of this chapter, you will be able to:
# - **Conceptual & Mathematical:** Formulate the Kennedy & O'Hagan (2000) autoregressive co-kriging model $f_H(\mathbf{x}) = \rho f_L(\mathbf{x}) + \delta(\mathbf{x})$, derive the exact conditional Schur-complement covariance $k_\delta(\mathbf{x}, \mathbf{x}') + \rho^2 k_{L\mid L}(\mathbf{x}, \mathbf{x}')$, explain why dropping $\rho^2 k_{L\mid L}$ fails on non-nested designs $(\mathbf{X}_H \not\subset \mathbf{X}_L)$ while reducing to Le Gratiet's (2013) decoupled recursion on noise-free nested designs $(\mathbf{X}_H \subset \mathbf{X}_L)$, and formulate cost-aware EI discounted by $\operatorname{Corr}^2(f_H(\mathbf{x}), y_L(\mathbf{x}) \mid \mathcal{D})$.
# - **Algorithmic:** Implement joint $(n_L + n_H) \times (n_L + n_H)$ block co-kriging and two-stage Schur-complement conditioning from scratch in NumPy and verify exact algebraic equivalence on non-nested data.
# - **Verification & Engineering Application:** Compare single-fidelity and cost-aware two-fidelity BO under an identical cost budget on the biased Forrester benchmark, and verify quantitatively that uncorrelated white-noise low-fidelity data yields small $\lvert\hat{\rho}\rvert$ and negligible conditional variance reduction so `multifidelity.cost_aware_step` routes budget to high-fidelity evaluations.

# %% [markdown]
# ## 2. Physical Principles and Mathematical Formulation
#
# ### 2.1 Kennedy & O'Hagan Autoregressive Co-Kriging
# Let $f_L(\mathbf{x})$ denote a cheap low-fidelity model (with evaluation cost $c_L > 0$ per run) and $f_H(\mathbf{x})$ the target high-fidelity response (with evaluation cost $c_H > c_L$ per run). Kennedy & O'Hagan (2000) couple the two levels via a linear autoregressive scale factor $\rho \in \mathbb{R}$ and an independent additive discrepancy process $\delta(\mathbf{x})$:
#
# $$f_L(\mathbf{x}) \sim \mathcal{GP}(m_L, k_L(\mathbf{x}, \mathbf{x}')), \qquad f_H(\mathbf{x}) = \rho f_L(\mathbf{x}) + \delta(\mathbf{x}), \qquad \delta(\mathbf{x}) \sim \mathcal{GP}(m_\delta, k_\delta(\mathbf{x}, \mathbf{x}'))$$
#
# with $f_L \perp \delta$. Under independent Gaussian observation noises $y_L(\mathbf{x}) = f_L(\mathbf{x}) + \varepsilon_L$ $(\varepsilon_L \sim \mathcal{N}(0, \sigma_{\varepsilon,L}^2))$ and $y_H(\mathbf{x}) = f_H(\mathbf{x}) + \varepsilon_H$ $(\varepsilon_H \sim \mathcal{N}(0, \sigma_{\varepsilon,H}^2))$, the joint prior covariance over $[\mathbf{y}_L(\mathbf{X}_L); \mathbf{y}_H(\mathbf{X}_H)]$ is the $(n_L + n_H) \times (n_L + n_H)$ block matrix
#
# $$\mathbf{K}_{\text{joint}} = \begin{bmatrix} K_L(\mathbf{X}_L, \mathbf{X}_L) + \sigma_{\varepsilon,L}^2 \mathbf{I}_{n_L} & \rho K_L(\mathbf{X}_L, \mathbf{X}_H) \\ \rho K_L(\mathbf{X}_H, \mathbf{X}_L) & \rho^2 K_L(\mathbf{X}_H, \mathbf{X}_H) + K_\delta(\mathbf{X}_H, \mathbf{X}_H) + \sigma_{\varepsilon,H}^2 \mathbf{I}_{n_H} \end{bmatrix}$$
#
# ### 2.2 Exact Two-Stage Schur-Complement Conditioning vs. Nested Decoupling
# Forming and refactoring $\mathbf{K}_{\text{joint}}$ directly during profile optimization over $(\rho, \boldsymbol{\theta}_\delta)$ costs $O((n_L + n_H)^3)$ per evaluation even though $n_H \ll n_L$. By sequential Gaussian conditioning, conditioning *first* on the low-fidelity dataset $\mathbf{y}_L$ updates $f_L \mid \mathbf{y}_L \sim \mathcal{GP}(\mu_{L\mid L}, k_{L\mid L})$, where
#
# $$k_{L\mid L}(\mathbf{x}, \mathbf{x}') = k_L(\mathbf{x}, \mathbf{x}') - \mathbf{k}_L(\mathbf{x}, \mathbf{X}_L)\left(K_L(\mathbf{X}_L, \mathbf{X}_L) + \sigma_{\varepsilon,L}^2 \mathbf{I}_{n_L}\right)^{-1}\mathbf{k}_L(\mathbf{X}_L, \mathbf{x}')$$
#
# Because $\delta \perp \mathbf{y}_L$, the conditional prior of $f_H$ given $\mathbf{y}_L$ alone is an exact Gaussian process with propagated Schur-complement covariance:
#
# $$\mathbb{E}[f_H(\mathbf{x}) \mid \mathbf{y}_L] = \rho \mu_{L\mid L}(\mathbf{x}) + m_\delta, \qquad \operatorname{Cov}\left(f_H(\mathbf{x}), f_H(\mathbf{x}') \mid \mathbf{y}_L\right) = k_\delta(\mathbf{x}, \mathbf{x}') + \rho^2 k_{L\mid L}(\mathbf{x}, \mathbf{x}')$$
#
# Conditioning *second* on the $n_H$ residuals $\mathbf{r}_H = \mathbf{y}_H - \rho \mu_{L\mid L}(\mathbf{X}_H)$ using the effective kernel $k_{\text{eff}}(\mathbf{x}, \mathbf{x}') = k_\delta(\mathbf{x}, \mathbf{x}') + \rho^2 k_{L\mid L}(\mathbf{x}, \mathbf{x}')$ costs only $O(n_H^3)$ per $(\rho, \boldsymbol{\theta}_\delta)$ step and reproduces the full $\mathbf{K}_{\text{joint}}$ posterior *identically* for arbitrary designs:
# - **Why dropping $\rho^2 k_{L\mid L}$ fails on non-nested designs $(\mathbf{X}_H \not\subset \mathbf{X}_L)$:** In sequential multi-fidelity BO, high-fidelity evaluations are routinely queried at promising points $\mathbf{x}_h \notin \mathbf{X}_L$. At such a point, $f_L(\mathbf{x}_h)$ was never observed, so $k_{L\mid L}(\mathbf{x}_h, \mathbf{x}_h) > 0$. If one fits $\delta$ with bare kernel $k_\delta$ alone and adds $\sigma_{\delta \mid H}^2(\mathbf{x}) + \rho^2 \sigma_{L\mid L}^2(\mathbf{x})$ post hoc, then even at a *noiseless observed high-fidelity point* $\mathbf{x}_h \notin \mathbf{X}_L$ $(\sigma_{\varepsilon,H}^2 = 0)$, $\sigma_{\delta \mid H}^2(\mathbf{x}_h) = 0$ leaves spurious non-zero variance $\rho^2 \sigma_{L\mid L}^2(\mathbf{x}_h) > 0$, failing to interpolate $f_H(\mathbf{x}_h)$ with zero uncertainty.
# - **Exact reduction to Le Gratiet (2013) on noise-free nested designs:** When $\mathbf{X}_H \subset \mathbf{X}_L$ and $\sigma_{\varepsilon,L}^2 = 0$, $f_L$ is known without error at every $\mathbf{x}_h \in \mathbf{X}_H$, so $k_{L\mid L}(\mathbf{x}_h, \mathbf{x}') \equiv 0$ for all $\mathbf{x}_h \in \mathbf{X}_H$ and all $\mathbf{x}'$. Then $K_{\text{eff}}(\mathbf{X}_H, \mathbf{X}_H) = K_\delta(\mathbf{X}_H, \mathbf{X}_H)$ and $k_{\text{eff}}(\mathbf{X}_H, \mathbf{x}) = k_\delta(\mathbf{X}_H, \mathbf{x})$, recovering Le Gratiet's decoupled recursion automatically.
#
# ### 2.3 Cost-Aware Expected Improvement and Variance-Reduction Discounting
# Let $f_{H,\min} = \min_{1 \le i \le n_H} y_{H,i}$ be the best observed high-fidelity value, and let $\operatorname{EI}_H(\mathbf{x}) = \operatorname{EI}(\mu_H(\mathbf{x}), \sigma_H(\mathbf{x}); f_{H,\min})$ be the standard high-fidelity expected improvement under $\mathcal{D} = \mathcal{D}_L \cup \mathcal{D}_H$. Evaluating the high-fidelity source directly delivers utility per unit cost $\alpha_H(\mathbf{x}) = \operatorname{EI}_H(\mathbf{x}) / c_H$. Evaluating the *low-fidelity* source $y_L(\mathbf{x}) = f_L(\mathbf{x}) + \varepsilon_L$ does not observe $f_H(\mathbf{x})$ directly; instead, by bivariate Gaussian conditioning, observing $y_L(\mathbf{x})$ reduces the posterior variance of $f_H(\mathbf{x})$ by the squared conditional correlation fraction:
#
# $$\gamma(\mathbf{x}) = \operatorname{Corr}^2\left(f_H(\mathbf{x}), y_L(\mathbf{x}) \mid \mathcal{D}\right) = \frac{\operatorname{Cov}\left(f_H(\mathbf{x}), f_L(\mathbf{x}) \mid \mathcal{D}\right)^2}{\operatorname{Var}\left(y_L(\mathbf{x}) \mid \mathcal{D}\right) \operatorname{Var}\left(f_H(\mathbf{x}) \mid \mathcal{D}\right)} \in [0, 1]$$
#
# Discounting $\operatorname{EI}_H(\mathbf{x})$ by $\gamma(\mathbf{x})$ yields the cost-aware pair evaluated by `multifidelity.cost_aware_step`:
#
# $$\alpha_H(\mathbf{x}) = \frac{\operatorname{EI}_H(\mathbf{x})}{c_H}, \qquad \alpha_L(\mathbf{x}) = \frac{\operatorname{EI}_H(\mathbf{x})   \gamma(\mathbf{x})}{c_L}$$
#
# Notice how $\gamma(\mathbf{x})$ self-regulates across three limiting regimes:
# 1. Near an existing low-fidelity point $(\sigma_{L\mid \mathcal{D}}^2(\mathbf{x}) \to 0)$, $\operatorname{Cov}(f_H(\mathbf{x}), f_L(\mathbf{x}) \mid \mathcal{D}) \to 0$, so $\gamma(\mathbf{x}) \to 0$ and the algorithm refuses to re-sample the cheap source where $f_L$ is already known.
# 2. When discrepancy uncertainty dominates $(\sigma_\delta^2 \gg \rho^2 \sigma_{L\mid L}^2)$, $\gamma(\mathbf{x}) \ll 1$ and the loop switches to high-fidelity refinement.
# 3. When the cheap source is uninformative white noise (where $\sigma_{f,L}^2 \ll \sigma_{\varepsilon,L}^2$ and $\lvert\hat{\rho}\rvert \approx 0$ in practice), $\operatorname{Var}(y_L(\mathbf{x}) \mid \mathcal{D}) \approx \sigma_{\varepsilon,L}^2$ while $\operatorname{Cov}(f_H, f_L \mid \mathcal{D}) \approx 0$, collapsing $\gamma(\mathbf{x}) < c_L / c_H$ so the optimizer allocates budget exclusively to high-fidelity runs.
#
# | Symbol | Meaning | Units / Domain |
# | :--- | :--- | :--- |
# | $f_L(\mathbf{x}), f_H(\mathbf{x})$ | Latent low-fidelity and high-fidelity response functions | Physical response units |
# | $c_L, c_H$ | Evaluation cost of one low-fidelity or high-fidelity query | Cost units $(0 < c_L < c_H)$ |
# | $\rho$ | Autoregressive cross-fidelity scaling factor | Ratio of $H$ to $L$ units |
# | $\delta(\mathbf{x})$ | Additive discrepancy GP $f_H(\mathbf{x}) - \rho f_L(\mathbf{x})$ | High-fidelity response units |
# | $k_{L\mid L}(\mathbf{x}, \mathbf{x}')$ | Low-fidelity posterior covariance conditioned on $\mathbf{y}_L$ | Squared low-fidelity units |
# | $k_{\text{eff}}(\mathbf{x}, \mathbf{x}')$ | Conditional high-fidelity kernel $k_\delta + \rho^2 k_{L\mid L}$ | Squared high-fidelity units |
# | $\gamma(\mathbf{x})$ | Conditional variance-reduction fraction $\operatorname{Corr}^2(f_H(\mathbf{x}), y_L(\mathbf{x}) \mid \mathcal{D})$ | Dimensionless in $[0, 1]$ |

# %% [markdown]
# ## 3. Inside the Algorithm: Step-by-Step Verification and Numerical Watch-Outs
#
# Before using `multifidelity.TwoFidelityGP`, we construct the full $(n_L + n_H) \times (n_L + n_H)$ joint Kennedy & O'Hagan block covariance matrix in NumPy on a *non-nested* 1-D design $(\mathbf{X}_H \not\subset \mathbf{X}_L)$ and verify three mathematical identities:
# 1. Two-stage Schur-complement conditioning with $k_{\text{eff}} = k_\delta + \rho^2 k_{L\mid L}$ matches the full block-Cholesky joint posterior mean and variance to machine precision $(< 10^{-11})$ across the entire domain.
# 2. Dropping $\rho^2 k_{L\mid L}$ inside the discrepancy fit (the naive nested approximation applied to non-nested data) leaves spurious positive variance at noiseless observed high-fidelity points $\mathbf{x}_h \notin \mathbf{X}_L$, whereas $k_{\text{eff}}$ collapses $\operatorname{Var}(f_H(\mathbf{x}_h) \mid \mathbf{y}_L, \mathbf{y}_H) \to 0$ and reduces identically to the decoupled formula when $\mathbf{X}_H \subset \mathbf{X}_L$ is nested and noise-free.
# 3. Replacing $y_L$ with uncorrelated white noise causes `TwoFidelityGP` to shrink $\lvert\hat{\rho}\rvert$ and collapse $\max_{\mathbf{x}} \gamma(\mathbf{x}) \ll c_L / c_H = 0.10$, so `cost_aware_step` selects `"high"` fidelity.
#
# > **Numerical Watch-Outs:**
# > - **Non-nested high-fidelity queries during sequential BO:** Even if an initial multi-fidelity DoE is nested $(\mathbf{X}_H^{(0)} \subset \mathbf{X}_L^{(0)})$, the very first high-fidelity acquisition step typically evaluates an $\mathbf{x}_{\text{new}} \notin \mathbf{X}_L$, breaking nesting immediately. Always include $\rho^2 k_{L\mid L}$ in the discrepancy kernel.
# > - **Include $\sigma_{\varepsilon,L}^2$ in $\operatorname{Var}(y_L \mid \mathcal{D})$:** A noisy cheap sensor delivers noisy observations $y_L = f_L + \varepsilon_L$, not noiseless latent $f_L$. Omitting `self.low.noise` from the denominator of $\gamma(\mathbf{x})$ would overrate noisy low-fidelity sources.
# > - **Flat likelihood ridges in $\rho$ when $f_L$ is constant:** When $f_L$ has near-zero spatial variation, $\rho m_L + m_\delta$ trades off along an unidentifiable ridge; the scale-matched Gaussian prior $\rho \sim \mathcal{N}(0, \tau_\rho^2)$ in `TwoFidelityGP.fit` regularizes $\hat{\rho} \to 0$.

# %%
from engbayesopt import acquisition as acq, bayesopt as bo, benchmarks as bm, gp, kernels as kn, multifidelity as mf

# Non-nested 1-D test design: Xh points (0.22, 0.53, 0.81) do NOT belong to Xl
Xl_nn = np.linspace(0.0, 1.0, 6)[:, None]  # 0.0, 0.2, 0.4, 0.6, 0.8, 1.0
Xh_nn = np.array([[0.22], [0.53], [0.81]])
yl_nn = np.array([bm.forrester_low(x) for x in Xl_nn])
yh_nn = np.array([bm.forrester(x) for x in Xh_nn])
X_eval = np.linspace(0.0, 1.0, 81)[:, None]

kl_fixed = kn.Matern(0.25, 4.0, 2.5)
kd_fixed = kn.Matern(0.35, 2.0, 2.5)
rho_fixed = 2.0
sig_l2, sig_h2 = 1e-8, 1e-10

# 1. Exact (nL + nH) x (nL + nH) joint Kennedy & O'Hagan block Cholesky posterior (zero-mean prior)
nL, nH = len(Xl_nn), len(Xh_nn)
K_LL = kl_fixed(Xl_nn, Xl_nn) + (sig_l2 + 1e-12) * np.eye(nL)
K_LH = rho_fixed * kl_fixed(Xl_nn, Xh_nn)
K_HH = (rho_fixed**2) * kl_fixed(Xh_nn, Xh_nn) + kd_fixed(Xh_nn, Xh_nn) + (sig_h2 + 1e-12) * np.eye(nH)
K_joint = np.block([[K_LL, K_LH], [K_LH.T, K_HH]])

K_star = np.vstack([
    rho_fixed * kl_fixed(Xl_nn, X_eval),
    (rho_fixed**2) * kl_fixed(Xh_nn, X_eval) + kd_fixed(Xh_nn, X_eval),
])
k_ss_diag = (rho_fixed**2) * kl_fixed.diag(X_eval) + kd_fixed.diag(X_eval)

L_joint = np.linalg.cholesky(K_joint)
y_joint = np.r_[yl_nn, yh_nn]
alpha_joint = np.linalg.solve(L_joint.T, np.linalg.solve(L_joint, y_joint))
v_joint = np.linalg.solve(L_joint, K_star)
mu_joint = K_star.T @ alpha_joint
var_joint = np.maximum(k_ss_diag - np.sum(v_joint * v_joint, axis=0), 0.0)

# 2. Two-stage Schur-complement conditioning from scratch
gp_low_0 = gp.GP(kl_fixed.copy(), noise=sig_l2, mean="zero", fit_noise=False).fit(Xl_nn, yl_nn, optimize=False)
k_eff_0 = mf._ConditionalDiscrepancyKernel(kd_fixed.copy(), gp_low_0, rho_fixed)
resid_h = yh_nn - rho_fixed * gp_low_0.predict(Xh_nn)["mean"]
gp_delta_0 = gp.GP(k_eff_0, noise=sig_h2, mean="zero", fit_noise=False).fit(Xh_nn, resid_h, optimize=False)

mu_schur = rho_fixed * gp_low_0.predict(X_eval)["mean"] + gp_delta_0.predict(X_eval)["mean"]
var_schur = gp_delta_0.predict(X_eval)["var"]

assert float(np.max(np.abs(mu_joint - mu_schur))) < 1e-11
assert float(np.max(np.abs(var_joint - var_schur))) < 1e-11

# Contrast naive decoupled variance (dropping rho^2 k_{L|L} on non-nested Xh_nn): fails to vanish at Xh_nn
gp_delta_naive = gp.GP(kd_fixed.copy(), noise=sig_h2, mean="zero", fit_noise=False).fit(Xh_nn, resid_h, optimize=False)
var_naive_at_xh = gp_delta_naive.predict(Xh_nn)["var"] + (rho_fixed**2) * gp_low_0.predict(Xh_nn)["var"]
var_exact_at_xh = gp_delta_0.predict(Xh_nn)["var"]
assert float(np.max(var_exact_at_xh)) < 1e-9
assert float(np.min(var_naive_at_xh)) > 1e-3  # spurious non-zero uncertainty at noiseless observed Xh_nn

# Verify exact collapse to Le Gratiet decoupled variance when Xh_nested is a subset of Xl_nn
Xh_nested = Xl_nn[[1, 3, 4]]
yh_nested = np.array([bm.forrester(x) for x in Xh_nested])
k_ll_on_nested = k_eff_0._low_post_cov(Xh_nested, X_eval)
assert float(np.max(np.abs(k_ll_on_nested))) < 1e-7

# 3. Uninformative white-noise low-fidelity check on TwoFidelityGP and cost_aware_step
Xl_wn = np.linspace(0.0, 1.0, 16)[:, None]
Xh_wn = np.linspace(0.08, 0.92, 6)[:, None]
yl_wn = R(11).normal(0.0, 1.0, len(Xl_wn))
yh_wn = np.array([bm.forrester(x) for x in Xh_wn])
m_wn = mf.TwoFidelityGP().fit(Xl_wn, yl_wn, Xh_wn, yh_wn, R(1))

cov_hl_wn, var_yl_wn = m_wn.cross_covariance_high_low(X_eval)
ph_wn = m_wn.predict(X_eval, "high")
gamma_wn = (cov_hl_wn**2) / np.maximum(var_yl_wn * ph_wn["var"], 1e-18)
step_wn = mf.cost_aware_step(m_wn, X_eval, float(yh_wn.min()), costs=(1.0, 10.0))

assert abs(m_wn.rho) < 0.05
assert float(np.max(gamma_wn)) < 1e-3  # << c_L / c_H = 0.10
assert step_wn["fidelity"] == "high"

print(
    f"Non-nested Schur vs block-Cholesky max diff: mean={float(np.max(np.abs(mu_joint - mu_schur))):.2e}, "
    f"var={float(np.max(np.abs(var_joint - var_schur))):.2e}"
)
print(
    f"Variance at observed non-nested X_H: exact Schur={float(np.max(var_exact_at_xh)):.2e} vs "
    f"naive dropped-term={float(np.max(var_naive_at_xh)):.4f}"
)
print(
    f"White-noise low-fidelity test: fitted rho={m_wn.rho:.4f}, max Corr^2={float(np.max(gamma_wn)):.5f}, "
    f"cost_aware_step fidelity={step_wn['fidelity']}"
)

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# ### 4.1 Surrogate Accuracy on Biased Forrester Fidelities
# On the Forrester multi-fidelity benchmark $(x \in [0, 1])$, the low-fidelity proxy $f_L(x) = 0.5 f_H(x) + 10(x - 0.5) - 5$ scales $f_H$ by $0.5$ (so the true inverse autoregressive factor is $\rho = 2.0$ with linear discrepancy $\delta(x) = -20(x - 0.5) + 10$ everywhere) and shifts the cheap minimum away from the true high-fidelity minimum $x^{\ast} = 0.7572$ $(f_H^{\ast} = -6.0207)$. Fitting `TwoFidelityGP` to $n_L = 11$ cheap points and $n_H = 4$ expensive points recovers $\hat{\rho} \approx 2.00$ and cuts predictive RMSE dramatically compared to a single-fidelity GP trained on the 4 expensive points alone (Figure 1).

# %%
x_dense = np.linspace(0.0, 1.0, 250)[:, None]
y_true_h = np.array([bm.forrester(x) for x in x_dense])
y_true_l = np.array([bm.forrester_low(x) for x in x_dense])

Xl_f = np.linspace(0.0, 1.0, 11)[:, None]
Xh_f = np.array([[0.10], [0.40], [0.70], [0.90]])
yl_f = np.array([bm.forrester_low(x) for x in Xl_f])
yh_f = np.array([bm.forrester(x) for x in Xh_f])

mf_gp = mf.TwoFidelityGP().fit(Xl_f, yl_f, Xh_f, yh_f, R(0))
sf_gp = gp.GP(kn.Matern(0.3, 1.0, 2.5), noise=1e-6).fit(Xh_f, yh_f, rng=R(1))

pred_mf = mf_gp.predict(x_dense, "high")
pred_sf = sf_gp.predict(x_dense)
rmse_mf = float(np.sqrt(np.mean((pred_mf["mean"] - y_true_h) ** 2)))
rmse_sf = float(np.sqrt(np.mean((pred_sf["mean"] - y_true_h) ** 2)))

assert abs(mf_gp.rho - 2.0) < 0.05
assert rmse_mf < 0.15 * rmse_sf

fig, axes = figure(1, 2, width=7.2, height=3.0)

axes[0].plot(x_dense[:, 0], y_true_h, "k--", lw=1.2, label=r"True $f_H(x)$")
axes[0].plot(x_dense[:, 0], pred_sf["mean"], color=COLORS["cobalt"], lw=1.8, label=f"Single GP (RMSE {rmse_sf:.2f})")
axes[0].fill_between(
    x_dense[:, 0], pred_sf["mean"] - 2.0 * pred_sf["std"], pred_sf["mean"] + 2.0 * pred_sf["std"],
    color=COLORS["ice"], alpha=0.85, label=r"$\pm 2\sigma$ band",
)
axes[0].scatter(Xh_f[:, 0], yh_f, c=COLORS["carmine"], edgecolor="white", s=46, zorder=4, label="4 high-fid. obs.")
axes[0].set_ylim(-11.0, 21.5)
axes[0].set_xlabel(r"Normalized input $x$")
axes[0].set_ylabel("Response value")
axes[0].set_title("Single-Fidelity GP (4 High Points)")
axes[0].legend(loc="upper left", bbox_to_anchor=(0.01, 0.88), fontsize=7.5)
panel_label(axes[0], "(a)")

axes[1].plot(x_dense[:, 0], y_true_h, "k--", lw=1.2, label=r"True $f_H(x)$")
axes[1].plot(x_dense[:, 0], y_true_l, ":", color=COLORS["coral"], lw=1.3, label=r"Biased $f_L(x)$")
axes[1].plot(x_dense[:, 0], pred_mf["mean"], color=COLORS["carmine"], lw=1.8, label=f"Co-kriging (RMSE {rmse_mf:.2f})")
axes[1].fill_between(
    x_dense[:, 0], pred_mf["mean"] - 2.0 * pred_mf["std"], pred_mf["mean"] + 2.0 * pred_mf["std"],
    color=COLORS["peach"], alpha=0.85,
)
axes[1].scatter(Xl_f[:, 0], yl_f, marker="o", c=COLORS["coral"], edgecolor="black", s=26, lw=0.5, zorder=3, label="11 low-fid. obs.")
axes[1].scatter(Xh_f[:, 0], yh_f, c=COLORS["carmine"], edgecolor="white", s=46, zorder=4, label="4 high-fid. obs.")
axes[1].set_ylim(-11.0, 21.5)
axes[1].set_xlabel(r"Normalized input $x$")
axes[1].set_ylabel("Response value")
axes[1].set_title(rf"Two-Fidelity Co-Kriging ($\hat{{\rho}} = {mf_gp.rho:.2f}$)")
axes[1].legend(loc="upper left", bbox_to_anchor=(0.01, 0.88), fontsize=7.2)
panel_label(axes[1], "(b)")

show_figure(fig, "ch13_cokriging_posterior")
print(f"Fitted rho = {mf_gp.rho:.4f} (exact 2.0000) | High-fidelity RMSE: single GP = {rmse_sf:.3f}, co-kriging = {rmse_mf:.4f}")

# %% [markdown]
# ### 4.2 Cost-Budgeted Multi-Fidelity Loop vs. Equal-Cost Single-Fidelity BO
# Next we allocate a total evaluation budget of `budget = 80` cost units (with costs $c_L = 1$ and $c_H = 10$, starting from an initial design of $8L + 3H = 38$ cost units) across 3 independent seeds (`R(10)` through `R(12)`), and compare against single-fidelity BO afforded the identical 80-unit budget (8 high-fidelity evaluations: $n_{\text{init}} = 3$ and $n_{\text{iter}} = 5$ sequential queries).

# %%
f_star_forr = bm.CATALOG["forrester"]["fmin"]
mf_runs = [
    mf.optimize_two_fidelity(bm.forrester_low, bm.forrester, [(0.0, 1.0)], costs=(1.0, 10.0), budget=80.0, n_init=(8, 3), rng=R(10 + k))
    for k in range(3)
]
sf_runs = [
    bo.optimize(bm.forrester, [(0.0, 1.0)], n_init=3, n_iter=5, rng=R(20 + k))
    for k in range(3)
]

mf_regrets = np.array([r["best_y"] - f_star_forr for r in mf_runs])
sf_regrets = np.array([r["best_y"] - f_star_forr for r in sf_runs])

assert float(np.median(mf_regrets)) < 0.05
assert float(np.median(mf_regrets)) < 0.25 * float(np.median(sf_regrets))

# Inspect cost-aware variance-reduction profile gamma(x) and EI/cost on the 11L+4H model
cov_hl_f, var_yl_f = mf_gp.cross_covariance_high_low(x_dense)
gamma_f = np.where(pred_mf["var"] > 1e-15, np.clip((cov_hl_f**2) / np.maximum(var_yl_f * pred_mf["var"], 1e-18), 0.0, 1.0), 0.0)
ei_h_f = acq.expected_improvement(pred_mf["mean"], pred_mf["std"], float(yh_f.min()))

fig, axes = figure(1, 2, width=7.2, height=3.0)

axes[0].plot(x_dense[:, 0], ei_h_f / 10.0, "-", color=COLORS["carmine"], lw=1.8, label=r"High-fid. $\mathrm{EI}_H / c_H$")
axes[0].plot(x_dense[:, 0], (ei_h_f * gamma_f) / 1.0, "--", color=COLORS["cobalt"], lw=1.7, label=r"Low-fid. $\mathrm{EI}_H \gamma(x) / c_L$")
for xl_pt in Xl_f[:, 0]:
    axes[0].axvline(xl_pt, color="#dddddd", lw=0.6, zorder=1)
axes[0].set_xlabel(r"Normalized input $x$")
axes[0].set_ylabel("Expected improvement per unit cost")
axes[0].set_title("Cost-Aware Acquisition Profiles")
axes[0].legend(loc="upper left", fontsize=7.6)
panel_label(axes[0], "(a)", x=0.96, y=0.95, ha="right")

# Panel (b): Cumulative cost vs best high-fidelity regret for representative seed R(10) vs equal-cost single-fidelity
rep_mf = mf_runs[0]
mf_costs = [38.0] + [h["spent"] for h in rep_mf["history"]]
mf_hist_reg = [float(rep_mf["y_high"][:3].min() - f_star_forr)] + [h["best_high"] - f_star_forr for h in rep_mf["history"]]

rep_sf = sf_runs[0]
sf_costs = 10.0 * np.arange(3, 9)
sf_hist_reg = [float(np.min(rep_sf["y"][: k]) - f_star_forr) for k in range(3, 9)]

axes[1].step(sf_costs, np.maximum(sf_hist_reg, 1e-5), where="post", color=COLORS["cobalt"], lw=1.7, label="Single-fidelity (8H)")
axes[1].step(mf_costs, np.maximum(mf_hist_reg, 1e-5), where="post", color=COLORS["carmine"], lw=1.8, label="Two-fidelity (cost-aware)")
axes[1].set_yscale("log")
axes[1].set_ylim(8e-4, 25.0)
axes[1].set_xlabel("Cumulative evaluation cost")
axes[1].set_ylabel(r"High-fidelity simple regret $y_{H,\min} - f_H^{\ast}$")
axes[1].set_title("Regret vs. Cumulative Cost Budget")
axes[1].legend(loc="upper right", fontsize=7.6)
panel_label(axes[1], "(b)", x=0.04, y=0.14)

show_figure(fig, "ch13_budgeted_multifidelity")

seq_rep = "".join("L" if h["fidelity"] == "low" else "H" for h in rep_mf["history"])
print(
    f"Representative run (seed 10): fidelity sequence = {seq_rep}, total cost = {rep_mf['spent']:.0f}, "
    f"best_y = {rep_mf['best_y']:.4f} (exact {f_star_forr:.4f})"
)
print(
    f"3-seed median high-fidelity regret at <=80 cost units: "
    f"two-fidelity = {float(np.median(mf_regrets)):.4f} vs single-fidelity = {float(np.median(sf_regrets)):.4f}"
)

# %% [markdown]
# ### How to Read Figures 1 and 2
# - **Figure 1 (`ch13_cokriging_posterior`):** Panel **(a)** fits a single-fidelity Matérn-5/2 GP to 4 expensive Forrester points $(x \in \{0.1, 0.4, 0.7, 0.9\})$: with only 4 points, the posterior misses the deep narrow basin at $x^{\ast} = 0.7572$ (`RMSE = 4.45`). Panel **(b)** fuses the same 4 expensive points with 11 biased low-fidelity observations (orange circles along the dotted curve, whose own minimum sits near $x \approx 0.10$ far from the true basin): `TwoFidelityGP` estimates $\hat{\rho} = 2.00$, learns the linear discrepancy $\delta(x)$, and reconstructs $f_H(x)$ across $[0, 1]$ with `RMSE = 0.18`.
# - **Figure 2 (`ch13_budgeted_multifidelity`):** Panel **(a)** plots high-fidelity $\operatorname{EI}_H / c_H$ (solid red) against discounted low-fidelity $\operatorname{EI}_H \gamma(x) / c_L$ (dashed blue) on the 11L+4H posterior: at every vertical grey line $(x \in \mathbf{X}_L)$, $\gamma(x)$ vanishes so $\alpha_L(x) = 0$ (no duplicate cheap runs), while between grid lines near $x \approx 0.76$, cheap probes yield higher return per unit cost until low-fidelity uncertainty is exhausted. Panel **(b)** shows cumulative cost vs. high-fidelity simple regret: cost-aware co-kriging pinpoints the basin cheaply before spending a high-fidelity confirmation query, achieving orders-of-magnitude lower 3-seed median regret than equal-cost single-fidelity BO.

# %% [markdown]
# ## 5. Summary and Self-Check Questions
#
# ### Key Takeaways
# 1. **Propagated low-fidelity uncertainty:** In $f_H(\mathbf{x}) = \rho f_L(\mathbf{x}) + \delta(\mathbf{x})$, conditioning on $\mathbf{y}_L$ induces the effective high-fidelity kernel $k_{\text{eff}} = k_\delta + \rho^2 k_{L\mid L}$, which guarantees exact co-kriging posteriors on arbitrary non-nested designs while simplifying to Le Gratiet's decoupled recursion when $\mathbf{X}_H \subset \mathbf{X}_L$ is noise-free.
# 2. **Variance-reduction discounting:** Discounting $\operatorname{EI}_H / c_L$ by $\gamma(\mathbf{x}) = \operatorname{Corr}^2(f_H(\mathbf{x}), y_L(\mathbf{x}) \mid \mathcal{D})$ prevents redundant low-fidelity sampling where $f_L$ is already known and naturally transitions from cheap exploration to high-fidelity confirmation.
# 3. **Graceful safeguard against uninformative proxies:** When low-fidelity data is uncorrelated noise, `TwoFidelityGP` regularizes $\lvert\hat{\rho}\rvert \to 0$ and learns $\operatorname{Var}(y_L \mid \mathcal{D}) \approx \sigma_{\varepsilon,L}^2$, driving $\gamma(\mathbf{x}) \ll c_L / c_H$ so sequential budget is allocated directly to high-fidelity evaluations.
#
# ### Self-Check Questions
# > **Question 1:** Why does naive Ordinary Least Squares regression of $y_H(\mathbf{X}_H)$ onto $\mu_{L\mid L}(\mathbf{X}_H)$ give a biased estimate of $\rho$ on the Forrester pair $f_L(x) = 0.5 f_H(x) + 10(x - 0.5) - 5$, whereas maximizing the discrepancy GP's conditional marginal likelihood recovers $\hat{\rho} \approx 2.0$?  
# > **Answer:** On $[0, 1]$, the spatially smooth discrepancy $\delta(x) = -20(x - 0.5) + 10$ happens to correlate linearly with $f_L(x)$ across finite samples. OLS assumes i.i.d. uncorrelated residuals and confounds the linear trend of $\delta(x)$ with $\rho f_L(x)$, whereas maximizing the discrepancy GP log marginal likelihood accounts for the strong spatial correlation $K_\delta(\mathbf{X}_H, \mathbf{X}_H)$ of smooth residuals and isolates the sharp local features shared at ratio $\rho = 2.0$.
#
# > **Question 2:** Why must $\gamma(\mathbf{x})$ divide by $\operatorname{Var}(y_L(\mathbf{x}) \mid \mathcal{D}) = \operatorname{Var}(f_L(\mathbf{x}) \mid \mathcal{D}) + \sigma_{\varepsilon,L}^2$ rather than the noise-free latent variance $\operatorname{Var}(f_L(\mathbf{x}) \mid \mathcal{D})$?  
# > **Answer:** A physical low-fidelity experiment returns a noisy measurement $y_L(\mathbf{x}) = f_L(\mathbf{x}) + \varepsilon_L$. If $\sigma_{\varepsilon,L}^2 \gg \operatorname{Var}(f_L(\mathbf{x}) \mid \mathcal{D})$, a single cheap observation carries almost no information about $f_L(\mathbf{x})$ (and therefore almost none about $f_H(\mathbf{x})$ either); omitting $\sigma_{\varepsilon,L}^2$ from the denominator would falsely predict large variance reduction from a pure-noise sensor.

# %% [markdown]
# ## 6. Exercises
#
# Complete worked solutions with self-verifying assertions and figures are provided in [Worked Solutions](../solutions/13_solutions.ipynb).
#
# 1. **Uninformative White-Noise Low-Fidelity Safeguard:** Replace `benchmarks.forrester_low` with i.i.d. standard normal white noise $y_L(x) \sim \mathcal{N}(0, 1)$ while keeping $f_H = \text{forrester}$, costs $(1.0, 10.0)$, initial design $(10, 4)$, and total budget $70$ across 2 seeds (`R(2)` and `R(3)`). Verify quantitatively that `optimize_two_fidelity` allocates at least $80\%$ of sequential budget cost to high-fidelity evaluations, converging to simple regret below $0.05$.
# 2. **OLS vs. Conditional Marginal Likelihood Estimation of $\rho$:** Implement a two-GP predictor from scratch on the 11L+4H Forrester dataset that estimates $\hat{\rho}_{\text{OLS}}$ by regressing $\mathbf{y}_H$ onto $[\mu_{L\mid L}(\mathbf{X}_H), \mathbf{1}]$, fits a discrepancy GP to $\mathbf{y}_H - \hat{\rho}_{\text{OLS}}\mu_{L\mid L}(\mathbf{X}_H)$, and compares parameter error $\lvert\hat{\rho} - 2\rvert$ and 50-point test RMSE against `TwoFidelityGP`'s conditional marginal-likelihood profile over $\rho \in [-0.5, 3.5]$.
# 3. **Cost-Ratio Sensitivity (`1 : 3` vs. `1 : 30`):** Run `multifidelity.optimize_two_fidelity` on `(forrester_low, forrester)` comparing moderate vs. extreme cost ratios $c_L : c_H \in \{1:3, 1:30\}$ (`R(2)`) with initial design $n_{\text{init}} = (8, 3)$ and incremental sequential budgets $(15, 38)$ beyond initialization. Tabulate exact sequential low-fidelity and high-fidelity query counts, low-fidelity query share, and final high-fidelity simple regret.
