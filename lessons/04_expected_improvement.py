# %% [markdown]
# # 04 · Acquisition Functions: Expected Improvement, Gradients, and Exploration
#
# A fitted Gaussian process converts experimental history into a predictive distribution $Y(\mathbf{x}) \sim \mathcal{N}(\mu(\mathbf{x}), \sigma^2(\mathbf{x}))$, but an experimentalist cannot test a probability distribution—the reactor or solver requires one concrete operating vector $\mathbf{x}_{t+1}$ next. An acquisition function compresses $(\mu(\mathbf{x}), \sigma(\mathbf{x}))$ into a scalar expected-utility surface whose maximizer defines the next experiment. This chapter derives closed-form Expected Improvement and its exact spatial gradient (highlighting an algebraic cancellation of $\nabla z$ terms), verifies both against numerical quadrature, compares Expected Improvement against Probability of Improvement and Lower Confidence Bound, and handles observation noise via denoised incumbents.
#
# **Prerequisites:** [Chapters 01](01_gaussian_processes_from_scratch.ipynb) and [03](03_fitting_hyperparameters.ipynb); Gaussian integration and chain-rule differentiation.  
# **Estimated time:** 60 minutes.

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
#
# 1. **Derive** closed-form Expected Improvement $\operatorname{EI}(\mathbf{x}) = (f_{\min} - \xi - \mu(\mathbf{x}))\Phi(z) + \sigma(\mathbf{x})\phi(z)$ for minimization and verify it against Gauss-Legendre and composite Simpson quadrature to $< 10^{-12}$.
# 2. **Prove and verify** the exact spatial gradient $\nabla \operatorname{EI}(\mathbf{x}) = -\Phi(z)\nabla\mu(\mathbf{x}) + \phi(z)\nabla\sigma(\mathbf{x})$, showing how all $\nabla z(\mathbf{x})$ derivative terms cancel via $\phi'(z) = -z\phi(z)$.
# 3. **Contrast** Expected Improvement (`ei`), Probability of Improvement (`pi`), and Lower Confidence Bound (`lcb`), and tune exploration dials $\xi$ and $\kappa$ (`acq.ucb_kappa`).
# 4. **Select** a bias-corrected incumbent $f_{\min}^{\mathrm{noisy}} = \min_i \mu(\mathbf{x}_i)$ (`acq.noisy_ei_incumbent`) when experimental measurements contain non-negligible noise.
#
# ### Engineering Context
#
# In two or more design dimensions ( $d \ge 3$ ), evaluating an acquisition function on a fine Cartesian mesh scales exponentially as $M^d$ and quickly becomes intractable. Having an exact, smooth closed form for $\operatorname{EI}(\mathbf{x})$ and its gradient $\nabla \operatorname{EI}(\mathbf{x})$ allows multi-start bounded L-BFGS to pinpoint the acquisition global maximum across continuous design boxes in milliseconds.

# %% [markdown]
# ## 2. Physical Principles and Mathematical Formulation
#
# Consider minimizing $f(\mathbf{x})$ given incumbent target $f_{\min}$ and non-negative exploration margin $\xi \ge 0$, defining the effective threshold $\tau = f_{\min} - \xi$. Under the Gaussian predictive distribution $Y(\mathbf{x}) \sim \mathcal{N}(\mu(\mathbf{x}), \sigma^2(\mathbf{x}))$, the non-negative **improvement** over $\tau$ is the random variable $I(\mathbf{x}) = \max(\tau - Y(\mathbf{x}), 0)$.
#
# ### Closed-Form Expected Improvement Derivation
#
# For $\sigma(\mathbf{x}) > 0$, standardize $Y = \mu(\mathbf{x}) + \sigma(\mathbf{x}) u$ with $u \sim \mathcal{N}(0, 1)$, standard normal density $\phi(u) = (2\pi)^{-1/2}e^{-u^2/2}$, and cumulative distribution $\Phi(z) = \int_{-\infty}^z \phi(u) \mathrm{d}u$. Improvement is positive precisely when $\mu + \sigma u \le \tau$, or $u \le z(\mathbf{x})$ where
#
# $$
# z(\mathbf{x}) = \frac{\tau - \mu(\mathbf{x})}{\sigma(\mathbf{x})} = \frac{f_{\min} - \xi - \mu(\mathbf{x})}{\sigma(\mathbf{x})}.
# $$
#
# Taking the expectation over $u \in (-\infty, z]$ and noting that $\phi'(u) = -u\phi(u)$ implies $\int_{-\infty}^z u \phi(u) \mathrm{d}u = [-\phi(u)]_{-\infty}^z = -\phi(z)$, we obtain (Mockus 1975; Jones, Schonlau, and Welch 1998):
#
# $$
# \operatorname{EI}(\mathbf{x}) = \int_{-\infty}^{z(\mathbf{x})} \left[\tau - \mu(\mathbf{x}) - \sigma(\mathbf{x}) u\right]\phi(u) \mathrm{d}u = \underbrace{\left(f_{\min} - \xi - \mu(\mathbf{x})\right)\Phi(z(\mathbf{x}))}_{\text{exploitation (low mean)}} + \underbrace{\sigma(\mathbf{x})\phi(z(\mathbf{x}))}_{\text{exploration (high std)}}.
# $$
#
# In the deterministic limit $\sigma(\mathbf{x}) \to 0^+$, $\sigma\phi(z) \to 0$ and $\Phi(z) \to \mathbb{I}(\tau > \mu(\mathbf{x}))$, recovering $\operatorname{EI}(\mathbf{x}) = \max(f_{\min} - \xi - \mu(\mathbf{x}), 0)$ continuously.
#
# ### Exact Spatial Gradient and Cancellation of $\nabla z$ Terms
#
# Rewrite Expected Improvement compactly using $\tau - \mu = \sigma z$ as $\operatorname{EI}(\mathbf{x}) = \sigma(\mathbf{x})[z\Phi(z) + \phi(z)]$. Differentiating with respect to $\mathbf{x}$ via the product and chain rules yields
#
# $$
# \nabla \operatorname{EI}(\mathbf{x}) = \left[z\Phi(z) + \phi(z)\right]\nabla\sigma(\mathbf{x}) + \sigma(\mathbf{x})\left[\Phi(z)\nabla z + z\phi(z)\nabla z + \phi'(z)\nabla z\right].
# $$
#
# Because $\phi'(z) = -z\phi(z)$, the last two bracketed terms $z\phi(z)\nabla z - z\phi(z)\nabla z = \mathbf{0}$ cancel identically. Next, differentiating $\sigma(\mathbf{x}) z(\mathbf{x}) = \tau - \mu(\mathbf{x})$ gives $\sigma(\mathbf{x})\nabla z = -\nabla\mu(\mathbf{x}) - z\nabla\sigma(\mathbf{x})$. Substituting this relation cancels $z\Phi(z)\nabla\sigma(\mathbf{x})$ as well, leaving the remarkably clean two-term gradient:
#
# $$
# \nabla \operatorname{EI}(\mathbf{x}) = -\Phi(z(\mathbf{x}))\nabla \mu(\mathbf{x}) + \phi(z(\mathbf{x}))\nabla \sigma(\mathbf{x}).
# $$
#
# Since $\Phi(z) > 0$ and $\phi(z) > 0$ everywhere for $\sigma > 0$, Expected Improvement strictly increases whenever $\mu(\mathbf{x})$ decreases ( $\partial \operatorname{EI}/\partial \mu = -\Phi(z) < 0$ ) and strictly increases whenever $\sigma(\mathbf{x})$ increases ( $\partial \operatorname{EI}/\partial \sigma = \phi(z) > 0$ ).
#
# ### Companion Acquisitions and Noisy Incumbents
#
# - **Probability of Improvement (Kushner 1964):** $\operatorname{PI}(\mathbf{x}) = \mathbb{P}(Y(\mathbf{x}) \le f_{\min} - \xi) = \Phi(z(\mathbf{x}))$, which weighs any infinitesimal improvement equally and therefore favors greedy local queries unless $\xi > 0$.
# - **Lower Confidence Bound (Cox and John 1997; Srinivas et al. 2010):** Minimizes the optimistic lower envelope $\operatorname{LCB}(\mathbf{x}) = \mu(\mathbf{x}) - \kappa \sigma(\mathbf{x})$ (equivalently maximizing ${-\operatorname{LCB}}$ ), where $\kappa = \sqrt{\beta_t} \ge 0$ with theoretical finite-domain schedule $\beta_t = 2\log(\lvert \mathcal{D}\rvert t^2 \pi^2 / (6\delta))$.
# - **Noisy Incumbent Correction:** Under additive observation noise $y_i = f(\mathbf{x}_i) + \varepsilon_i$, the raw minimum $\min_i y_i$ suffers downward **winner's-curse bias** (selecting the luckiest negative noise realization). Replacing $f_{\min}$ with $f_{\min}^{\mathrm{noisy}} = \min_{1 \le i \le n} \mu(\mathbf{x}_i)$ anchors improvement to the best denoised posterior estimate.
#
# | Symbol | Meaning | Dimensions / Units |
# | :--- | :--- | :--- |
# | $f_{\min}, \xi$ | Incumbent objective value and non-negative exploration margin | Objective units |
# | $\tau$ | Margin-shifted target threshold $f_{\min} - \xi$ | Objective units |
# | $z(\mathbf{x})$ | Standardized improvement score $(f_{\min} - \xi - \mu(\mathbf{x})) / \sigma(\mathbf{x})$ | Dimensionless |
# | $\phi(z), \Phi(z)$ | Standard normal PDF and CDF evaluated at $z$ | Dimensionless |
# | $\operatorname{EI}(\mathbf{x})$ | Expected Improvement $\mathbb{E}[\max(\tau - Y(\mathbf{x}), 0)]$ | Objective units |
# | $\operatorname{PI}(\mathbf{x})$ | Probability of Improvement $\mathbb{P}(Y(\mathbf{x}) \le \tau)$ | Dimensionless probability |
# | $\operatorname{LCB}(\mathbf{x}), \kappa$ | Lower Confidence Bound $\mu(\mathbf{x}) - \kappa \sigma(\mathbf{x})$ and std multiplier $\kappa \ge 0$ | Objective units / dimensionless |

# %%
from engbayesopt import acquisition as acq
from engbayesopt import benchmarks as bm
from engbayesopt import gp
from engbayesopt import kernels as kn
from engbayesopt import optim
from engbayesopt import special as sf

# %% [markdown]
# ## 3. Inside the Algorithm: Step-by-Step Verification and Numerical Watch-Outs
#
# Before calling `engbayesopt.acquisition`, we verify our closed-form Expected Improvement formula from scratch in pure NumPy against two independent deterministic quadrature rules—64-node Gauss-Legendre quadrature and composite Simpson's rule—integrating $\int_{-\infty}^{\tau} (\tau - y) p(y) \mathrm{d}y$ across multiple $(\mu, \sigma, f_{\min}, \xi)$ regimes. Notice that integrating exactly up to the kink $y = \tau$ (rather than integrating $\max(\tau - y, 0)$ across the non-smooth corner) gives spectral accuracy for Gauss-Legendre and fourth-order accuracy $\mathcal{O}(h^4)$ for Simpson's rule. We also verify the simplified gradient formula (free of $\nabla z$ terms) against central finite differences on a fitted GP.

# %%
def ei_closed_np(mu: float, sigma: float, f_min: float, xi: float = 0.0) -> float:
    """Closed-form Expected Improvement in pure Python/NumPy with zero-std guard."""
    imp = f_min - xi - mu
    if sigma <= 0.0:
        return max(imp, 0.0)
    z = imp / sigma
    phi = math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    Phi = 0.5 * math.erfc(-z / math.sqrt(2.0))
    return max(imp * Phi + sigma * phi, 0.0)


def ei_quadrature_gl(mu: float, sigma: float, f_min: float, xi: float = 0.0, n_nodes: int = 64) -> float:
    """64-node Gauss-Legendre quadrature on the smooth truncated half-interval [mu - 12 sigma, tau]."""
    tau = f_min - xi
    lo = mu - 12.0 * sigma
    if sigma <= 0.0 or tau <= lo:
        return max(tau - mu, 0.0) if sigma <= 0.0 else 0.0
    nodes, weights = np.polynomial.legendre.leggauss(n_nodes)
    y_pts = 0.5 * (tau - lo) * nodes + 0.5 * (tau + lo)
    w_pts = 0.5 * (tau - lo) * weights
    pdf = np.exp(-0.5 * ((y_pts - mu) / sigma) ** 2) / (sigma * math.sqrt(2.0 * math.pi))
    return float(np.sum(w_pts * (tau - y_pts) * pdf))


def ei_quadrature_simpson(mu: float, sigma: float, f_min: float, xi: float = 0.0, n_panels: int = 4000) -> float:
    """Composite Simpson's 1/3 rule on [mu - 12 sigma, tau] with even n_panels."""
    tau = f_min - xi
    lo = mu - 12.0 * sigma
    if sigma <= 0.0 or tau <= lo:
        return max(tau - mu, 0.0) if sigma <= 0.0 else 0.0
    y_pts = np.linspace(lo, tau, n_panels + 1)
    h = (tau - lo) / n_panels
    pdf = np.exp(-0.5 * ((y_pts - mu) / sigma) ** 2) / (sigma * math.sqrt(2.0 * math.pi))
    f_vals = (tau - y_pts) * pdf
    coeff = np.ones(n_panels + 1)
    coeff[1:-1:2] = 4.0
    coeff[2:-2:2] = 2.0
    return float((h / 3.0) * np.sum(coeff * f_vals))


quad_cases = [
    ("High improvement (z > 0)", 0.20, 0.80, 0.60, 0.00),
    ("Incumbent tie (z = 0)", -1.50, 0.65, -1.50, 0.00),
    ("Exploratory tail (z < 0, xi > 0)", 1.20, 0.75, 0.50, 0.15),
    ("Deep tail (z = -3.0)", 2.30, 0.50, 0.80, 0.00),
]

quad_rows = []
for label, mu_c, sd_c, best_c, xi_c in quad_cases:
    val_cf = ei_closed_np(mu_c, sd_c, best_c, xi_c)
    val_gl = ei_quadrature_gl(mu_c, sd_c, best_c, xi_c)
    val_sp = ei_quadrature_simpson(mu_c, sd_c, best_c, xi_c)
    err_gl = abs(val_cf - val_gl)
    err_sp = abs(val_cf - val_sp)
    assert err_gl < 1e-13, f"Gauss-Legendre mismatch on {label}: {err_gl}"
    assert err_sp < 1e-12, f"Simpson mismatch on {label}: {err_sp}"
    quad_rows.append((label, val_cf, err_gl, err_sp))

table(quad_rows, ["Regime", "Closed-form EI", "|CF - Gauss-Legendre|", "|CF - Simpson|"], fmt="%.3e")

# Verify spatial gradient dEI/dx = -Phi(z) dmu/dx + phi(z) dsigma/dx on 4-point Forrester GP
X_f4 = np.array([[0.05], [0.30], [0.55], [0.80]])
y_f4 = np.array([bm.forrester(x) for x in X_f4])
gp_f4 = gp.GP(kn.Matern(0.20, 1.0, 2.5), noise=1e-6, fit_noise=False).fit(X_f4, y_f4, optimize=False)
best_f4 = float(np.min(y_f4))

x_probe = np.array([0.87])
p_probe = gp_f4.predict(x_probe[None, :])
pg_probe = gp_f4.predict_grad(x_probe)
z_pr = (best_f4 - float(p_probe["mean"][0])) / float(p_probe["std"][0])
grad_manual = -float(sf.norm_cdf(z_pr)) * pg_probe["dmean"] + float(sf.norm_pdf(z_pr)) * pg_probe["dstd"]
grad_lib = acq.ei_grad(p_probe["mean"][0], p_probe["std"][0], pg_probe["dmean"], pg_probe["dstd"], best_f4)
grad_fd = optim.finite_difference_grad(
    lambda u: float(acq.expected_improvement(gp_f4.predict(u[None, :])["mean"], gp_f4.predict(u[None, :])["std"], best_f4)[0]),
    x_probe,
)

assert float(np.max(np.abs(grad_manual - grad_lib))) < 1e-14, "Manual vs acq.ei_grad mismatch"
assert float(np.max(np.abs(grad_manual - grad_fd))) < 1e-7, f"EI gradient FD mismatch: {abs(grad_manual[0] - grad_fd[0])}"
print(f"\ndEI/dx at x = 0.87: manual = {grad_manual[0]:.7f}, library = {grad_lib[0]:.7f}, FD = {grad_fd[0]:.7f}")

# %% [markdown]
# ### Numerical Watch-Outs
#
# 1. **Zero-variance division at noise-free data sites:** At an exact training input $\mathbf{x}_i$ with $\sigma_n^2 = 0$, $\sigma(\mathbf{x}_i) = 0$ and $\mu(\mathbf{x}_i) = y_i \ge f_{\min}$, so naive evaluation `(f_min - mu) / std` produces `0.0 / 0.0 = NaN` or `-inf`. Always mask `std > 0` inside `np.errstate(divide="ignore", invalid="ignore")` and fall back to the exact limit `np.maximum(f_min - xi - mu, 0.0)`.
# 2. **Vanishing gradients on flat EI plateaus:** Whenever $\mu(\mathbf{x})$ exceeds $f_{\min}$ by more than $6\sigma(\mathbf{x})$ ( $z < -6$ ), both $\Phi(z) < 10^{-9}$ and $\phi(z) < 10^{-8}$ underflow toward zero, creating vast flat plains where local gradient ascent stalls immediately. `bo.maximize_acquisition` overcomes this by screening $1000$ uniform random points first and launching bounded L-BFGS from the top `n_starts=5` non-zero peaks.
# 3. **Winner's-curse stagnation under noise:** If measurements have noise $\sigma_n = 1.0$ and one lucky draw hits $y_k = f(\mathbf{x}_k) - 2.5$, setting $f_{\min} = y_k$ demands improvements beyond an unrepeatable noise outlier, depressing EI everywhere. Using `acq.noisy_ei_incumbent(model)` restores a realistic target.

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# Using `engbayesopt.acquisition`, we now compare `expected_improvement`, `probability_of_improvement`, and `lower_confidence_bound` side by side on the four-point Forrester posterior, examine how exploration margin $\xi$ and confidence multiplier $\kappa$ shift query locations, and quantify denoised incumbent selection on 12 noisy Forrester observations with $\sigma_n = 1.0$ (`Tier 1` analytical verification and `Tier 2` noisy incumbent recovery).

# %%
xx_acq = np.linspace(0.0, 1.0, 401)[:, None]
pred_f4 = gp_f4.predict(xx_acq)

ei_vals = acq.expected_improvement(pred_f4["mean"], pred_f4["std"], best_f4, xi=0.0)
pi_vals = acq.probability_of_improvement(pred_f4["mean"], pred_f4["std"], best_f4, xi=0.0)
lcb_vals = acq.lower_confidence_bound(pred_f4["mean"], pred_f4["std"], beta=2.0)
neg_lcb_scaled = (lcb_vals.max() - lcb_vals) / np.ptp(lcb_vals)

x_ei = float(xx_acq[int(np.argmax(ei_vals)), 0])
x_pi = float(xx_acq[int(np.argmax(pi_vals)), 0])
x_lcb = float(xx_acq[int(np.argmin(lcb_vals)), 0])

# Verify ordering on right-hand Forrester well (incumbent at x = 0.80): PI hugs incumbent closest, LCB pushes furthest into wide right/interior uncertainty
assert abs(x_pi - 0.80) < abs(x_ei - 0.80) <= abs(x_lcb - 0.80) + 1e-3, (
    f"Expected PI closest to incumbent x=0.80, got PI={x_pi}, EI={x_ei}, LCB={x_lcb}"
)

# Noisy incumbent demonstration (12 observations of Forrester with additive noise sd = 1.0)
rng_nz = R(5)
X_nz = np.sort(rng_nz.random(12))[:, None]
y_true_nz = np.array([bm.forrester(x) for x in X_nz])
y_obs_nz = y_true_nz + 1.0 * rng_nz.normal(size=12)
gp_nz = gp.GP(kn.Matern(0.20, 1.0, 2.5), noise=1.0, fit_noise=False).fit(X_nz, y_obs_nz, optimize=False)

raw_best = float(np.min(y_obs_nz))
denoised_best = acq.noisy_ei_incumbent(gp_nz)
idx_denoised = int(np.argmin(gp_nz.predict(X_nz)["mean"]))
true_at_denoised = float(bm.forrester(X_nz[idx_denoised]))

assert raw_best < true_at_denoised, "Raw noisy minimum should exhibit downward optimistic bias here"
assert abs(denoised_best - true_at_denoised) < abs(raw_best - true_at_denoised), "Denoised incumbent should lie closer to true latent value"

print(f"Acquisition optimizers on 4-pt posterior: PI = {x_pi:.3f}, EI = {x_ei:.3f}, LCB(kappa=2) = {x_lcb:.3f}")
print(
    f"Noisy Forrester (sd=1.0): raw min y = {raw_best:.3f}, denoised GP incumbent = {denoised_best:.3f}, "
    f"true f at denoised point = {true_at_denoised:.3f}"
)

# %%
# Figure 1: Stacked 2-row comparison of 4-point Forrester GP posterior and EI / PI / -LCB acquisition profiles
fig, (ax1, ax2) = figure(2, 1, width=6.5, height=4.4, sharex=True)

ax1.plot(xx_acq[:, 0], [bm.forrester(x) for x in xx_acq], "--", color="#555555", lw=1.1, label=r"True $f(x)$")
ax1.fill_between(
    xx_acq[:, 0],
    pred_f4["mean"] - 2.0 * pred_f4["std"],
    pred_f4["mean"] + 2.0 * pred_f4["std"],
    color=COLORS["ice"],
    alpha=0.95,
    label=r"Posterior $\pm 2\sigma(x)$",
)
ax1.plot(xx_acq[:, 0], pred_f4["mean"], color=COLORS["cobalt"], lw=1.8, label=r"Posterior mean $\mu(x)$")
ax1.axhline(best_f4, ls=":", color=COLORS["crimson"], lw=1.1, label=rf"Incumbent $f_{{\min}} = {best_f4:.2f}$")
ax1.scatter(X_f4[:, 0], y_f4, color="#111111", s=34, zorder=5, label="4 observations")
ax1.set_ylabel(r"Objective $f(x)$ (-)")
ax1.set_ylim(-9.0, 18.0)
ax1.legend(loc="upper left", ncol=2, fontsize=7.6)
panel_label(ax1, "(a)", x=0.93, y=0.93)

acq_cols = [COLORS["crimson"], COLORS["indigo"], COLORS["cerulean"]]
ax2.plot(xx_acq[:, 0], ei_vals / ei_vals.max(), "-", color=acq_cols[0], lw=1.9, label=rf"EI / max (argmax {x_ei:.3f})")
ax2.plot(xx_acq[:, 0], pi_vals / pi_vals.max(), "--", color=acq_cols[1], lw=1.5, label=rf"PI / max (argmax {x_pi:.3f})")
ax2.plot(xx_acq[:, 0], neg_lcb_scaled, "-.", color=acq_cols[2], lw=1.5, label=rf"$-\mathrm{{LCB}}$ scaled ($\kappa=2$, {x_lcb:.3f})")
for x_opt, col in zip((x_ei, x_pi, x_lcb), acq_cols):
    ax2.axvline(x_opt, ls=":", color=col, lw=1.1)

ax2.set_xlabel(r"Design coordinate $x$ (-)")
ax2.set_ylabel("Normalized utility (-)")
ax2.set_xlim(0.0, 1.0)
ax2.set_ylim(-0.04, 1.12)
ax2.legend(loc="upper left", fontsize=7.8)
panel_label(ax2, "(b)", x=0.58, y=0.93)

show_figure(fig, "ch04_acquisitions_comparison")

# %%
# Figure 2: (a) Effect of exploration margin xi on EI; (b) Noisy observations and denoised incumbent
fig, (ax1, ax2) = figure(1, 2, width=6.8, height=2.9)

xi_list = (0.0, 0.5, 2.0)
xi_cols = palette(3)
for xi_val, col in zip(xi_list, xi_cols):
    ei_xi = acq.expected_improvement(pred_f4["mean"], pred_f4["std"], best_f4, xi=xi_val)
    x_peak = float(xx_acq[int(np.argmax(ei_xi)), 0])
    ax1.plot(xx_acq[:, 0], ei_xi / ei_xi.max(), color=col, lw=1.6, label=rf"$\xi = {xi_val:.1f}$ (peak {x_peak:.2f})")
    ax1.axvline(x_peak, ls=":", color=col, lw=0.9)

ax1.set_xlabel(r"Design coordinate $x$ (-)")
ax1.set_ylabel("Normalized EI (-)")
ax1.set_xlim(0.0, 1.0)
ax1.set_ylim(-0.04, 1.12)
ax1.legend(loc="upper left", fontsize=7.6)
panel_label(ax1, "(a)", x=0.58, y=0.95)

pred_nz_grid = gp_nz.predict(xx_acq)
ax2.plot(xx_acq[:, 0], [bm.forrester(x) for x in xx_acq], "--", color="#555555", lw=1.1, label=r"True $f(x)$")
ax2.fill_between(
    xx_acq[:, 0],
    pred_nz_grid["mean"] - 2.0 * pred_nz_grid["std"],
    pred_nz_grid["mean"] + 2.0 * pred_nz_grid["std"],
    color=COLORS["ice"],
    alpha=0.95,
)
ax2.plot(xx_acq[:, 0], pred_nz_grid["mean"], color=COLORS["cobalt"], lw=1.7, label=r"GP mean $\mu(x)$")
ax2.scatter(X_nz[:, 0], y_obs_nz, color="#222222", s=22, zorder=4, label="Noisy $y_i$")
ax2.axhline(raw_best, ls="--", color=COLORS["crimson"], lw=1.2, label=rf"Raw $\min y_i = {raw_best:.2f}$")
ax2.axhline(denoised_best, ls="-.", color=COLORS["indigo"], lw=1.3, label=rf"Denoised $\min \mu(x_i) = {denoised_best:.2f}$")
ax2.set_xlabel(r"Design coordinate $x$ (-)")
ax2.set_ylabel(r"Response $y$ (-)")
ax2.set_xlim(-0.025, 1.025)
ax2.set_ylim(-9.5, 18.0)
ax2.legend(loc="upper left", fontsize=7.1)
panel_label(ax2, "(b)", x=0.80, y=0.95)

show_figure(fig, "ch04_exploration_dials_and_noise")

# %% [markdown]
# ### How to Read Figures 1 and 2
#
# - **Figure 1(a)–(b) — Three philosophies on one posterior:** In panel (a), the best observation among `[0.05, 0.30, 0.55, 0.80]` sits at $x = 0.80$ ( $f_{\min} = -4.95$, horizontal crimson dotted line). In panel (b), Probability of Improvement (indigo dashed) spikes almost on top of the incumbent ( $x = 0.802$ ), seeking a near-certain tiny gain. Lower Confidence Bound with $\kappa = 2$ (cerulean dash-dot) pushes furthest rightward into the wide boundary uncertainty ( $x = 0.888$ ). Expected Improvement (crimson solid) compromises at $x = 0.850$, weighting improvement *magnitude* against uncertainty. Notice also that all three functions vanish identically at the three higher-cost observations where $\sigma = 0$ and $\mu > f_{\min}$.
# - **Figure 2(a) — Margin $\xi$ as an exploration dial:** Raising $\xi$ from $0.0$ to $2.0$ lowers the effective threshold $\tau = f_{\min} - \xi$, disqualifying modest local gains near $x = 0.80$ and shifting the acquisition maximum further out into high-variance territory.
# - **Figure 2(b) — Guarding against lucky noise outliers:** With additive noise $\sigma_n = 1.0$, one measurement dipped below the true curve at its location to $\min_i y_i = -4.56$. `acq.noisy_ei_incumbent` replaces that optimistic draw with the denoised posterior minimum $\min_i \mu(x_i) = -2.16$, closely tracking the true underlying response ( $f = -2.32$ ) among the sampled sites.

# %% [markdown]
# ## 5. Summary and Self-Check Questions
#
# ### Key Takeaways
#
# - **Closed-form EI decomposes cleanly:** $\operatorname{EI}(\mathbf{x}) = (f_{\min} - \xi - \mu(\mathbf{x}))\Phi(z) + \sigma(\mathbf{x})\phi(z)$ adds an exploitation term favoring low $\mu$ to an exploration term favoring wide $\sigma$, vanishing at evaluated points when $\sigma = 0$.
# - **Derivative cancellation simplifies gradient optimization:** Because $\phi'(z) = -z\phi(z)$, all $\nabla z$ contributions cancel out of $\nabla \operatorname{EI}(\mathbf{x}) = -\Phi(z)\nabla\mu(\mathbf{x}) + \phi(z)\nabla\sigma(\mathbf{x})$.
# - **Noisy data require denoised incumbents:** Replacing $\min_i y_i$ with $\min_i \mu(\mathbf{x}_i)$ eliminates winner's-curse underestimation of Expected Improvement.
#
# ### Self-Check Questions
#
# 1. **Question:** At an untested location $\mathbf{x}$ whose predicted mean equals the current incumbent ( $\mu(\mathbf{x}) = f_{\min}$, $\xi = 0$ ), what is $\operatorname{EI}(\mathbf{x})$?  
#    **Answer:** Here $z = 0$, so $(f_{\min} - \mu)\Phi(0) = 0$ and $\operatorname{EI}(\mathbf{x}) = \sigma(\mathbf{x})\phi(0) = \sigma(\mathbf{x}) / \sqrt{2\pi} \approx 0.3989 \sigma(\mathbf{x})$: expected gain scales linearly with predictive uncertainty.
#
# 2. **Question:** Why is Expected Improvement multimodal even when the true objective $f(\mathbf{x})$ is unimodal (convex)?  
#    **Answer:** Because $\sigma(\mathbf{x})$ drops to near zero at every observation $\mathbf{x}_1, \dots, \mathbf{x}_t$, carving $t$ valleys of near-zero EI across the domain and splitting the acquisition surface into separate humps inside each inter-point gap.
#
# 3. **Question:** How does Srinivas et al.'s (2010) schedule `acq.ucb_kappa(t, domain_size, delta)` evolve with iteration index $t$, and why?  
#    **Answer:** Since $\beta_t = 2\log(\lvert\mathcal{D}\rvert t^2 \pi^2 / (6\delta))$, the multiplier $\kappa_t = \sqrt{\beta_t} \propto \sqrt{\log t}$ grows slowly and monotonically with $t$ so that union-bound confidence intervals hold simultaneously across all iterations with probability at least $1 - \delta$, guaranteeing asymptotic no-regret exploration.

# %% [markdown]
# ## 6. Exercises
#
# 1. **Maximization-to-minimization duality of Expected Improvement:** Derive the closed-form Expected Improvement $\operatorname{EI}_{\max}(\mathbf{x}) = \mathbb{E}[\max(Y(\mathbf{x}) - f_{\max} - \xi, 0)]$ for maximizing an objective with predictive normal $Y(\mathbf{x}) \sim \mathcal{N}(\mu(\mathbf{x}), \sigma^2(\mathbf{x}))$ over incumbent $f_{\max}$. Prove algebraically—and verify numerically across 500 random $(\mu, \sigma, f_{\max}, \xi)$ tuples—that $\operatorname{EI}_{\max}(\mu, \sigma, f_{\max}, \xi)$ equals the minimization implementation `acq.expected_improvement(-mu, sigma, -f_max, xi)` to machine precision.
# 2. **One-step lookahead Knowledge Gradient vs. myopic Expected Improvement:** On the four-point Forrester posterior of this chapter, evaluate `acq.knowledge_gradient_discrete(model, xx_grid, x)` across a 101-point candidate grid under both near-noiseless observations ( $\sigma_n^2 = 10^{-6}$ ) and moderate measurement noise ( $\sigma_n^2 = 0.25$ ). Plot normalized EI against normalized KG in both regimes and explain physically when and why KG's argmax diverges from EI's.
# 3. **Implement vectorized Expected Improvement with zero-variance and deep-tail verification:** Write `expected_improvement_safe(mean, std, best, xi=0.0)` from scratch in NumPy using `sf.norm_cdf` and `sf.norm_pdf` with safe zero-standard-deviation handling. Verify smooth continuity as $\sigma \downarrow 0$ across $\{10^{-2}, 10^{-6}, 10^{-12}, 0\}$ for both $\mu < f_{\min}$ and $\mu > f_{\min}$, and verify agreement to $< 10^{-14}$ against `acq.expected_improvement` on 1000 random test triples (with every tenth entry set to exact $\sigma = 0$ ).
#
# [Worked Solutions](../solutions/04_solutions.ipynb)
