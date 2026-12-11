# %% [markdown]
# # Solutions · 04 — Acquisition Functions: Expected Improvement, Gradients, and Exploration
#
# Worked quantitative solutions to the exercises in [Chapter 04](../notebooks/04_expected_improvement.ipynb).

# %%
from engbayesopt import acquisition as acq
from engbayesopt import benchmarks as bm
from engbayesopt import gp
from engbayesopt import kernels as kn
from engbayesopt import special as sf

# %% [markdown]
# ## Exercise 1
#
# **Problem restatement:** Derive the closed-form Expected Improvement $\operatorname{EI}_{\max}(\mathbf{x}) = \mathbb{E}[\max(Y(\mathbf{x}) - f_{\max} - \xi, 0)]$ for maximizing an objective with predictive normal $Y(\mathbf{x}) \sim \mathcal{N}(\mu(\mathbf{x}), \sigma^2(\mathbf{x}))$ over incumbent $f_{\max}$. Prove algebraically — and verify numerically across 500 random $(\mu, \sigma, f_{\max}, \xi)$ tuples — that $\operatorname{EI}_{\max}(\mu, \sigma, f_{\max}, \xi)$ equals `acq.expected_improvement(-mu, sigma, -f_max, xi)` to machine precision.
#
# ### Algebraic Proof
#
# Let $Y = \mu + \sigma u$ with $u \sim \mathcal{N}(0, 1)$ and $\sigma > 0$. Improvement over threshold $f_{\max} + \xi$ occurs when $\mu + \sigma u \ge f_{\max} + \xi$, or $u \ge -z_{\max}$ where $z_{\max} = (\mu - f_{\max} - \xi)/\sigma$. By symmetry of the standard normal density $\phi(-v) = \phi(v)$, substituting $v = -u$ maps $u \in [-z_{\max}, \infty)$ onto $v \in (-\infty, z_{\max}]$:
#
# $$
# \operatorname{EI}_{\max}(\mu, \sigma, f_{\max}, \xi) = \int_{-\infty}^{z_{\max}} \left(\mu - f_{\max} - \xi - \sigma v\right)\phi(v) \mathrm{d}v = \left(\mu - f_{\max} - \xi\right)\Phi(z_{\max}) + \sigma \phi(z_{\max}).
# $$
#
# Now evaluate the minimization formula $\operatorname{EI}_{\min}(\tilde{\mu}, \sigma, \tilde{f}_{\min}, \xi) = (\tilde{f}_{\min} - \xi - \tilde{\mu})\Phi(\tilde{z}) + \sigma\phi(\tilde{z})$ at negated mean $\tilde{\mu} = -\mu$ and negated incumbent $\tilde{f}_{\min} = -f_{\max}$:
#
# $$
# \tilde{f}_{\min} - \xi - \tilde{\mu} = -f_{\max} - \xi - (-\mu) = \mu - f_{\max} - \xi, \qquad \tilde{z} = \frac{\tilde{f}_{\min} - \xi - \tilde{\mu}}{\sigma} = z_{\max}.
# $$
#
# Every factor matches identically, proving $\operatorname{EI}_{\max}(\mu, \sigma, f_{\max}, \xi) \equiv \operatorname{EI}_{\min}(-\mu, \sigma, -f_{\max}, \xi)$ for all $\sigma \ge 0$ and $\xi \ge 0$.

# %%
rng_ex1 = R(41)
mu_rand = rng_ex1.normal(loc=1.5, scale=3.0, size=500)
sd_rand = np.abs(rng_ex1.normal(loc=0.8, scale=0.6, size=500))
sd_rand[::25] = 0.0  # include exact zero-variance points
fmax_rand = rng_ex1.normal(loc=1.5, scale=3.0, size=500)
xi_val = 0.12

imp_max = mu_rand - fmax_rand - xi_val
with np.errstate(divide="ignore", invalid="ignore"):
    z_max = np.where(sd_rand > 0.0, imp_max / sd_rand, 0.0)
    ei_max_direct = np.where(
        sd_rand > 0.0,
        imp_max * sf.norm_cdf(z_max) + sd_rand * sf.norm_pdf(z_max),
        np.maximum(imp_max, 0.0),
    )
ei_max_direct = np.maximum(ei_max_direct, 0.0)

# Evaluate library minimization EI row-by-row via (-mu, sd, -f_max, xi)
ei_via_neg = np.array(
    [acq.expected_improvement(np.array([-m]), np.array([s]), best=float(-fm), xi=xi_val)[0] for m, s, fm in zip(mu_rand, sd_rand, fmax_rand)]
)

max_duality_err = float(np.max(np.abs(ei_max_direct - ei_via_neg)))
assert max_duality_err < 1e-14, f"Duality identity error exceeded machine precision: {max_duality_err}"
print(f"Tested 500 random (mu, sigma, f_max, xi) tuples (including 20 with sigma = 0): max discrepancy = {max_duality_err:.2e}")

# %% [markdown]
# **Interpretation:** Negating observed targets ( $y \mapsto -y$ ) reduces any maximization problem — such as maximizing catalytic conversion or specific strength — directly to minimization without duplicating acquisition or gradient code.

# %% [markdown]
# ## Exercise 2
#
# **Problem restatement:** On the four-point Forrester posterior ( $X = [[0.05], [0.30], [0.55], [0.80]]^{\top}$ ), evaluate `acq.knowledge_gradient_discrete(model, xx_grid, x)` across a 101-point candidate grid under both near-noiseless observations ( $\sigma_n^2 = 10^{-6}$ ) and moderate measurement noise ( $\sigma_n^2 = 0.25$ ). Plot normalized EI against normalized KG in both regimes and explain physically when and why KG's argmax diverges from EI's.

# %%
X4 = np.array([[0.05], [0.30], [0.55], [0.80]])
y4 = np.array([bm.forrester(x) for x in X4])
xx101 = np.linspace(0.0, 1.0, 101)[:, None]

gp_clean = gp.GP(kn.Matern(0.20, 1.0, 2.5), noise=1e-6, fit_noise=False).fit(X4, y4, optimize=False)
gp_noisy = gp.GP(kn.Matern(0.20, 1.0, 2.5), noise=0.25, fit_noise=False).fit(X4, y4, optimize=False)

p_clean = gp_clean.predict(xx101)
p_noisy = gp_noisy.predict(xx101)

ei_clean = acq.expected_improvement(p_clean["mean"], p_clean["std"], float(np.min(y4)))
kg_clean = np.array([acq.knowledge_gradient_discrete(gp_clean, xx101, x) for x in xx101])

inc_noisy = acq.noisy_ei_incumbent(gp_noisy)
ei_noisy = acq.expected_improvement(p_noisy["mean"], p_noisy["std"], inc_noisy)
kg_noisy = np.array([acq.knowledge_gradient_discrete(gp_noisy, xx101, x) for x in xx101])

x_ei_clean = float(xx101[int(np.argmax(ei_clean)), 0])
x_kg_clean = float(xx101[int(np.argmax(kg_clean)), 0])
x_ei_noisy = float(xx101[int(np.argmax(ei_noisy)), 0])
x_kg_noisy = float(xx101[int(np.argmax(kg_noisy)), 0])

kg_rows = [
    ("Near-noiseless (sn2 = 1e-6)", x_ei_clean, x_kg_clean, float(ei_clean[80]), float(kg_clean[80])),
    ("Noisy observations (sn2 = 0.25)", x_ei_noisy, x_kg_noisy, float(ei_noisy[80]), float(kg_noisy[80])),
]
table(kg_rows, ["Regime", "EI argmax", "KG argmax", "EI at x=0.80", "KG at x=0.80"], fmt="%.4f")

assert float(np.max(kg_clean)) > 0.0 and float(np.max(kg_noisy)) > 0.0, "Knowledge gradient must be strictly positive"
assert float(kg_noisy[80]) > 0.0, "Under noise, re-measuring at an existing sample x=0.80 still yields strictly positive KG"

# %%
# Publication figure comparing normalized EI and discrete Knowledge Gradient in noiseless vs noisy regimes
fig, (ax1, ax2) = figure(1, 2, width=6.8, height=2.9, sharey=True)

ax1.plot(xx101[:, 0], ei_clean / ei_clean.max(), "-", color=COLORS["cobalt"], lw=1.7, label=f"EI (peak {x_ei_clean:.2f})")
ax1.plot(xx101[:, 0], kg_clean / kg_clean.max(), "--", color=COLORS["crimson"], lw=1.7, label=f"KG (peak {x_kg_clean:.2f})")
for xv in X4[:, 0]:
    ax1.axvline(xv, ls=":", color="#999999", lw=0.8)
ax1.set_xlabel(r"Candidate coordinate $x$ (-)")
ax1.set_ylabel("Normalized acquisition (-)")
ax1.set_xlim(0.0, 1.0)
ax1.set_ylim(-0.04, 1.10)
ax1.legend(loc="upper left", fontsize=7.6)
panel_label(ax1, "(a)", x=0.10, y=0.72)

ax2.plot(xx101[:, 0], ei_noisy / ei_noisy.max(), "-", color=COLORS["cobalt"], lw=1.7, label=f"Noisy EI (peak {x_ei_noisy:.2f})")
ax2.plot(xx101[:, 0], kg_noisy / kg_noisy.max(), "--", color=COLORS["crimson"], lw=1.7, label=f"Noisy KG (peak {x_kg_noisy:.2f})")
for xv in X4[:, 0]:
    ax2.axvline(xv, ls=":", color="#999999", lw=0.8)
ax2.set_xlabel(r"Candidate coordinate $x$ (-)")
ax2.set_ylabel("Normalized acquisition (-)")
ax2.set_xlim(0.0, 1.0)
ax2.legend(loc="upper left", fontsize=7.6)
panel_label(ax2, "(b)", x=0.10, y=0.72)

show_figure(fig, "sol04_ei_vs_kg")

# %% [markdown]
# **Interpretation of Exercise 2 and Figure 1:** Expected Improvement scores a candidate $x$ solely by whether the value *at $x$ itself* beats the incumbent, whereas the Knowledge Gradient $\operatorname{KG}(x) = \min_{x'} \mu_t(x') - \mathbb{E}_{y(x)}[\min_{x'} \mu_{t+1}(x')]$ measures how much observing $y(x)$ lowers the **global minimum of the entire posterior mean surface** across all candidates $x'$ via off-diagonal spatial correlation $\operatorname{Cov}(f(x'), f(x))$.
#
# - **Near-noiseless regime (Figure 1a, $\sigma_n^2 = 10^{-6}$ ):** Both acquisitions vanish at already evaluated sites (vertical gray dotted lines) and place their primary peaks in the promising right-hand basin around $x \in [0.85, 0.88]$, with KG assigning slightly broader weight to leverage points whose observation informs neighboring points across the steep slope.
# - **Noisy regime (Figure 1b, $\sigma_n^2 = 0.25$ ):** Notice that Noisy EI remains strictly positive at $x = 0.80$ ( $0.1759$ ) because posterior uncertainty no longer collapses to zero at noisy observations; meanwhile, Knowledge Gradient peaks near the high-leverage right boundary ( $x = 0.95$ ) and secondary shoulder ( $x \approx 0.71$ ) where an observation maximally shifts the global minimum of the posterior mean curve across the entire candidate set.

# %% [markdown]
# ## Exercise 3
#
# **Problem restatement:** Write `expected_improvement_safe(mean, std, best, xi=0.0)` from scratch in NumPy using `sf.norm_cdf` and `sf.norm_pdf` with safe zero-standard-deviation handling. Verify smooth continuity as $\sigma \downarrow 0$ across $\{10^{-2}, 10^{-6}, 10^{-12}, 0\}$ for both $\mu < f_{\min}$ and $\mu > f_{\min}$, and verify agreement to $< 10^{-14}$ against `acq.expected_improvement` on 1000 random test triples (with every tenth entry set to exact $\sigma = 0$ ).

# %%
def expected_improvement_safe(mean, std, best: float, xi: float = 0.0) -> np.ndarray:
    """Vectorized Expected Improvement with exact sigma = 0 branch and non-negativity floor."""
    mu_arr = np.asarray(mean, dtype=float)
    sd_arr = np.asarray(std, dtype=float)
    imp = best - xi - mu_arr
    out = np.maximum(imp, 0.0)
    pos = sd_arr > 0.0
    if np.any(pos):
        z = imp[pos] / sd_arr[pos]
        out[pos] = np.maximum(imp[pos] * sf.norm_cdf(z) + sd_arr[pos] * sf.norm_pdf(z), 0.0)
    return out


# 1. Zero-limit continuity verification as sigma -> 0+
sigmas_lim = np.array([1e-2, 1e-6, 1e-12, 0.0])
ei_improving = expected_improvement_safe(np.full(4, 0.20), sigmas_lim, best=0.50, xi=0.0)
ei_worse = expected_improvement_safe(np.full(4, 0.80), sigmas_lim, best=0.50, xi=0.0)

cont_rows = [(s, ei_imp, ei_w) for s, ei_imp, ei_w in zip(sigmas_lim, ei_improving, ei_worse)]
table(cont_rows, ["Std sigma", "EI when mu=0.2 < best=0.5", "EI when mu=0.8 > best=0.5"], fmt="%.12f")

assert abs(ei_improving[-1] - 0.30) < 1e-15 and abs(ei_improving[-2] - ei_improving[-1]) < 1e-12
assert ei_worse[-1] == 0.0 and abs(ei_worse[-2] - ei_worse[-1]) < 1e-15

# 2. Vectorized check on 1000 random (mu, sd) pairs including 100 degenerate sigma = 0 points
rng_ex3 = R(0)
mu_1000 = rng_ex3.normal(size=1000)
sd_1000 = np.abs(rng_ex3.normal(size=1000))
sd_1000[::10] = 0.0

ei_mine_1000 = expected_improvement_safe(mu_1000, sd_1000, best=0.30, xi=0.05)
ei_lib_1000 = acq.expected_improvement(mu_1000, sd_1000, best=0.30, xi=0.05)
max_err_1000 = float(np.max(np.abs(ei_mine_1000 - ei_lib_1000)))

assert np.all(np.isfinite(ei_mine_1000)), "Expected Improvement must contain zero NaNs or Infs"
assert max_err_1000 < 1e-14, f"Discrepancy vs acq.expected_improvement exceeded 1e-14: {max_err_1000}"
print(f"\n1000-case vectorized test (100 exact sigma=0 points): max |mine - library| = {max_err_1000:.2e}")

# %% [markdown]
# **Interpretation:** Separating the `std > 0` mask avoids `0 / 0` invalid-value traps at interpolated noise-free observations while seamlessly matching the continuous right-hand limit $\lim_{\sigma \to 0^+} \operatorname{EI}(\mu, \sigma) = \max(f_{\min} - \xi - \mu, 0)$ to full double precision ( $0.300000000000$ when $\mu = 0.2 < 0.5$ and exact $0.0$ when $\mu = 0.8 > 0.5$ ).
