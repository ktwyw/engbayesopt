# %% [markdown]
# # Solutions · 01 — Gaussian Processes from Scratch: Prior, Conditioning, and Cholesky Algebra
#
# Worked quantitative solutions to the exercises in [Chapter 01](../notebooks/01_gaussian_processes_from_scratch.ipynb).

# %%
from engbayesopt import gp
from engbayesopt import kernels as kn

# %% [markdown]
# ## Exercise 1
#
# **Problem restatement:** Fit an RBF GP ( $\ell = 0.20, \sigma_f^2 = 1.0, \sigma_n^2 = 10^{-6}$, `mean="zero"`, `optimize=False` ) to 10 uniform random points of $\sin(2\pi x)$ on $[0, 1]$ drawn with `R(0)`. Locate $x_{\max} = \arg\max_{x \in [0, 1]} \sigma^2(x)$ on a 500-point grid, verify how $x_{\max}$ relates to the sorted inter-point gaps and domain boundaries, add $(x_{\max}, \sin(2\pi x_{\max}))$ to the training set, and quantify the reduction in $\max_x \sigma^2(x)$.

# %%
rng_ex1 = R(0)
X10 = rng_ex1.random((10, 1))
y10 = np.sin(2.0 * np.pi * X10[:, 0])
xx500 = np.linspace(0.0, 1.0, 500)[:, None]

gp_10 = gp.GP(kn.RBF(0.20, 1.0), noise=1e-6, mean="zero", fit_noise=False).fit(X10, y10, optimize=False)
pred_10 = gp_10.predict(xx500)
idx_max = int(np.argmax(pred_10["var"]))
x_max_var = float(xx500[idx_max, 0])
var_before = float(pred_10["var"][idx_max])

sorted_x = np.sort(X10[:, 0])
interior_gaps = np.diff(sorted_x)
widest_gap_idx = int(np.argmax(interior_gaps))

X11 = np.vstack([X10, [[x_max_var]]])
y11 = np.r_[y10, math.sin(2.0 * math.pi * x_max_var)]
gp_11 = gp.GP(kn.RBF(0.20, 1.0), noise=1e-6, mean="zero", fit_noise=False).fit(X11, y11, optimize=False)
pred_11 = gp_11.predict(xx500)
var_after = float(np.max(pred_11["var"]))
x_next_max = float(xx500[int(np.argmax(pred_11["var"])), 0])

print("Sorted 10 training locations:", np.round(sorted_x, 3).tolist())
print(
    f"Widest interior gap: [{sorted_x[widest_gap_idx]:.3f}, {sorted_x[widest_gap_idx + 1]:.3f}] "
    f"(width = {interior_gaps[widest_gap_idx]:.3f}, midpoint = {0.5 * (sorted_x[widest_gap_idx] + sorted_x[widest_gap_idx + 1]):.3f})"
)
print(f"Before augmentation: max variance = {var_before:.6f} at x = {x_max_var:.3f}")
print(f"After adding x = {x_max_var:.3f}: new max variance = {var_after:.6f} at x = {x_next_max:.3f}")

assert var_after < 0.25 * var_before, f"Expected > 4x reduction in peak variance, got {var_before} -> {var_after}"
assert float(gp_11.predict(np.array([[x_max_var]]))["var"][0]) < 2e-6, "Variance at newly added point must collapse to ~noise"

# %% [markdown]
# **Interpretation:** Check the sorted sample locations `[0.017, 0.041, 0.270, 0.544, 0.607, 0.637, 0.729, 0.813, 0.913, 0.935]`: although $[0.270, 0.544]$ is slightly wider than $[0.041, 0.270]$ ( $0.274$ vs. $0.229$ ), the $[0.270, 0.544]$ interval is flanked on its right by seven densely clustered points on $[0.544, 0.935]$ whose multi-point smooth RBF conditioning suppresses interior uncertainty, whereas $[0.041, 0.270]$ borders the sparsely supported left edge. Consequently, peak posterior variance occurs inside the left gap at $x_{\max} = 0.166$ ( $\sigma^2 = 0.001723$ ). Adding one observation there collapses local variance to $\approx 10^{-6}$ and reduces domain-wide peak variance more than fivefold to $0.000340$ (shifting the next maximum to the unsampled right endpoint $x = 1.000$ ).

# %% [markdown]
# ## Exercise 2
#
# **Problem restatement:** Fit an RBF GP ( $\ell = 0.25, \sigma_f^2 = 1.0, \sigma_n^2 = 10^{-6}$, `mean="zero"`, `optimize=False` ) to $X = [[0.10], [0.35], [0.60], [0.90]]^{\top}$ with targets $\mathbf{y} = [0.5, 0.9, -0.6, -0.1]^{\top}$. Evaluate the exact $50 \times 50$ posterior covariance matrix $\boldsymbol{\Sigma}_{\ast}$ on `np.linspace(0, 1, 50)[:, None]`, draw $M \in \{250, 1000, 4000\}$ sample paths, and verify $\mathcal{O}(M^{-1/2})$ convergence of the empirical sample covariance.

# %%
X_cov = np.array([[0.10], [0.35], [0.60], [0.90]])
y_cov = np.array([0.50, 0.90, -0.60, -0.10])
xs50 = np.linspace(0.0, 1.0, 50)[:, None]

gp_cov = gp.GP(kn.RBF(0.25, 1.0), noise=1e-6, mean="zero", fit_noise=False).fit(X_cov, y_cov, optimize=False)
exact_cov = gp_cov.predict(xs50, full_cov=True)["cov"]

mc_rows = []
errs_inf = []
for m_draws in (250, 1000, 4000):
    rep_max, rep_frob = [], []
    for rep in range(10):
        draws = gp_cov.sample(xs50, n=m_draws, rng=R(100 * rep + m_draws))
        emp_cov = np.cov(draws, rowvar=False, ddof=1)
        rep_max.append(float(np.max(np.abs(emp_cov - exact_cov))))
        rep_frob.append(float(np.linalg.norm(emp_cov - exact_cov, ord="fro")))
    err_max = float(np.mean(rep_max))
    err_frob = float(np.mean(rep_frob))
    errs_inf.append(err_max)
    mc_rows.append((m_draws, err_max, err_frob, err_max * math.sqrt(m_draws)))

table(mc_rows, ["Posterior draws M", "Mean max |Sigma_hat - Sigma*|", "Mean Frobenius err", "Max err * sqrt(M)"], fmt="%.5f")

assert errs_inf[2] < errs_inf[1] < errs_inf[0], f"Mean empirical covariance error must decrease with M: {errs_inf}"
assert errs_inf[2] < 0.005, f"At M = 4000, mean max covariance error should be < 0.005, got {errs_inf[2]}"

# %% [markdown]
# **Interpretation:** Because `gp.GP.sample` generates realizations via $\boldsymbol{\mu}_{\ast} + \mathbf{L}_{\ast}\mathbf{z}$ where $\mathbf{L}_{\ast}\mathbf{L}_{\ast}^{\top} = \boldsymbol{\Sigma}_{\ast} + 10^{-9}\mathbf{I}$, the Wishart sampling fluctuation of $\widehat{\boldsymbol{\Sigma}}_M$ scales proportionally to $M^{-1/2}$. Quadrupling $M$ from $250 \to 1000 \to 4000$ roughly halves both the maximum elementwise error and the Frobenius norm at each step, keeping $\sqrt{M}\lVert \widehat{\boldsymbol{\Sigma}}_M - \boldsymbol{\Sigma}_{\ast} \rVert_{\infty}$ $\mathcal{O}(1)$ ( $\approx 0.17$ to $0.18$ ).

# %% [markdown]
# ## Exercise 3
#
# **Problem restatement:** Write a standalone function `predict_from_cholesky(X_train, y_train, X_test, kernel, noise=1e-6, mean_mode="constant", include_noise=False, full_cov=False)` using only `np.linalg.cholesky` and `np.linalg.solve` (including the $10^{-12}$ jitter and plug-in constant mean $m_0 = \bar{y}$ ). Verify agreement to within $10^{-10}$ against `gp.GP` across mean, latent variance, noisy variance, and full covariance on 200 test points.

# %%
def predict_from_cholesky(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    kernel,
    noise: float = 1e-6,
    mean_mode: str = "constant",
    include_noise: bool = False,
    full_cov: bool = False,
) -> dict:
    """Standalone Cholesky GP predictor supporting constant mean and noisy/full covariance modes."""
    X_tr = np.atleast_2d(np.asarray(X_train, float))
    X_te = np.atleast_2d(np.asarray(X_test, float))
    y_tr = np.asarray(y_train, float)

    m0 = 0.0 if mean_mode == "zero" else float(np.mean(y_tr))
    K_y = kernel(X_tr, X_tr) + (noise + 1e-12) * np.eye(len(X_tr))
    L = np.linalg.cholesky(K_y)
    alpha = np.linalg.solve(L.T, np.linalg.solve(L, y_tr - m0))

    K_s = kernel(X_tr, X_te)
    mean = m0 + K_s.T @ alpha
    V = np.linalg.solve(L, K_s)

    if full_cov:
        cov = kernel(X_te, X_te) - V.T @ V
        if include_noise:
            cov = cov + noise * np.eye(len(X_te))
        var = np.maximum(np.diag(cov), 0.0)
        return {"mean": mean, "var": var, "std": np.sqrt(var), "cov": cov}

    var = kernel.diag(X_te) - np.sum(V * V, axis=0)
    if include_noise:
        var = var + noise
    var = np.maximum(var, 0.0)
    return {"mean": mean, "var": var, "std": np.sqrt(var)}


X_ex3 = np.array([[0.10], [0.35], [0.60], [0.90]])
y_ex3 = np.sin(2.0 * np.pi * X_ex3[:, 0]) + 0.50 * X_ex3[:, 0] + 3.50  # non-zero offset tests mean="constant"
xx200 = np.linspace(0.0, 1.0, 200)[:, None]
kern_ex3 = kn.RBF(0.25, 1.20)
nz_ex3 = 2e-3

gp_ref3 = gp.GP(kern_ex3, noise=nz_ex3, mean="constant", fit_noise=False).fit(X_ex3, y_ex3, optimize=False)

mine_lat = predict_from_cholesky(X_ex3, y_ex3, xx200, kern_ex3, noise=nz_ex3, mean_mode="constant", include_noise=False)
ref_lat = gp_ref3.predict(xx200, include_noise=False)

mine_nzy = predict_from_cholesky(X_ex3, y_ex3, xx200, kern_ex3, noise=nz_ex3, mean_mode="constant", include_noise=True, full_cov=True)
ref_nzy = gp_ref3.predict(xx200, include_noise=True, full_cov=True)

d_mean = float(np.max(np.abs(mine_lat["mean"] - ref_lat["mean"])))
d_var = float(np.max(np.abs(mine_lat["var"] - ref_lat["var"])))
d_nzy_var = float(np.max(np.abs(mine_nzy["var"] - ref_nzy["var"])))
d_cov = float(np.max(np.abs(mine_nzy["cov"] - ref_nzy["cov"])))

assert max(d_mean, d_var, d_nzy_var, d_cov) < 1e-10, f"Discrepancy exceeded 1e-10: {(d_mean, d_var, d_nzy_var, d_cov)}"
print(f"Max errors vs GP.predict: mean={d_mean:.2e}, latent var={d_var:.2e}, noisy var={d_nzy_var:.2e}, full cov={d_cov:.2e}")

# %%
# Publication figure: Exercise 1 variance reduction and Exercise 2 exact vs empirical covariance
fig, (ax1, ax2) = figure(1, 2, width=6.8, height=2.9)

ax1.plot(xx500[:, 0], pred_10["var"], "-", color=COLORS["crimson"], lw=1.7, label="Before (10 pts)")
ax1.plot(xx500[:, 0], pred_11["var"], "--", color=COLORS["cobalt"], lw=1.7, label=f"After adding x = {x_max_var:.2f}")
ax1.scatter(X10[:, 0], np.zeros(len(X10)), marker="|", s=45, color="#333333", label="Initial 10 sites")
ax1.axvline(x_max_var, ls=":", color=COLORS["crimson"], lw=1.1)
ax1.set_xlabel(r"Input coordinate $x$ (-)")
ax1.set_ylabel(r"Posterior variance $\sigma^2(x)$ (-)")
ax1.set_xlim(0.0, 1.0)
ax1.set_ylim(-0.0001, 0.0020)
ax1.legend(loc="upper right", fontsize=7.6)
panel_label(ax1, "(a)")

im = ax2.imshow(
    exact_cov,
    origin="lower",
    extent=[0.0, 1.0, 0.0, 1.0],
    cmap=JOSEY_CMAP,
    vmin=-0.05,
    vmax=0.25,
    aspect="equal",
)
cbar = fig.colorbar(im, ax=ax2, pad=0.03)
cbar.set_label(r"$\Sigma_{\ast}(x, x')$", fontsize=8.5)
ax2.set_xlabel(r"Test coordinate $x$ (-)")
ax2.set_ylabel(r"Test coordinate $x'$ (-)")
panel_label(ax2, "(b)", color="#111111")

show_figure(fig, "sol01_variance_and_covariance")

# %% [markdown]
# **Interpretation of Exercise 3 and Figure 1:** Factoring $\mathbf{K}_y = \mathbf{L}\mathbf{L}^{\top}$ once reproduces `gp.GP.predict` to IEEE-754 machine precision ( $< 10^{-15}$ ) across all four prediction modes. Figure 1(a) visualizes Exercise 1's pure-exploration step extinguishing the variance bulge at $x = 0.166$, while Figure 1(b) displays the block-pinched structure of the $50 \times 50$ posterior covariance matrix $\boldsymbol{\Sigma}_{\ast}(x, x')$ from Exercise 2, showing zero-variance nodal crosshairs at the four observed coordinates `[0.10, 0.35, 0.60, 0.90]` and positive correlated pockets inside each unsampled span.
