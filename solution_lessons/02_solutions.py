# %% [markdown]
# # Solutions · 02 — Kernels and Structural Priors: Smoothness, Relevance, and Composition
#
# Worked quantitative solutions to the exercises in [Chapter 02](../notebooks/02_kernels_and_what_they_assume.ipynb).

# %%
from scipy.optimize import brentq
from engbayesopt import gp
from engbayesopt import kernels as kn

# %% [markdown]
# ## Exercise 1
#
# **Problem restatement:**  
# (a) Solve numerically for the dimensionless threshold distances $r_{0.05}/\ell$ where $k(r)/k(0) = 0.05$ for `RBF`, `Matern` $\nu = 5/2$, `Matern` $\nu = 3/2$, and `Matern` $\nu = 1/2$, and tabulate $k(r)/k(0)$ at short separation $r/\ell = 0.20$ and tail separation $r/\ell = 3.00$.  
# (b) Differentiate $k_{5/2}(r) = \sigma_f^2 (1 + a + a^2/3) e^{-a}$ with $a = \sqrt{5} r$ analytically with respect to $\log \ell$, implement both `matern52(X1, X2, ell, sf2)` and `dmatern52_dlogl(X, ell, sf2)` in pure NumPy, and verify agreement to $< 10^{-8}$ against `kn.Matern(0.4, 1.3, 2.5)` and central finite differences.
#
# ### Analytic Derivation for Part (b)
#
# Let $r = \lVert \mathbf{x} - \mathbf{x}' \rVert_2 / \ell$ and $a = \sqrt{5} r$. Differentiating $g(a) = (1 + a + \frac{1}{3}a^2)e^{-a}$ with respect to $a$ gives extensive cancellation of the linear and constant terms:
#
# $$
# \frac{\mathrm{d}g}{\mathrm{d}a} = \left(1 + \frac{2}{3}a\right)e^{-a} - \left(1 + a + \frac{1}{3}a^2\right)e^{-a} = -\frac{1}{3}a(1 + a)e^{-a}.
# $$
#
# Because $\frac{\partial a}{\partial \log \ell} = \ell \frac{\partial (\sqrt{5}\lVert \mathbf{x} - \mathbf{x}' \rVert_2 / \ell)}{\partial \ell} = -a$, the chain rule yields a smooth, singularity-free expression valid for all $r \ge 0$ (including $r = 0$ ):
#
# $$
# \frac{\partial k_{5/2}(r)}{\partial \log \ell} = \sigma_f^2 \frac{\mathrm{d}g}{\mathrm{d}a} \frac{\partial a}{\partial \log \ell} = \frac{1}{3}\sigma_f^2 a^2 (1 + a)e^{-a} = \frac{5}{3}\sigma_f^2 r^2 \left(1 + \sqrt{5} r\right)e^{-\sqrt{5} r}.
# $$

# %%
# Part (a): Dimensionless correlation decay near r = 0 vs asymptotic tail
corr_funcs = [
    ("RBF (nu -> inf)", lambda u: math.exp(-0.5 * u * u)),
    ("Matern 5/2", lambda u: (1.0 + math.sqrt(5.0) * u + 5.0 * u * u / 3.0) * math.exp(-math.sqrt(5.0) * u)),
    ("Matern 3/2", lambda u: (1.0 + math.sqrt(3.0) * u) * math.exp(-math.sqrt(3.0) * u)),
    ("Matern 1/2", lambda u: math.exp(-u)),
]

range_rows = []
r005_vals = []
for name, fn in corr_funcs:
    r_thresh = float(brentq(lambda u: fn(u) - 0.05, 0.0, 10.0))
    r005_vals.append(r_thresh)
    range_rows.append((name, fn(0.20), r_thresh, fn(3.00)))

table(range_rows, ["Kernel family", "k(0.20 l)/k(0)", "Threshold r_0.05 / l", "Tail k(3.00 l)/k(0)"], fmt="%.5f")

# Analytic checks on closed-form RBF and Matern 1/2 roots
assert abs(r005_vals[0] - math.sqrt(-2.0 * math.log(0.05))) < 1e-12
assert abs(r005_vals[3] - (-math.log(0.05))) < 1e-12
assert r005_vals[0] < r005_vals[1] < r005_vals[2] < r005_vals[3], "5% threshold distance increases strictly as nu decreases"


# Part (b): Pure-NumPy Matern 5/2 kernel and log-lengthscale gradient verification
def matern52_np(X1: np.ndarray, X2: np.ndarray, ell: float, sf2: float) -> np.ndarray:
    r = np.sqrt(kn.sqdist(X1, X2, ell))
    a = math.sqrt(5.0) * r
    return sf2 * (1.0 + a + (a * a) / 3.0) * np.exp(-a)


def dmatern52_dlogl_np(X: np.ndarray, ell: float, sf2: float) -> np.ndarray:
    r2 = kn.sqdist(X, X, ell)
    a = math.sqrt(5.0) * np.sqrt(r2)
    return sf2 * (5.0 / 3.0) * r2 * (1.0 + a) * np.exp(-a)


Xg = R(3).random((6, 2))
ell_test, sf2_test = 0.40, 1.30
k_ref52 = kn.Matern(ell_test, sf2_test, nu=2.5)

err_k = float(np.max(np.abs(matern52_np(Xg, Xg, ell_test, sf2_test) - k_ref52(Xg, Xg))))
err_g_lib = float(np.max(np.abs(dmatern52_dlogl_np(Xg, ell_test, sf2_test) - k_ref52.grads(Xg)[0])))

eps_fd = 1e-6
g_fd52 = (
    matern52_np(Xg, Xg, ell_test * math.exp(eps_fd), sf2_test)
    - matern52_np(Xg, Xg, ell_test * math.exp(-eps_fd), sf2_test)
) / (2.0 * eps_fd)
err_g_fd = float(np.max(np.abs(dmatern52_dlogl_np(Xg, ell_test, sf2_test) - g_fd52)))

assert err_k < 1e-14, f"Matern 5/2 value mismatch: {err_k}"
assert err_g_lib < 1e-14, f"Matern 5/2 library grad mismatch: {err_g_lib}"
assert err_g_fd < 1e-9, f"Matern 5/2 finite-difference mismatch: {err_g_fd}"
print(f"\nMatern 5/2 max errors: kernel={err_k:.2e}, vs library grad={err_g_lib:.2e}, vs FD={err_g_fd:.2e}")

# %% [markdown]
# **Interpretation:** Notice the crossover revealed by the printed table in Part (a):
#
# - **Near the origin ( $r/\ell = 0.20$ ):** Matérn kernels decay *more rapidly* than RBF (`0.8187` for Matérn $1/2$ and `0.9680` for Matérn $5/2$, versus `0.9802` for RBF), reflecting sharper local decorrelation and rougher small-scale curvature ( $1 - r$ or $1 - \frac{5}{6}r^2$ vs. $1 - \frac{1}{2}r^2$ ).
# - **In the far tail ( $r/\ell \ge 2.4$ ):** Because super-exponential Gaussian decay $\exp(-r^2/2)$ eventually drops much faster than simple exponential decay $\exp(-\sqrt{2\nu} r)$, RBF crosses the $5\%$ correlation threshold *earliest* at $r_{0.05}/\ell = \sqrt{-2\ln 0.05} = 2.44775$, followed by Matérn $5/2$ at $2.64690$, Matérn $3/2$ at $2.73887$, and Matérn $1/2$ at $r_{0.05}/\ell = -\ln 0.05 = 2.99573$. At $r/\ell = 3.00$, Matérn $1/2$ retains nearly $4.5\times$ the correlation of RBF (`0.04979` vs. `0.01111`).

# %% [markdown]
# ## Exercise 2
#
# **Problem restatement:** Generate 60 noisy observations on $t \in [0, 6]$ from $y(t) = \sin(2\pi t) + 0.3 t + 0.1 \varepsilon$ using `R(0)`. Fit `kn.RBF(1.0)`, `kn.Periodic(1.0, 1.0, 1.0)`, and `kn.Periodic(1.0, 1.0, 1.0) + kn.Linear(0.1)` with `n_starts=6`, compare their maximized log marginal likelihoods and fitted periods, and plot their posterior extrapolations over $t \in [0, 9]$.

# %%
rng_ex2 = R(0)
t_train = np.sort(rng_ex2.random(60) * 6.0)[:, None]
y_drift = np.sin(2.0 * np.pi * t_train[:, 0]) + 0.30 * t_train[:, 0] + 0.10 * rng_ex2.normal(size=60)

t_ext = np.linspace(0.0, 9.0, 450)[:, None]
y_ext_true = np.sin(2.0 * np.pi * t_ext[:, 0]) + 0.30 * t_ext[:, 0]

candidates_ex2 = [
    ("RBF", kn.RBF(1.0)),
    ("Periodic", kn.Periodic(1.0, 1.0, 1.0)),
    ("Periodic + Linear", kn.Periodic(1.0, 1.0, 1.0) + kn.Linear(0.1)),
]

rows_ex2 = []
fitted_ex2 = {}
for label, kern in candidates_ex2:
    m_fit = gp.GP(kern, noise=0.01).fit(t_train, y_drift, n_starts=6, rng=R(12))
    hyp = m_fit.hyperparameters()
    period_est = hyp.get("period", hyp.get("a.period", float("nan")))
    pred_future = m_fit.predict(t_ext[t_ext[:, 0] >= 6.0])
    rmse_ext = float(np.sqrt(np.mean((pred_future["mean"] - y_ext_true[t_ext[:, 0] >= 6.0]) ** 2)))
    rows_ex2.append((label, m_fit.log_marginal_likelihood(), period_est, hyp["noise"], rmse_ext))
    fitted_ex2[label] = m_fit

table(rows_ex2, ["Kernel model", "Log marg. lik.", "Fitted period", "Fitted sn2", "Extrapolation RMSE [6,9]"], fmt="%.4f")

lml_rbf = rows_ex2[0][1]
lml_per = rows_ex2[1][1]
lml_sum = rows_ex2[2][1]
period_sum = rows_ex2[2][2]
rmse_sum = rows_ex2[2][4]

assert lml_sum > lml_rbf + 20.0, f"Periodic + Linear LML ({lml_sum}) should strongly beat RBF ({lml_rbf})"
assert lml_sum > lml_per + 20.0, f"Periodic + Linear LML ({lml_sum}) should strongly beat pure Periodic ({lml_per})"
assert abs(period_sum - 1.0) < 0.01, f"Expected recovered period near 1.0, got {period_sum}"
assert rmse_sum < 0.15, f"Extrapolation RMSE of Periodic + Linear should stay small (< 0.15), got {rmse_sum}"

# %%
# Publication figure comparing in-sample fit [0, 6] and out-of-sample extrapolation [6, 9]
fig, (ax1, ax2) = figure(1, 2, width=6.8, height=2.9, sharey=True)

p_rbf = fitted_ex2["RBF"].predict(t_ext)
p_per = fitted_ex2["Periodic"].predict(t_ext)
p_sum = fitted_ex2["Periodic + Linear"].predict(t_ext)

ax1.plot(t_ext[:, 0], y_ext_true, "--", color="#555555", lw=1.0, label="True signal")
ax1.plot(t_ext[:, 0], p_rbf["mean"], "-", color=COLORS["crimson"], lw=1.5, label="RBF mean")
ax1.plot(t_ext[:, 0], p_per["mean"], "-.", color=COLORS["cerulean"], lw=1.4, label="Periodic mean")
ax1.scatter(t_train[:, 0], y_drift, color="#111111", s=10, zorder=4)
ax1.axvline(6.0, ls=":", color="#444444", lw=1.0)
ax1.set_xlabel(r"Time $t$ (-)")
ax1.set_ylabel(r"Response $y(t)$ (-)")
ax1.set_xlim(-0.2, 9.2)
ax1.set_ylim(-1.6, 4.4)
ax1.legend(loc="upper left", fontsize=7.5)
panel_label(ax1, "(a)", x=0.88, y=0.95)

ax2.plot(t_ext[:, 0], y_ext_true, "--", color="#555555", lw=1.0, label="True signal")
ax2.fill_between(
    t_ext[:, 0],
    p_sum["mean"] - 2.0 * p_sum["std"],
    p_sum["mean"] + 2.0 * p_sum["std"],
    color=COLORS["ice"],
    alpha=0.95,
    label=r"$\pm 2\sigma$ band",
)
ax2.plot(t_ext[:, 0], p_sum["mean"], "-", color=COLORS["cobalt"], lw=1.6, label="Periodic + Linear")
ax2.scatter(t_train[:, 0], y_drift, color="#111111", s=10, zorder=4)
ax2.axvline(6.0, ls=":", color="#444444", lw=1.0)
ax2.set_xlabel(r"Time $t$ (-)")
ax2.set_ylabel(r"Response $y(t)$ (-)")
ax2.set_xlim(-0.2, 9.2)
ax2.legend(loc="upper left", fontsize=7.5)
panel_label(ax2, "(b)", x=0.88, y=0.95)

show_figure(fig, "sol02_composite_extrapolation")

# %% [markdown]
# **Interpretation of Exercise 2 and Figure 1:** Pure `RBF` (panel a, crimson) fits the six observed oscillations by adopting a short lengthscale, which incurs a heavy determinant complexity penalty and causes the prediction beyond $t = 6$ to decay immediately back to the sample mean $\bar{y}$. Pure `Periodic` (panel a, cerulean) cannot reconcile strict periodicity $f(t + p) = f(t)$ with the $+0.3t$ secular drift and inflates its noise estimate to absorb the mismatch. Composing `Periodic + Linear` (panel b, cobalt) raises the log marginal likelihood by tens of nats, pins down the true period ( $p = 0.9990 \approx 1.00$ ) and noise variance $\sigma_n^2 = 0.0106 \approx 0.10^2$, and extrapolates coherently across all three unseen cycles $t \in [6, 9]$.

# %% [markdown]
# ## Exercise 3
#
# **Problem restatement:** On $y(\mathbf{x}) = \sin(4 x_0) + 0.3 x_1 + 0 \cdot x_2 + 0.05 \varepsilon$, fit a Matérn $\nu = 5/2$ ARD GP at $n = 20$ versus $n = 60$ across 5 independent random seeds (`0` through `4`), comparing the median and spread of $(\ell_0, \ell_1, \ell_2)$.

# %%
ard_summary = []
ells_by_n = {}
for n_obs in (20, 60):
    arr_ell = []
    for s_idx in range(5):
        g_ard = R(20 * s_idx + 2)
        X_s = g_ard.random((n_obs, 3))
        y_s = np.sin(4.0 * X_s[:, 0]) + 0.30 * X_s[:, 1] + 0.05 * g_ard.normal(size=n_obs)
        m_s = gp.GP(kn.Matern([0.30, 0.30, 0.30], 1.0, nu=2.5), noise=1e-3).fit(X_s, y_s, n_starts=6, rng=g_ard)
        h_s = m_s.hyperparameters()
        arr_ell.append([h_s["lengthscale_0"], h_s["lengthscale_1"], h_s["lengthscale_2"]])
    arr_ell = np.array(arr_ell)
    ells_by_n[n_obs] = arr_ell
    med = np.median(arr_ell, axis=0)
    iqr = np.percentile(arr_ell, 75, axis=0) - np.percentile(arr_ell, 25, axis=0)
    ard_summary.append((n_obs, med[0], iqr[0], med[1], iqr[1], med[2], iqr[2]))

table(
    ard_summary,
    ["Sample size n", "Med ell_0", "IQR ell_0", "Med ell_1", "IQR ell_1", "Med ell_2 (inert)", "IQR ell_2"],
    fmt="%.3f",
)
for n_obs in (20, 60):
    mins = np.min(ells_by_n[n_obs], axis=0)
    maxs = np.max(ells_by_n[n_obs], axis=0)
    print(
        f"n = {n_obs} 5-seed min..max: ell_0 in [{mins[0]:.3f}, {maxs[0]:.3f}], "
        f"ell_1 in [{mins[1]:.3f}, {maxs[1]:.3f}], ell_2 in [{mins[2]:.3f}, {maxs[2]:.3f}]"
    )

assert float(np.median(ells_by_n[60][:, 0])) < 2.0, "Active nonlinear x_0 must keep short lengthscale < 2.0"
assert float(np.median(ells_by_n[60][:, 0])) < 0.25 * float(np.median(ells_by_n[60][:, 1])), (
    "Oscillatory x_0 must have > 4x shorter lengthscale than weak linear x_1"
)
assert float(np.median(ells_by_n[60][:, 2])) > 20.0 * float(np.median(ells_by_n[60][:, 1])), (
    "Inert x_2 median lengthscale must exceed weak linear x_1 by > 20x"
)

# %% [markdown]
# **Interpretation:** Because $x_2$ contributes exact zero signal ( $0 \cdot x_2$ ) under modest noise ( $\sigma_n = 0.05$ ), Automatic Relevance Determination already drives $\ell_2$ onto or near the upper hyperparameter box bound ( $e^6 \approx 403.429$, with $\mathrm{IQR} = 0.000$ at both $n = 20$ and $n = 60$, and 5-seed minimum $229.904$ at $n = 60$ ), cleanly silencing the inert coordinate by more than twentyfold relative to $\ell_1$. Increasing sample volume from $n = 20$ to $n = 60$ stabilizes the active-factor hierarchy $\ell_0 \ll \ell_1 \ll \ell_2$ against small-sample underestimation: at $n = 20$, sparse 3-D coverage pulls one seed down to $(\ell_0, \ell_1) = (0.441, 2.201)$ around medians $(0.880, 8.170)$, whereas at $n = 60$ denser coverage shifts the medians to $(\ell_0, \ell_1) = (1.137, 10.684)$ (with $\min \ell_0 = 0.716$ and $\min \ell_1 = 6.762$ ), cleanly separating rapid nonlinear curvature along $x_0$ from the gentle linear slope $+0.3 x_1$.
