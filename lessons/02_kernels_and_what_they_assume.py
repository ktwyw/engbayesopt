# %% [markdown]
# # 02 · Kernels and Structural Priors: Smoothness, Relevance, and Composition
#
# In Gaussian process regression, the covariance kernel *is* the structural prior. Before a single observation is recorded, the kernel specifies how many derivatives sample paths possess, how rapidly spatial correlation decays across each design coordinate, whether responses repeat periodically or drift linearly, and how distinct physical mechanisms combine. This chapter formulates the five kernel families in `engbayesopt.kernels`, derives their log-hyperparameter matrix derivatives, demonstrates Automatic Relevance Determination in multi-input screening, and composes additive and multiplicative priors.
#
# **Prerequisites:** [Chapter 01](01_gaussian_processes_from_scratch.ipynb); multivariable calculus and positive-semidefinite matrices.  
# **Estimated time:** 60 minutes.

# %% [markdown]
# ## 1. Learning Objectives and Engineering Context
#
# By the end of this chapter, you will be able to:
#
# 1. **Write down** the closed-form equations of the Squared Exponential (RBF), Matérn $\nu \in \{1/2, 3/2, 5/2\}$, Rational Quadratic, Periodic, and Linear kernels and classify their sample-path differentiability from $C^0$ to $C^{\infty}$.
# 2. **Derive and verify** analytic kernel gradients $\partial \mathbf{K} / \partial \log \theta_j$ from scratch in NumPy against central finite differences to $< 10^{-8}$, handling the $r = 0$ diagonal limit cleanly without `0 / 0` division.
# 3. **Apply** Automatic Relevance Determination (ARD) with coordinate-wise lengthscales $\ell_1, \dots, \ell_d$ to separate active engineering design factors from inert inputs.
# 4. **Construct** composite sum and product kernels (`k1 + k2`, `k1 * k2`) encoding trend-plus-fluctuation and locally decaying periodicity.
#
# ### Engineering Context
#
# Most physical and computational engineering responses—reactor conversion across catalyst regimes, drag coefficients near flow separation, or finite-element stress concentrations—are smooth up to first or second derivatives ( $C^1$ or $C^2$ ) rather than real-analytic ( $C^{\infty}$ ). Assuming an infinitely differentiable RBF prior can induce oscillatory over-extrapolation across sharp transitions, whereas a Matérn $\nu = 5/2$ ARD kernel accommodates realistic local curvature change while automatically discounting irrelevant control knobs.

# %% [markdown]
# ## 2. Physical Principles and Mathematical Formulation
#
# A real-valued function $k : \mathcal{X} \times \mathcal{X} \to \mathbb{R}$ is a valid **covariance kernel** (Mercer's condition) if it is symmetric, $k(\mathbf{x}, \mathbf{x}') = k(\mathbf{x}', \mathbf{x})$, and generates a positive-semidefinite Gram matrix $\mathbf{v}^{\top}\mathbf{K}\mathbf{v} \ge 0$ for every finite point set $\{\mathbf{x}_i\}_{i=1}^n$ and every vector $\mathbf{v} \in \mathbb{R}^n$.
#
# For anisotropic stationary kernels with coordinate-wise Automatic Relevance Determination lengthscales $\boldsymbol{\ell} = (\ell_1, \dots, \ell_d)^{\top} > \mathbf{0}$, correlation depends purely on the dimensionless scaled Euclidean distance:
#
# $$
# r(\mathbf{x}, \mathbf{x}') = \sqrt{\sum_{j=1}^d \frac{(x_j - x_j')^2}{\ell_j^2}}.
# $$
#
# ### The Five Canonical Kernel Families
#
# 1. **Squared Exponential / Radial Basis Function (RBF):**
#
# $$
# k_{\mathrm{RBF}}(r) = \sigma_f^2 \exp\left(-\frac{1}{2} r^2\right).
# $$
#
# 2. **Matérn Family** for half-integer smoothness $\nu \in \{1/2, 3/2, 5/2\}$, whose general Bessel form simplifies to products of polynomials and exponentials:
#
# $$
# k_{1/2}(r) = \sigma_f^2 \exp(-r), \qquad
# k_{3/2}(r) = \sigma_f^2 \left(1 + \sqrt{3} r\right)\exp(-\sqrt{3} r), \qquad
# k_{5/2}(r) = \sigma_f^2 \left(1 + \sqrt{5} r + \frac{5}{3} r^2\right)\exp(-\sqrt{5} r).
# $$
#
# 3. **Rational Quadratic (RQ)** with positive scale-mixture shape $\alpha > 0$, obtained by integrating RBF kernels over an inverse-gamma distribution of lengthscales and converging to $k_{\mathrm{RBF}}$ as $\alpha \to \infty$:
#
# $$
# k_{\mathrm{RQ}}(r) = \sigma_f^2 \left(1 + \frac{r^2}{2\alpha}\right)^{-\alpha}.
# $$
#
# 4. **Periodic Kernel** (MacKay 1998) on a 1-D coordinate with fundamental period $p > 0$ and harmonic smoothness scale $\ell > 0$:
#
# $$
# k_{\mathrm{Per}}(x, x') = \sigma_f^2 \exp\left(-\frac{2 \sin^2(\pi \lvert x - x' \rvert / p)}{\ell^2}\right).
# $$
#
# 5. **Linear Kernel** (non-stationary inner product centered at reference point $c$, equivalent to Bayesian linear regression with Gaussian weight prior):
#
# $$
# k_{\mathrm{Lin}}(\mathbf{x}, \mathbf{x}') = \sigma_f^2 (\mathbf{x} - c\mathbf{1})^{\top}(\mathbf{x}' - c\mathbf{1}).
# $$
#
# ### Algebraic Closure and Log-Parameter Gradients
#
# Positive-semidefinite kernels are closed under non-negative addition and pointwise Schur multiplication: if $f_1 \sim \mathcal{GP}(0, k_1)$ and $f_2 \sim \mathcal{GP}(0, k_2)$ are independent, then $f_1 + f_2 \sim \mathcal{GP}(0, k_1 + k_2)$, while $k_1(\mathbf{x}, \mathbf{x}') k_2(\mathbf{x}, \mathbf{x}')$ modulates one covariance structure by another. Because all strictly positive hyperparameters $\theta_j \in \{\ell_i, \sigma_f^2, \alpha, p\}$ are stored internally as unconstrained log-parameters $\psi_j = \log \theta_j$, chain differentiation gives
#
# $$
# \frac{\partial \mathbf{K}}{\partial \log \theta_j} = \theta_j \frac{\partial \mathbf{K}}{\partial \theta_j}, \qquad
# \frac{\partial (r^2)}{\partial \log \ell_i} = -2 \frac{(x_i - x_i')^2}{\ell_i^2}.
# $$
#
# ### Sample-Path Differentiability Comparison
#
# By Adler's theorem and mean-square differentiability theory (Rasmussen and Williams 2006, Section 4.2), a stationary GP is $m$ times mean-square differentiable if and only if $k(r)$ is $2m$ times differentiable at $r = 0$:
#
# | Kernel Family | Stationarity | Sample-Path Class | Taylor Expansion of $k(r)/\sigma_f^2$ as $r \to 0^+$ | Typical Engineering Prior |
# | :--- | :--- | :--- | :--- | :--- |
# | Matérn $\nu = 1/2$ | Stationary | $C^0$ (nowhere differentiable) | $1 - r + \frac{1}{2}r^2 + \mathcal{O}(r^3)$ | Rough Ornstein-Uhlenbeck sensor drift |
# | Matérn $\nu = 3/2$ | Stationary | $C^1$ (once differentiable) | $1 - \frac{3}{2}r^2 + \sqrt{3}r^3 + \mathcal{O}(r^4)$ | Piecewise-smooth regime transitions |
# | Matérn $\nu = 5/2$ | Stationary | $C^2$ (twice differentiable) | $1 - \frac{5}{6}r^2 + \frac{5\sqrt{5}}{6}r^3 + \mathcal{O}(r^4)$ | Default BO surrogate for physical responses |
# | RBF ( $\nu \to \infty$ ) | Stationary | $C^{\infty}$ (infinitely smooth) | $1 - \frac{1}{2}r^2 + \frac{1}{8}r^4 + \mathcal{O}(r^6)$ | Analytic low-noise PDE surfaces |
# | Rational Quadratic | Stationary | $C^{\infty}$ (multi-scale smooth) | $1 - \frac{1}{2}r^2 + \frac{\alpha + 1}{8\alpha}r^4 + \mathcal{O}(r^6)$ | Multi-scale smooth transport fields |
# | Periodic | Stationary | $C^{\infty}$, period $p$ | $1 - \frac{2\pi^2}{\ell^2 p^2}(x - x')^2 + \mathcal{O}(\lvert x - x'\rvert^4)$ | Diurnal, rotational, or cyclic forcing |
# | Linear | Non-stationary | $C^{\infty}$ affine hyperplanes | Non-stationary inner product | Global monotonic baseline drift |
#
# | Symbol | Meaning | Dimensions / Units |
# | :--- | :--- | :--- |
# | $\boldsymbol{\ell} = (\ell_1, \dots, \ell_d)^{\top}$ | Characteristic ARD correlation lengthscales | Input coordinate units |
# | $r(\mathbf{x}, \mathbf{x}')$ | Scaled dimensionless separation between $\mathbf{x}$ and $\mathbf{x}'$ | Dimensionless |
# | $\sigma_f^2$ | Prior signal variance $k(\mathbf{x}, \mathbf{x})$ for stationary kernels | Squared objective units |
# | $\nu$ | Matérn smoothness index governing sample-path regularity | Dimensionless |
# | $\alpha$ | Rational Quadratic inverse-gamma scale-mixture shape | Dimensionless |
# | $p, c$ | Fundamental period of `Periodic` and origin center of `Linear` | Input coordinate units |

# %%
from engbayesopt import gp
from engbayesopt import kernels as kn

# %% [markdown]
# ## 3. Inside the Algorithm: Step-by-Step Verification and Numerical Watch-Outs
#
# Before calling `engbayesopt.kernels`, we implement vectorized squared-distance evaluation alongside the analytic value and log-parameter gradient matrices of the anisotropic RBF and Matérn $\nu = 3/2$ kernels in pure NumPy. Pay particular attention to how $\partial k_{3/2}/\partial \log \ell_i$ factors through $(1/r)(\mathrm{d}f/\mathrm{d}r) r_i^2$: for $f_{3/2}(r) = (1 + \sqrt{3}r)e^{-\sqrt{3}r}$, differentiation yields $\mathrm{d}f_{3/2}/\mathrm{d}r = -3 r e^{-\sqrt{3}r}$, so the factor $r$ cancels identically and avoids any `0 / 0` singularity along the diagonal $r = 0$.

# %%
def sqdist_np(X1: np.ndarray, X2: np.ndarray, ell: np.ndarray) -> np.ndarray:
    """Pairwise squared scaled distance matrix with floating-point floor at zero."""
    A = X1 / ell
    B = X2 / ell
    d2 = np.sum(A * A, axis=1)[:, None] + np.sum(B * B, axis=1)[None, :] - 2.0 * (A @ B.T)
    return np.maximum(d2, 0.0)


def matern32_value_and_grads_np(X: np.ndarray, ell: np.ndarray, sf2: float) -> tuple[np.ndarray, list[np.ndarray]]:
    """Matérn 3/2 Gram matrix and analytic derivatives w.r.t. [log ell_0, ..., log ell_{d-1}, log sf2]."""
    d2 = sqdist_np(X, X, ell)
    r = np.sqrt(d2)
    a = math.sqrt(3.0) * r
    K = sf2 * (1.0 + a) * np.exp(-a)
    # Since df/dr = -3 r exp(-sqrt(3) r) and dr/d(log ell_i) = -r_i^2 / r, the product is +3 sf2 exp(-a) r_i^2
    prefactor = 3.0 * sf2 * np.exp(-a)
    grads = []
    for i in range(len(ell)):
        ri2 = ((X[:, i : i + 1] - X[:, i : i + 1].T) / ell[i]) ** 2
        grads.append(prefactor * ri2)
    grads.append(K.copy())  # dK / d(log sf2) = K
    return K, grads


X_test_grad = R(4).random((7, 2))
ell_vec = np.array([0.35, 0.60])
sf2_val = 1.40

K_np, grads_np = matern32_value_and_grads_np(X_test_grad, ell_vec, sf2_val)

# Central finite-difference check on log-parameters in pure NumPy
eps_fd = 1e-6
fd_errs = []
for i in range(2):
    ell_p, ell_m = ell_vec.copy(), ell_vec.copy()
    ell_p[i] *= math.exp(eps_fd)
    ell_m[i] *= math.exp(-eps_fd)
    Kp, _ = matern32_value_and_grads_np(X_test_grad, ell_p, sf2_val)
    Km, _ = matern32_value_and_grads_np(X_test_grad, ell_m, sf2_val)
    fd_errs.append(float(np.max(np.abs((Kp - Km) / (2.0 * eps_fd) - grads_np[i]))))

Kp_v, _ = matern32_value_and_grads_np(X_test_grad, ell_vec, sf2_val * math.exp(eps_fd))
Km_v, _ = matern32_value_and_grads_np(X_test_grad, ell_vec, sf2_val * math.exp(-eps_fd))
fd_errs.append(float(np.max(np.abs((Kp_v - Km_v) / (2.0 * eps_fd) - grads_np[2]))))

# Cross-check against engbayesopt.kernels.Matern
k_lib32 = kn.Matern(ell_vec, sf2_val, nu=1.5)
lib_val_err = float(np.max(np.abs(K_np - k_lib32(X_test_grad, X_test_grad))))
lib_grad_err = max(float(np.max(np.abs(gn - gl))) for gn, gl in zip(grads_np, k_lib32.grads(X_test_grad)))
min_eig_K = float(np.min(np.linalg.eigvalsh(K_np)))

assert min_eig_K > 0.0, f"Matérn 3/2 Gram matrix must be positive definite, min eig = {min_eig_K}"
assert max(fd_errs) < 1e-8, f"Finite-difference gradient error too large: {max(fd_errs)}"
assert lib_val_err < 1e-14, f"Kernel matrix mismatch vs library: {lib_val_err}"
assert lib_grad_err < 1e-14, f"Kernel gradient mismatch vs library: {lib_grad_err}"
assert np.all(np.isfinite(grads_np[0])) and np.allclose(np.diag(grads_np[0]), 0.0), "Diagonal gradient must be clean 0"

print(f"Manual Matérn 3/2 min eigenvalue: {min_eig_K:.4e}")
print(f"Max finite-difference error: {max(fd_errs):.2e}; max library discrepancy: {max(lib_val_err, lib_grad_err):.2e}")

# %% [markdown]
# ### Numerical Watch-Outs
#
# 1. **Catastrophic cancellation in expanded squared distances:** Computing $\lVert \mathbf{a}_i - \mathbf{b}_j \rVert_2^2 = \lVert \mathbf{a}_i \rVert_2^2 + \lVert \mathbf{b}_j \rVert_2^2 - 2\mathbf{a}_i^{\top}\mathbf{b}_j$ via fast BLAS matrix multiplication can yield ${-10^{-16}}$ on identical rows $\mathbf{a}_i = \mathbf{b}_i$, turning $\sqrt{d^2}$ into `NaN` inside Matérn kernels. Clamping via `np.maximum(d2, 0.0)` before taking square roots is mandatory.
# 2. **Cusp derivative at $r = 0$ for Matérn $\nu = 1/2$:** Unlike $\nu = 3/2$ and $5/2$, $f_{1/2}(r) = e^{-r}$ has a genuine kink $\mathrm{d}f_{1/2}/\mathrm{d}r = -e^{-r}$ at $r = 0^+$. Along the Gram diagonal $\mathbf{x}_i = \mathbf{x}_i$, $K_{ii} \equiv \sigma_f^2$ does not depend on $\ell_k$, so $\partial K_{ii}/\partial \log \ell_k = 0$ identically; `engbayesopt` evaluates `np.where(r > 0, -np.exp(-r) / r, 0.0) * (-r_k^2)` inside `np.errstate(divide="ignore", invalid="ignore")` so off-diagonal limits ${-r_k^2 e^{-r}/r \to 0}$ and diagonal zeros remain continuous and `NaN`-free.
# 3. **Over-parameterized ARD in small samples:** Assigning $d$ independent lengthscales adds $d$ hyperparameters to the marginal likelihood optimization. When the training budget is barely larger than dimension ( $n \lesssim 2d$ ), ARD lengthscales can latch onto spurious alignments; isotropic kernels or weakly informative bounds are safer until $n \gtrsim 5d$.

# %% [markdown]
# ## 4. Library Workflow and Publication Visuals
#
# We now validate analytic gradients across all five `engbayesopt.kernels` classes and their `Sum` / `Product` compositions via `kn.check_gradients`, demonstrate Automatic Relevance Determination on a three-input synthetic engineering response $y = \sin(4 x_0) + 0.3 x_1 + 0 \cdot x_2 + \varepsilon$ where $x_2$ is completely inert (`Tier 2` synthetic relevance recovery), and render publication figures comparing Matérn smoothness classes and composite structural priors.

# %%
Xg_2d = R(5).random((8, 2))
Xg_1d = Xg_2d[:, :1]

kernel_suite = [
    ("RBF (2-D ARD)", kn.RBF([0.30, 0.55], 1.20), Xg_2d),
    ("Matérn 3/2 (2-D ARD)", kn.Matern([0.25, 0.45], 0.90, nu=1.5), Xg_2d),
    ("Matérn 5/2", kn.Matern(0.40, 1.00, nu=2.5), Xg_2d),
    ("Rational Quadratic", kn.RationalQuadratic(0.50, 1.10, alpha=0.80), Xg_2d),
    ("Periodic (1-D)", kn.Periodic(0.60, 1.20, period=0.75), Xg_1d),
    ("Linear", kn.Linear(0.50, center=0.25), Xg_2d),
    ("RBF * Periodic + Linear", kn.RBF(0.40) * kn.Periodic(0.50, 1.0, 0.70) + kn.Linear(0.50), Xg_1d),
]

grad_rows = []
for name, kern_obj, X_in in kernel_suite:
    max_err = kn.check_gradients(kern_obj, X_in)
    assert max_err < 1e-8, f"Gradient check failed for {name}: {max_err}"
    grad_rows.append((name, len(kern_obj.params), max_err))

# Off-diagonal check for C^0 Matérn 1/2 (on diagonal i=i, expanded sqdist round-off ~1e-16 has sqrt ~1e-8 cusp in FD)
k_m12 = kn.Matern(0.40, 1.10, nu=0.5)
off_mask = ~np.eye(len(Xg_2d), dtype=bool)
p0_m12 = k_m12.params.copy()
k_m12.params = p0_m12 + np.array([1e-6, 0.0])
Kp_12 = k_m12(Xg_2d, Xg_2d)
k_m12.params = p0_m12 - np.array([1e-6, 0.0])
Km_12 = k_m12(Xg_2d, Xg_2d)
k_m12.params = p0_m12
err_m12_off = float(np.max(np.abs(((Kp_12 - Km_12) / 2e-6 - k_m12.grads(Xg_2d)[0])[off_mask])))
assert err_m12_off < 1e-8 and np.allclose(np.diag(k_m12.grads(Xg_2d)[0]), 0.0)
grad_rows.append(("Matérn 1/2 (off-diag)", len(k_m12.params), err_m12_off))

table(grad_rows, ["Kernel configuration", "Num log-params", "Max |analytic - FD grad|"], fmt="%.2e")

# Automatic Relevance Determination on 3-D synthetic problem with one active, one weak, and one inert input
rng_ard = R(2)
X_ard = rng_ard.random((60, 3))
y_ard = np.sin(4.0 * X_ard[:, 0]) + 0.30 * X_ard[:, 1] + 0.0 * X_ard[:, 2] + 0.05 * rng_ard.normal(size=60)
gp_ard = gp.GP(kn.Matern([0.30, 0.30, 0.30], 1.0, nu=2.5), noise=1e-3).fit(X_ard, y_ard, n_starts=6, rng=rng_ard)
hyp_ard = gp_ard.hyperparameters()

ell_0, ell_1, ell_2 = hyp_ard["lengthscale_0"], hyp_ard["lengthscale_1"], hyp_ard["lengthscale_2"]
assert ell_0 < 2.0 and 5.0 * ell_0 < ell_1 < 0.10 * ell_2, (
    f"Expected strong tenfold separation ell_0 << ell_1 << ell_2, got {(ell_0, ell_1, ell_2)}"
)
assert ell_2 > 200.0, f"Inert input x_2 lengthscale should grow large (> 200), got {ell_2}"

print(
    f"\nARD fitted lengthscales (n = 60): x_0 (oscillatory) = {ell_0:.3f}, "
    f"x_1 (weak linear) = {ell_1:.3f}, x_2 (inert) = {ell_2:.2f}"
)

# %%
# Figure 1: Correlation decay profiles and sample-path regularity across the Matérn-RBF hierarchy
r_span = np.linspace(0.0, 3.5, 350)
xx_1d = np.linspace(0.0, 1.0, 350)[:, None]
k_cols = palette(4)

fig, (ax1, ax2) = figure(1, 2, width=6.8, height=2.9)

family_list = [
    (r"Matérn $\nu = 1/2$ ($C^0$)", kn.Matern(1.0, 1.0, 0.5), k_cols[0], "-"),
    (r"Matérn $\nu = 3/2$ ($C^1$)", kn.Matern(1.0, 1.0, 1.5), k_cols[1], "--"),
    (r"Matérn $\nu = 5/2$ ($C^2$)", kn.Matern(1.0, 1.0, 2.5), k_cols[2], "-."),
    (r"RBF ($\nu \to \infty$, $C^{\infty}$)", kn.RBF(1.0, 1.0), k_cols[3], "-"),
]
for label, kern_unit, col, ls_style in family_list:
    corr = kern_unit(np.zeros((1, 1)), r_span[:, None])[0]
    ax1.plot(r_span, corr, ls=ls_style, color=col, lw=1.6, label=label)

ax1.axhline(0.05, ls=":", color="#666666", lw=0.9)
ax1.text(0.12, 0.08, r"$k(r)/k(0) = 0.05$", fontsize=7.8, color="#555555")
ax1.set_xlabel(r"Scaled separation $r / \ell$ (-)")
ax1.set_ylabel(r"Normalized correlation $k(r) / \sigma_f^2$ (-)")
ax1.set_xlim(0.0, 3.5)
ax1.set_ylim(-0.03, 1.05)
ax1.legend(loc="upper right", fontsize=7.5)
panel_label(ax1, "(a)", x=0.04, y=0.52)

sample_specs = [
    (r"$\nu = 1/2$ ($C^0$)", kn.Matern(0.20, 0.35, 0.5), 0.0, k_cols[0]),
    (r"$\nu = 5/2$ ($C^2$)", kn.Matern(0.20, 0.35, 2.5), 2.4, k_cols[2]),
    (r"RBF ($C^{\infty}$)", kn.RBF(0.20, 0.35), 4.8, k_cols[3]),
]
for label, kern_s, offset, col in sample_specs:
    draw = gp.GP(kern_s).sample(xx_1d, n=1, rng=R(0))[0] + offset
    ax2.axhline(offset, ls=":", color="#bbbbbb", lw=0.8)
    ax2.plot(xx_1d[:, 0], draw, color=col, lw=1.4, label=label)

ax2.set_xlabel(r"Input coordinate $x$ (-)")
ax2.set_ylabel("Offset prior sample path (-)")
ax2.set_xlim(0.0, 1.0)
ax2.set_ylim(-1.6, 7.4)
ax2.legend(loc="upper right", fontsize=7.5)
panel_label(ax2, "(b)")

show_figure(fig, "ch02_matern_smoothness")

# %%
# Figure 2: Composite structural priors — locally decaying periodicity (Product) vs. trend + wiggles (Sum)
t_span = np.linspace(0.0, 4.0, 350)[:, None]
k_quasi_per = kn.Periodic(lengthscale=0.65, variance=1.0, period=1.0) * kn.RBF(lengthscale=1.6, variance=1.0)
k_trend_fluct = kn.Linear(variance=0.35, center=0.0) + kn.Matern(lengthscale=0.35, variance=0.25, nu=2.5)
draw_cols = palette(3)

fig, (ax1, ax2) = figure(1, 2, width=6.8, height=2.9)

draws_qp = gp.GP(k_quasi_per).sample(t_span, n=3, rng=R(3))
for idx, curve in enumerate(draws_qp):
    ax1.plot(t_span[:, 0], curve, color=draw_cols[idx], lw=1.35, label=f"Draw {idx + 1}")
ax1.set_xlabel(r"Time or spatial coordinate $t$ (-)")
ax1.set_ylabel(r"Quasi-periodic prior $f(t)$ (-)")
ax1.set_xlim(0.0, 4.0)
ax1.set_ylim(-2.9, 3.7)
ax1.legend(loc="upper right", fontsize=7.6)
panel_label(ax1, "(a)")

draws_tf = gp.GP(k_trend_fluct).sample(t_span, n=3, rng=R(6))
for idx, curve in enumerate(draws_tf):
    ax2.plot(t_span[:, 0], curve, color=draw_cols[idx], lw=1.35, label=f"Draw {idx + 1}")
ax2.set_xlabel(r"Time or spatial coordinate $t$ (-)")
ax2.set_ylabel(r"Trend + fluctuation prior $f(t)$ (-)")
ax2.set_xlim(0.0, 4.0)
ax2.set_ylim(-2.3, 3.1)
ax2.legend(loc="upper left", fontsize=7.6)
panel_label(ax2, "(b)", x=0.04, y=0.10)

show_figure(fig, "ch02_composite_priors")

# %% [markdown]
# ### How to Read Figures 1 and 2
#
# - **Figure 1(a) — Local drop vs. asymptotic tail:** At small separations $r/\ell < 1$, Matérn $\nu = 1/2$ drops linearly ( $1 - r/\ell$ ) while RBF has zero slope ( $1 - \frac{1}{2}(r/\ell)^2$ ), reflecting fine-scale roughness at small smoothness index $\nu$. Beyond $r/\ell \approx 2.1$, however, the curves cross: Gaussian decay $\exp(-r^2/2)$ plunges below the exponential tails $\exp(-\sqrt{2\nu} r)$ of the Matérn family, crossing the $0.05$ correlation threshold earliest ( $r/\ell \approx 2.45$ for RBF vs. $2.65$ for Matérn $5/2$ and $3.00$ for Matérn $1/2$ ).
# - **Figure 1(b) — Regularity of prior realizations:** All three paths share lengthscale $\ell = 0.20$ and seed `R(0)`, shifted vertically by $2.4$ units for legibility. The $\nu = 1/2$ curve exhibits Brownian-like cusps everywhere, $\nu = 5/2$ bends smoothly with continuous curvature ( $C^2$ ), and RBF filters out all high-wavenumber jitter.
# - **Figure 2(a)–(b) — Algebra of prior structure:** Multiplying `Periodic` ( $p = 1.0$ ) by `RBF` ( $\ell = 1.6$ ) in panel (a) generates cyclic waveforms whose amplitude and phase gradually drift over multiple periods. Adding `Linear` to `Matern` in panel (b) superimposes localized $C^2$ departures onto global affine slopes of varying inclination.

# %% [markdown]
# ## 5. Summary and Self-Check Questions
#
# ### Key Takeaways
#
# - **Matérn $\nu = 5/2$ with ARD is the workhorse BO prior:** It guarantees twice-differentiable ( $C^2$ ) surrogates compatible with gradient-based acquisition maximization without imposing the fragile infinite analyticity of RBF.
# - **ARD performs continuous factor screening:** Coordinate-wise lengthscales $\ell_j$ inversely measure input sensitivity; an inert variable drives $\ell_j \gg 1$ so $(x_j - x_j')^2 / \ell_j^2 \to 0$.
# - **Sums and products encode domain physics:** Additive kernels represent superposition of independent effects (`trend + seasonal + local`), whereas multiplicative kernels represent modulation or localized windowing (`periodic * decay`).
#
# ### Self-Check Questions
#
# 1. **Question:** Why does a stationary kernel alone (`RBF` or `Matern` with `mean="constant"`) extrapolate poorly far outside the convex hull of training data when the underlying process has a linear drift?  
#    **Answer:** Because $k(\mathbf{x}, \mathbf{x}_{\ast}) \to 0$ when $\lVert \mathbf{x}_{\ast} - \mathbf{x} \rVert \gg \ell$, every stationary GP reverts toward its constant mean $m_0$ outside the observed window; adding a non-stationary `Linear` kernel allows the posterior mean to continue the learned slope.
#
# 2. **Question:** What is the interpretation of the Rational Quadratic parameter $\alpha > 0$, and what happens as $\alpha \to \infty$?  
#    **Answer:** Writing $(1 + r^2/(2\alpha))^{-\alpha}$ reveals a gamma-distributed mixture of RBF kernels across multiple lengthscales; by the exponential limit $\lim_{\alpha \to \infty} (1 + u/\alpha)^{-\alpha} = e^{-u}$, it reduces identically to $k_{\mathrm{RBF}}(r) = \sigma_f^2 \exp(-r^2/2)$.
#
# 3. **Question:** Why are kernel derivatives computed with respect to $\log \theta_j$ rather than $\theta_j$ directly?  
#    **Answer:** Optimizing $\psi_j = \log \theta_j \in \mathbb{R}$ enforces $\theta_j = e^{\psi_j} > 0$ automatically without positivity barriers and makes gradient steps scale-invariant (a step $\Delta \psi_j = 0.1$ corresponds to a $10\%$ relative change whether $\ell_j = 10^{-3}$ or $10^2$ ).

# %% [markdown]
# ## 6. Exercises
#
# 1. **Correlation range, exponential tails, and hand-coded Matérn 5/2 gradient:**  
#    (a) Solve numerically for the dimensionless threshold distances $r_{0.05}/\ell$ where $k(r)/k(0) = 0.05$ for `RBF`, `Matern` $\nu = 5/2$, `Matern` $\nu = 3/2$, and `Matern` $\nu = 1/2$, and tabulate $k(r)/k(0)$ at short separation $r/\ell = 0.20$ and tail separation $r/\ell = 3.00$ to contrast near-origin curvature against tail decay.  
#    (b) Differentiate $k_{5/2}(r) = \sigma_f^2 (1 + a + a^2/3) e^{-a}$ with $a = \sqrt{5} r$ analytically with respect to $\log \ell$, implement both `matern52(X1, X2, ell, sf2)` and `dmatern52_dlogl(X, ell, sf2)` in pure NumPy, and verify agreement to $< 10^{-8}$ against `kn.Matern(0.4, 1.3, 2.5)` and central finite differences.
# 2. **Structural kernel selection and extrapolation on drifting periodic data:** Generate 60 noisy observations on $t \in [0, 6]$ from $y(t) = \sin(2\pi t) + 0.3 t + 0.1 \varepsilon$ using `R(0)`. Fit `kn.RBF(1.0)`, `kn.Periodic(1.0, 1.0, 1.0)`, and `kn.Periodic(1.0, 1.0, 1.0) + kn.Linear(0.1)` with `n_starts=6`, compare their maximized log marginal likelihoods and fitted periods, and plot their posterior extrapolations over $t \in [0, 9]$.
# 3. **Sample-size sensitivity of ARD factor screening:** On the three-input response $y(\mathbf{x}) = \sin(4 x_0) + 0.3 x_1 + 0 \cdot x_2 + 0.05 \varepsilon$, fit a Matérn $\nu = 5/2$ ARD GP at $n = 20$ versus $n = 60$ across 5 independent random seeds (`0` through `4`). Compare the median and spread of $(\ell_0, \ell_1, \ell_2)$ and explain how data volume governs confidence that $x_2$ is inert.
#
# [Worked Solutions](../solutions/02_solutions.ipynb)
