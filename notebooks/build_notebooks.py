"""Generate the course notebooks (single source of truth) and execute them.

python notebooks/build_notebooks.py            # write and execute all notebooks
python notebooks/build_notebooks.py 03 15      # only notebooks whose names start with 03 or 15
python notebooks/build_notebooks.py --no-run   # write without executing
python notebooks/build_notebooks.py --jobs 4   # execute in parallel across 4 workers
"""

from __future__ import annotations

import hashlib
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

HERE = Path(__file__).resolve().parent
NOTEBOOKS: dict[str, list] = {}
EXTRAS: dict[str, dict] = {}
REPO_SLUG = "ktwyw/engbayesopt"

COLAB = """try:                      # on Google Colab (or anywhere engbayesopt is missing): install it from GitHub
    import engbayesopt
except ImportError:
    import subprocess, sys
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "git+https://github.com/ktwyw/engbayesopt"], check=True)"""

STYLE = '''from engbayesopt import plotting
plotting.use_style(dpi=100)
C = plotting.COLORS

R = np.random.default_rng      # R(seed): a fresh, reproducible generator

def table(rows, columns, fmt="%.4g"):
    """Print a list of rows as a compact table."""
    print(pd.DataFrame(rows, columns=columns).to_string(index=False, float_format=lambda v: fmt % v))'''


def md(text):
    return new_markdown_cell(text.strip("\n"))


def code(text):
    return new_code_cell(text.strip("\n"))


def colab_badge(rel_path: str) -> str:
    url = f"https://colab.research.google.com/github/{REPO_SLUG}/blob/main/{rel_path}"
    return f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]({url})"


def with_colab_badge(cell, rel_path: str):
    """Insert a Google Colab launch badge directly beneath the H1 title of cell 0."""
    lines = cell.source.splitlines()
    badge = colab_badge(rel_path)
    if badge in cell.source:
        return cell
    if lines and lines[0].startswith("# "):
        new_src = "\n".join([lines[0], "", badge] + lines[1:])
    else:
        new_src = badge + "\n\n" + cell.source
    return new_markdown_cell(new_src)


def assign_cell_ids(nb_key: str, cells: list) -> list:
    """Assign deterministic, globally unique nbformat 4.5 cell IDs."""
    for i, cell in enumerate(cells):
        cell["id"] = hashlib.sha256(f"{nb_key}:{i}".encode()).hexdigest()[:12]
    return cells


def clean_executed_notebook(nb) -> None:
    """Strip environment-specific Python version and wall-clock execution timing metadata."""
    nb.nbformat = 4
    nb.nbformat_minor = 5
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    for cell in nb.cells:
        cell.metadata.pop("execution", None)


def setup_cell(extra_imports=()):
    lines = ["import math", "import matplotlib.pyplot as plt", "import numpy as np", "import pandas as pd"]
    for imp in extra_imports:
        if imp not in lines:
            lines.append(imp)
    return code(COLAB + "\n" + "\n".join(lines) + "\n" + STYLE)


# =====================================================================================================

NOTEBOOKS["00_why_sequential_design"] = [
    md(r"""
# 00 · Why sequential design? Expensive evaluations and the value of a model

When one evaluation of the objective costs a day in the lab or an hour on a cluster, the question is not
"what is the best algorithm?" but "what is the best next experiment, given everything learned so far?".
This notebook sets the problem up: a black-box function, a budget, and three ways to spend it - a grid, a
space-filling design, and a sequence of choices informed by a model of the function. It ends with the idea
the course develops: a probabilistic model turns past evaluations into a map of where improvement is
likely, and an acquisition function turns that map into the next experiment.
"""),
    setup_cell(["from engbayesopt import acquisition as acq, benchmarks as bm, baselines, bayesopt as bo, gp, kernels as kn"]),
    md("## A black box and a budget of 12 evaluations"),
    code(r"""f = bm.forrester; xx = np.linspace(0, 1, 400)
fig, ax = plt.subplots(figsize=(7, 3.5)); ax.plot(xx, [f(x) for x in xx], color="#333333", lw=1.4); ax.set_xlabel("x"); ax.set_ylabel("f(x)"); ax.set_title("Forrester's function: minimum -6.02 at x = 0.757"); plt.show()
grid = baselines.grid_search(f, [(0, 1)], 12); lhs = baselines.lhs_search(f, [(0, 1)], 12, R(0)); rnd = baselines.random_search(f, [(0, 1)], 12, R(1))
print(f"best of 12: grid {grid['best_y']:.3f}, Latin hypercube {lhs['best_y']:.3f}, random {rnd['best_y']:.3f}; true minimum {bm.CATALOG['forrester']['fmin']:.4f}")"""),
    md(r"""
Twelve evaluations placed in advance find the general region of the minimum but not its value: the best
grid point is a fraction of the way down the well. Each of these designs decides all twelve locations
before seeing any result, so the information in the first six is never used to place the last six.

## What four evaluations already tell you
"""),
    code(r"""X4 = np.array([[0.1], [0.4], [0.6], [0.95]]); y4 = np.array([f(x) for x in X4])
m = gp.GP(kn.Matern(0.2, 1.0, 2.5), noise=1e-6, fit_noise=False).fit(X4, y4, rng=R(2))
p = m.predict(xx[:, None])
fig, ax = plt.subplots(figsize=(7, 3.8)); ax.plot(xx, [f(x) for x in xx], "k:", lw=1, label="true f (unknown to the optimiser)")
ax.plot(xx, p["mean"], color=C["cobalt"], label="posterior mean"); ax.fill_between(xx, p["mean"] - 2 * p["std"], p["mean"] + 2 * p["std"], color=C["sky"], alpha=0.4, label="95 % band"); ax.scatter(X4, y4, color="#222222", zorder=3, label="4 evaluations"); ax.set_xlabel("x"); ax.set_ylabel("f(x)"); ax.legend(fontsize=8); plt.show()
print("where is the band wide? where is the mean low? the next evaluation should go where both are true")"""),
    md(r"""
A Gaussian process fitted to four points is a distribution over functions consistent with them: a mean
curve and a band of plausible values that is narrow near the data and wide between. The band is the key
object. Where the mean is low the function is probably low; where the band is wide the function could be
much lower than the mean. The next experiment should go where the chance of a large improvement is
highest - which is a precise quantity the GP can compute.

## The sequential strategy, in one picture
"""),
    code(r"""r = bo.optimize(f, [(0, 1)], n_init=4, n_iter=8, rng=R(3))
fig, ax = plt.subplots(figsize=(7, 3.5)); ax.plot(xx, [f(x) for x in xx], "k:", lw=1)
ax.scatter(r["X"][:4], r["y"][:4], color="0.5", s=40, label="initial design"); ax.scatter(r["X"][4:], r["y"][4:], c=range(8), cmap="josey2024", s=45, zorder=3, label="sequential choices (early to late)")
for i, (x, y) in enumerate(zip(r["X"][4:, 0], r["y"][4:])): ax.annotate(str(i + 1), (x, y), fontsize=8, xytext=(3, 3), textcoords="offset points")
ax.set_xlabel("x"); ax.set_ylabel("f(x)"); ax.legend(fontsize=8); plt.show()
print(f"12 evaluations, 8 of them chosen sequentially: best {r['best_y']:.4f} (true minimum -6.0207); grid of 12: {grid['best_y']:.3f}")"""),
    md(r"""
Four points to start, then eight chosen one at a time by maximising the expected improvement under the
GP: the sequence first explores the uncertain regions, then homes in on the well, reaching within a
few thousandths of the minimum by the twelfth evaluation. The grid of twelve stopped at −5.6 and the Latin
hypercube at −3.8; random search happened to land near the well on this seed, which is luck rather than
a method (notebook 06 averages over seeds). That is the whole promise of Bayesian optimisation; the rest of the course is how to make it work when the function is
noisy, high-dimensional, constrained, multi-objective, or available at several fidelities - and how to tell
when it is not working.

## The anatomy of the loop
"""),
    code(r"""print('''1. Evaluate an initial design (a few points, space-filling).
2. Fit a probabilistic surrogate (a Gaussian process) to all evaluations so far.
3. Compute an acquisition function from the surrogate: a score for every candidate x that trades off
   low predicted value (exploitation) against high uncertainty (exploration).
4. Evaluate the objective at the argmax of the acquisition.
5. Repeat from 2 until the budget is spent or the acquisition says there is nothing left to gain.
6. Recommend: the best observed point, or the point of lowest posterior mean if observations are noisy.''')
print("\nnotebooks 01-04 build steps 2 and 3 from scratch; 05-10 run the loop and its variants; 11-16 extend it; 17-19 diagnose, compare and apply it")"""),
    md(r"""
Every step has choices (which kernel, which acquisition, how to optimise it, when to stop) and every
choice has failure modes. The course builds each component by hand so that the choices are visible, and
validates each against a reference so that the components can be trusted before they are combined.
"""),
]

NOTEBOOKS["01_gaussian_processes_from_scratch"] = [
    md(r"""
# 01 · Gaussian processes from scratch

A Gaussian process is a distribution over functions: any finite set of function values is jointly normal,
with a covariance given by a kernel. Conditioning on observed values is linear algebra - a Cholesky
factorisation and two triangular solves - and gives the posterior mean and variance everywhere. This
notebook builds the prior, draws functions from it, derives the posterior, checks it against
scikit-learn, and shows what the noise term does.
"""),
    setup_cell(["from engbayesopt import gp, kernels as kn"]),
    md("## The prior: functions drawn from a kernel"),
    code(r"""xx = np.linspace(0, 1, 200)[:, None]
fig, ax = plt.subplots(1, 3, figsize=(13, 3.2))
for a, (nm, k) in zip(ax, (("RBF, l = 0.1", kn.RBF(0.1)), ("RBF, l = 0.3", kn.RBF(0.3)), ("Matern 3/2, l = 0.3", kn.Matern(0.3, 1.0, 1.5)))):
    F = gp.GP(k).sample(xx, 5, R(0)); a.plot(xx, F.T, lw=1); a.set_title(nm); a.set_ylim(-3, 3)
plt.show()
K = kn.RBF(0.3)(xx[::40], xx[::40]); print("covariance matrix of 5 points (RBF, l = 0.3):"); print(K.round(3))"""),
    md(r"""
The kernel k(x, x′) says how correlated the function values at x and x′ are. The RBF kernel with a short
lengthscale gives wiggly functions, a long one smooth functions; the Matérn 3/2 gives functions that are
rougher at small scales (once differentiable, not infinitely). Sampling from the prior is sampling from a
multivariate normal with the kernel matrix as covariance - which is what the five curves are.

## Conditioning: the posterior in four lines
"""),
    code(r"""X = np.array([[0.1], [0.35], [0.6], [0.9]]); y = np.sin(2 * np.pi * X[:, 0]) + 0.5 * X[:, 0]
k = kn.RBF(0.25); noise = 1e-6
K = k(X, X) + noise * np.eye(len(X)); L = np.linalg.cholesky(K)
alpha = np.linalg.solve(L.T, np.linalg.solve(L, y))                    # K^-1 y via two triangular solves
Ks = k(X, xx); mean = Ks.T @ alpha
v = np.linalg.solve(L, Ks); var = k.diag(xx) - np.sum(v * v, axis=0)    # k(x,x) - k(x,X) K^-1 k(X,x)
m = gp.GP(k, noise=noise, mean="zero", fit_noise=False).fit(X, y, optimize=False); p = m.predict(xx)
print("by hand vs library: mean", np.max(np.abs(mean - p["mean"])), " variance", np.max(np.abs(var - p["var"])))
fig, ax = plt.subplots(figsize=(7, 3.6)); ax.plot(xx, mean, color=C["cobalt"], label="posterior mean"); ax.fill_between(xx[:, 0], mean - 2 * np.sqrt(var), mean + 2 * np.sqrt(var), color=C["sky"], alpha=0.4, label="95 % band"); ax.scatter(X, y, color="#222222", zorder=3, label="observations"); ax.plot(xx, m.sample(xx, 3, R(1)).T, lw=0.9, alpha=0.75); ax.set_xlabel("x"); ax.set_ylabel("f(x)"); ax.set_title("posterior mean, 95 % band and three posterior samples"); ax.legend(loc="lower left", fontsize=8); plt.show()"""),
    md(r"""
With K = k(X, X) + σ²I, the posterior mean at x is k(x, X) K⁻¹ y and the posterior variance is
k(x, x) − k(x, X) K⁻¹ k(X, x). The Cholesky factor L of K makes both cheap and stable: α = K⁻¹y by two
triangular solves, and the variance from one. The posterior samples pass through the data and wander
in between - every one of them is a function the data have not ruled out.

## Checking against scikit-learn
"""),
    code(r"""from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF as skRBF, WhiteKernel
sk = GaussianProcessRegressor(skRBF(0.25) + WhiteKernel(1e-6), alpha=0.0, optimizer=None).fit(X, y)
mu, sd = sk.predict(xx, return_std=True)
mean_err = float(np.max(np.abs(mu - p["mean"])))
std_err = float(np.max(np.abs(sd - m.predict(xx, include_noise=True)["std"])))
assert mean_err < 1e-10 and std_err < 1e-9
print(f"mean agrees to {mean_err:.2e}; std (scikit-learn includes the noise): {std_err:.2e}")"""),
    md(r"""
The library's posterior matches scikit-learn's to machine precision. One convention to watch: some
packages report the predictive standard deviation *including* observation noise, some the standard
deviation of the latent function; the difference is exactly σ² added to the variance.

## What the noise term does
"""),
    code(r"""g = R(2); Xn = g.uniform(0, 1, (25, 1)); yn = np.sin(2 * np.pi * Xn[:, 0]) + 0.3 * g.normal(size=25)
fig, ax = plt.subplots(1, 3, figsize=(13, 3.2))
for a, nz in zip(ax, (1e-6, 0.09, 0.5)):
    mm = gp.GP(kn.RBF(0.2), noise=nz, mean="zero", fit_noise=False).fit(Xn, yn, optimize=False); pp = mm.predict(xx)
    a.plot(xx, pp["mean"], color=C["cobalt"]); a.fill_between(xx[:, 0], pp["mean"] - 2 * pp["std"], pp["mean"] + 2 * pp["std"], color=C["sky"], alpha=0.4); a.scatter(Xn, yn, color="#222222", s=12); a.plot(xx, np.sin(2 * np.pi * xx), "k:", lw=0.9); a.set_xlabel("x"); a.set_title(f"noise variance {nz}"); a.set_ylim(-2.5, 2.5)
ax[0].set_ylabel("f(x)")
plt.show()
print("the data were generated with noise variance 0.09")"""),
    md(r"""
With the noise set near zero the GP interpolates every noisy point and wiggles between them; with the
true noise it smooths and its band says how uncertain the *underlying function* is; with too much noise it
underfits. The noise variance is a hyperparameter like the lengthscale, and notebook 03 shows how the
data choose it.

## Cost
"""),
    code(r"""import time
for n in (50, 200, 800):
    Xb = R(3).random((n, 2)); yb = np.sin(3 * Xb[:, 0]) + Xb[:, 1]
    t = time.time(); gp.GP(kn.RBF([0.3, 0.3]), noise=1e-4, fit_noise=False).fit(Xb, yb, optimize=False).predict(Xb[:10]); print(f"n = {n}: fit and predict {time.time() - t:.3f} s")"""),
    md(r"""
The Cholesky factorisation costs O(n³) and the memory O(n²): fine for the hundreds of evaluations a
Bayesian optimisation loop accumulates, impractical beyond tens of thousands. In the regime where
evaluations are expensive, the GP's cost is never the bottleneck.
"""),
]

NOTEBOOKS["02_kernels_and_what_they_assume"] = [
    md(r"""
# 02 · Kernels and what they assume

The kernel is the prior: it says how smooth the function is, how far correlations reach, whether some
inputs matter more than others, and whether there is structure like periodicity or a trend. This
notebook compares the kernels in the library on what they imply, builds composite kernels, shows
automatic relevance determination, and checks the analytic gradients that notebook 03 needs for fitting.
"""),
    setup_cell(["from engbayesopt import gp, kernels as kn"]),
    md("## Smoothness: the Matérn family"),
    code(r"""r = np.linspace(0, 3, 300)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
for nm, k in (("Matern 1/2 (exponential)", kn.Matern(1.0, 1.0, 0.5)), ("Matern 3/2", kn.Matern(1.0, 1.0, 1.5)), ("Matern 5/2", kn.Matern(1.0, 1.0, 2.5)), ("RBF (Matern inf)", kn.RBF(1.0))):
    ax[0].plot(r, k(np.zeros((1, 1)), r[:, None])[0], label=nm)
ax[0].set_xlabel("distance r / l"); ax[0].set_ylabel("k(r)"); ax[0].legend(fontsize=8)
xx = np.linspace(0, 1, 300)[:, None]
for i, k in enumerate((kn.Matern(0.2, 1.0, 0.5), kn.Matern(0.2, 1.0, 2.5), kn.RBF(0.2))): ax[1].plot(xx, gp.GP(k).sample(xx, 1, R(0))[0] + 3 * i, lw=1)
ax[1].set_title("one draw each: Matern 1/2, Matern 5/2, RBF (offset)"); ax[1].set_yticks([]); plt.show()"""),
    md(r"""
All four kernels decay with distance, but the Matérn 1/2 has a kink at zero (its functions are continuous
but nowhere differentiable, like Brownian motion), the 3/2 and 5/2 are once and twice differentiable, and
the RBF is infinitely smooth. Physical responses are rarely infinitely smooth; the Matérn 5/2 is the
usual default in Bayesian optimisation because it is smooth enough to model well and rough enough not to
over-extrapolate.

## Lengthscale and variance
"""),
    code(r"""fig, ax = plt.subplots(1, 3, figsize=(13, 3))
for a, (ls, v) in zip(ax, ((0.05, 1.0), (0.3, 1.0), (0.3, 4.0))):
    a.plot(xx, gp.GP(kn.RBF(ls, v)).sample(xx, 3, R(1)).T, lw=1); a.set_title(f"lengthscale {ls}, variance {v}"); a.set_ylim(-6, 6)
plt.show()"""),
    md(r"""
The lengthscale is the distance over which the function changes appreciably - the number of "wiggles"
across the domain is about 1/l - and the signal variance sets their amplitude. On inputs scaled to the
unit cube, a lengthscale of 0.3 means the function has a few features across the range; 0.05 means dozens.
These two numbers, with the noise, are what notebook 03 fits.

## Automatic relevance determination
"""),
    code(r"""g = R(2); X = g.random((60, 3)); y = np.sin(4 * X[:, 0]) + 0.3 * X[:, 1] + 0 * X[:, 2] + 0.05 * g.normal(size=60)
m = gp.GP(kn.Matern([0.3, 0.3, 0.3], 1.0, 2.5), noise=1e-3).fit(X, y, rng=g)
h = m.hyperparameters(); print({k_: round(v, 3) for k_, v in h.items() if k_ != "mean"})
print("x1 drives most of the variation (short lengthscale), x2 is a weak linear trend (long), x3 is inert (the lengthscale runs to the bound: the function does not depend on it)")"""),
    md(r"""
One lengthscale per input (ARD) lets the data say which inputs matter: an inert input gets a lengthscale
so long that the kernel ignores it. In Bayesian optimisation this is how a 10-dimensional problem whose
objective depends on 3 inputs is solved almost as easily as a 3-dimensional one - and how the fitted
lengthscales become a diagnostic (notebook 17).

## Composite kernels: structure as a sum or product
"""),
    code(r"""t = np.linspace(0, 4, 300)[:, None]
fig, ax = plt.subplots(1, 3, figsize=(13, 3))
for a, (nm, k) in zip(ax, (("periodic", kn.Periodic(0.7, 1.0, 1.0)), ("periodic x RBF (decaying periodicity)", kn.Periodic(0.7, 1.0, 1.0) * kn.RBF(1.5)), ("linear + RBF (trend + wiggles)", kn.Linear(0.3) + kn.RBF(0.3, 0.3)))):
    a.plot(t, gp.GP(k).sample(t, 3, R(3)).T, lw=1); a.set_title(nm, fontsize=9)
plt.show()"""),
    md(r"""
Sums of kernels model sums of functions (a trend plus fluctuations); products model modulation (a
periodic pattern whose shape drifts). Choosing the structure is where domain knowledge enters the prior;
for a black box with no known structure the Matérn 5/2 with ARD is the honest default.

## Gradients of the kernel, checked
"""),
    code(r"""Xg = R(4).random((8, 2))
for nm, k in (("RBF ARD", kn.RBF([0.3, 0.5], 1.2)), ("Matern 5/2", kn.Matern(0.4, 1.0, 2.5)), ("rational quadratic", kn.RationalQuadratic(0.5, 1.0, 0.8)), ("RBF x periodic + linear", kn.RBF(0.3) * kn.Periodic(0.5, 1.0, 0.7) + kn.Linear(0.5))):
    print(f"{nm:<24}: max |analytic - finite-difference gradient| = {kn.check_gradients(k, Xg if nm != 'RBF x periodic + linear' else Xg[:, :1]):.1e}")"""),
    md(r"""
Every kernel carries the derivative of its matrix with respect to each log-hyperparameter; composite
kernels combine them by the sum and product rules. The finite-difference check is the test that the
fitting of notebook 03 rests on: an error of 10⁻⁹ means the gradients are right.
"""),
]

NOTEBOOKS["03_fitting_hyperparameters"] = [
    md(r"""
# 03 · Fitting hyperparameters: the marginal likelihood

Lengthscale, variance and noise are not known; the data choose them. The marginal likelihood p(y | X, θ)
integrates out the function and rewards a kernel that explains the data without excess flexibility -
Occam's razor built into the normal distribution. This notebook derives it, computes its gradient, fits
by L-BFGS from several starts, compares with scikit-learn, and shows the two ways fitting goes wrong:
local optima and too few points.
"""),
    setup_cell(["from engbayesopt import gp, kernels as kn, optim"]),
    md("## The marginal likelihood and its two terms"),
    code(r"""g = R(0); X = g.random((20, 1)); y = np.sin(2 * np.pi * X[:, 0]) + 0.2 * g.normal(size=20)
ls = np.logspace(-2, 0.5, 60); fit_terms, cplx, total = [], [], []
for l in ls:
    k = kn.RBF(l, 1.0); K = k(X, X) + 0.04 * np.eye(20); L = np.linalg.cholesky(K); a = np.linalg.solve(L.T, np.linalg.solve(L, y))
    fit_terms.append(-0.5 * y @ a); cplx.append(-np.sum(np.log(np.diag(L)))); total.append(fit_terms[-1] + cplx[-1] - 10 * np.log(2 * np.pi))
fig, ax = plt.subplots(figsize=(7, 3.6)); ax.semilogx(ls, fit_terms, label="data fit  -1/2 y'K^-1 y"); ax.semilogx(ls, cplx, label="complexity  -1/2 log|K|"); ax.semilogx(ls, total, "k", lw=2, label="log marginal likelihood"); ax.axvline(ls[int(np.argmax(total))], ls=":"); ax.set_xlabel("lengthscale"); ax.legend(fontsize=8); plt.show()
print(f"maximum at lengthscale {ls[int(np.argmax(total))]:.3f} (noise fixed at 0.04)")"""),
    md(r"""
log p(y) = −½ y′K⁻¹y − ½ log|K| − (n/2) log 2π. The first term rewards fit (short lengthscales make K
flexible and fit the data); the second penalises complexity (a flexible K has a large determinant). The
sum peaks at a lengthscale that is neither so short that it fits noise nor so long that it cannot follow
the signal. No cross-validation was needed - the trade-off is inside the likelihood.

## The gradient
"""),
    code(r"""m = gp.GP(kn.RBF(0.3, 1.0), noise=0.04, mean="zero").fit(X, y, optimize=False)
p0 = np.r_[m.kernel.params, [m.log_noise]]; f0, grad = m.lml_and_grad(p0)
fd = optim.finite_difference_grad(lambda q: m.lml_and_grad(q)[0], p0)
print("d(-log p)/d[log l, log s^2, log noise]: analytic", grad.round(5), " finite differences", fd.round(5))
print("the formula: d log p / d theta_j = 1/2 tr((alpha alpha' - K^-1) dK/dtheta_j), with alpha = K^-1 y")"""),
    md(r"""
The gradient has the same cost as the likelihood once K⁻¹ is available, so gradient-based optimisation is
cheap; and the kernel gradients of notebook 02 are exactly what dK/dθ requires. With the gradient
checked, L-BFGS can be trusted to climb.

## Multi-start L-BFGS and the local optima
"""),
    code(r"""g12 = R(0); X12 = g12.random((12, 1)); y12 = np.sin(2 * np.pi * X12[:, 0]) + 0.2 * g12.normal(size=12)      # a smaller data set, where the surface has two maxima
m12 = gp.GP(kn.RBF(0.3, 1.0), noise=0.04, mean="zero").fit(X12, y12, optimize=False)
starts = [np.array([np.log(l), 0.0, np.log(0.01)]) for l in (0.02, 0.1, 0.5, 2.0)]
rows = []
for s in starts:
    r = optim.lbfgs(m12.lml_and_grad, s, bounds=[(-6, 6), (-6, 6), (np.log(1e-10), 2)])
    rows.append((np.exp(s[0]), np.exp(r["x"][0]), np.exp(r["x"][1]), np.exp(r["x"][2]), -r["fun"]))
table(rows, ["start lengthscale", "fitted lengthscale", "variance", "noise", "log marginal likelihood"], "%.4f")"""),
    md(r"""
With twelve points the likelihood surface has two distinct local maxima: starts at short lengthscales climb
to a "fit the wiggles" interpolating ridge (short lengthscale, near-zero noise), whereas longer starts climb
to the smooth, noisy solution (lengthscale near 0.2, noise near 0.04). Depending on the tiny sample, the
interpolating ridge can even score slightly higher in marginal likelihood despite being physically worse -
which is why both multi-start optimisation and sensible hyperparameter bounds matter.

## Against scikit-learn
"""),
    code(r"""from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF as skRBF, WhiteKernel, ConstantKernel as Ck
m2 = gp.GP(kn.RBF(0.3, 1.0), noise=0.04, mean="zero").fit(X, y, n_starts=6, rng=R(1))
sk = GaussianProcessRegressor(Ck(1.0) * skRBF(0.3) + WhiteKernel(0.04), alpha=0.0, n_restarts_optimizer=6, random_state=0).fit(X, y)
assert abs(m2.log_marginal_likelihood() - float(sk.log_marginal_likelihood_value_)) < 1e-4
print("library:", {k_: round(v, 4) for k_, v in m2.hyperparameters().items() if k_ != "mean"}, " lml", round(m2.log_marginal_likelihood(), 4))
print("sklearn:", sk.kernel_, " lml", round(sk.log_marginal_likelihood_value_, 4))"""),
    md(r"""
Both optimisers reach the same maximum to machine tolerance. The fitted noise variance (around 0.014 on
this 20-point realisation, compared with the generating variance 0.2² = 0.04) is estimated without
replicates, from the scatter the smooth kernel cannot explain; larger samples tighten the estimate.

## Too few points
"""),
    code(r"""rows = []
for n in (4, 8, 15, 30, 60):
    gk = R(10 + n); Xk = gk.random((n, 1)); yk = np.sin(2 * np.pi * Xk[:, 0]) + 0.2 * gk.normal(size=n)
    mk = gp.GP(kn.RBF(0.3, 1.0), noise=0.04, mean="zero").fit(Xk, yk, n_starts=6, rng=gk); h = mk.hyperparameters()
    rows.append((n, h["lengthscale"], h["variance"], h["noise"]))
table(rows, ["n", "fitted lengthscale", "variance", "noise"], "%.4f")
print("the generating values: lengthscale about 0.15-0.2 for a sine of period 1, variance about 0.5, noise 0.04")"""),
    md(r"""
With four or eight points the fitted hyperparameters are far from the generating ones - the likelihood
is flat and the optimum is wherever a few points happen to fall. This is the situation at the start of
every Bayesian-optimisation run, which is why the early iterations of the loop are fragile, why priors
or bounds on the hyperparameters matter, and why notebook 17 treats the fitted lengthscales as something
to watch rather than trust.
"""),
]

NOTEBOOKS["04_expected_improvement"] = [
    md(r"""
# 04 · Expected improvement, derived

The acquisition function scores every candidate by how much better than the incumbent it is expected to
be. Expected improvement has a closed form under the GP's normal predictive distribution, a gradient, and
a parameter that shifts it towards exploration. This notebook derives EI, checks it against numerical
integration, compares it with probability of improvement and the lower confidence bound, and shows how
each one trades exploitation for exploration.
"""),
    setup_cell(["from engbayesopt import gp, kernels as kn, acquisition as acq, benchmarks as bm, special as sf"]),
    md("## The derivation"),
    code(r"""mu, sd, best = 0.3, 0.8, 0.5
z = (best - mu) / sd
ei = (best - mu) * sf.norm_cdf(z) + sd * sf.norm_pdf(z)
from scipy import integrate, stats
num = integrate.quad(lambda t: max(best - t, 0) * stats.norm.pdf(t, mu, sd), mu - 10 * sd, mu + 10 * sd)[0]
print(f"EI = E[max(best - Y, 0)], Y ~ N({mu}, {sd}^2): closed form {ei:.6f}, numerical integral {num:.6f}, library {acq.expected_improvement(np.array([mu]), np.array([sd]), best)[0]:.6f}")"""),
    md(r"""
Improvement is max(best − Y, 0); its expectation under Y ~ N(μ, σ²) splits into the probability of
improvement times the expected size of the improvement given that it happens: EI = (best − μ)Φ(z) + σφ(z),
z = (best − μ)/σ. The first term is exploitation (a low mean), the second exploration (a wide band); both
vanish where σ = 0 and μ ≥ best.

## EI, PI and LCB on the same posterior
"""),
    code(r"""X = np.array([[0.05], [0.3], [0.55], [0.8]]); y = np.array([bm.forrester(x) for x in X]); xx = np.linspace(0, 1, 400)[:, None]
m = gp.GP(kn.Matern(0.2, 1.0, 2.5), noise=1e-6, fit_noise=False).fit(X, y, optimize=False); p = m.predict(xx); best = y.min()
ei = acq.expected_improvement(p["mean"], p["std"], best); pi = acq.probability_of_improvement(p["mean"], p["std"], best); lcb = acq.lower_confidence_bound(p["mean"], p["std"], 2.0)
fig, ax = plt.subplots(2, 1, figsize=(7, 5.8), sharex=True)
ax[0].plot(xx, p["mean"], color=C["cobalt"], label="posterior mean"); ax[0].fill_between(xx[:, 0], p["mean"] - 2 * p["std"], p["mean"] + 2 * p["std"], color=C["sky"], alpha=0.4, label="95 % band"); ax[0].scatter(X, y, color="#222222", zorder=3, label="observations"); ax[0].axhline(best, ls=":", color=C["plum"], label="incumbent"); ax[0].set_ylabel("f(x)"); ax[0].set_ylim(-6.4, 2.4); ax[0].legend(loc="lower left", ncol=2, fontsize=8); ax[0].set_title("posterior and the incumbent")
ax[1].plot(xx, ei / ei.max(), color=C["crimson"], label="EI (scaled)"); ax[1].plot(xx, pi, color=C["cobalt"], label="PI"); ax[1].plot(xx, (lcb.max() - lcb) / np.ptp(lcb), color=C["plum"], ls="--", label="-LCB (scaled)"); ax[1].set_xlabel("x"); ax[1].set_ylabel("score"); ax[1].legend(loc="upper left", fontsize=8); ax[1].set_title("acquisition functions")
for a_, col in zip((ei, pi, -lcb), (C["crimson"], C["cobalt"], C["plum"])): ax[1].axvline(xx[int(np.argmax(a_)), 0], color=col, ls=":", lw=1.0)
plt.show()
print({nm: round(float(xx[int(np.argmax(a_)), 0]), 3) for a_, nm in zip((ei, pi, -lcb), ("EI argmax", "PI argmax", "LCB argmin"))})"""),
    md(r"""
On the same posterior the three acquisitions point to different places. PI is greedy: it rewards any
chance of beating the incumbent and sits right next to the best point (0.80). LCB with β = 2 rewards the
mean minus two standard deviations and is drawn further into the wide band towards the edge. EI sits
between, weighing how *much* improvement is likely, not just whether.

## The exploration parameter
"""),
    code(r"""fig, ax = plt.subplots(figsize=(7, 3.3))
for xi, col in zip((0.0, 0.5, 2.0), (C["crimson"], C["coral"], C["plum"])):
    e = acq.expected_improvement(p["mean"], p["std"], best, xi=xi); ax.plot(xx, e / e.max(), color=col, label=f"EI, xi = {xi}: argmax {xx[int(np.argmax(e)), 0]:.2f}")
for beta, col in zip((0.5, 5.0), (C["cobalt"], C["cerulean"])):
    l = acq.lower_confidence_bound(p["mean"], p["std"], beta); ax.plot(xx, (l.max() - l) / np.ptp(l), "--", color=col, label=f"-LCB, beta = {beta}: argmin {xx[int(np.argmin(l)), 0]:.2f}")
ax.set_xlabel("x"); ax.set_ylabel("scaled score"); ax.legend(loc="upper left", fontsize=7.8); plt.show()"""),
    md(r"""
EI's ξ subtracts a margin from the incumbent: a large ξ asks for big improvements, which only wide bands
can promise, so it explores. LCB's multiplier on σ is the same dial: small values exploit the mean, large
values explore the variance. Neither parameter has a universally right value; the Srinivas et al. (2010)
schedule sets β_t ∝ log t and multiplies σ by √β_t ∝ √(log t) (`acq.ucb_sqrt_beta`), while ξ = 0.01 is a
common practical choice for EI. Notebook 06 measures what each does over whole runs.

## The gradient of EI
"""),
    code(r"""x0 = np.array([0.87]); pg = m.predict_grad(x0)
g_an = acq.ei_grad(pg["mean"], pg["std"], pg["dmean"], pg["dstd"], best)
from engbayesopt import optim
g_fd = optim.finite_difference_grad(lambda u: float(acq.expected_improvement(m.predict(u[None, :])["mean"], m.predict(u[None, :])["std"], best)[0]), x0)
assert np.allclose(g_an, g_fd, atol=1e-5)
print(f"dEI/dx at x = 0.87: analytic chain rule {g_an[0]:.6f}, finite differences {g_fd[0]:.6f}")
print("dEI = -Phi(z) dmu + phi(z) dsigma: with analytic GP spatial gradients (predict_grad), EI is maximised directly by L-BFGS (notebook 09)")"""),
    md(r"""
Differentiating the closed form gives dEI = −Φ(z) dμ + φ(z) dσ; with the gradients of the posterior mean
and standard deviation, the acquisition can be maximised by L-BFGS from several starts rather than
searched on a grid - which is what makes BO practical in more than two dimensions.

## Noisy observations: which incumbent?
"""),
    code(r"""g = R(5); Xn = g.random((12, 1)); yn = np.array([bm.forrester(x) for x in Xn]) + 1.0 * g.normal(size=12)
mn = gp.GP(kn.Matern(0.2, 1.0, 2.5), noise=1.0, fit_noise=False).fit(Xn, yn, optimize=False)
print(f"noisy data (sd 1): best observed value {yn.min():.2f} (an optimistic draw), smallest posterior mean at the data {acq.noisy_ei_incumbent(mn):.2f}, true f at that point {bm.forrester(Xn[int(np.argmin(mn.predict(Xn)['mean']))]):.2f}")"""),
    md(r"""
With noise, the best observed value is biased low - it is the luckiest draw - and EI measured against it
undervalues everything. Using the smallest posterior *mean* at the evaluated points as the incumbent
(noisy EI) corrects this; notebook 07 shows the difference over a run.
"""),
]

NOTEBOOKS["05_the_loop_in_one_dimension"] = [
    md(r"""
# 05 · The loop in one dimension

Everything is in place: a surrogate, an acquisition, an optimiser. This notebook runs the loop step by
step on Forrester's function so that every decision is visible, then on the reactor's starting data, and
introduces the three questions that recur in every later notebook: how good was the recommendation,
how fast did it get there, and when should it have stopped.
"""),
    setup_cell(["from engbayesopt import gp, kernels as kn, acquisition as acq, bayesopt as bo, benchmarks as bm, datasets, models"]),
    md("## Six iterations, watched"),
    code(r"""f = bm.forrester; xx = np.linspace(0, 1, 400)[:, None]; X = np.array([[0.0], [0.33], [0.66], [1.0]]); y = np.array([f(x) for x in X])
fig, axes = plt.subplots(2, 3, figsize=(13, 6))
for it, ax in enumerate(axes.ravel()):
    m, mu, sd = bo.fit_model(X, y, noise=1e-6, fit_noise=False, rng=R(it)); p = m.predict(xx); mean, std = mu + sd * p["mean"], sd * p["std"]
    ei = acq.expected_improvement(p["mean"], p["std"], float((y.min() - mu) / sd)) * sd
    xn = xx[int(np.argmax(ei))]
    ax.plot(xx, [f(x) for x in xx], "k:", lw=0.8); ax.plot(xx, mean, color=C["cobalt"]); ax.fill_between(xx[:, 0], mean - 2 * std, mean + 2 * std, color=C["sky"], alpha=0.4); ax.scatter(X, y, color="#222222", s=22, zorder=3)
    ax2 = ax.twinx(); ax2.plot(xx, ei, color=C["crimson"], lw=1.0); ax2.set_yticks([]); ax.axvline(xn[0], color=C["crimson"], ls=":"); ax.set_title(f"iteration {it + 1}: next x = {xn[0]:.3f}, max EI = {ei.max():.3f}", fontsize=9)
    X = np.vstack([X, xn]); y = np.r_[y, f(xn)]
fig.tight_layout(); plt.show()
print("best after 10 evaluations:", round(float(y.min()), 4), "at x =", round(float(X[int(np.argmin(y)), 0]), 4), "; true minimum -6.0207 at 0.757")"""),
    md(r"""
Four points, then EI (red, right axis) picks the next: the region the model suspects is low, then
successively closer to the minimum as the band narrows there, then - once the well is pinned down - one
exploratory evaluation on the far left where the band is still wide, and back. By iteration six the
maximum EI has dropped by orders of magnitude - the model believes little improvement remains, which is
both the stopping signal and the recommendation.

## The library loop and its history
"""),
    code(r"""r = bo.optimize(f, [(0, 1)], n_init=4, n_iter=12, rng=R(1), noise=1e-8, fit_noise=False)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
ax[0].semilogy(np.arange(1, 13), bo.simple_regret(r["y"], bm.CATALOG["forrester"]["fmin"])[4:], "o-"); ax[0].set_xlabel("iteration"); ax[0].set_ylabel("simple regret (best so far - f*)")
ax[1].semilogy(np.arange(1, 13), r["history"]["acq_value"], "s-", color=C["crimson"]); ax[1].set_xlabel("iteration"); ax[1].set_ylabel("max EI (original units)"); plt.show()
print(f"best {r['best_y']:.5f} at x = {r['best_x'][0]:.4f}")"""),
    md(r"""
Two curves summarise a run. Simple regret - the gap between the best value found and the true minimum -
is the outcome; it can only be plotted when the truth is known, which is why the course uses benchmarks.
The maximum acquisition value is the model's own estimate of what remains to be gained; it is available
in practice and falls towards zero as the loop converges. When it stays small for several iterations the
run can stop.

## The reactor: starting from logged data
"""),
    code(r"""rc = pd.read_csv(datasets.path("reactor_initial.csv"), comment="#")
X0 = rc[["temperature", "time", "catalyst", "stirring"]].to_numpy(); y0 = -rc["yield"].to_numpy()           # minimise -yield
noise_rng = R(99)
f_reactor = lambda x: -models.reactor(x, noise_rng)                                                        # independent noisy measurement per experiment
r = bo.optimize(f_reactor, models.REACTOR_BOUNDS, X0=X0, y0=y0, n_iter=10, rng=R(2), noisy=True)
rec = bo.recommend(r)
rec_dict = {k: round(float(v), 1) for k, v in zip(["T", "t", "cat", "stir"], rec["x"])}
print(f"12 logged runs + 10 chosen: best observed yield {-r['best_y']:.1f}; recommended (lowest posterior mean) {rec_dict} with predicted yield {-rec['mean']:.1f} +- {rec['std']:.1f}")
print(f"true (noise-free) yield at the recommendation: {models.reactor(rec['x']):.1f}; at the best logged run: {models.reactor(X0[int(np.argmax(-y0))]):.1f}")"""),
    md(r"""
The loop accepts existing data as its initial design - a logged Latin hypercube of twelve runs - and
continues from there. With noisy yields the best *observed* value overstates what the process does; the
recommendation is the point with the lowest posterior mean, and its predicted value is what to report,
with its standard deviation. Notebook 19 gives this problem forty runs and three strategies.

## Stopping
"""),
    code(r"""r2 = bo.optimize(f, [(0, 1)], n_init=4, n_iter=30, rng=R(1), noise=1e-8, fit_noise=False, stop_tol=1e-4)
print(f"with stop_tol = 1e-4 (max EI below 0.0001 in original units) the loop stopped after {len(r2['y']) - 4} iterations with best {r2['best_y']:.5f}")
print("acquisition values at the end:", np.round(r2["history"]["acq_value"][-4:], 6).tolist())"""),
    md(r"""
A threshold on the maximum expected improvement is the natural stopping rule: it says the model expects
to gain less than the threshold anywhere. It is only as good as the model - a GP with a badly fitted
lengthscale can be confident and wrong - which is why the diagnostics of notebook 17 accompany it.
"""),
]

NOTEBOOKS["06_exploration_versus_exploitation"] = [
    md(r"""
# 06 · Exploration versus exploitation

Every acquisition function is a policy for spending evaluations between two uses: confirming what looks
good and discovering what might be better. This notebook measures the trade-off over many runs rather
than one: EI, PI and LCB with several parameters, on a function with a deceptive local minimum, and reads
the results as distributions of regret rather than single numbers.
"""),
    setup_cell(["from engbayesopt import bayesopt as bo, benchmarks as bm, baselines, diagnostics as dg"]),
    md("## A function with a trap"),
    code(r"""def trap(x):
    x = np.asarray(x, float).ravel()[0]
    return -0.8 * np.exp(-((x - 0.25) / 0.12) ** 2) - 1.0 * np.exp(-((x - 0.8) / 0.05) ** 2) + 0.1 * np.sin(12 * x)
xx = np.linspace(0, 1, 500); fig, ax = plt.subplots(figsize=(7, 3)); ax.plot(xx, [trap(x) for x in xx]); ax.set_title("a broad local minimum at 0.25 and a narrow global one at 0.8"); plt.show()
fmin = min(trap(x) for x in xx)"""),
    md(r"""
A broad, easy minimum and a narrow, deeper one: an acquisition that exploits will settle in the broad one;
one that explores will eventually find the narrow one, if it looks there before the budget runs out.

## Twelve seeds per policy
"""),
    code(r"""policies = {"PI (xi 0)": dict(kind="pi", xi=0.0), "EI": dict(kind="ei"), "EI (xi 0.1)": dict(kind="ei", xi=0.1), "LCB beta 1": dict(kind="lcb", beta=1.0), "LCB beta 3": dict(kind="lcb", beta=3.0), "random": None}
runs = {}
for nm, kw in policies.items():
    runs[nm] = [(baselines.random_search(trap, [(0, 1)], 23, R(100 + k))["y"] if kw is None else bo.optimize(trap, [(0, 1)], n_init=3, n_iter=20, rng=R(100 + k), **kw)["y"]) for k in range(12)]
fig, ax = plt.subplots(figsize=(8, 4))
for nm, ys in runs.items():
    s = dg.regret_summary(ys, fmin); ax.semilogy(np.arange(1, 24), s["median"] + 1e-6, label=nm)
ax.set_xlabel("evaluations"); ax.set_ylabel("median simple regret"); ax.legend(fontsize=8); plt.show()
table([(nm, np.mean([min(y) - fmin for y in ys]), np.mean([min(y) - fmin < 0.05 for y in ys])) for nm, ys in runs.items()], ["policy", "mean final regret", "fraction finding the global minimum"], "%.3f")"""),
    md(r"""
PI with no margin and LCB with β = 1 find the global minimum only half the time - no better than random
search - because they fall into the broad well and refine it. EI finds it in most runs, and EI with a
margin ξ = 0.1 in every run here: the margin keeps it sampling the shoulders of the broad well, where the
mean is within ξ of the incumbent and the band is wide, until it stumbles on the narrow one. Raising
LCB's β helps only a little. Random search finds the narrow well by luck half the time and never refines
it. No policy dominates at every budget - the right amount of exploration depends on how many evaluations
remain, and on whether the surrogate can even see the feature being sought.

## How the chosen points differ
"""),
    code(r"""fig, ax = plt.subplots(1, 3, figsize=(13, 2.8))
for a, nm in zip(ax, ("PI (xi 0)", "EI", "LCB beta 3")):
    kw = policies[nm]; r = bo.optimize(trap, [(0, 1)], n_init=3, n_iter=20, rng=R(7), **kw)
    a.plot(xx, [trap(x) for x in xx], "k", lw=0.7); a.scatter(r["X"][3:], r["y"][3:], c=range(20), cmap="josey2024", s=22, zorder=3); a.set_xlabel("x"); a.set_title(f"{nm}: best {r['best_y']:.3f}", fontsize=9)
ax[0].set_ylabel("f(x)")
plt.show()"""),
    md(r"""
The same seed, three policies: PI clusters its twenty evaluations in one well; EI spreads a few across the
domain and then concentrates; LCB with β = 3 keeps sampling the uncertain edges long after the minimum is
found. The pictures explain the regret curves.

## Exploration decays with the budget: a schedule
"""),
    code(r"""from engbayesopt import acquisition as acq
print("Srinivas sqrt(beta_t) for d = 1, delta = 0.1:", [round(acq.ucb_sqrt_beta(t, 1, 0.1), 2) for t in (1, 5, 20, 100)])
sched = []
for k in range(12):
    rng = R(200 + k); U = bo.initial_design(3, 1, rng); y = np.array([trap(u) for u in U])
    for t in range(1, 21):
        m, mu, sd = bo.fit_model(U, y, rng=rng); res = bo.maximize_acquisition(m, 1, rng, "lcb", beta=3.0 * (1 - t / 20) + 0.5)     # explore first, exploit last
        U = np.vstack([U, res["x"]]); y = np.r_[y, trap(res["x"])]
    sched.append(y)
print(f"LCB with a decaying-exploration schedule: mean final regret {np.mean([min(y) - fmin for y in sched]):.3f}, fraction finding the global minimum {np.mean([min(y) - fmin < 0.05 for y in sched]):.2f}")"""),
    md(r"""
The theory behind UCB/LCB (Srinivas et al. 2010) multiplies σ by √β_t growing like √(log t), which
guarantees sublinear *cumulative* regret - a different goal from finding the best point; in practice the
values are often too exploratory and are scaled down. A schedule that explores early and exploits late sounds right
for a fixed budget, yet here it does no better than a constant β: LCB explores where the band is
widest, and a well narrower than the GP's fitted lengthscale leaves no band to find - the surrogate has
smoothed it away. EI's margin found it by a different route. The lesson is that the acquisition cannot
compensate for a surrogate whose lengthscale is longer than the feature being sought (notebook 15).
"""),
]

NOTEBOOKS["07_noisy_observations"] = [
    md(r"""
# 07 · Noisy observations

Laboratory measurements and stochastic simulations return the function plus noise, and three things
change: the GP must estimate the noise, the incumbent must not be the luckiest draw, and the
recommendation at the end is a posterior mean rather than an observation. This notebook demonstrates the
winner's curse on noisy Hartmann-3, compares noisy and naive rules on noisy Branin, and shows how
replication and the noise level interact with the budget.
"""),
    setup_cell(["from engbayesopt import gp, kernels as kn, acquisition as acq, bayesopt as bo, benchmarks as bm, diagnostics as dg"]),
    md("## What noise does to the incumbent"),
    code(r"""h3 = bm.CATALOG["hartmann3"]; sd_h = 0.3                                   # a function with range about 4, noise sd 0.3
g = R(0); f_noisy = bm.noisy(h3["f"], sd_h, g)
U = bo.initial_design(40, 3, g); X = bm.from_unit(U, h3["bounds"]); y = np.array([f_noisy(x) for x in X]); ytrue = np.array([h3["f"](x) for x in X])
m, mu, sd = bo.fit_model(U, y, rng=g)
p_obs = mu + sd * m.predict(U)["mean"]
i_obs = int(np.argmin(y)); i_mean = int(np.argmin(p_obs))
fig, ax = plt.subplots(figsize=(6.4, 3.8))
ax.scatter(ytrue, y, color=C["cerulean"], alpha=0.75, s=26, label="noisy observations")
ax.scatter(ytrue, p_obs, color=C["cobalt"], s=24, marker="s", label="GP posterior mean")
ax.scatter([ytrue[i_obs]], [y[i_obs]], color=C["crimson"], s=95, marker="v", zorder=5, label="lowest noisy observation")
ax.scatter([ytrue[i_mean]], [p_obs[i_mean]], color=C["plum"], s=115, marker="*", zorder=5, label="lowest posterior mean")
lo_, hi_ = min(ytrue.min(), y.min()) - 0.2, max(ytrue.max(), y.max()) + 0.2
ax.plot([lo_, hi_], [lo_, hi_], "k:", lw=1.0, label="truth = prediction")
ax.set_xlabel("true noise-free f(x)"); ax.set_ylabel("observed or predicted value"); ax.set_title("Winner's curse vs GP shrinkage on noisy Hartmann-3"); ax.legend(fontsize=8); plt.show()
print(f"best observed value {y[i_obs]:.2f} at a point whose true value is {ytrue[i_obs]:.2f}: the lucky draw overstates it by {ytrue[i_obs] - y[i_obs]:.2f}")
print(f"point of smallest posterior mean: predicted {p_obs[i_mean]:.2f}, true {ytrue[i_mean]:.2f} - a better point than the best observation's")
print(f"fitted noise variance {sd**2 * m.noise:.3f} (true {sd_h**2:.3f})")
b = bm.CATALOG["branin"]; sd_noise = 3.0                                   # the rest of the notebook uses Branin with noise sd 3"""),
    md(r"""
With noise of SD 0.3 on a function whose range is about 4, the best observation is a point whose true
value is higher - the winner's curse: among forty noisy draws the smallest is biased low. The GP, having
estimated the noise from the scatter, averages across neighbouring points, and the point of smallest
posterior mean is genuinely better than the best observation's point. The posterior mean is the more
honest incumbent for EI and the more honest recommendation at the end. (With only fifteen or twenty
points the GP cannot yet separate noise from signal and fits a noise of zero - the warning sign of
notebook 15.)

## Noisy EI versus naive EI over many runs
"""),
    code(r"""rows = []
for noisy_flag in (False, True):
    true_at_rec, true_at_best_obs = [], []
    for k in range(8):
        r = bo.optimize(bm.noisy(b["f"], sd_noise, R(500 + k)), b["bounds"], n_init=6, n_iter=24, rng=R(600 + k), noisy=noisy_flag)
        rec = bo.recommend(r); true_at_rec.append(b["f"](rec["x"]) - b["fmin"]); true_at_best_obs.append(b["f"](r["best_x"]) - b["fmin"])
    rows.append(("noisy EI (posterior-mean incumbent)" if noisy_flag else "naive EI (best observation)", np.mean(true_at_rec), np.mean(true_at_best_obs)))
table(rows, ["incumbent rule", "true regret of the recommended point", "true regret of the best observed point"], "%.3f")"""),
    md(r"""
The recommendation by posterior mean has lower true regret than the best observed point under the naive
rule, and about the same under the noisy rule - the model averages out the noise, and this is the effect
that matters most. The incumbent rule itself cuts the other way from what one might expect: measuring
improvement against the (higher) posterior-mean incumbent makes EI explore more, and within thirty
evaluations the naive rule's extra exploitation wins. With a larger budget or heavier noise the balance
shifts; the recommendation rule is the one to get right regardless.

## Noise level versus budget
"""),
    code(r"""rows = []
for sdn in (0.5, 2.0, 5.0):
    for budget in (20, 40):
        reg = [b["f"](bo.recommend(bo.optimize(bm.noisy(b["f"], sdn, R(700 + k)), b["bounds"], n_init=6, n_iter=budget - 6, rng=R(800 + k), noisy=True))["x"]) - b["fmin"] for k in range(5)]
        rows.append((sdn, budget, np.mean(reg), np.median(reg)))
table(rows, ["noise sd", "evaluations", "mean true regret", "median"], "%.3f")
fig, ax = plt.subplots(figsize=(6.4, 3.3))
for bgt, col, mk in ((20, C["cobalt"], "o-"), (40, C["crimson"], "s-")):
    sub = [r_ for r_ in rows if r_[1] == bgt]
    ax.plot([r_[0] for r_ in sub], [r_[3] for r_ in sub], mk, color=col, lw=1.9, label=f"budget = {bgt} evaluations")
ax.set_xlabel("observation noise SD"); ax.set_ylabel("median true regret (Branin)"); ax.set_title("More noise demands more evaluations"); ax.legend(); plt.show()"""),
    md(r"""
Noise and budget trade off: with SD 0.5 twenty evaluations suffice; with SD 5 forty are needed to reach
the same regret, because the GP needs more points to average out the noise before it can locate the
minimum. The fitted noise variance tells the loop how much to trust each observation; it also tells the
experimenter whether the budget is adequate.

## Replication versus new points
"""),
    code(r"""rows = []
for reps in (1, 3):
    reg = []
    for k in range(6):
        f_rep = lambda x, g_=R(900 + k): np.mean([b["f"](x) + sd_noise * g_.standard_normal() for _ in range(reps)])
        r = bo.optimize(f_rep, b["bounds"], n_init=6, n_iter=30 // reps - 6, rng=R(1000 + k), noisy=True)
        reg.append(b["f"](bo.recommend(r)["x"]) - b["fmin"])
    rows.append((reps, 30 // reps, np.mean(reg)))
table(rows, ["replicates per point", "distinct points (30 evaluations)", "mean true regret"], "%.3f")"""),
    md(r"""
Replicating each point three times reduces its noise by √3 but leaves only ten distinct locations; for
the same 30 evaluations, more distinct points beat replication, because the GP already pools information
across nearby points. The exception is when the noise is heteroscedastic or heavy-tailed, where a few
replicates at the recommendation protect against a false minimum - the subject of the first exercise.
"""),
]

NOTEBOOKS["08_higher_dimensions_and_ard"] = [
    md(r"""
# 08 · Higher dimensions and automatic relevance determination

Bayesian optimisation works well in a handful of dimensions and degrades beyond ten or so: the GP needs
more points to learn the shape, the acquisition is harder to maximise, and random search's share of the
volume near the optimum shrinks exponentially fast. This notebook measures the degradation on Hartmann-6 and
Ackley, shows how ARD rescues problems whose objective depends on a few of many inputs, and sets
expectations for what a budget can buy.
"""),
    setup_cell(["from engbayesopt import gp, kernels as kn, bayesopt as bo, benchmarks as bm, baselines, diagnostics as dg"]),
    md("## Hartmann-6: BO against random search and CMA-ES"),
    code(r"""b = bm.CATALOG["hartmann6"]
runs = {"BO (EI, ARD)": [bo.optimize(b["f"], b["bounds"], n_init=10, n_iter=50, rng=R(k))["y"] for k in range(4)],
        "random": [baselines.random_search(b["f"], b["bounds"], 60, R(100 + k))["y"] for k in range(10)],
        "CMA-ES": [baselines.cma_es(b["f"], b["bounds"], 60, R(200 + k))["y"] for k in range(5)]}
fig, ax = plt.subplots(figsize=(7, 3.8))
for nm, ys in runs.items():
    s = dg.regret_summary(ys, b["fmin"]); ax.plot(np.arange(1, 61), s["median"], label=nm); ax.fill_between(np.arange(1, 61), s["q25"], s["q75"], alpha=0.15)
ax.set_xlabel("evaluations"); ax.set_ylabel("simple regret (median, IQR)"); ax.set_yscale("log"); ax.legend(); plt.show()
table([(nm, np.median([min(y) - b["fmin"] for y in ys])) for nm, ys in runs.items()], ["method", "median regret after 60 evaluations"], "%.3f")"""),
    md(r"""
Six dimensions, sixty evaluations: BO's median regret is an order of magnitude below random search's and
well below CMA-ES's, which needs hundreds of evaluations to adapt its covariance. The spread across seeds
is wider than in two dimensions - a single run can get stuck in one of Hartmann's local minima - and the
median rather than one run is the honest comparison.

## ARD on a problem with inert inputs
"""),
    code(r"""def f_embedded(x):                     # Branin on the first two of eight inputs; six are inert
    x = np.asarray(x, float); return bm.branin([-5 + 15 * x[0], 15 * x[1]])
bounds8 = [(0, 1)] * 8
rows = []
for nm, kern in (("isotropic Matern", kn.Matern(0.3, 1.0, 2.5)), ("ARD Matern", kn.Matern(np.full(8, 0.3), 1.0, 2.5))):
    reg = [bo.optimize(f_embedded, bounds8, n_init=10, n_iter=40, rng=R(300 + k), kernel=kern)["best_y"] - bm.CATALOG["branin"]["fmin"] for k in range(4)]
    rows.append((nm, np.median(reg), np.min(reg)))
rows.append(("random (50 evaluations)", np.median([baselines.random_search(f_embedded, bounds8, 50, R(400 + k))["best_y"] - bm.CATALOG["branin"]["fmin"] for k in range(10)]), np.nan))
table(rows, ["kernel", "median regret after 50 evaluations", "best of 4"], "%.3f")
r = bo.optimize(f_embedded, bounds8, n_init=10, n_iter=40, rng=R(300), kernel=kn.Matern(np.full(8, 0.3), 1.0, 2.5))
ls_ard = [r["model"].hyperparameters()[f"lengthscale_{j}"] for j in range(8)]
print("fitted ARD lengthscales:", np.round(ls_ard, 2).tolist())
fig, ax = plt.subplots(figsize=(6.8, 3.0))
cols = [C["crimson"] if l < 2.0 else C["sky"] for l in ls_ard]
ax.bar([f"$x_{j+1}$" for j in range(8)], ls_ard, color=cols, edgecolor="#333333", lw=0.7)
ax.axhline(2.0, ls="--", color=C["plum"], lw=1.0, label="active / inert threshold ($\\ell = 2$)")
ax.set_ylabel("fitted lengthscale $\\ell_j$"); ax.set_title("ARD separates the two active inputs from the six inert ones"); ax.legend(fontsize=8); plt.show()"""),
    md(r"""
With one lengthscale for all eight inputs the kernel cannot tell the two active dimensions from the six
inert ones, and the GP wastes its flexibility; with ARD the fitted lengthscales of the inert inputs grow
large and the problem becomes effectively two-dimensional. In real problems most inputs are nearly inert,
which is why ARD is the default and why BO often works in "high" dimensions that are secretly low.

## When nothing is inert: Ackley in 5 dimensions
"""),
    code(r"""b5 = bm.CATALOG["ackley5"]
rows = []
for nm, fn in (("BO (EI)", lambda k: bo.optimize(b5["f"], b5["bounds"], n_init=10, n_iter=50, rng=R(k))["best_y"]), ("random", lambda k: baselines.random_search(b5["f"], b5["bounds"], 60, R(k))["best_y"]), ("CMA-ES", lambda k: baselines.cma_es(b5["f"], b5["bounds"], 60, R(k))["best_y"])):
    vals = [fn(k) for k in range(3)]; rows.append((nm, np.median(vals), np.min(vals)))
table(rows, ["method", "median best value after 60 evaluations (min 0)", "best of 3"], "%.3f")"""),
    md(r"""
Ackley is multimodal in every dimension with a needle-like global minimum: no input is inert, the
surface has structure at a scale the GP must learn from scratch, and sixty evaluations are not enough
for any method to reach the floor. BO still beats random search, but the gap is modest. The lesson:
dimension itself is not the enemy; it is the number of distinct features the surrogate must resolve.

## A budget rule of thumb
"""),
    code(r"""rows = []
for nm, dim in (("branin", 2), ("hartmann3", 3), ("hartmann6", 6)):
    bb = bm.CATALOG[nm]
    for n_eval in (10 * dim, 20 * dim):
        reg = [bo.optimize(bb["f"], bb["bounds"], n_init=max(5, 2 * dim), n_iter=n_eval - max(5, 2 * dim), rng=R(k))["best_y"] - bb["fmin"] for k in range(3)]
        rows.append((nm, dim, n_eval, np.median(reg)))
table(rows, ["function", "d", "evaluations", "median regret"], "%.4f")"""),
    md(r"""
Ten evaluations per dimension gives a usable answer on smooth problems; twenty gives a precise one in
two and three dimensions. On Hartmann-6 doubling the budget barely helps: by sixty evaluations the loop
has settled into a good basin and the remaining regret is the gap between that basin and the best one,
which more local refinement cannot close. Below ten per dimension the GP has not learned the
lengthscales, and the loop behaves like a slightly better random search. The number is a planning tool,
not a law - but a request for "the optimum of a 20-dimensional process in 30 runs" should be met with
this table.
"""),
]

NOTEBOOKS["09_optimising_the_acquisition"] = [
    md(r"""
# 09 · Optimising the acquisition function

The next evaluation is the argmax of the acquisition, and the acquisition is itself a hard function:
multimodal, flat over most of the domain, sharply peaked near the data. A poor inner optimiser wastes the
GP's information. This notebook compares random candidates, grids, multi-start L-BFGS with
finite-difference and analytic gradients, and measures what the inner optimisation costs and buys.
"""),
    setup_cell(["from engbayesopt import gp, kernels as kn, acquisition as acq, bayesopt as bo, benchmarks as bm, optim"]),
    md("## What the acquisition surface looks like"),
    code(r"""b = bm.CATALOG["branin"]; g = R(0); U = bo.initial_design(10, 2, g); y = np.array([b["f"](bm.from_unit(u, b["bounds"])) for u in U])
m, mu, sd = bo.fit_model(U, y, rng=g); best_s = float((y.min() - mu) / sd)
xx, yy = np.meshgrid(np.linspace(0, 1, 120), np.linspace(0, 1, 120)); grid = np.column_stack([xx.ravel(), yy.ravel()])
p = m.predict(grid); ei = acq.expected_improvement(p["mean"], p["std"], best_s).reshape(xx.shape)
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4))
cf0 = ax[0].contourf(xx, yy, p["mean"].reshape(xx.shape), 20, cmap="josey2024"); fig.colorbar(cf0, ax=ax[0], pad=0.02); ax[0].scatter(*U.T, color="w", s=18, edgecolor="k"); ax[0].set_xlabel("$u_1$"); ax[0].set_ylabel("$u_2$"); ax[0].set_title("posterior mean (10 points)")
cf1 = ax[1].contourf(xx, yy, np.log10(ei + 1e-12), 20, cmap="josey2024"); fig.colorbar(cf1, ax=ax[1], pad=0.02); ax[1].scatter(*U.T, color="w", s=18, edgecolor="k"); ax[1].set_xlabel("$u_1$"); ax[1].set_ylabel("$u_2$"); ax[1].set_title("log10 EI: multimodal, flat, peaked"); fig.tight_layout(); plt.show()
print(f"fraction of the domain with EI above 1 % of its maximum: {np.mean(ei > 0.01 * ei.max()):.1%}; above 1e-6 of it: {np.mean(ei > 1e-6 * ei.max()):.1%} - the rest is numerically zero")"""),
    md(r"""
EI has several peaks (one per promising region), is essentially zero over most of the square, and is
exactly zero at every evaluated point. A grid fine enough to resolve the peaks in two dimensions has
thousands of points; in six dimensions no grid is fine enough.

## Four inner optimisers
"""),
    code(r"""def negei(u):
    q = m.predict(u[None, :]); return -float(acq.expected_improvement(q["mean"], q["std"], best_s)[0])
rng = R(1); rows = []
import time
t = time.time(); cand = rng.random((200, 2)); q_ = m.predict(cand); v = acq.expected_improvement(q_["mean"], q_["std"], best_s); rows.append(("200 random candidates (vectorised)", float(v.max()), time.time() - t))
t = time.time(); cand = rng.random((5000, 2)); q_ = m.predict(cand); v = acq.expected_improvement(q_["mean"], q_["std"], best_s); rows.append(("5000 random candidates (vectorised)", float(v.max()), time.time() - t))
t = time.time(); gridc = np.column_stack([xx.ravel(), yy.ravel()]); qg = m.predict(gridc); eg = acq.expected_improvement(qg["mean"], qg["std"], best_s); rows.append(("120 x 120 grid (14 400 points)", float(eg.max()), time.time() - t))
t = time.time(); cand_fd = rng.random((500, 2)); qf = m.predict(cand_fd); ef = acq.expected_improvement(qf["mean"], qf["std"], best_s); order_fd = np.argsort(-ef)[:5]; best_fd = min((optim.lbfgs(lambda u: (negei(u), optim.finite_difference_grad(negei, u, 1e-5)), cand_fd[i], [(0, 1)] * 2, max_iter=50) for i in order_fd), key=lambda r_: r_["fun"]); rows.append(("500 candidates + 5 L-BFGS starts (FD gradients)", -best_fd["fun"], time.time() - t))
t = time.time(); res = bo.maximize_acquisition(m, 2, rng, "ei", best_s, n_random=500, n_starts=5); rows.append(("500 candidates + 5 L-BFGS starts (analytic GP + EI gradients)", res["value"], time.time() - t))
table(rows, ["inner optimiser", "max EI found", "seconds"], "%.4f")"""),
    md(r"""
Random candidates alone miss the sharp peak unless there are thousands of them; a grid finds it in two
dimensions at a cost that explodes with dimension (14 400 points here, 207 million in four: 120⁴); L-BFGS
from the best few candidates finds the peak reliably and cheaply. Because `gp.predict_grad` uses analytic
kernel spatial gradients (`kernel.grad_x`), the analytic chain rule for EI is both exact and noticeably
faster than finite differences. The library's default - a few hundred candidates, then L-BFGS with analytic
gradients from the best starts - is this strategy.

## Does the inner optimiser matter for the outer loop?
"""),
    code(r"""def run_variant(mode, seed):
    rng = R(seed); U = bo.initial_design(5, 2, rng); y = np.array([b["f"](bm.from_unit(u, b["bounds"])) for u in U])
    for _ in range(20):
        m_, mu_, sd_ = bo.fit_model(U, y, rng=rng); bs = float((y.min() - mu_) / sd_)
        if mode == "lbfgs":
            u = bo.maximize_acquisition(m_, 2, rng, "ei", bs, n_random=200, n_starts=4)["x"]
        else:
            cand = rng.random((mode, 2)); q = m_.predict(cand); u = cand[int(np.argmax(acq.expected_improvement(q["mean"], q["std"], bs)))]
        U = np.vstack([U, u]); y = np.r_[y, b["f"](bm.from_unit(u, b["bounds"]))]
    return y.min() - b["fmin"]
table([(nm, np.median([run_variant(mode, k) for k in range(4)])) for nm, mode in (("50 random candidates", 50), ("2000 random candidates", 2000), ("200 candidates + L-BFGS", "lbfgs"))], ["inner optimiser", "median regret after 25 evaluations"], "%.4f")"""),
    md(r"""
A crude inner optimiser costs real outer-loop performance: with fifty candidates the loop evaluates
near, not at, the EI peak, and the final regret is worse by a factor of several. In two dimensions two
thousand random candidates are dense enough to match L-BFGS; in higher dimensions random candidates
spread thin, and gradient refinement is what keeps the inner optimiser accurate as dimension grows.
The acquisition is cheap to evaluate; spending a fraction of a second optimising it is nothing against
an expensive experiment.
"""),
]

NOTEBOOKS["10_batch_and_parallel_evaluations"] = [
    md(r"""
# 10 · Batch and parallel evaluations

A laboratory can run four reactors at once; a cluster can train eight models in parallel. Sequential BO
proposes one point at a time, so a batch needs a rule for choosing several points that are jointly
informative rather than four copies of the same argmax. This notebook builds three: Monte Carlo q-EI,
Kriging believer (fantasised observations), and local penalisation, and measures the price of parallelism.
"""),
    setup_cell(["from engbayesopt import gp, kernels as kn, acquisition as acq, bayesopt as bo, benchmarks as bm, diagnostics as dg"]),
    md("## The problem: the argmax of EI is one point"),
    code(r"""b = bm.CATALOG["branin"]; g = R(1); U = bo.initial_design(10, 2, g); y = np.array([b["f"](bm.from_unit(u, b["bounds"])) for u in U])
m, mu, sd = bo.fit_model(U, y, rng=g); best_s = float((y.min() - mu) / sd)
cand = g.random((3000, 2)); q = m.predict(cand); ei = acq.expected_improvement(q["mean"], q["std"], best_s)
peak = cand[int(np.argmax(ei))]; near = cand[np.argsort(np.linalg.norm(cand - peak, axis=1))[:4]]       # the peak and its three nearest candidates
print("the EI peak sampled four times (points within", round(float(np.linalg.norm(near - peak, axis=1).max()), 3), "of it):"); print(near.round(3))
print(f"q-EI of this batch {acq.q_ei_mc(m, near, best_s, R(1), n_mc=4000):.4f} vs EI of the single best {ei.max():.4f}: four near-copies add little")
top4 = cand[np.argsort(-ei)[:4]]"""),
    md(r"""
Four points at the same EI peak have a joint expected improvement barely larger than one of them: the
second, third and fourth would each be evaluated where the first already tells the model almost everything. A
batch must be chosen for its joint value, which requires either the joint distribution (q-EI) or a
heuristic that spreads the points.

## Three batch strategies
"""),
    code(r"""def batch_qei(m, best_s, rng, q=4, n_cand=400, n_mc=256):
    cand = rng.random((n_cand, 2)); chosen = []
    for _ in range(q):                                                   # greedy: add the candidate that most raises q-EI
        vals = [acq.q_ei_mc(m, np.vstack(chosen + [c]), best_s, R(5), n_mc) for c in cand]
        chosen.append(cand[int(np.argmax(vals))])
    return np.array(chosen)
def batch_believer(rng, U, ys, q=4):
    Uf, yf, chosen = U.copy(), ys.copy(), []
    for _ in range(q):
        mf, muf, sdf = bo.fit_model(Uf, yf, rng=rng, n_starts=2); res = bo.maximize_acquisition(mf, 2, rng, "ei", float((yf.min() - muf) / sdf), n_random=300, n_starts=3)
        chosen.append(res["x"]); Uf = np.vstack([Uf, res["x"]]); yf = np.r_[yf, muf + sdf * mf.predict(res["x"][None, :])["mean"][0]]      # believe the mean
    return np.array(chosen)
def batch_penalised(m, best_s, rng, q=4):
    chosen = []
    for _ in range(q):
        res = bo.maximize_acquisition(m, 2, rng, "ei", best_s, n_random=300, n_starts=3, pending=np.array(chosen) if chosen else None); chosen.append(res["x"])
    return np.array(chosen)
fig, ax = plt.subplots(1, 3, figsize=(13.2, 4.0))
xx, yy = np.meshgrid(np.linspace(0, 1, 100), np.linspace(0, 1, 100)); grid = np.column_stack([xx.ravel(), yy.ravel()]); qq = m.predict(grid)
log_ei = np.log10(acq.expected_improvement(qq["mean"], qq["std"], best_s) + 1e-12).reshape(xx.shape)
for a, (nm, fn) in zip(ax, (("greedy q-EI", lambda: batch_qei(m, best_s, R(2))), ("Kriging believer", lambda: batch_believer(R(3), U, y)), ("local penalisation", lambda: batch_penalised(m, best_s, R(4))))):
    B = fn()
    cf = a.contourf(xx, yy, log_ei, 20, cmap="josey2024"); a.scatter(*U.T, color="w", s=16, edgecolor="k"); a.scatter(*B.T, color=C["carmine"], edgecolor="w", s=58, zorder=3); a.set_xlabel("$u_1$"); a.set_title(f"{nm}: q-EI {acq.q_ei_mc(m, B, best_s, R(9)):.3f}", fontsize=9)
ax[0].set_ylabel("$u_2$")
fig.colorbar(cf, ax=ax.ravel().tolist(), pad=0.015, label="$\\log_{10}\\,\\mathrm{EI}$")
plt.show()"""),
    md(r"""
All three spread the batch across the EI peaks. Greedy q-EI chooses points by their joint Monte Carlo
value and is the most principled and the most expensive. Kriging believer pretends the posterior mean at
each chosen point was observed, refits, and picks the next - cheap, and it naturally avoids re-sampling.
Local penalisation multiplies EI by a smooth normal-CDF exclusion factor $\Phi((\|x - x_j\| - r_j)/s_j)$
around each pending point with radius set by a Lipschitz estimate - the cheapest, and the library's default.

## The price of parallelism
"""),
    code(r"""rows = []
for q in (1, 2, 4):
    reg = []
    for k in range(5):
        r = bo.optimize(b["f"], b["bounds"], n_init=8, n_iter=24 // q, rng=R(100 + k), batch=q); reg.append(r["best_y"] - b["fmin"])
    rows.append((q, 24 // q, 8 + 24, np.median(reg)))
table(rows, ["batch size", "rounds", "total evaluations", "median regret"], "%.4f")"""),
    md(r"""
Thirty-two evaluations in 24 sequential rounds beat the same 32 in 6 rounds of four: each sequential
point is chosen with more information. The gap is the price of parallelism, and it is small here -
batches of four lose far less than a quarter of the information. When the wall-clock budget is fixed and
runs can proceed in parallel, the batch wins outright.

## Asynchronous evaluations
"""),
    code(r"""rng = R(7); U2 = bo.initial_design(8, 2, rng); y2 = np.array([b["f"](bm.from_unit(u, b["bounds"])) for u in U2]); pending = []
import heapq
queue = []                                                   # (finish time, uid, point)
t_now = 0.0; workers = 3; log = []; uid = 0
for _ in range(30):
    while len(queue) < workers:                              # keep the workers busy: propose with the pending points penalised
        mm, mu2, sd2 = bo.fit_model(U2, y2, rng=rng, n_starts=2); res = bo.maximize_acquisition(mm, 2, rng, "ei", float((y2.min() - mu2) / sd2), n_random=300, n_starts=3, pending=np.array(pending) if pending else None)
        duration = rng.uniform(0.5, 2.0); uid += 1; heapq.heappush(queue, (t_now + duration, uid, res["x"])); pending.append(res["x"])
    t_fin, _, u = heapq.heappop(queue); t_now = t_fin; pending = [p for p in pending if not np.allclose(p, u)]
    U2 = np.vstack([U2, u]); y2 = np.r_[y2, b["f"](bm.from_unit(u, b["bounds"]))]; log.append((t_now, y2.min() - b["fmin"]))
print(f"asynchronous loop with 3 workers of random duration: 30 evaluations completed by time {t_now:.1f} (sequential would take about {30 * 1.25:.0f}); final regret {log[-1][1]:.4f}")"""),
    md(r"""
With workers that finish at different times, the loop proposes a new point whenever one frees up,
penalising the points still running. The same local-penalisation rule handles batches and asynchrony;
throughput triples and the regret is close to the sequential loop's.
"""),
]

NOTEBOOKS["11_unknown_constraints"] = [
    md(r"""
# 11 · Unknown constraints

Some settings cannot be run, and nobody knows in advance which: the reaction runs away, the material
decomposes, the simulation diverges. A constraint that is only learned by trying it is a second black
box, modelled by its own GP, and the acquisition becomes expected improvement times the probability
that the point is feasible. This notebook builds constrained BO and applies it to the materials data.
"""),
    setup_cell(["from engbayesopt import gp, kernels as kn, acquisition as acq, bayesopt as bo, benchmarks as bm, constraints as cn, models, datasets"]),
    md("## A constrained benchmark"),
    code(r"""b = bm.CATALOG["branin"]; con = lambda x: x[0] ** 2 + x[1] ** 2 - 50.0          # feasible inside the circle of radius sqrt(50)
xx, yy = np.meshgrid(np.linspace(-5, 10, 150), np.linspace(0, 15, 150)); Z = np.array([[b["f"]([a, c]) for a in xx[0]] for c in yy[:, 0]])
fig, ax = plt.subplots(figsize=(5.5, 4.5)); ax.contour(xx, yy, Z, 25, colors="0.6", linewidths=0.5); ax.contour(xx, yy, xx**2 + yy**2 - 50, [0], colors=C["crimson"]); ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$"); ax.set_title("Branin with $x_1^2 + x_2^2 \\leq 50$: two of the three minima are infeasible"); plt.show()
print("the global minimum at (pi, 2.275) is feasible; the minima at (-pi, 12.3) and (9.4, 2.5) are not")"""),
    md(r"""
Of Branin's three equal minima, only one lies inside the circle. An unconstrained optimiser that lands
on another has found a point that cannot be used; a constrained one must learn the boundary from the
same evaluations that teach it the objective.

## Expected feasible improvement
"""),
    code(r"""r = cn.optimize_constrained(b["f"], [con], b["bounds"], n_init=6, n_iter=24, rng=R(0))
fig, ax = plt.subplots(figsize=(5.5, 4.5)); ax.contour(xx, yy, Z, 25, colors="0.6", linewidths=0.5); ax.contour(xx, yy, xx**2 + yy**2 - 50, [0], colors=C["crimson"])
ax.scatter(*r["X"][r["feasible"]].T, color=C["cobalt"], s=28, label="feasible"); ax.scatter(*r["X"][~r["feasible"]].T, color="#333333", marker="x", s=28, label="infeasible"); ax.plot(*r["best_x"], "*", color=C["crimson"], ms=13, label="best feasible"); ax.set_xlabel("$x_1$"); ax.set_ylabel("$x_2$"); ax.legend(fontsize=8); plt.show()
print(f"best feasible {r['best_y']:.4f} at {r['best_x'].round(3)} (optimum 0.3979 at (3.14, 2.27)); infeasible evaluations: {int((~r['feasible']).sum())} of {len(r['y'])}")"""),
    md(r"""
The product EI(x) · P(c(x) ≤ 0) sends evaluations to where improvement is likely *and* feasibility is
probable; the constraint GP learns the boundary from the infeasible points it does encounter (every one
is informative), and the loop converges on the feasible minimum. Infeasible evaluations are a cost, not a
failure - without a few of them the boundary cannot be located.

## When nothing is feasible yet
"""),
    code(r"""print("when no feasible point exists yet, Gardner et al. (2014) drop EI and maximise pure probability of feasibility P(c(x) <= 0) until the first feasible point is found")
rows = []
for k in range(4):
    rr = cn.optimize_constrained(b["f"], [lambda x: (x[0] - 3.0) ** 2 + (x[1] - 2.5) ** 2 - 4.0], b["bounds"], n_init=6, n_iter=16, rng=R(10 + k))        # feasible only inside a circle of radius 2 (about 6 % of the box)
    first = next((h["iteration"] for h in rr["history"] if h["feasible"]), None); rows.append((k, int(rr["feasible"][:6].sum()), first, rr["best_y"]))
table(rows, ["seed", "feasible in the initial 6", "first feasible iteration", "best feasible value"], "%.3f")"""),
    md(r"""
Even when the initial design is entirely infeasible, the constraint model (fitted to the constraint
values, not just the flags) points towards the feasible region and the loop finds it within a few
iterations. Recording the constraint's *value* rather than only pass/fail is what makes this possible.

## The materials synthesis data
"""),
    code(r"""mi = pd.read_csv(datasets.path("materials_initial.csv"), comment="#"); X0 = mi[["x1", "x2", "x3", "x4"]].to_numpy()
y0 = -mi["yield"].to_numpy(); C0 = np.array([[models.materials_feasible(x)] for x in X0])
print(f"15 initial syntheses: {int(mi.feasible.sum())} phase-pure, best feasible yield {mi[mi.feasible == 1]['yield'].max():.3f}")
seedbox = [0]
def f_mat(x): seedbox[0] += 1; return -models.materials_yield(x, R(seedbox[0]))
def c_mat(x): return models.materials_feasible(x)
r = cn.optimize_constrained(f_mat, [c_mat], models.MATERIALS_BOUNDS, X0=X0, y0=y0, C0=C0, n_iter=25, rng=R(1))
print(f"after 25 more syntheses (starting from the 15 logged runs): best noisy feasible yield {-r['best_y']:.3f} (true {models.materials_yield(r['best_x']):.3f}) at {r['best_x'].round(2)}; infeasible attempts {int((~r['feasible']).sum())} of {len(r['y'])}")
xg = np.array([[a, b_, c_, 1.0] for a in np.linspace(0, 1, 21) for b_ in np.linspace(0, 1, 21) for c_ in np.linspace(0, 1, 21)]); feas = np.array([c_mat(x) <= 0 for x in xg]); vals = np.array([models.materials_yield(x) for x in xg])
xopt = xg[feas][int(np.argmax(vals[feas]))]
print(f"true constrained optimum (grid, noise-free): yield {vals[feas].max():.3f} at {xopt.round(2)} (constraint value {c_mat(xopt):.3f} < 0, interior)")"""),
    md(r"""
The materials problem has a feasibility boundary (decomposition at high temperature and long time) that
excludes the hot corner of the design space, while the true constrained optimum sits safely in the interior
(c ≈ −0.33). Warm-starting from the 15 logged syntheses in `materials_initial.csv`, the loop finds the high-yield
phase-pure region with only a handful of new decomposed samples. Notice also the familiar winner's curse from
notebook 07: the single best noisy observation slightly exceeds the noise-free truth at that point.
"""),
]

NOTEBOOKS["12_multi_objective_optimisation"] = [
    md(r"""
# 12 · Multi-objective optimisation

Conversion against cost, strength against weight, accuracy against latency: when two objectives
conflict there is no single optimum but a Pareto front of trade-offs, and the goal is to map the front
with few evaluations. This notebook defines dominance and the hypervolume indicator, builds expected
hypervolume improvement, runs ParEGO's scalarisation, and maps the catalyst problem's front.
"""),
    setup_cell(["from engbayesopt import gp, kernels as kn, bayesopt as bo, benchmarks as bm, multiobjective as mo, models, datasets"]),
    md("## Dominance, the Pareto front, and the hypervolume"),
    code(r"""g = R(0); Y = g.random((40, 2)) * [2, 2]; Y[:, 1] = 2 - 0.8 * Y[:, 0] + 0.5 * g.random(40)
mask = mo.pareto_mask(Y); ref = [2.5, 2.5]
fig, ax = plt.subplots(figsize=(5, 4.5)); ax.scatter(*Y[~mask].T, color="0.6", label="dominated"); ax.scatter(*Y[mask].T, color="C3", label="Pareto set")
P = Y[mask][np.argsort(Y[mask][:, 0])]; ax.step(np.r_[P[:, 0], ref[0]], np.r_[ref[1], P[:, 1]], where="pre", color="C3", lw=0.8); ax.plot(*ref, "k+", ms=12); ax.set_xlabel("f1 (minimise)"); ax.set_ylabel("f2 (minimise)"); ax.legend(); plt.show()
print(f"{mask.sum()} non-dominated points; hypervolume (area dominated, bounded by the reference point) = {mo.hypervolume_2d(Y, ref):.3f}; Monte Carlo {mo.hypervolume_mc(Y, ref, R(1)):.3f}")"""),
    md(r"""
A point is dominated if another is at least as good in every objective and better in one. The
non-dominated points form the Pareto set, and the area they dominate (up to a reference point) is the
hypervolume - a single number that grows when the front moves outward or fills in, and so can serve as the
objective of a multi-objective optimiser.

## Expected hypervolume improvement
"""),
    code(r"""f2 = lambda x: mo.zdt1(x)[:2]; bounds = [(0, 1)] * 2
r = mo.ehvi_loop(f2, bounds, 2, n_init=6, n_iter=14, rng=R(2), n_cand=150)
front = mo.zdt1_front()
fig, ax = plt.subplots(1, 2, figsize=(10.5, 4)); ax[0].plot(*front.T, "k:", label="true front"); ax[0].scatter(*r["Y"][:6].T, color="0.6", label="initial"); sc = ax[0].scatter(*r["Y"][6:].T, c=range(1, 15), cmap="josey2024", label="EHVI choices"); ax[0].scatter(*r["Y"][r["pareto"]].T, facecolors="none", edgecolors=C["carmine"], s=85, label="Pareto set"); fig.colorbar(sc, ax=ax[0], pad=0.02, label="iteration"); ax[0].legend(fontsize=8); ax[0].set_xlabel("$f_1$"); ax[0].set_ylabel("$f_2$")
ax[1].plot(r["hv_history"], color=C["cobalt"]); ax[1].set_xlabel("iteration"); ax[1].set_ylabel("hypervolume"); fig.tight_layout(); plt.show()
print(f"hypervolume {r['hv_history'][0]:.3f} -> {r['hv_history'][-1]:.3f}; reference {r['ref'].round(2)}; ideal (true front) {mo.hypervolume_2d(front, r['ref']):.3f}")"""),
    md(r"""
With a GP per objective, the expected hypervolume improvement of a candidate is estimated by sampling
both GPs and measuring how much the dominated area would grow; the loop evaluates the maximiser. The
chosen points fill the front rather than crowd its middle, because EHVI rewards extending it as much as
pushing it. The Monte Carlo estimate is expensive (a hypervolume per sample per candidate), which limits
this implementation to a few hundred candidates.

## ParEGO: scalarise at random, then do ordinary BO
"""),
    code(r"""rp = mo.parego(mo.zdt1, [(0, 1)] * 3, 2, n_init=6, n_iter=30, rng=R(3))
fig, ax = plt.subplots(1, 2, figsize=(10, 4)); ax[0].plot(*front.T, "k:", label="true front"); ax[0].scatter(*rp["Y"].T, color="0.6", s=14, label="all runs"); ax[0].scatter(*rp["Y"][rp["pareto"]].T, color=C["crimson"], s=32, label="Pareto set"); ax[0].set_xlabel("$f_1$"); ax[0].set_ylabel("$f_2$"); ax[0].legend(fontsize=8); ax[0].set_title("ParEGO on ZDT1 (3 inputs): 36 evaluations"); ax[1].plot(rp["hv_history"], color=C["cobalt"]); ax[1].set_xlabel("iteration"); ax[1].set_ylabel("hypervolume"); fig.tight_layout(); plt.show()
print(f"{rp['pareto'].sum()} Pareto points; hypervolume {rp['hv_history'][-1]:.3f} of the ideal {mo.hypervolume_2d(front, rp['ref']):.3f}")"""),
    md(r"""
ParEGO draws a random weight vector each iteration, collapses the objectives to one scalar with the
augmented Tchebycheff function, and runs one step of single-objective EI. Over many iterations the random
weights sweep the front. It is cheaper than EHVI, scales to more objectives, and reaches a comparable
front here; it gives no control over which part of the front is explored next.

## The catalyst problem
"""),
    code(r"""cp = pd.read_csv(datasets.path("catalyst_pareto.csv"), comment="#")
Y0 = np.column_stack([-cp.conversion, cp.cost]); m0 = mo.pareto_mask(Y0)
print(f"25 logged runs: {m0.sum()} on the Pareto front; hypervolume {mo.hypervolume_2d(Y0, [0, 1.5]):.3f} (reference: conversion 0, cost 1.5)")
seedbox = [0]
def f_cat(x): seedbox[0] += 1; return models.catalyst(x, R(seedbox[0]))
rc = mo.parego(f_cat, models.CATALYST_BOUNDS, 2, n_init=6, n_iter=24, rng=R(4))
fig, ax = plt.subplots(figsize=(5.5, 4.5)); ax.scatter(cp.conversion, cp.cost, color="0.6", s=15, label="logged runs"); ax.scatter(-rc["Y"][rc["pareto"], 0], rc["Y"][rc["pareto"], 1], color="C3", s=30, label="ParEGO Pareto set (30 runs)"); ax.set_xlabel("conversion"); ax.set_ylabel("cost"); ax.legend(); plt.show()
print(f"hypervolume of the ParEGO set (same reference): {mo.hypervolume_2d(rc['Y'], [0, 1.5]):.3f}")"""),
    md(r"""
The logged runs show the trade-off but not the front; thirty ParEGO evaluations push it outward at both
ends - cheaper low-conversion catalysts and higher-conversion expensive ones - and fill in the knee,
which is usually where the engineering decision is made. The front, not a single point, is the
deliverable; the choice along it belongs to whoever pays for the catalyst.
"""),
]

NOTEBOOKS["13_multi_fidelity_optimisation"] = [
    md(r"""
# 13 · Multi-fidelity optimisation

A coarse simulation, a small-scale experiment or a short training run approximates the expensive
quantity at a fraction of its cost. If the cheap source is correlated with the expensive one, a model
that links them can use many cheap evaluations to decide where to spend the few expensive ones. This
notebook builds the two-fidelity autoregressive GP, fits its correlation parameter, and spends a cost
budget across both sources with a cost-aware acquisition.
"""),
    setup_cell(["from engbayesopt import gp, kernels as kn, multifidelity as mf, benchmarks as bm, bayesopt as bo"]),
    md("## Forrester's two fidelities"),
    code(r"""xx = np.linspace(0, 1, 300)
fig, ax = plt.subplots(figsize=(7, 3.4)); ax.plot(xx, [bm.forrester(x) for x in xx], color="#222222", label="high fidelity (cost 10)"); ax.plot(xx, [bm.forrester_low(x) for x in xx], color=C["crimson"], label="low fidelity (cost 1)"); ax.set_xlabel("x"); ax.set_ylabel("f(x)"); ax.legend(); plt.show()
print("f_low = 0.5 f_high + 10 (x - 0.5) - 5: correlated but biased, with a trend; the low fidelity's minimum is in the wrong place")"""),
    md(r"""
The cheap source has the right shape but a different scale and a linear bias: its own minimum is
displaced. Used alone it would mislead; used as a correlated predictor of the expensive source it carries
most of the information about where the expensive minimum lies.

## The autoregressive model
"""),
    code(r"""Xl = np.linspace(0, 1, 11)[:, None]; Xh = np.array([[0.1], [0.4], [0.7], [0.9]])
yh = np.array([bm.forrester(x) for x in Xh])
m = mf.TwoFidelityGP().fit(Xl, [bm.forrester_low(x) for x in Xl], Xh, yh, R(0))
single_m, mu_s, sd_s = bo.fit_model(Xh, yh, noise=1e-6, fit_noise=False, rng=R(1))
ph = m.predict(xx[:, None], "high")
ps_raw = single_m.predict(xx[:, None]); ps = {"mean": mu_s + sd_s * ps_raw["mean"], "std": sd_s * ps_raw["std"]}
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
for a, (nm, p) in zip(ax, (("GP on 4 high-fidelity points only", ps), ("two-fidelity GP: 11 low + 4 high", ph))):
    a.plot(xx, [bm.forrester(x) for x in xx], "k:", lw=0.9); a.plot(xx, p["mean"], color=C["cobalt"]); a.fill_between(xx, p["mean"] - 2 * p["std"], p["mean"] + 2 * p["std"], color=C["sky"], alpha=0.45); a.scatter(Xh, yh, color=C["crimson"], zorder=3); a.set_xlabel("x"); a.set_title(nm, fontsize=9.5); a.set_ylim(-10, 18)
ax[0].set_ylabel("f(x)"); fig.tight_layout(); plt.show()
truth = np.array([bm.forrester(x) for x in xx])
print(f"fitted rho = {m.rho:.3f} (true 2); RMSE of the high-fidelity prediction: single GP {np.sqrt(np.mean((ps['mean'] - truth) ** 2)):.2f}, two-fidelity {np.sqrt(np.mean((ph['mean'] - truth) ** 2)):.2f}")"""),
    md(r"""
The model is f_high(x) = ρ f_low(x) + δ(x): a GP for the cheap source, a scale ρ, and a GP for the
discrepancy. With ρ estimated by maximising the discrepancy GP's marginal likelihood (ρ = 2.00, as the
construction implies), four expensive points plus eleven cheap ones predict the expensive function far
better than four expensive points alone - the cheap source supplies the shape, the expensive points the
level and the correction.

## Cost-aware acquisition
"""),
    code(r"""cand = np.linspace(0, 1, 200)[:, None]
step = mf.cost_aware_step(m, cand, best_high=min(bm.forrester(x) for x in Xh), costs=(1.0, 10.0))
print(f"next evaluation: {step['fidelity']} fidelity at x = {step['x'][0]:.3f}; EI per unit cost: high {step['ei_high'] / 10:.4f}, low {step['ei_low'] / 1:.4f}")
print("the low fidelity is chosen when its (discounted) EI per cost exceeds the high fidelity's; the discount is the fraction of the high-fidelity variance that a low-fidelity observation would remove")"""),
    md(r"""
Choosing *where* and *at which fidelity* to evaluate: the high-fidelity EI is divided by its cost; the
low-fidelity value is the same EI scaled by how much of the high-fidelity uncertainty a cheap observation
would resolve (ρ²Var_low / Var_high), divided by its cost. Early on, cheap evaluations win; near the
optimum, where the discrepancy dominates the remaining uncertainty, the expensive ones do.

## A budgeted run
"""),
    code(r"""r = mf.optimize_two_fidelity(bm.forrester_low, bm.forrester, [(0, 1)], costs=(1.0, 10.0), budget=70, n_init=(8, 3), rng=R(2))
seq = "".join("L" if h["fidelity"] == "low" else "H" for h in r["history"])
print(f"sequence of fidelities after the initial 8 low + 3 high: {seq} (the last H is the reserved confirmation run); total cost {r['spent']:.0f} <= 70; best high-fidelity value {r['best_y']:.4f} (minimum -6.0207)")
rs = bo.optimize(bm.forrester, [(0, 1)], n_init=3, n_iter=4, rng=R(3))
print(f"single-fidelity BO with the same budget (7 high-fidelity evaluations, cost 70): best {rs['best_y']:.4f}")
rows = []
for k in range(6):
    rr = mf.optimize_two_fidelity(bm.forrester_low, bm.forrester, [(0, 1)], (1.0, 10.0), 70, (8, 3), R(10 + k)); r1 = bo.optimize(bm.forrester, [(0, 1)], n_init=3, n_iter=4, rng=R(20 + k)); rows.append((rr["best_y"] - bm.CATALOG["forrester"]["fmin"], r1["best_y"] - bm.CATALOG["forrester"]["fmin"]))
rows = np.array(rows); print(f"over 6 seeds (matched budget 70), median regret: two-fidelity {np.median(rows[:, 0]):.4f}, single-fidelity {np.median(rows[:, 1]):.4f}")"""),
    md(r"""
Under a strict budget of 70 cost units (initial 8 low + 3 high = 38, plus sequential choices and one
reserved high-fidelity confirmation), the two-fidelity loop uses cheap evaluations to map the shape and
high-fidelity ones to pin down the minimum; single-fidelity BO with the same budget affords only seven
expensive evaluations and stops further from the minimum. The gain depends on genuine correlation between
the sources: if the cheap source is pure noise and high-fidelity points are scarce, the marginal-likelihood
fit for ρ can be misled unless source correlation is checked explicitly (Exercise 1).
"""),
]

NOTEBOOKS["14_discrete_and_categorical_inputs"] = [
    md(r"""
# 14 · Discrete, categorical and log-scaled inputs

Not every input is a continuous number on a sensible scale: batch size is a power of two, catalyst is one
of five, the learning rate spans four orders of magnitude. This notebook handles each: log transforms
for scale, rounding for integers, one-hot columns with their own lengthscales for categories, and a
random-forest surrogate for cases where the GP's assumptions do not fit - on the hyperparameter log.
"""),
    setup_cell(["from engbayesopt import gp, kernels as kn, acquisition as acq, bayesopt as bo, benchmarks as bm, constraints as cn, forest, models, datasets"]),
    md("## The hyperparameter log and the scale problem"),
    code(r"""hl = pd.read_csv(datasets.path("hyperparam_log.csv"), comment="#")
print(hl.head(6).to_string(index=False)); print(f"\n{int((hl.status == 'diverged').sum())} of 40 trials diverged (loss recorded as 2.0)")
ok = hl[hl.status == "ok"]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.2)); ax[0].scatter(ok.learning_rate, ok.val_loss); ax[0].set_xlabel("learning rate (linear axis)"); ax[1].scatter(np.log10(ok.learning_rate), ok.val_loss); ax[1].set_xlabel("log10 learning rate"); ax[0].set_ylabel("validation loss"); plt.show()"""),
    md(r"""
On a linear axis the learning rates crowd near zero and the structure is invisible; on a log axis a
clear bowl appears. A GP with one lengthscale cannot model a function whose features are a thousand
times narrower at one end of the range than the other - the input must be transformed first.

## Transforms and integer rounding
"""),
    code(r"""lt = cn.LogTransform(1e-4, 1e-1)
def decode(u):                                      # unit cube -> (learning rate, batch size, dropout)
    return [float(lt.from_unit(u[0])), int(2 ** round(4 + 5 * u[1])), float(0.9 * u[2])]
seedbox = [0]
def f_hyper(u): seedbox[0] += 1; return models.hyperparameter_loss(decode(u), R(seedbox[0]))
r = bo.optimize(f_hyper, [(0, 1)] * 3, n_init=8, n_iter=24, rng=R(0), noisy=True)
rec = bo.recommend(r); print(f"recommended: learning rate {decode(rec['x'])[0]:.4f}, batch size {decode(rec['x'])[1]}, dropout {decode(rec['x'])[2]:.2f}; predicted loss {rec['mean']:.3f}; diverged trials during the search: {int(np.sum(r['y'] >= 2.0))}")
print("true optimum: learning rate 10^-2.5 = 0.0032, batch size about 2^5.4 (32 or 64), dropout 0.3; loss 0.2")"""),
    md(r"""
Working in the unit cube with a decoder - log scale for the learning rate, rounding to a power of two for
the batch size - the loop treats the problem as continuous and the decoder maps each proposal to a valid
configuration. The diverged trials, recorded as a large loss, are learned by the GP as a plateau to avoid;
a smaller "failure" value than 2.0 would distort the surface less (an exercise).

## Categorical inputs: one-hot columns
"""),
    code(r"""cats = ["Pd", "Pt", "Ni", "Cu", "Ru"]; cat_eff = {"Pd": 0.0, "Pt": -0.3, "Ni": 1.2, "Cu": 0.8, "Ru": 0.4}
def f_cat(u):                                       # continuous temperature in u[0], catalyst = argmax of the one-hot block u[1:6]
    c = cats[int(np.argmax(u[1:6]))]; T = u[0]
    return (T - 0.6) ** 2 * 3 + cat_eff[c] + 0.5 * (T - 0.3) ** 2 * (c == "Ni")
g = R(1); U = g.random((15, 6)); y = np.array([f_cat(u) for u in U])
r = bo.optimize(f_cat, [(0, 1)] * 6, X0=U, y0=y, n_iter=25, rng=g, kernel=kn.Matern(np.full(6, 0.5), 1.0, 2.5))
print(f"best: catalyst {cats[int(np.argmax(r['best_x'][1:6]))]}, T = {r['best_x'][0]:.2f}, value {r['best_y']:.3f} (optimum: Pt at T = 0.6, value -0.3)")
vals_c, cnts_c = np.unique([cats[int(np.argmax(u[1:6]))] for u in r["X"][15:]], return_counts=True)
print("catalysts tried in the 25 sequential evaluations:", {str(k): int(v) for k, v in zip(vals_c, cnts_c)})"""),
    md(r"""
A categorical input with five levels becomes five continuous coordinates in the unit cube, and the
decoder takes the largest; the GP with ARD learns a lengthscale per level, which lets it treat
"Pt-like" and "Ni-like" regions differently. The encoding is crude - the GP sees a 6-dimensional space with
spurious structure - but it works for a handful of levels, and the loop concentrates its evaluations on
the best catalyst quickly.

## When the GP is the wrong surrogate: a random forest
"""),
    code(r"""def f_cond(u):                                      # conditional: the second input matters only when the first is above 0.5
    return (u[0] - 0.7) ** 2 + (0.5 * (u[1] - 0.2) ** 2 if u[0] > 0.5 else 0.3) + 0.1 * abs(u[2] - 0.4)
rows = []
for nm, fn in (("GP-BO", lambda k: bo.optimize(f_cond, [(0, 1)] * 3, 10, 30, R(k))["best_y"]), ("forest-BO", lambda k: forest.forest_bo(f_cond, [(0, 1)] * 3, 10, 30, R(k), n_trees=40)["best_y"])):
    vals = [fn(k) for k in range(4)]; rows.append((nm, np.median(vals), np.min(vals)))
table(rows, ["surrogate", "median best after 40 evaluations (optimum 0)", "best of 4"], "%.4f")"""),
    md(r"""
A conditional objective - one input only matters when another is above a threshold - has a
discontinuity that a stationary kernel smooths over. A random forest, whose trees split on thresholds,
represents it naturally, and its between-tree spread stands in for the posterior variance. Even so the
GP wins here: the discontinuity is one feature among smooth ones, and the GP's calibrated uncertainty
guides the search better than the forest's crude spread. The forest earns its place (as in SMAC) when
the space is dominated by discrete and conditional structure - many categorical inputs, parameters that
exist only for some choices - where a kernel on a one-hot cube becomes meaningless; Exercise 3 builds
your own bagged regression forest on this conditional function.
"""),
]

NOTEBOOKS["15_when_bayesian_optimisation_fails"] = [
    md(r"""
# 15 · When Bayesian optimisation fails

The loop is only as good as its model, and the model has assumptions: a smooth, stationary function on
well-scaled inputs with Gaussian noise. This notebook breaks each one on purpose - a discontinuity, a
scale mismatch, an optimum on the boundary, heavy-tailed noise, a bad kernel - and shows the symptom and
the remedy, so that a failing run in practice can be recognised rather than blamed on the algorithm.
"""),
    setup_cell(["from engbayesopt import gp, kernels as kn, acquisition as acq, bayesopt as bo, benchmarks as bm, baselines, diagnostics as dg"]),
    md("## 1. The wrong kernel for a rough function"),
    code(r"""def rough(x):
    x = np.asarray(x, float).ravel()[0]; return abs(x - 0.6) * 4 + 0.5 * np.sin(25 * x) - 1
xx = np.linspace(0, 1, 50000); fmin = min(rough(x) for x in xx)
rows = []
for nm, k in (("RBF, lengthscale fitted", kn.RBF(0.3)), ("Matern 5/2", kn.Matern(0.3, 1.0, 2.5)), ("Matern 1/2", kn.Matern(0.3, 1.0, 0.5))):
    reg = [max(0.0, bo.optimize(rough, [(0, 1)], 4, 20, R(s), kernel=k.copy())["best_y"] - fmin) for s in range(4)]
    rows.append((nm, np.median(reg), np.max(reg)))
table(rows, ["kernel", "median regret (24 evals)", "worst"], "%.3f")
X12 = np.linspace(0, 1, 12)[:, None]; y12 = np.array([rough(x) for x in X12])
m_rbf, mu_r, sd_r = bo.fit_model(X12, y12, kernel=kn.RBF(0.3), rng=R(0))
m_mat, mu_m, sd_m = bo.fit_model(X12, y12, kernel=kn.Matern(0.3, 1.0, 0.5), rng=R(0))
xp = np.linspace(0, 1, 400)[:, None]
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.4), sharey=True)
for a, (nm, mdl, mu_, sd_) in zip(ax, (("RBF (explains roughness as noise)", m_rbf, mu_r, sd_r), ("Matérn 1/2 (tracks the rough curve)", m_mat, mu_m, sd_m))):
    pr = mdl.predict(xp); mn, st = mu_ + sd_ * pr["mean"], sd_ * pr["std"]
    a.plot(xp, [rough(x) for x in xp], "k:", lw=0.9, label="true rough f"); a.plot(xp, mn, color=C["cobalt"], label="GP mean")
    a.fill_between(xp[:, 0], mn - 2 * st, mn + 2 * st, color=C["sky"], alpha=0.4); a.scatter(X12, y12, color=C["crimson"], s=24, zorder=3)
    a.set_xlabel("x"); a.set_title(f"{nm}\nl={mdl.hyperparameters()['lengthscale']:.2f}, noise={mdl.hyperparameters()['noise']:.3f}", fontsize=9)
ax[0].set_ylabel("f(x)"); ax[0].legend(fontsize=8); fig.tight_layout(); plt.show()
print("RBF fitted to 12 points of the rough function: lengthscale", round(m_rbf.hyperparameters()["lengthscale"], 3), "noise", round(m_rbf.hyperparameters()["noise"], 3), "- the kernel explains the roughness as noise")"""),
    md(r"""
A function with a kink and fast oscillation is not smooth. The RBF kernel's response is to call the
roughness noise: fitted to twelve points of a deterministic function it inflates the noise variance,
which widens the band everywhere and blunts EI. In one dimension the loop finds the minimum anyway -
twenty-four evaluations nearly cover the interval - so the symptom is in the fitted noise, not just the
regret. In higher dimensions the mismatch costs evaluations; the remedy is a kernel whose smoothness
matches the function.

## 2. Badly scaled inputs
"""),
    code(r"""def scaled(x):                                 # the function lives on x1 in [0, 1] and x2 in [0, 1000]
    return bm.branin([-5 + 15 * x[0], 15 * x[1] / 1000])
rows = []
for nm, bounds in (("inputs normalised to the unit cube (the library's default)", [(0, 1), (0, 1000)]),):
    reg = [bo.optimize(scaled, bounds, 5, 25, R(s))["best_y"] - bm.CATALOG["branin"]["fmin"] for s in range(4)]; rows.append((nm, np.median(reg)))
# the same without normalisation: a GP on raw inputs with one isotropic lengthscale
def run_raw(seed):
    rng = R(seed); X = np.column_stack([rng.random(5), 1000 * rng.random(5)]); y = np.array([scaled(x) for x in X])
    for _ in range(25):
        m = gp.GP(kn.Matern(1.0, 1.0, 2.5), noise=1e-4, fit_noise=True).fit(X, y, rng=rng, bounds=[(-6, 10), (-6, 6), (np.log(1e-10), 2)])
        cand = np.column_stack([rng.random(2000), 1000 * rng.random(2000)]); p = m.predict(cand); u = cand[int(np.argmax(acq.expected_improvement(p["mean"], p["std"], y.min())))]
        X = np.vstack([X, u]); y = np.r_[y, scaled(u)]
    return y.min() - bm.CATALOG["branin"]["fmin"]
rows.append(("raw inputs, isotropic kernel", np.median([run_raw(s) for s in range(4)])))
table(rows, ["treatment of input scale", "median regret"], "%.3f")"""),
    md(r"""
With one input spanning 1 and the other 1000, an isotropic kernel on the raw values sees distance along
x₂ only; x₁ is invisible and the loop is a one-dimensional search of the wrong variable. Normalising
every input to the unit cube - which the library does by default - or using ARD removes the problem. Scale
mismatch is the most common cause of "BO does not work here".

## 3. The optimum on the boundary
"""),
    code(r"""edge = lambda x: float(-(x[0] ** 1.5) + 0.3 * (x[1] - 0.5) ** 2)       # minimum at x1 = 1 (the boundary)
rows = []
for nm, kw in (("EI", dict(kind="ei")), ("LCB beta 2", dict(kind="lcb", beta=2.0))):
    res = [bo.optimize(edge, [(0, 1)] * 2, 5, 15, R(s), **kw) for s in range(4)]
    rows.append((nm, np.median([r["best_y"] + 1 for r in res]), np.median([r["best_x"][0] for r in res])))
table(rows, ["acquisition", "median regret", "median x1 of the best point (optimum 1.0)"], "%.3f")
print("a stationary GP expects the function to turn back towards its mean beyond the data; near a boundary it under-predicts how low the function goes, but the acquisition optimiser is bounded and still reaches the edge")"""),
    md(r"""
A stationary kernel pulls predictions towards the prior mean away from the data, so near a boundary where
the function keeps improving the GP is pessimistic. In practice the loop still finds boundary optima
because the acquisition is maximised inside the box and the edge keeps being the best place; the
symptom to watch is the recommended point sitting on a bound, which says the range should be extended.

## 4. Heavy-tailed noise and outliers
"""),
    code(r"""b = bm.CATALOG["branin"]
def heavy(x, g=R(0)): return b["f"](x) + (8.0 * g.standard_t(2) if g.random() < 0.15 else 1.0 * g.normal())
rows = []
for nm, noisy in (("noisy EI, recommend by posterior mean", True),):
    res = [bo.optimize(heavy, b["bounds"], 6, 30, R(100 + s), noisy=noisy) for s in range(4)]
    rows.append((nm, np.median([b["f"](bo.recommend(r)["x"]) - b["fmin"] for r in res]), np.median([b["f"](r["best_x"]) - b["fmin"] for r in res]), np.median([r["model"].hyperparameters()["noise"] * r["y_sd"] ** 2 for r in res])))
table(rows, ["treatment", "true regret of the recommendation", "true regret of the best observation", "fitted noise variance"], "%.3f")
# Visualise how a single wild outlier distorts a 1-D GP fit vs the smoothed posterior mean
xo = np.linspace(0.05, 0.95, 12)[:, None]; yo = np.array([bm.forrester(x) for x in xo]); yo_out = yo.copy(); yo_out[3] -= 12.0
mo, mu_o, sd_o = bo.fit_model(xo, yo_out, rng=R(1)); po = mo.predict(xp)
fig, ax = plt.subplots(figsize=(6.8, 3.3))
ax.plot(xp, [bm.forrester(x) for x in xp], "k:", lw=1.0, label="true Forrester")
ax.plot(xp, mu_o + sd_o * po["mean"], color=C["cobalt"], lw=1.9, label="GP posterior mean")
ax.fill_between(xp[:, 0], mu_o + sd_o * (po["mean"] - 2 * po["std"]), mu_o + sd_o * (po["mean"] + 2 * po["std"]), color=C["sky"], alpha=0.4)
ax.scatter(xo, yo_out, color="#333333", s=24, zorder=3, label="observations")
ax.scatter([xo[3, 0]], [yo_out[3]], color=C["crimson"], s=85, marker="v", zorder=4, label="single wild outlier (false best)")
ax.set_xlabel("x"); ax.set_ylabel("f(x)"); ax.set_title("A single wild outlier creates a false best observation and inflates GP noise"); ax.legend(fontsize=8); plt.show()
print("the best observation is often an outlier; the posterior-mean recommendation is more robust, and an outlier filter (Exercise 2) or Student-t likelihood handles heavy tails directly")"""),
    md(r"""
An occasional wild observation becomes the "best" value and, under naive EI, the incumbent that nothing
can beat; the loop stalls on a mirage. Recommending by posterior mean ignores the outlier, and the fitted
noise variance, inflated by the tails, is the warning. Replicating the final recommendation before
reporting it is cheap insurance.

## 5. Too much confidence too early
"""),
    code(r"""rows = []
for n_init in (2, 5, 10):
    reg = [bo.optimize(b["f"], b["bounds"], n_init, 30 - n_init, R(200 + s))["best_y"] - b["fmin"] for s in range(4)]; rows.append((n_init, np.median(reg), np.max(reg)))
table(rows, ["initial design size (30 evaluations total)", "median regret", "worst of 4"], "%.4f")"""),
    md(r"""
Starting the loop with two points fits a GP with no information about the lengthscale, and the first
acquisitions are driven by whatever that fit happened to find. On Branin with thirty evaluations it does
not hurt: the early sequential points act as the design. It hurts when the problem is noisy, multimodal
or in more dimensions, where a confident early misfit sends many evaluations the wrong way. Five to ten
initial points (a few per dimension) cost little and make the early model honest. A checklist for a
failing run: are the inputs normalised? is the fitted noise plausible? are the lengthscales at their
bounds? is the recommendation on a boundary? was the initial design too small?
"""),
]

NOTEBOOKS["16_bayesian_optimisation_versus_designed_experiments"] = [
    md(r"""
# 16 · Bayesian optimisation versus designed experiments

Response-surface methodology (the companion `engdoe` course) and Bayesian optimisation answer the same
question - where to run the next experiments to find the best operating point - with different
machinery: a sequence of designed batches and a quadratic model against a sequential GP. This notebook
runs both on the same noisy reactor with the same budget, uses a designed experiment as BO's initial
design, and draws the line between the two.
"""),
    setup_cell(["from engbayesopt import gp, kernels as kn, bayesopt as bo, benchmarks as bm, models, diagnostics as dg"]),
    md("## The reactor and the two strategies"),
    code(r"""bounds = models.REACTOR_BOUNDS; opt = models.reactor_optimum(13); print(f"true optimum (noise-free, grid): yield {opt['y']:.1f} at {opt['x'].round(1)}")
seedbox = [0]
def f_noisy(x): seedbox[0] += 1; return -models.reactor(x, R(seedbox[0]))
def rsm_strategy(seed, budget=40):
    '''screen with a 2^(4-1) + 2 centre runs, climb along the gradient, drop the weakest factor, then a CCD in the three active factors.'''
    rng = R(seed); lo, hi = np.array([b_[0] for b_ in bounds]), np.array([b_[1] for b_ in bounds]); c, h = (lo + hi) / 2, (hi - lo) / 4; used = 0
    base = np.array([[a, b_, c_] for a in (-1, 1) for b_ in (-1, 1) for c_ in (-1, 1)], float); X1 = np.vstack([np.column_stack([base, base[:, 0] * base[:, 1] * base[:, 2]]), np.zeros((2, 4))])
    y1 = np.array([models.reactor(c + h * x, rng) for x in X1]); used += len(y1)
    coef = np.linalg.lstsq(np.column_stack([np.ones(8), X1[:8]]), y1[:8], rcond=None)[0][1:]
    inert = int(np.argmin(np.abs(coef))); active = [j for j in range(4) if j != inert]
    best, bestc = y1.max(), np.zeros(4); step = coef / np.abs(coef).max()
    for i in range(1, 6):
        xc = i * step; xn = c + h * xc
        if np.any(xn < lo) or np.any(xn > hi): break
        yv = models.reactor(xn, rng); used += 1
        if yv > best: best, bestc = yv, xc
        elif i >= 2: break
    c2 = np.clip(c + h * bestc, lo + 0.8 * h * 1.68, hi - 0.8 * h * 1.68); h2 = 0.8 * h
    ccd = np.vstack([base, 1.68 * np.eye(3), -1.68 * np.eye(3), np.zeros((max(2, budget - used - 14), 3))])[: budget - used]
    y2 = []
    for x3 in ccd:
        xfull = c2.copy(); xfull[active] = c2[active] + h2[active] * x3
        y2.append(models.reactor(xfull, rng))
    y2 = np.array(y2); used += len(y2)
    M = np.column_stack([np.ones(len(ccd)), ccd, ccd[:, [0]] * ccd[:, [1]], ccd[:, [0]] * ccd[:, [2]], ccd[:, [1]] * ccd[:, [2]], ccd**2]); bq = np.linalg.lstsq(M, y2, rcond=None)[0]
    grid = np.array([[a, b_, c_] for a in np.linspace(-1.68, 1.68, 15) for b_ in np.linspace(-1.68, 1.68, 15) for c_ in np.linspace(-1.68, 1.68, 15)])
    Mg = np.column_stack([np.ones(len(grid)), grid, grid[:, [0]] * grid[:, [1]], grid[:, [0]] * grid[:, [2]], grid[:, [1]] * grid[:, [2]], grid**2]); gbest = grid[int(np.argmax(Mg @ bq))]
    xrec = c2.copy(); xrec[active] = c2[active] + h2[active] * gbest; return {"runs": used, "x": xrec, "true": models.reactor(xrec)}
def bo_strategy(seed, budget=40):
    r = bo.optimize(f_noisy, bounds, n_init=10, n_iter=budget - 10, rng=R(seed), noisy=True); rec = bo.recommend(r); return {"runs": len(r["y"]), "x": rec["x"], "true": models.reactor(rec["x"])}
rows, seed_vals = [], {}
for nm, fn in (("RSM (screen, climb, CCD)", rsm_strategy), ("BO (noisy EI, 10 LHS + 30)", bo_strategy)):
    res = [fn(s) for s in range(4)]; vals = [r["true"] for r in res]; seed_vals[nm] = vals
    rows.append((nm, np.median(vals), np.min(vals), np.max(vals)))
table(rows, ["strategy (40 noisy runs)", "median true yield at the recommendation", "worst seed", "best seed"], "%.2f")
fig, ax = plt.subplots(figsize=(6.4, 3.2))
for idx, (nm, vals) in enumerate(seed_vals.items()):
    col = C["cobalt"] if idx == 0 else C["crimson"]
    ax.scatter(np.full(len(vals), idx) + np.linspace(-0.08, 0.08, len(vals)), vals, color=col, s=55, zorder=3)
    ax.hlines(np.median(vals), idx - 0.22, idx + 0.22, color=col, lw=2.4)
ax.axhline(opt["y"], ls="--", color="#333333", lw=1.0, label=f"true optimum ({opt['y']:.1f})")
ax.set_xticks([0, 1]); ax.set_xticklabels(list(seed_vals)); ax.set_ylabel("true yield at recommendation (%)"); ax.set_title("40 noisy reactor runs: RSM vs Bayesian optimisation (4 seeds)"); ax.legend(); plt.show()"""),
    md(r"""
Both strategies get close to the optimum in forty runs. BO's median is a little higher and its worst seed
better: it spends every run on the current best estimate of where to look, while RSM commits to three
batches whose shapes were fixed in advance. RSM's advantage is not in the table: it produces a quadratic
model whose coefficients an engineer can read, an ANOVA with a lack-of-fit test, and three batches that
can be run in parallel on a schedule.

## A designed experiment as BO's initial design
"""),
    code(r"""from engbayesopt.bayesopt import initial_design
def bo_from_design(seed, init):
    rng = R(seed); U = init(rng); X0 = bm.from_unit(U, bounds); y0 = np.array([f_noisy(x) for x in X0])
    r = bo.optimize(f_noisy, bounds, X0=X0, y0=y0, n_iter=40 - len(U), rng=rng, noisy=True); return models.reactor(bo.recommend(r)["x"])
def frac_unit(rng):
    base = np.array([[a, b_, c_] for a in (-1, 1) for b_ in (-1, 1) for c_ in (-1, 1)], float)
    ff = np.column_stack([base, base[:, 0] * base[:, 1] * base[:, 2]])             # genuine Resolution IV 2^(4-1) fractional factorial
    return 0.5 + 0.25 * np.vstack([ff, np.zeros((2, 4))])                          # + 2 centre runs in the middle half
rows = [(nm, np.median([bo_from_design(s, init) for s in range(3)])) for nm, init in (("Latin hypercube (10)", lambda rng: initial_design(10, 4, rng)), ("2^(4-1) + centre (10)", frac_unit), ("random (10)", lambda rng: rng.random((10, 4))))]
table(rows, ["initial design for BO", "median true yield after 40 runs"], "%.2f")"""),
    md(r"""
The initial design matters little once the sequential phase has thirty runs to correct it: all three
starts end within a yield point of each other, inside the seed-to-seed spread. The reasons to prefer a
designed start are elsewhere - a fractional factorial's runs can be analysed on their own (which
factors matter, which could be dropped), its structure is defensible, and the first GP fit is more
honest. Using `engdoe`'s designs as BO's starting point is the natural hand-off, and the GP takes over
from there.

## Where the line falls
"""),
    code(r"""print('''Use designed experiments (RSM) when:
  - runs are cheap enough to do in batches, or must be scheduled in parallel
  - an interpretable model (effects, interactions, ANOVA) is a deliverable
  - the response is close to quadratic over the region of interest
  - the experiment must be defended to a regulator or a reviewer

Use Bayesian optimisation when:
  - each run is expensive and sequential decisions are possible
  - the response has structure a quadratic cannot capture (many local optima, plateaus)
  - there are constraints learned by trying, several objectives, or several fidelities
  - the goal is the best point, not the model of the region

Use both: a factorial screen to find the active factors and a sensible region, then BO within it.''')"""),
    md(r"""
The two traditions share a logic - model, then choose the next experiment by what the model does not
know - and differ in how much they trust the model's form. The quadratic is a strong assumption that buys
interpretability; the GP is a weak one that buys flexibility. An engineer who knows both can choose.
"""),
]

NOTEBOOKS["17_diagnostics_and_reporting"] = [
    md(r"""
# 17 · Diagnostics and reporting

A BO run produces a recommendation, a model and a history, and all three should be examined before the
recommendation is trusted. This notebook assembles the diagnostics used throughout the course - calibration
of the GP's uncertainty, the drift of fitted hyperparameters, the sensitivity of the next point to them,
regret and acquisition curves, and leave-one-out checks - into a report that accompanies every result.
"""),
    setup_cell(["from engbayesopt import gp, kernels as kn, acquisition as acq, bayesopt as bo, benchmarks as bm, diagnostics as dg, models"]),
    md("## Is the GP's uncertainty honest? Calibration"),
    code(r"""g = R(0); b = bm.CATALOG["hartmann3"]; U = g.random((60, 3)); y = np.array([b["f"](bm.from_unit(u, b["bounds"])) for u in U]) + 0.05 * g.normal(size=60)
m, mu, sd = bo.fit_model(U, y, rng=g)
Ut = g.random((500, 3)); yt = np.array([b["f"](bm.from_unit(u, b["bounds"])) for u in Ut]) + 0.05 * g.normal(size=500)
p = m.predict(Ut, include_noise=True); cal = dg.calibration(mu + sd * p["mean"], sd * p["std"], yt)
table([(lv, c) for lv, c in cal["coverage"].items()], ["nominal interval", "empirical coverage"], "%.3f"); print(f"standardised residual SD {cal['z_sd']:.2f} (1 if calibrated); PIT mean {cal['pit_mean']:.2f} (0.5 if unbiased)")
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4)); ax[0].scatter(mu + sd * p["mean"], yt, s=8); ax[0].plot([yt.min(), yt.max()], [yt.min(), yt.max()], "k:"); ax[0].set_xlabel("predicted"); ax[0].set_ylabel("observed")
z = (yt - mu - sd * p["mean"]) / (sd * p["std"]); ax[1].hist(z, 30, density=True); zz = np.linspace(-4, 4, 100); ax[1].plot(zz, np.exp(-zz**2 / 2) / np.sqrt(2 * np.pi), "k"); ax[1].set_title("standardised residuals vs N(0, 1)"); plt.show()"""),
    md(r"""
Calibration asks whether the GP's 90 % intervals contain 90 % of new observations. Under-coverage
(intervals too narrow) means the model is overconfident and the acquisition will under-explore;
over-coverage means it is timid. The standardised residuals should look standard normal; a heavy-tailed
histogram points to outliers or a kernel that is too smooth.

## Hyperparameter drift over a run
"""),
    code(r"""models_, names = [], []
r = bo.optimize(b["f"], b["bounds"], n_init=6, n_iter=30, rng=R(1), callback=lambda it, X, yv, mdl: (models_.append(mdl), names.append(6 + it)) if it % 5 == 0 else None)
rows = dg.lengthscale_table(models_, names); table(rows, ["evaluations", "l1", "l2", "l3", "variance", "noise"], "%.3f")"""),
    md(r"""
The fitted lengthscales move as data accumulate: early values are guesses from a handful of points, and
a lengthscale that jumps between iterations means the model's picture of the function changed. Values
pinned at a bound (very long: the input is inert or the data are too few; very short: noise is being
fitted as signal) are a warning. Stable lengthscales in the last third of a run are the sign of a model
that has settled.

## How fragile is the next point?
"""),
    code(r"""U_, y_ = r["U"][:12], (r["y"][:12] - r["y_mean"]) / r["y_sd"]; m12 = bo.fit_model(U_, y_, rng=R(2))[0]
cand = R(3).random((2000, 3))
sens = dg.hyperparameter_sensitivity(m12, cand, lambda mm, UU: acq.expected_improvement(mm.predict(UU)["mean"], mm.predict(UU)["std"], float(y_.min())))
table([(s, cand[i].round(2).tolist(), v) for s, i, v in zip(sens["scale"], sens["argmax"], sens["max_value"])], ["log lengthscale shift", "EI argmax (unit cube)", "max EI"], "%.4f")
print(f"{sens['n_distinct_argmax']} distinct next points across the 5 shifts: the proposal {'is' if sens['n_distinct_argmax'] <= 2 else 'is not'} robust to the lengthscale estimate at this stage")"""),
    md(r"""
Multiplying the fitted lengthscales by factors between e⁻¹ and e and recomputing the acquisition's argmax
shows whether the next evaluation depends on a quantity that twelve points barely determine. When it
does, averaging the acquisition over several hyperparameter values (a cheap approximation to a fully
Bayesian treatment) or taking a few more space-filling points is wiser than trusting a single fit.

## The run's two curves and the leave-one-out check
"""),
    code(r"""fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
ax[0].semilogy(bo.simple_regret(r["y"], b["fmin"])); ax[0].set_xlabel("evaluation"); ax[0].set_ylabel("simple regret"); ax[1].semilogy(r["history"]["acq_value"]); ax[1].set_xlabel("iteration"); ax[1].set_ylabel("max EI"); plt.show()
loo = r["model"].loo(); print(f"leave-one-out RMSE of the final model (standardised units): {loo['rmse']:.3f}; log predictive density {loo['log_pred_density']:.1f}")
print(f"converged by the acquisition criterion (max EI < 1e-3) at iteration: {dg.convergence_from_acquisition(r['history']['acq_value'], 1e-3)}")"""),
    md(r"""
The regret curve needs the truth; the acquisition curve does not, and its decay is the practical
convergence signal. Leave-one-out predictions of the final model, available in closed form, test whether
it predicts held-out points - a model that interpolates its data but fails leave-one-out is overfitted
and its recommendation should be replicated before being believed.

## A report template
"""),
    code(r"""rec = bo.recommend(r); h = r["model"].hyperparameters()
u_rec = bm.to_unit(rec["x"], r["bounds"])
print(f'''# Optimisation report: Hartmann-3 benchmark
Evaluations: {len(r['y'])} (6 initial, 30 sequential, EI). Recommendation: {rec['x'].round(3)} with predicted value {rec['mean']:.3f} +- {rec['std']:.3f}; best observed {r['best_y']:.3f}.
Model: Matern 5/2 with ARD; lengthscales {[round(h[f'lengthscale_{j}'], 2) for j in range(3)]}, noise {h['noise'] * r['y_sd']**2:.2e}; LOO RMSE {loo['rmse']:.3f} (standardised).
Convergence: max EI fell below 1e-3 at iteration {dg.convergence_from_acquisition(r['history']['acq_value'], 1e-3)}; last five acquisition values {np.round(r['history']['acq_value'][-5:], 5).tolist()}.
Caveats: lengthscale drift over the last ten iterations {np.round([abs(np.log(rows[-1][j + 1] / rows[-3][j + 1])) for j in range(3)], 2).tolist()} (log ratio); recommendation interior in unit cube: {bool(np.all((u_rec > 0.02) & (u_rec < 0.98)))}.''')"""),
    md(r"""
A recommendation with its predicted value and uncertainty, the model and its hyperparameters, the
convergence evidence, and the caveats: that is the report. The number alone - "the optimum is at
(0.11, 0.56, 0.85)" - is the least important line in it.
"""),
]

NOTEBOOKS["18_comparing_optimisers_fairly"] = [
    md(r"""
# 18 · Comparing optimisers fairly

"BO beat random search" means nothing without the budget, the number of seeds, the spread, and the
baseline's own tuning. This notebook sets up a benchmark study the way one should be reported: several
functions, matched budgets, many seeds, median and interquartile regret, and a check of whether the
differences survive the noise of the seeds - with the baselines given a fair chance.
"""),
    setup_cell(["from engbayesopt import bayesopt as bo, benchmarks as bm, baselines, diagnostics as dg, forest"]),
    md("## The protocol"),
    code(r"""print('''1. Functions: a set with known minima, of different dimension and character (smooth, multimodal, needle).
2. Budget: the same number of evaluations for every method, including the initial design.
3. Seeds: at least 10 per method and function; the initial designs differ by seed.
4. Metric: simple regret (best so far minus the true minimum) at every evaluation count.
5. Summary: median and interquartile range across seeds, plotted against evaluations; final-regret table.
6. Fairness: baselines with reasonable settings (CMA-ES with a sensible sigma, Nelder-Mead restarted), not defaults chosen to lose.''')"""),
    md(r"""
The protocol is cheap to state and often ignored; the point of writing it down before running the
benchmark is that the numbers cannot then be chosen after the fact.

## Running it (a small version)
"""),
    code(r"""funcs = ["branin", "hartmann3", "six_hump_camel"]; n_seeds = 5; budget = 40
methods = {"BO-EI": lambda bb, s: bo.optimize(bb["f"], bb["bounds"], n_init=2 * len(bb["bounds"]) + 1, n_iter=budget - 2 * len(bb["bounds"]) - 1, rng=R(s))["y"],
           "BO-LCB": lambda bb, s: bo.optimize(bb["f"], bb["bounds"], n_init=2 * len(bb["bounds"]) + 1, n_iter=budget - 2 * len(bb["bounds"]) - 1, rng=R(s), kind="lcb", beta=2.0)["y"],
           "random": lambda bb, s: baselines.random_search(bb["f"], bb["bounds"], budget, R(s))["y"],
           "CMA-ES": lambda bb, s: baselines.cma_es(bb["f"], bb["bounds"], budget, R(s), sigma0=0.3)["y"],
           "Nelder-Mead": lambda bb, s: baselines.nelder_mead(bb["f"], bb["bounds"], rng=R(s), max_evals=budget, n_restarts=3)["y"]}
results = {fn: {mn: [np.minimum.accumulate(np.asarray(fm(bm.CATALOG[fn], s), float))[:budget] for s in range(n_seeds)] for mn, fm in methods.items()} for fn in funcs}
fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
ev_axis = np.arange(1, budget + 1)
for ax, fn in zip(axes, funcs):
    for mn, ys in results[fn].items():
        Y = np.array([np.pad(y, (0, budget - len(y)), mode="edge") for y in ys]) - bm.CATALOG[fn]["fmin"]; med = np.median(Y, 0); ax.semilogy(ev_axis, med + 1e-8, label=mn); ax.fill_between(ev_axis, np.quantile(Y, 0.25, 0) + 1e-8, np.quantile(Y, 0.75, 0) + 1e-8, alpha=0.12)
    ax.set_title(fn); ax.set_xlabel("evaluations")
axes[0].set_ylabel("simple regret (median, IQR)"); axes[-1].legend(fontsize=7.5); fig.tight_layout(); plt.show()"""),
    md(r"""
On the smooth two- and three-dimensional functions BO-EI's median regret is one to three orders of
magnitude below random search's and CMA-ES's at forty evaluations, with the interquartile band well
separated. Restarted Nelder-Mead (`n_restarts=3`) avoids the worst local-basin traps and beats random
search and CMA-ES on Branin, yet still trails BO-EI by two to three orders of magnitude because local
simplex steps waste evaluations without a global surrogate. CMA-ES, built for hundreds of evaluations, has
barely begun; random search's regret falls as the budget's power, slowly. The bands matter: where they
overlap, the ranking is not established.

## Final-regret table and the seed-to-seed spread
"""),
    code(r"""rows = []
for fn in funcs:
    for mn, ys in results[fn].items():
        fin = np.array([y[-1] for y in ys]) - bm.CATALOG[fn]["fmin"]; rows.append((fn, mn, np.median(fin), np.quantile(fin, 0.25), np.quantile(fin, 0.75), np.max(fin)))
table(rows, ["function", "method", "median final regret", "q25", "q75", "worst"], "%.4f")"""),
    md(r"""
A table of medians with quartiles and the worst seed says more than a mean: a method whose worst seed is
poor is a risk in a one-shot campaign even if its median is good. BO-EI has both the lowest medians and
the lowest worst cases across all three functions; BO-LCB matches BO-EI in the median on Branin and
Hartmann-3, but its extra exploration costs it on one bad seed there and on the camel function.

## Does the difference survive the seeds? A rank test
"""),
    code(r"""from scipy import stats
for fn in funcs:
    a = np.array([y[-1] for y in results[fn]["BO-EI"]]); b_ = np.array([y[-1] for y in results[fn]["CMA-ES"]])
    print(f"{fn:<16}: BO-EI vs CMA-ES final regret, Mann-Whitney p = {stats.mannwhitneyu(a, b_, alternative='less').pvalue:.4f} ({n_seeds} seeds each)")"""),
    md(r"""
With five seeds a one-sided Mann-Whitney U test (`alternative="less"`) can only detect large differences; the ones here are large. For a published
comparison, twenty or more seeds, at least five functions, and the full regret curves are the standard;
anything less is an anecdote. The same protocol applies when the "method" is a choice of kernel,
acquisition, or initial design, and it is how the recommendations in this course were checked.
"""),
]

NOTEBOOKS["19_project_optimising_the_reactor_with_40_runs"] = [
    md(r"""
# 19 · Project: optimising the reactor with 40 runs

The task from notebook 05, now in full. A batch reactor with four factors, a noisy yield (SD about 1.5),
twelve logged runs, and a budget of forty more. Deliver a recommended operating point with its predicted
yield and uncertainty, compare three strategies on the same budget, and report what the data support.
The reactor is a simulator (`models.reactor`), used as a black box until the final section grades the
answer against the truth.
"""),
    setup_cell(["from engbayesopt import gp, kernels as kn, acquisition as acq, bayesopt as bo, benchmarks as bm, baselines, diagnostics as dg, models, datasets"]),
    md("## 1. The data and the plan"),
    code(r"""rc = pd.read_csv(datasets.path("reactor_initial.csv"), comment="#"); bounds = models.REACTOR_BOUNDS; names = ["temperature", "time", "catalyst", "stirring"]
X0 = rc[names].to_numpy(); y0 = rc["yield"].to_numpy()
print(rc.describe().loc[["min", "max", "mean"]].round(1).to_string()); print(f"\nbest logged yield {y0.max():.1f} at run {int(rc.run[y0.argmax()])}")
BUDGET = 40
counter = [0]
def run_reactor(x):                       # one experiment: costs one unit of budget; noisy
    counter[0] += 1; return models.reactor(x, R(1000 + counter[0]))
print('''plan: three strategies, each given the 12 logged runs and 40 new ones, each ending in a recommendation by posterior mean:
  A. BO with noisy EI, one run at a time
  B. BO in batches of 4 (10 rounds), as a lab with four reactors would do it
  C. a space-filling design of 40 (no sequential decisions), as a control
each strategy is scored by the true (noise-free) yield at its recommendation, revealed only in section 5''')"""),
    md(r"""
The budget is fixed before the first run, the recommendation rule (posterior mean, not best observation)
is fixed before the data, and the control strategy exists so that the value of the sequential decisions
can be measured. The logged runs are the same for every strategy.

## 2. Strategy A: sequential noisy EI
"""),
    code(r"""counter[0] = 0
rA = bo.optimize(lambda x: -run_reactor(x), bounds, X0=X0, y0=-y0, n_iter=BUDGET, rng=R(1), noisy=True)
recA = bo.recommend(rA); hA = rA["model"].hyperparameters()
print(f"runs used: {counter[0]}; recommendation { {k: round(float(v), 2 if k == 'catalyst' else 1) for k, v in zip(names, recA['x'])} }; predicted yield {-recA['mean']:.1f} +- {recA['std']:.1f}")
print(f"fitted lengthscales (unit cube) {[round(hA[f'lengthscale_{j}'], 2) for j in range(4)]}; noise SD in yield units {np.sqrt(hA['noise']) * rA['y_sd']:.2f}")
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4)); ax[0].plot(np.arange(1, len(rA["y"]) + 1), -np.minimum.accumulate(rA["y"]), "o-", color=C["cobalt"], ms=3); ax[0].axvline(12, ls=":", color="#666666"); ax[0].set_xlabel("evaluation"); ax[0].set_ylabel("best observed yield"); ax[1].semilogy(np.arange(1, len(rA["history"]["acq_value"]) + 1), np.array(rA["history"]["acq_value"]) + 1e-9, color=C["crimson"]); ax[1].set_xlabel("iteration"); ax[1].set_ylabel("max EI (yield units)"); fig.tight_layout(); plt.show()"""),
    md(r"""
The sequential loop spends its first runs exploring the corners the Latin hypercube left open, finds the
high-temperature, high-catalyst region, and refines it; the acquisition decays to a fraction of a yield
point, the fitted noise SD is close to the true 1.5, and the long lengthscale on stirring says that factor
barely matters. The recommendation's stated uncertainty (a fraction of a yield point) is the model's
statement of how well it knows the optimum.

## 3. Strategy B: batches of four
"""),
    code(r"""counter[0] = 0
rB = bo.optimize(lambda x: -run_reactor(x), bounds, X0=X0, y0=-y0, n_iter=BUDGET // 4, rng=R(2), noisy=True, batch=4)
recB = bo.recommend(rB); print(f"runs used: {counter[0]} in {BUDGET // 4} rounds; recommendation { {k: round(float(v), 1) for k, v in zip(names, recB['x'])} }; predicted yield {-recB['mean']:.1f} +- {recB['std']:.1f}")"""),
    md(r"""
Ten rounds of four, each round's points spread by local penalisation. The lab finishes in ten days
instead of forty; the price is that each point is chosen with slightly less information. The
recommendation is close to strategy A's.

## 4. Strategy C: a space-filling design, no sequential decisions
"""),
    code(r"""counter[0] = 0; rng = R(3)
UC = bo.initial_design(BUDGET, 4, rng); XC = bm.from_unit(UC, bounds); yC = np.array([run_reactor(x) for x in XC])
Xall, yall = np.vstack([X0, XC]), np.r_[y0, yC]
mC, muC, sdC = bo.fit_model(bm.to_unit(Xall, bounds), -yall, rng=rng); pC = mC.predict(bm.to_unit(Xall, bounds)); iC = int(np.argmin(pC["mean"]))
# the model can also propose a point better than any evaluated: maximise the posterior mean
cand = rng.random((5000, 4)); pc = mC.predict(cand); u_star = cand[int(np.argmin(pc["mean"]))]
recC = {"x": Xall[iC], "mean": muC + sdC * pC["mean"][iC], "std": sdC * pC["std"][iC]}; recC_model = {"x": bm.from_unit(u_star, bounds), "mean": muC + sdC * pc["mean"].min(), "std": sdC * pc["std"][int(np.argmin(pc["mean"]))]}
print(f"runs used: {counter[0]}; recommendation among evaluated points { {k: round(float(v), 1) for k, v in zip(names, recC['x'])} }: predicted {-recC['mean']:.1f} +- {recC['std']:.1f}")
print(f"the GP's own maximum (never evaluated) { {k: round(float(v), 1) for k, v in zip(names, recC_model['x'])} }: predicted {-recC_model['mean']:.1f} +- {recC_model['std']:.1f}")"""),
    md(r"""
Fifty-two space-filling points fit a decent GP, and its maximum predicts a yield as high as the
sequential strategies' - but at a point that was never run, with a wider uncertainty, because the design
spent most of its runs far from the optimum. The control strategy's weakness is precision where it
matters, not coverage.

## 5. Grading against the truth
"""),
    code(r"""opt = models.reactor_optimum(13)
rows = [("A: sequential noisy EI", -recA["mean"], recA["std"], models.reactor(recA["x"])), ("B: batches of 4", -recB["mean"], recB["std"], models.reactor(recB["x"])), ("C: space-filling, best evaluated", -recC["mean"], recC["std"], models.reactor(recC["x"])), ("C: space-filling, model maximum", -recC_model["mean"], recC_model["std"], models.reactor(recC_model["x"]))]
table(rows, ["strategy", "predicted yield", "+-", "true yield at the recommendation"], "%.2f")
print(f"true optimum (noise-free grid): {opt['y']:.2f} at { {k: round(float(v), 1) for k, v in zip(names, opt['x'])} }")
print(f"best logged run (true yield): {models.reactor(X0[int(np.argmax(y0))]):.2f}")"""),
    md(r"""
The sequential strategies land within a yield point of the true optimum; the space-filling control is
a couple of points lower. The predicted values are the real test of a BO report - not whether the number
is high but whether the stated uncertainty was right - and here every strategy's true yield lies within
about one standard deviation of its stated prediction. Strategy A's recommendation sits on the
temperature and stirring boundaries, where a stationary kernel can pull the posterior mean slightly back
towards the interior (notebook 15); the report flags those boundary factors so the next step can extend
their ranges.

## 6. Robustness over seeds
"""),
    code(r"""counter[0] = 0
def nxt(): counter[0] += 1; return counter[0]
rows = []
for nm, fn in (("A: sequential", lambda s: bo.recommend(bo.optimize(lambda x: -models.reactor(x, R(s * 1000 + nxt())), bounds, X0=X0, y0=-y0, n_iter=BUDGET, rng=R(s), noisy=True))["x"]),
               ("B: batches of 4", lambda s: bo.recommend(bo.optimize(lambda x: -models.reactor(x, R(s * 1000 + nxt())), bounds, X0=X0, y0=-y0, n_iter=BUDGET // 4, rng=R(s), noisy=True, batch=4))["x"])):
    t = [models.reactor(fn(s)) for s in range(4)]; rows.append((nm, np.mean(t), np.min(t), np.max(t)))
table(rows, ["strategy", "mean true yield over 4 seeds", "worst", "best"], "%.2f")"""),
    md(r"""
Four seeds is a small sample, but the pattern is the one every notebook has shown: the sequential
strategy's worst seed is close to its best. A strategy that is good on average but occasionally poor
would be a gamble in a forty-run campaign; the spread belongs in the report.

## 7. The report
"""),
    code(r"""rec_fmt = {k: round(float(v), 2 if k == "catalyst" else 1) for k, v in zip(names, recA["x"])}
u_recA = bm.to_unit(recA["x"], bounds)
at_upper = [nm for nm, u_ in zip(names, u_recA) if u_ > 0.95]
at_lower = [nm for nm, u_ in zip(names, u_recA) if u_ < 0.05]
print(f'''# Reactor optimisation: 12 logged + 40 new runs

Recommendation (strategy A): {rec_fmt}; predicted yield {-recA['mean']:.1f} +- {recA['std']:.1f} (posterior mean and SD).
Evidence: best observed yield {-rA['best_y']:.1f}; max expected improvement at the end {rA['history']['acq_value'][-1]:.3f} yield points; noise SD estimated {np.sqrt(hA['noise']) * rA['y_sd']:.1f}.
Model: Matern 5/2 with ARD on the unit cube; lengthscales {[round(hA[f'lengthscale_{j}'], 2) for j in range(4)]} (stirring nearly inert).
Alternatives: batches of 4 reach {-recB['mean']:.1f} +- {recB['std']:.1f} in 10 rounds; a 40-run space-filling design reaches {-recC['mean']:.1f} +- {recC['std']:.1f} at its best evaluated point.
Limits: factors near upper bound (>95% of range): {at_upper or 'none'}; near lower bound (<5%): {at_lower or 'none'}.
Next: replicate the recommended point three times before adopting it; consider extending any factor pinned at a bound.''')"""),
    md(r"""
The report states the recommendation with uncertainty, the evidence that the search converged, the model
and what it learned about the factors, the alternatives and what they cost, the limits of the explored
region, and the next step. Every number in it came from the data and the model; the truth was consulted
only to grade it.
"""),
]
# =====================================================================================================
# Teaching layer
def _x(objectives, prereq, time, inside, exercises=(), implement=""):
    return dict(objectives=objectives, prereq=prereq, time=time, inside=inside, exercises=list(exercises), implement=implement)


EXTRAS["00_why_sequential_design"] = _x(
    ["state the expensive-evaluation problem and why fixed designs waste information", "read a GP posterior as a map of where improvement is likely", "describe every step of the BO loop", "run the library loop on a one-dimensional function"],
    "basic probability and linear algebra; the engregress or engdoe course helps but is not required", "45 min",
    [md("## Inside the algorithm: one sequential decision"), code(r"""p = m.predict(xx[:, None]); best = y4.min(); z = (best - p["mean"]) / p["std"]
from engbayesopt import special as sf
ei = (best - p["mean"]) * sf.norm_cdf(z) + p["std"] * sf.norm_pdf(z)
assert np.allclose(ei, acq.expected_improvement(p["mean"], p["std"], best))
print(f"after 4 points, the next evaluation by expected improvement is at x = {xx[int(np.argmax(ei))]:.3f}")""")],
    ["Repeat the 12-evaluation comparison on the six-hump camel function (2-D): grid 3 x 4, LHS of 12, and BO with 4 initial + 8. Report the best value of each over 5 seeds.",
     "In the four-point example, which point would you evaluate next by eye, and why? Compare with the EI argmax; then evaluate it, refit, and repeat twice."],
    "**Implement it yourself:** write the loop of the last cell by hand - fit, EI on a grid, argmax, evaluate - without bayesopt.optimize, and reproduce its sequence of points on Forrester's function.")

EXTRAS["01_gaussian_processes_from_scratch"] = _x(
    ["sample functions from a GP prior", "derive and compute the posterior mean and variance by Cholesky", "compare with scikit-learn", "explain the role of the noise variance"],
    "notebook 00; linear algebra", "60 min",
    [md("## Inside the algorithm: the Cholesky posterior"), code(r"""K = kn.RBF(0.25)(X, X) + 1e-6 * np.eye(len(X)); L = np.linalg.cholesky(K)
assert np.allclose(L @ L.T, K) and np.allclose(np.linalg.solve(L.T, np.linalg.solve(L, y)), np.linalg.solve(K, y))
print("K = L L': True ; solve K a = y as two triangular solves: True")""")],
    ["Fit a GP to 10 points of sin(2 pi x) with the RBF kernel and noise 1e-6. Where is the posterior variance largest? Add a point there and recompute.",
     "Compute the posterior covariance (full_cov=True) at 50 points and draw 2000 samples; verify the sample covariance against it."],
    "**Implement it yourself:** write predict() - mean, variance and full covariance - from the stored Cholesky factor and reproduce the library to 1e-10 on the example of this notebook.")

EXTRAS["02_kernels_and_what_they_assume"] = _x(
    ["relate kernel choices to smoothness, lengthscale and amplitude", "use ARD to identify inert inputs", "build composite kernels", "verify kernel gradients numerically"],
    "notebook 01", "60 min",
    [md("## Inside the algorithm: the RBF gradient"), code(r"""k = kn.RBF(0.3, 1.5); Xg = R(0).random((5, 1)); K = k(Xg, Xg); r2 = kn.sqdist(Xg, Xg, k.lengthscale)
assert np.allclose(k.grads(Xg)[0], K * r2) and np.allclose(k.grads(Xg)[1], K)
print("dK/dlog l = K r^2: True ; dK/dlog s^2 = K: True")""")],
    ["Generate data from a periodic function with a slow drift and compare the marginal likelihood of RBF, periodic, and periodic + linear kernels after fitting each.",
     "For the ARD example, refit with 20 points instead of 60. Does ARD still find the inert input? What does the fitted lengthscale do?"],
    "**Implement it yourself:** write the Matern 5/2 kernel and its gradient w.r.t. log lengthscale by hand, and check both against the library and finite differences.")

EXTRAS["03_fitting_hyperparameters"] = _x(
    ["decompose the log marginal likelihood into fit and complexity terms", "compute its gradient and verify it", "fit by multi-start L-BFGS and recognise local optima", "know what too few points do to the fit"],
    "notebooks 01-02", "60 min",
    [md("## Inside the algorithm: the likelihood gradient"), code(r"""Kinv = np.linalg.inv(m.kernel(X, X) + 0.04 * np.eye(20)); a = Kinv @ y; W = np.outer(a, a) - Kinv
g_hand = float(0.5 * np.sum(W * m.kernel.grads(X)[0]))
assert np.isclose(g_hand, -grad[0], atol=1e-10)
print("d lml / d log l = 1/2 tr(W dK/dlog l):", round(g_hand, 6), " library:", round(-grad[0], 6))""")],
    ["Plot the log marginal likelihood as a 2-D contour over (lengthscale, noise) for the data of this notebook. How many local maxima are there, and what do they correspond to?",
     "Fit the same data with the noise fixed at 1e-6 (fit_noise=False). What lengthscale results, and what does the posterior look like?"],
    "**Implement it yourself:** maximise the log marginal likelihood by plain gradient ascent on the log parameters (no L-BFGS) and compare the optimum and the number of iterations with the library.")

EXTRAS["04_expected_improvement"] = _x(
    ["derive the closed form of EI and verify it numerically", "compare EI, PI and LCB on one posterior", "use the exploration parameters", "compute the gradient of EI and choose the incumbent under noise"],
    "notebooks 01 and 03", "60 min",
    [md("## Inside the algorithm: EI from a Monte Carlo draw"), code(r"""mu0, sd0, best0 = 0.3, 0.8, 0.5; g = R(0); ys = mu0 + sd0 * g.standard_normal(200000)
mc_ei = float(np.mean(np.maximum(best0 - ys, 0))); lib_ei = float(acq.expected_improvement(np.array([mu0]), np.array([sd0]), best0)[0])
assert abs(mc_ei - lib_ei) < 0.01
print(f"Monte Carlo E[max(best - Y, 0)] = {mc_ei:.5f}; closed form {lib_ei:.5f}")""")],
    ["Derive the expected improvement for maximisation and show it equals the minimisation form applied to -y.",
     "On the posterior of this notebook, compute the knowledge gradient (acq.knowledge_gradient_discrete) over a grid and compare its argmax with EI's. When do they differ?"],
    "**Implement it yourself:** write expected_improvement() with the xi parameter and the zero-std guard, and reproduce the library on 1000 random (mu, sd, best) triples.")

EXTRAS["05_the_loop_in_one_dimension"] = _x(
    ["run the loop step by step and read each decision", "plot simple regret and the acquisition value", "start from logged data and recommend by posterior mean", "apply a stopping rule"],
    "notebooks 01-04", "60 min",
    [md("## Inside the algorithm: the standardisation"), code(r"""ys, mu_, sd_ = gp.standardize_y(y); print(f"targets standardised to mean 0, sd 1 before fitting (mean {mu_:.2f}, sd {sd_:.2f}); the incumbent in standardised units is {(y.min() - mu_) / sd_:.3f}")""")],
    ["Rerun the six watched iterations with LCB (beta 2) instead of EI and compare the sequence of points.",
     "On the reactor data, what happens to the recommendation if the noise is fixed at 1e-6 (fit_noise=False, noise=1e-6) instead of fitted? Explain."],
    "**Implement it yourself:** write the stopping rule 'stop when max EI has been below tol for three consecutive iterations' and compare its stopping point with the library's single-iteration rule on Forrester.")

EXTRAS["06_exploration_versus_exploitation"] = _x(
    ["measure acquisition policies over many seeds rather than one run", "read median regret curves and crossing points", "relate xi and beta to exploration", "use a decaying exploration schedule"],
    "notebook 05", "60 min",
    [md("## Inside the algorithm: the regret matrix"), code(r"""B = dg.best_so_far_matrix(runs["EI"]); print("rows = seeds, columns = evaluations; median across seeds at evaluation 10:", round(float(np.median(B[:, 9]) - fmin), 3))""")],
    ["Add Thompson sampling as a policy (sample the posterior on a grid, evaluate its minimiser) and place it on the regret plot.",
     "For the trap function, find the smallest beta for which LCB finds the global minimum in at least 90 % of 20 runs."],
    "**Implement it yourself:** write an epsilon-greedy policy (with probability epsilon evaluate a random point, otherwise the EI argmax) and compare epsilon = 0, 0.1, 0.3 on the trap function.")

EXTRAS["07_noisy_observations"] = _x(
    ["recognise the winner's curse in noisy observations", "use the posterior-mean incumbent and recommendation", "relate noise level to the budget", "decide between replication and new points"],
    "notebook 05", "60 min",
    [md("## Inside the algorithm: the posterior mean at the data"), code(r"""pm = mu + sd * m.predict(U)["mean"]; print(f"observed vs posterior mean at the 40 points: mean absolute shrinkage {np.mean(np.abs(pm - y)):.3f} towards the smoothed surface (noise sd {sd_h})")""")],
    ["Simulate heteroscedastic noise (SD proportional to |f|) on Branin and compare recommendations with and without replication of the final point.",
     "Fit the noise variance with 6, 12 and 24 points of noisy Branin (SD 3) over 10 seeds. How reliable is the estimate at each size?"],
    "**Implement it yourself:** write noisy_ei_incumbent() and a recommend() function from scratch and show on 5 seeds that the posterior-mean recommendation has lower true regret than the best observation.")

EXTRAS["08_higher_dimensions_and_ard"] = _x(
    ["compare BO with random search and CMA-ES on 5- and 6-dimensional functions", "use ARD to handle inert inputs", "recognise when dimension defeats the surrogate", "plan a budget per dimension"],
    "notebook 05", "75 min",
    [md("## Inside the algorithm: effective dimension"), code(r"""ls = np.array([r["model"].hyperparameters()[f"lengthscale_{j}"] for j in range(8)]); print("inputs with lengthscale < 2 (active):", int(np.sum(ls < 2)), "of 8; the problem has effective dimension 2")""")],
    ["Embed Hartmann-3 in 10 dimensions (7 inert) and compare isotropic and ARD kernels over 4 seeds with 60 evaluations.",
     "On Hartmann-6, compare initial designs of 6, 12 and 24 points with the same total of 60 evaluations."],
    "**Implement it yourself:** write a random-embedding BO (REMBO-style): draw a random 8 x 2 matrix A, optimise over z in [-1, 1]^2 with x = clip(0.5 + A z, 0, 1), and test it on the embedded Branin.")

EXTRAS["09_optimising_the_acquisition"] = _x(
    ["describe the shape of an acquisition surface", "compare candidate-set, grid and gradient inner optimisers", "use the analytic EI gradient", "measure the effect of the inner optimiser on the outer loop"],
    "notebook 04", "60 min",
    [md("## Inside the algorithm: multi-start selection"), code(r"""cand = R(5).random((500, 2)); v = np.array([negei(u) for u in cand]); print("starts for L-BFGS: the", 5, "best candidates, with EI", np.round(-np.sort(v)[:5], 4).tolist())""")],
    ["Count how many local maxima EI has on the 10-point posterior by running L-BFGS from 100 random starts and clustering the end points.",
     "Replace EI by LCB and repeat the inner-optimiser comparison. Is LCB easier or harder to maximise, and why?"],
    "**Implement it yourself:** write maximize_acquisition() with random candidates followed by L-BFGS using the analytic EI gradient (acq.ei_grad with gp.predict_grad), and compare its runtime and result with the library's finite-difference version.")

EXTRAS["10_batch_and_parallel_evaluations"] = _x(
    ["explain why the top-k EI candidates make a poor batch", "build q-EI, Kriging believer and local penalisation batches", "measure the price of parallelism", "run an asynchronous loop"],
    "notebook 05", "60 min",
    [md("## Inside the algorithm: the penaliser"), code(r"""L = acq.estimate_lipschitz(m, [(0, 1)] * 2, R(0)); x_pend = top4[0]; d = np.linspace(0, 0.5, 6)
print(f"Lipschitz estimate {L:.2f}; penalty factor at distance d from a pending point:", [round(acq.local_penalizer(x_pend[None, :], x_pend + np.array([dd, 0]), L, m), 3) for dd in d])""")],
    ["Compare batches of 2, 4 and 8 at a fixed total of 40 evaluations on Hartmann-3 over 4 seeds.",
     "Implement the 'constant liar' variant (pretend the pending points returned the current best value) and compare with Kriging believer."],
    "**Implement it yourself:** write Monte Carlo q-EI from scratch (joint posterior samples via the full covariance) and verify it equals EI for a batch of one.")

EXTRAS["11_unknown_constraints"] = _x(
    ["model an unknown constraint with its own GP", "use expected feasible improvement", "handle the case with no feasible point yet", "apply constrained BO to the materials data"],
    "notebook 05", "60 min",
    [md("## Inside the algorithm: EFI"), code(r"""print("EFI(x) = EI(x) * prod_j P(c_j(x) <= 0): EI from the objective GP, each probability from a constraint GP's normal predictive distribution")""")],
    ["Replace the probability of feasibility by a hard threshold (evaluate only where P > 0.5) and compare the number of infeasible evaluations and the final value.",
     "Add a second constraint to the materials problem (x1 + x4 <= 1.3) and rerun."],
    "**Implement it yourself:** write the constrained loop (objective GP, constraint GP, EFI over random candidates) without constraints.optimize_constrained and reproduce its behaviour on the circle-constrained Branin.")

EXTRAS["12_multi_objective_optimisation"] = _x(
    ["identify Pareto sets and compute the hypervolume", "build expected hypervolume improvement by Monte Carlo", "run ParEGO", "map the catalyst trade-off"],
    "notebook 05", "60 min",
    [md("## Inside the algorithm: 2-D hypervolume as a staircase"), code(r"""P = Y[mask][np.argsort(Y[mask][:, 0])]; hv = 0; prev = ref[1]
for x_, y_ in P: hv += (ref[0] - x_) * (prev - y_); prev = y_
assert np.isclose(hv, mo.hypervolume_2d(Y, ref))
print(f"staircase area {hv:.4f}; library {mo.hypervolume_2d(Y, ref):.4f}")""")],
    ["Run ParEGO with 60 evaluations on ZDT1 in 5 inputs and plot the hypervolume history over 3 seeds.",
     "For the catalyst problem, find the point on the ParEGO front closest to the 'knee' (minimum distance to the ideal point after normalisation)."],
    "**Implement it yourself:** write the Monte Carlo hypervolume for 3 objectives and check it against the 2-D exact value on a problem where the third objective is constant.")

EXTRAS["13_multi_fidelity_optimisation"] = _x(
    ["fit the two-fidelity autoregressive GP", "estimate the correlation parameter", "choose the fidelity by EI per cost", "run a budgeted two-fidelity loop"],
    "notebook 05", "60 min",
    [md("## Inside the algorithm: the high-fidelity prediction"), code(r"""pl = m.predict(xx[:, None], "low"); pdl = m.delta.predict(xx[:, None])
assert np.allclose(m.rho * pl["mean"] + pdl["mean"], ph["mean"])
print("mean_high = rho mean_low + mean_delta: True")""")],
    ["Make the low fidelity useless (replace it by noise) and check how rho and the cost-aware loop behave; diagnose any failure mode.",
     "Vary the cost ratio (1:3, 1:10, 1:30) and record the fraction of the budget spent on each fidelity."],
    "**Implement it yourself:** write the two-fidelity predictor (two GPs and rho) from scratch with rho by least squares, and compare its RMSE with the library's marginal-likelihood rho on Forrester.")

EXTRAS["14_discrete_and_categorical_inputs"] = _x(
    ["transform log-scaled inputs", "round continuous proposals to integers", "encode categorical inputs as one-hot blocks", "use a random-forest surrogate for conditional spaces"],
    "notebook 05", "60 min",
    [md("## Inside the algorithm: the decoder"), code(r"""print("unit-cube proposal", np.array([0.5, 0.33, 0.4]).tolist(), "->", decode(np.array([0.5, 0.33, 0.4])))""")],
    ["Record diverged trials as the worst observed non-diverged loss plus a margin instead of 2.0 and rerun the hyperparameter search. Does the GP surface improve?",
     "Encode the catalyst as an integer 0-4 with a single lengthscale instead of one-hot and compare."],
    "**Implement it yourself:** write a regression tree (axis-aligned splits, mean leaves) and bag 20 of them; compare the prediction and spread with forest.RandomForest on the conditional function.")

EXTRAS["15_when_bayesian_optimisation_fails"] = _x(
    ["recognise the symptoms of a wrong kernel, bad scaling, boundary optima, outliers and too small an initial design", "apply the remedy for each", "run the diagnostic checklist"],
    "notebooks 05-08", "60 min",
    [md("## Inside the algorithm: a checklist"), code(r"""print("normalised inputs? fitted noise plausible? lengthscales at bounds? recommendation on a boundary? initial design >= 2 per dimension?")""")],
    ["Construct a function with a plateau (f = 0 over half the domain, a well elsewhere) and show what the GP does and how EI behaves.",
     "Replace the Gaussian likelihood by a crude outlier filter (drop observations more than 4 fitted-noise SDs from the posterior mean, refit) and compare with the posterior-mean recommendation under heavy tails."],
    "**Implement it yourself:** write a function that runs the five checks of the checklist on a result dictionary from bayesopt.optimize and prints warnings; apply it to the runs of this notebook.")

EXTRAS["16_bayesian_optimisation_versus_designed_experiments"] = _x(
    ["run RSM and BO on the same problem and budget", "use a designed experiment as BO's initial design", "state when each approach is preferable"],
    "notebooks 05-07; the engdoe course for the RSM side", "60 min",
    [md("## Inside the algorithm: what each strategy returns"), code(r"""print("RSM: a quadratic model and its optimum; BO: a GP and its posterior-mean maximiser. Both: a point and a predicted value; only RSM: an ANOVA; only BO: a calibrated uncertainty at any point")""")],
    ["Give both strategies 25 runs instead of 40 and compare again. Which degrades more?",
     "Use the BO run's GP to estimate the main effects (average gradient of the posterior mean over the box) and compare with the RSM screen's coefficients."],
    "**Implement it yourself:** write a hybrid: a 2^(4-1) screen, drop the inert factor, then BO in the remaining three factors with the screen's runs as initial data; compare with pure BO over 4 seeds.")

EXTRAS["17_diagnostics_and_reporting"] = _x(
    ["check the calibration of a GP's uncertainty", "track hyperparameter drift and sensitivity", "read regret and acquisition curves and leave-one-out", "write a report"],
    "notebooks 05 and 07", "60 min",
    [md("## Inside the algorithm: coverage"), code(r"""inside = np.mean(np.abs(z) <= 1.6448536); print(f"fraction of standardised residuals within +-1.645: {inside:.3f} (nominal 0.90)")""")],
    ["Deliberately misspecify the kernel (RBF with a fixed long lengthscale) and show how the calibration table changes.",
     "Compute the calibration of the reactor model from notebook 19 against 100 fresh noisy evaluations at random points."],
    "**Implement it yourself:** write calibration() from scratch (coverage of central intervals from the normal quantiles, SD of standardised residuals) and reproduce the library on this notebook's data.")

EXTRAS["18_comparing_optimisers_fairly"] = _x(
    ["state a benchmark protocol before running it", "run matched-budget comparisons over seeds", "summarise with medians and quartiles", "test differences with a rank test"],
    "notebooks 05-08", "60 min",
    [md("## Inside the algorithm: the regret curve"), code(r"""raw_y = bo.optimize(bm.CATALOG["branin"]["f"], bm.CATALOG["branin"]["bounds"], n_init=5, n_iter=budget - 5, rng=R(0))["y"]
assert np.allclose(np.minimum.accumulate(raw_y), results["branin"]["BO-EI"][0])
print("best-so-far from raw evaluations matches stored regret curve: True")""")],
    ["Add forest-BO to the study and place it in the plots and table.",
     "Rerun with budget 80. Which method gains most from the extra evaluations?"],
    "**Implement it yourself:** write a function that runs the full protocol for a list of functions and methods and returns the summary table, then use it to compare three initial-design sizes for BO-EI.")

EXTRAS["19_project_optimising_the_reactor_with_40_runs"] = _x(
    ["run a complete BO campaign from logged data under a budget", "compare sequential, batch and fixed-design strategies", "report a recommendation with uncertainty, evidence and limits", "grade the campaign against the truth and over seeds"],
    "the whole course", "4 h",
    [md("## Inside the analysis: what the budget bought"), code(r"""print(f"sequential: 40 runs -> true yield {models.reactor(recA['x']):.1f}; best logged run {models.reactor(X0[int(np.argmax(y0))]):.1f}; optimum {opt['y']:.1f}")""")],
    ["Repeat strategy A with a budget of 20. How much is lost, and does the stated uncertainty reflect it?",
     "Run strategy A with the stirring factor fixed at 250 rpm (three-dimensional problem). Is the result better, and why?"],
    "**Implement it yourself:** write the campaign as a function of (budget, batch size, seed) and run it over 6 seeds for budgets 20 and 40 and batches 1 and 4; report the distribution of the true yield at the recommendation.")
def apply_extras(name, cells):
    ex = EXTRAS[name]
    title_cell = with_colab_badge(cells[0], f"notebooks/{name}.ipynb")
    header = md(
        "**What you will learn**\n"
        + "\n".join(f"- {o}" for o in ex["objectives"])
        + f"\n\n**Before you start:** {ex['prereq']}  ·  **Time:** about {ex['time']}"
    )
    out = [title_cell, header] + list(cells[1:])
    items = ex["exercises"] + [ex["implement"]]
    exercises = md("## Exercises\n" + "\n".join(f"{k}. {t}" for k, t in enumerate(items, 1)))
    out = out + list(ex["inside"]) + [exercises]
    return assign_cell_ids(f"nb_{name[:2]}", out)


def _build_one(args: tuple[str, bool]) -> str:
    name, run = args
    import nbclient

    # Ensure ipykernel captures inline PNG figures rather than using a headless non-inline backend
    os.environ.pop("MPLBACKEND", None)
    cells = apply_extras(name, NOTEBOOKS[name])
    nb = new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
            "language_info": {"name": "python"},
        },
    )
    nb.nbformat = 4
    nb.nbformat_minor = 5
    if run:
        nbclient.NotebookClient(nb, timeout=1200, kernel_name="python3", resources={"metadata": {"path": str(HERE)}}).execute()
    clean_executed_notebook(nb)
    nbformat.write(nb, HERE / f"{name}.ipynb")
    return name


def write_all(run: bool = True, only=(), jobs: int = 1):
    targets = [name for name in sorted(NOTEBOOKS) if not only or name.startswith(tuple(only))]
    if jobs > 1 and run and len(targets) > 1:
        with ProcessPoolExecutor(max_workers=jobs) as ex:
            futs = {ex.submit(_build_one, (n, run)): n for n in targets}
            for fut in as_completed(futs):
                name = fut.result()
                print("wrote", name, flush=True)
    else:
        for name in targets:
            _build_one((name, run))
            print("wrote", name, flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    jobs = 1
    only = []
    i = 0
    while i < len(args):
        if args[i] == "--jobs" and i + 1 < len(args):
            jobs = int(args[i + 1])
            i += 2
        elif args[i].startswith("--"):
            i += 1
        else:
            only.append(args[i])
            i += 1
    write_all(run="--no-run" not in args, only=only, jobs=jobs)
