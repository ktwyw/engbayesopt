"""Stratified validation of engbayesopt against exact mathematical identities (Tier 1),
external numerical reference libraries scikit-learn and SciPy (Tier 2), and statistical /
algorithmic convergence benchmarks (Tier 3).

Run: python docs/validate.py [--strict] (writes docs/VALIDATION.md).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import integrate, optimize, stats
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process import kernels as skk

from engbayesopt import acquisition as acq
from engbayesopt import (
    baselines,
    bayesopt,
    constraints,
    datasets,
    diagnostics,
    forest,
    models,
    multifidelity,
    multiobjective,
    optim,
    special,
)
from engbayesopt import benchmarks as bm
from engbayesopt import gp as gpm
from engbayesopt import kernels as kn

RESULTS: list[tuple] = []

TIER_LABELS = {
    1: "Tier 1 — Exact Closed Forms & Mathematical Identities",
    2: "Tier 2 — External Reference Implementations (SciPy & scikit-learn)",
    3: "Tier 3 — Algorithmic Convergence & Statistical Calibration",
}


def check(section: str, name: str, reference: str, value: float, expected: float, rtol: float = 0.0, atol: float = 0.0, tier: int = 2):
    ok = bool(np.isclose(float(value), float(expected), rtol=rtol, atol=atol))
    RESULTS.append((tier, section, name, reference, float(value), float(expected), ok))
    if not ok:
        print(f"FAIL [Tier {tier}]: {section} | {name}: computed {value!r}, expected {expected!r}")


def check_le(section: str, name: str, reference: str, value: float, upper_bound: float, tier: int = 3):
    ok = bool(float(value) <= float(upper_bound))
    RESULTS.append((tier, section, name, reference, float(value), float(upper_bound), ok))
    if not ok:
        print(f"FAIL [Tier {tier}]: {section} | {name}: computed {value!r} > bound {upper_bound!r}")


def check_ge(section: str, name: str, reference: str, value: float, lower_bound: float, tier: int = 3):
    ok = bool(float(value) >= float(lower_bound))
    RESULTS.append((tier, section, name, reference, float(value), float(lower_bound), ok))
    if not ok:
        print(f"FAIL [Tier {tier}]: {section} | {name}: computed {value!r} < bound {lower_bound!r}")


def maxerr(a, b) -> float:
    return float(np.max(np.abs(np.asarray(a, float) - np.asarray(b, float))))


def R(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


# ------------------------------------------------------------------ special functions (Tiers 1 & 2)
S = "Special functions & quantiles"
check(S, "standard normal CDF at 0", "exact symmetry", special.norm_cdf(0.0), 0.5, atol=1e-15, tier=1)
check(
    S,
    "standard normal quantile AS 241 vs SciPy across [1e-12, 1 - 1e-12]",
    "scipy.stats.norm.ppf",
    maxerr([special.norm_ppf(p) for p in (1e-12, 1e-6, 0.025, 0.5, 0.975, 1.0 - 1e-12)], stats.norm.ppf([1e-12, 1e-6, 0.025, 0.5, 0.975, 1.0 - 1e-12])),
    0.0,
    atol=1e-12,
    tier=2,
)
check(
    S,
    "chi-square quantile (df = 4, p = 1 - 1e-10)",
    "scipy.stats.chi2.ppf",
    special.chi2_ppf(1.0 - 1e-10, 4.0),
    float(stats.chi2.ppf(1.0 - 1e-10, 4.0)),
    rtol=1e-8,
    tier=2,
)
check(
    S,
    "Student-t heavy-tail Cauchy quantile (nu = 1, p = 1 - 1e-11)",
    "exact cot(pi * 1e-11)",
    special.t_ppf(1.0 - 1e-11, 1.0),
    1.0 / math.tan(math.pi * 1e-11),
    rtol=1e-5,
    tier=1,
)
check(
    S,
    "F-distribution quantile (d1 = 3, d2 = 5, p = 1 - 1e-9)",
    "scipy.stats.f.ppf",
    special.f_ppf(1.0 - 1e-9, 3.0, 5.0),
    float(stats.f.ppf(1.0 - 1e-9, 3.0, 5.0)),
    rtol=1e-6,
    tier=2,
)
check(
    S,
    "studentized range extreme quantile (k = 10, nu = 2, p = 0.999)",
    "scipy.stats.studentized_range.ppf",
    special.studentized_range_ppf(0.999, 10, 2.0),
    float(stats.studentized_range.ppf(0.999, 10, 2.0)),
    rtol=2e-2,
    tier=2,
)

# ------------------------------------------------------------------ kernels
S = "Kernels"
g = R(0)
X, Y = g.uniform(0, 1, (7, 2)), g.uniform(0, 1, (5, 2))
pairs = [
    ("RBF", kn.RBF(0.3, 2.0), 2.0 * skk.RBF(0.3)),
    ("RBF with ARD", kn.RBF([0.3, 0.6], 1.5), 1.5 * skk.RBF([0.3, 0.6])),
    ("Matern 1/2", kn.Matern(0.4, 1.0, 0.5), skk.Matern(0.4, nu=0.5)),
    ("Matern 3/2 with ARD", kn.Matern([0.3, 0.6], 1.5, 1.5), 1.5 * skk.Matern([0.3, 0.6], nu=1.5)),
    ("Matern 5/2", kn.Matern(0.4, 1.2, 2.5), 1.2 * skk.Matern(0.4, nu=2.5)),
    ("rational quadratic", kn.RationalQuadratic(0.5, 1.3, 0.8), 1.3 * skk.RationalQuadratic(0.5, 0.8)),
]
for nm, k, sk in pairs:
    check(S, f"{nm}: covariance matrix", "scikit-learn kernels", maxerr(k(X, Y), sk(X, Y)), 0.0, atol=1e-12, tier=2)
    check(
        S,
        f"{nm}: analytic gradient w.r.t. log hyperparameters",
        "central differences",
        kn.check_gradients(k, X),
        0.0,
        atol=1e-7,
        tier=1,
    )
check(
    S,
    "periodic: covariance",
    "scikit-learn ExpSineSquared",
    maxerr(kn.Periodic(0.7, 1.1, 0.9)(X[:, :1], Y[:, :1]), 1.1 * skk.ExpSineSquared(0.7, 0.9)(X[:, :1], Y[:, :1])),
    0.0,
    atol=1e-12,
    tier=2,
)
check(
    S,
    "periodic: gradient",
    "central differences",
    kn.check_gradients(kn.Periodic(0.7, 1.1, 0.9), X[:, :1]),
    0.0,
    atol=1e-7,
    tier=1,
)
comp = kn.RBF(0.3) * kn.Periodic(0.5, 1, 0.7) + kn.Linear(0.5)
check(S, "sum and product kernels: gradient", "central differences", kn.check_gradients(comp, X[:, :1]), 0.0, atol=1e-7, tier=1)
min_eig = float(min(np.linalg.eigvalsh(k(X, X)).min() for _, k, _ in pairs))
check_ge(S, "minimum eigenvalue across all Gram matrices (PSD >= -1e-10)", "Mercer PSD theorem", min_eig, -1e-10, tier=1)
corr_diff = float(
    kn.Matern(1.0, 1.0, 2.5)(np.zeros((1, 1)), np.full((1, 1), 0.5))[0, 0]
    - kn.Matern(1.0, 1.0, 0.5)(np.zeros((1, 1)), np.full((1, 1), 0.5))[0, 0]
)
check_ge(S, "Matern 5/2 minus Matern 1/2 correlation at r = 0.5 l (> 0)", "smoothness ordering", corr_diff, 1e-3, tier=1)

# ------------------------------------------------------------------ GP
S = "Gaussian-process regression"
g = R(1)
X = g.uniform(0, 1, (12, 2))
y = np.sin(3 * X[:, 0]) + X[:, 1] ** 2 + 0.05 * g.normal(size=12)
m = gpm.GP(kn.RBF([0.4, 0.6], 1.3), noise=0.01, mean="zero").fit(X, y, optimize=False)
sk = GaussianProcessRegressor(1.3 * skk.RBF([0.4, 0.6]) + skk.WhiteKernel(0.01), optimizer=None).fit(X, y)
Xt = g.uniform(0, 1, (6, 2))
p = m.predict(Xt)
mu, sd = sk.predict(Xt, return_std=True)
check(S, "posterior mean (fixed hyperparameters)", "scikit-learn GaussianProcessRegressor", maxerr(p["mean"], mu), 0.0, atol=1e-9, tier=2)
check(
    S,
    "posterior std (latent, without noise)",
    "scikit-learn",
    maxerr(p["std"], np.sqrt(np.maximum(sd**2 - 0.01, 0))),
    0.0,
    atol=1e-9,
    tier=2,
)
check(S, "posterior std (with observation noise)", "scikit-learn", maxerr(m.predict(Xt, include_noise=True)["std"], sd), 0.0, atol=1e-9, tier=2)
check(S, "log marginal likelihood", "scikit-learn", m.log_marginal_likelihood(), float(sk.log_marginal_likelihood()), atol=1e-7, tier=2)
p0 = np.r_[m.kernel.params, [m.log_noise]]
f0, gr = m.lml_and_grad(p0)
check(
    S,
    "gradient of log marginal likelihood (kernel and noise)",
    "central differences",
    maxerr(gr, optim.finite_difference_grad(lambda q: m.lml_and_grad(q)[0], p0)),
    0.0,
    atol=1e-6,
    tier=1,
)
m2 = gpm.GP(kn.RBF([1.0, 1.0], 1.0), noise=0.01, mean="zero").fit(X, y, n_starts=5, rng=R(2))
sk2 = GaussianProcessRegressor(
    skk.ConstantKernel(1.0) * skk.RBF([1.0, 1.0]) + skk.WhiteKernel(0.01), n_restarts_optimizer=5, random_state=0
).fit(X, y)
check(
    S,
    "fitted hyperparameters maximise marginal likelihood vs scikit-learn",
    "scikit-learn n_restarts_optimizer=5",
    m2.log_marginal_likelihood(),
    float(sk2.log_marginal_likelihood_value_),
    atol=1e-5,
    tier=2,
)
h = m2.hyperparameters()
check(S, "fitted ARD lengthscales vs scikit-learn", "scikit-learn", maxerr([h["lengthscale_0"], h["lengthscale_1"]], sk2.kernel_.k1.k2.length_scale), 0.0, atol=1e-3, tier=2)
Xg = np.linspace(0, 1, 8)[:, None]
yg = np.sin(2 * np.pi * Xg[:, 0])
mi = gpm.GP(kn.RBF(0.3), noise=1e-10, mean="zero", fit_noise=False).fit(Xg, yg, optimize=False)
check(S, "noise-free GP interpolates training targets", "exact posterior limit", maxerr(mi.predict(Xg)["mean"], yg), 0.0, atol=1e-6, tier=1)
check(S, "noise-free GP collapses posterior std at training inputs", "exact posterior limit", float(np.max(mi.predict(Xg)["std"])), 0.0, atol=1e-4, tier=1)
far = mi.predict(np.array([[10.0]]))
check(S, "far from data posterior mean reverts to prior mean 0", "prior reversion", float(abs(far["mean"][0])), 0.0, atol=1e-6, tier=1)
check(S, "far from data posterior variance reverts to prior variance 1", "prior reversion", float(far["var"][0]), 1.0, atol=1e-6, tier=1)
loo = m2.loo()
refit = np.array(
    [
        gpm.GP(m2.kernel.copy(), noise=m2.noise, mean="zero", fit_noise=False)
        .fit(np.delete(X, i, 0), np.delete(y, i), optimize=False)
        .predict(X[i : i + 1])["mean"][0]
        for i in range(12)
    ]
)
check(S, "analytic leave-one-out means match explicit n-1 refits", "Rasmussen & Williams Eq. 5.12", maxerr(loo["mean"], refit), 0.0, atol=1e-8, tier=1)
smp = m2.sample(Xt, 4000, R(3))
pp = m2.predict(Xt)
check_le(S, "posterior sample mean error (4000 draws)", "Monte Carlo <= 0.02", maxerr(smp.mean(0), pp["mean"]), 0.02, tier=3)
check_le(S, "posterior sample std error (4000 draws)", "Monte Carlo <= 0.02", maxerr(smp.std(0), pp["std"]), 0.02, tier=3)
mc = gpm.GP(kn.RBF(0.3), noise=0.01).fit(Xg, yg + 5.0, optimize=False)
check(
    S,
    "constant mean shift equivariance (+5.0)",
    "translation invariance",
    maxerr(
        mc.predict(Xg)["mean"],
        gpm.GP(kn.RBF(0.3), noise=0.01, mean="zero").fit(Xg, yg, optimize=False).predict(Xg)["mean"] + 5.0,
    ),
    0.0,
    atol=1e-10,
    tier=1,
)

# ------------------------------------------------------------------ optimisers
S = "Optimisers"
rb = lambda x: (
    float((1 - x[0]) ** 2 + 100 * (x[1] - x[0] ** 2) ** 2),
    np.array([-2 * (1 - x[0]) - 400 * x[0] * (x[1] - x[0] ** 2), 200 * (x[1] - x[0] ** 2)]),
)  # noqa: E731
r = optim.lbfgs(rb, np.array([-1.2, 1.0]), max_iter=500)
check(
    S,
    "L-BFGS minimises Rosenbrock from (-1.2, 1)",
    "scipy.optimize.minimize L-BFGS-B",
    maxerr(r["x"], optimize.minimize(lambda x: rb(x)[0], [-1.2, 1.0], jac=lambda x: rb(x)[1], method="L-BFGS-B").x),
    0.0,
    atol=1e-4,
    tier=2,
)
rbnd = optim.lbfgs(rb, np.array([0.0, 0.0]), bounds=[(-2, 0.5), (-2, 2)])
check(
    S,
    "bounded L-BFGS matches SciPy L-BFGS-B at active bound x1 = 0.5",
    "scipy L-BFGS-B",
    maxerr(
        rbnd["x"],
        optimize.minimize(
            lambda x: rb(x)[0], [0.0, 0.0], jac=lambda x: rb(x)[1], method="L-BFGS-B", bounds=[(-2, 0.5), (-2, 2)]
        ).x,
    ),
    0.0,
    atol=5e-3,
    tier=2,
)
nm = optim.nelder_mead(lambda x: rb(x)[0], np.array([-1.2, 1.0]))
check(S, "Nelder-Mead minimises Rosenbrock to (1, 1)", "exact optimum (1, 1)", maxerr(nm["x"], [1.0, 1.0]), 0.0, atol=1e-4, tier=1)
check(
    S,
    "central finite-difference gradient of quadratic x'x",
    "analytic 2x",
    maxerr(optim.finite_difference_grad(lambda x: float(x @ x), np.array([1.0, -2.0])), [2.0, -4.0]),
    0.0,
    atol=1e-6,
    tier=1,
)

# ------------------------------------------------------------------ acquisition
S = "Acquisition functions"
for mu_, sd_, best in ((0.3, 0.8, 0.5), (1.0, 0.2, 0.0), (-1.0, 1.5, 0.0)):
    num = integrate.quad(
        lambda t, b_=best, m_=mu_, s_=sd_: max(b_ - t, 0) * stats.norm.pdf(t, m_, s_), mu_ - 12 * sd_, mu_ + 12 * sd_
    )[0]
    check(
        S,
        f"expected improvement closed form (mu={mu_}, sd={sd_}, best={best})",
        "scipy.integrate.quad",
        float(acq.expected_improvement(np.array([mu_]), np.array([sd_]), best)[0]),
        num,
        atol=1e-9,
        tier=1,
    )
check(S, "EI at zero std equals max(best - mu, 0)", "exact limit", float(acq.expected_improvement(np.array([0.2]), np.array([0.0]), 0.5)[0]), 0.3, atol=1e-12, tier=1)
check(
    S,
    "probability of improvement",
    "scipy.stats.norm.cdf",
    float(acq.probability_of_improvement(np.array([0.3]), np.array([0.8]), 0.5)[0]),
    float(stats.norm.cdf((0.5 - 0.3) / 0.8)),
    atol=1e-12,
    tier=1,
)
ei_diff = float(
    acq.expected_improvement(np.array([0.5]), np.array([1.0]), 0.0)[0]
    - acq.expected_improvement(np.array([0.5]), np.array([0.5]), 0.0)[0]
)
check_ge(S, "EI exploration monotonicity: EI(sd=1.0) - EI(sd=0.5) at mu=0.5, best=0", "dEI/dsigma = phi(z) > 0", ei_diff, 1e-2, tier=1)
mm = gpm.GP(kn.RBF(0.2), noise=1e-4, fit_noise=False).fit(Xg, yg, optimize=False)
x0 = np.array([0.33])
pg = mm.predict_grad(x0)
pp0 = mm.predict(x0[None, :])
gei = acq.ei_grad(pp0["mean"][0], pp0["std"][0], pg["dmean"], pg["dstd"], best=-0.9)
fd = optim.finite_difference_grad(
    lambda u: float(acq.expected_improvement(mm.predict(u[None, :])["mean"], mm.predict(u[None, :])["std"], -0.9)[0]),
    x0,
)
check(S, "analytic EI gradient through GP posterior", "central differences", maxerr(gei, fd), 0.0, atol=1e-5, tier=1)
check(
    S,
    "GP-UCB beta_t schedule (Srinivas et al. 2010) at t=10, d=2, delta=0.1",
    "exact formula",
    acq.ucb_beta(10, 2, 0.1),
    2 * math.log(2 * 100 * math.pi**2 / 0.6),
    atol=1e-12,
    tier=1,
)
check(
    S,
    "GP-UCB kappa_t = sqrt(beta_t) std multiplier",
    "Srinivas et al. (2010) Theorem 1",
    acq.ucb_kappa(10, 2, 0.1),
    math.sqrt(2 * math.log(2 * 100 * math.pi**2 / 0.6)),
    atol=1e-12,
    tier=1,
)
cand = np.linspace(0, 1, 50)[:, None]
ts = [acq.thompson_sample(mm, cand, R(k)) for k in range(200)]
ts_gap = float(abs(int(np.bincount(ts).argmax()) - int(np.argmin(mm.predict(cand)["mean"]))))
check_le(S, "Thompson sampling mode index distance from posterior mean argmin", "<= 3 grid cells", ts_gap, 3.0, tier=3)
q1 = acq.q_ei_mc(mm, cand[[38]], best=-0.9, rng=R(5), n_mc=20000)
check(
    S,
    "Monte Carlo q-EI for q = 1 matches analytic EI",
    "analytic EI",
    q1,
    float(acq.expected_improvement(mm.predict(cand[[38]])["mean"], mm.predict(cand[[38]])["std"], -0.9)[0]),
    rtol=0.05,
    tier=3,
)
q2 = acq.q_ei_mc(mm, cand[[38, 39]], best=-0.9, rng=R(5), n_mc=5000)
check_ge(S, "submodularity lower bound: q-EI(q=2) / EI(q=1) >= 0.95", "monotonicity", q2 / max(q1, 1e-12), 0.95, tier=3)
check_le(S, "submodularity upper bound: q-EI(q=2) <= 2 * EI(q=1)", "subadditivity", q2, 2.0 * q1 + 0.01, tier=3)
kg = acq.knowledge_gradient_discrete(mm, cand, cand[20], rng=R(6))
check_ge(S, "discrete knowledge gradient non-negativity", "Jensen's inequality (>= 0)", kg, -1e-9, tier=1)
mes = acq.max_value_entropy_lite(mm, cand, R(7))
check_ge(S, "max-value entropy minimum score (>= 0)", "non-negative mutual information", float(mes.min()), -1e-9, tier=1)

# ------------------------------------------------------------------ benchmarks
S = "Benchmark functions"
for nm, b in bm.CATALOG.items():
    check(S, f"{nm}: catalogued global minimum f(xmin) == fmin", "16-digit analytical / L-BFGS-B optimum", b["f"](b["xmin"]), b["fmin"], atol=1e-11, tier=1)
    rr = optimize.minimize(b["f"], np.array(b["xmin"]), bounds=b["bounds"], method="L-BFGS-B")
    check_ge(S, f"{nm}: SciPy L-BFGS-B from xmin finds no deeper minimum", "stationarity", float(rr.fun - b["fmin"]), -1e-9, tier=2)
check(
    S,
    "affine unit-cube transforms to_unit / from_unit are exact inverses",
    "exact identity",
    maxerr(bm.from_unit(bm.to_unit([2.0, 7.0], bm.CATALOG["branin"]["bounds"]), bm.CATALOG["branin"]["bounds"]), [2.0, 7.0]),
    0.0,
    atol=1e-12,
    tier=1,
)

# ------------------------------------------------------------------ BO loop
S = "The Bayesian-optimisation loop"
res = {}
for nm in ("forrester", "branin", "hartmann3"):
    b = bm.CATALOG[nm]
    r = bayesopt.optimize(b["f"], b["bounds"], n_init=5, n_iter=25, rng=R(10))
    res[nm] = r
    check_le(S, f"{nm}: EI-BO simple regret after 30 evaluations", "<= 0.1", float(r["best_y"] - b["fmin"]), 0.1, tier=3)
b = bm.CATALOG["branin"]
rs_ = [baselines.random_search(b["f"], b["bounds"], 30, R(100 + k))["best_y"] for k in range(20)]
bo_ = [bayesopt.optimize(b["f"], b["bounds"], 5, 25, R(200 + k))["best_y"] for k in range(5)]
regret_ratio = float((np.median(bo_) - b["fmin"]) / max(np.median(rs_) - b["fmin"], 1e-12))
check_le(S, "Branin (30 evals): median BO regret / median random-search regret", "<= 0.10", regret_ratio, 0.10, tier=3)
check_le(S, "Branin (30 evals): worst of 5 BO seeds minus best of 20 random searches", "<= 0.05", float(max(bo_) - min(rs_)), 0.05, tier=3)
rl = bayesopt.optimize(b["f"], b["bounds"], 5, 25, R(11), kind="lcb", beta=2.0)
check_le(S, "LCB-BO simple regret on Branin (30 evals)", "<= 0.1", float(rl["best_y"] - b["fmin"]), 0.1, tier=3)
rp = bayesopt.optimize(b["f"], b["bounds"], 5, 25, R(12), kind="pi", xi=0.05)
check_le(S, "PI-BO (xi=0.05) simple regret on Branin (30 evals)", "<= 1.0", float(rp["best_y"] - b["fmin"]), 1.0, tier=3)
rbatch = bayesopt.optimize(b["f"], b["bounds"], 5, 8, R(13), batch=3)
check(S, "batch BO (q=3, 8 batches from 5 init) evaluation count", "5 + 8 * 3 = 29", float(len(rbatch["y"])), 29.0, atol=0.0, tier=1)
check_le(S, "batch BO (q=3, local penalisation) simple regret on Branin", "<= 0.1", float(rbatch["best_y"] - b["fmin"]), 0.1, tier=3)
rn = bayesopt.optimize(bm.noisy(b["f"], 2.0, R(14)), b["bounds"], 6, 30, R(15), noisy=True)
rec = bayesopt.recommend(rn)
check_le(S, "noisy Branin (sd=2.0): true regret of posterior-mean recommendation", "<= 1.0", float(b["f"](rec["x"]) - b["fmin"]), 1.0, tier=3)
lhs_err = float(
    max(
        max(abs(a - e) for a, e in zip(sorted(np.floor(bayesopt.initial_design(9, 3, R(16))[:, j] * 9).astype(int)), range(9)))
        for j in range(3)
    )
)
check(S, "Latin hypercube stratification defect across 9 strata in 3-D", "exact LHS permutation", lhs_err, 0.0, atol=0.0, tier=1)
max_regret_step = float(np.max(np.diff(bayesopt.simple_regret(res["branin"]["y"], b["fmin"]))))
check_le(S, "maximum step change in simple regret (monotone non-increasing)", "<= 0.0", max_regret_step, 0.0, tier=1)
pred_rmse = float(np.sqrt(np.mean((bayesopt.predict_original(res["branin"], res["branin"]["X"])["mean"] - res["branin"]["y"]) ** 2)))
check_le(S, "in-sample RMSE of predict_original in physical units on Branin", "<= 0.5", pred_rmse, 0.5, tier=3)

# ------------------------------------------------------------------ baselines
S = "Baselines"
nm_reg = float(baselines.nelder_mead(b["f"], b["bounds"], rng=R(17), max_evals=60)["best_y"] - b["fmin"])
check_le(S, "Nelder-Mead simple regret on Branin (60 evals)", "<= 0.05", nm_reg, 0.05, tier=3)
cm = [baselines.cma_es(bm.sphere, bm.CATALOG["sphere3"]["bounds"], 200, R(18 + k))["best_y"] for k in range(3)]
check_le(S, "CMA-ES-lite worst-of-3 regret on 3-D sphere (200 evals)", "<= 0.05", float(max(cm)), 0.05, tier=3)
grid_reg = float(baselines.grid_search(b["f"], b["bounds"], 10)["best_y"] - b["fmin"])
check_le(S, "10 x 10 grid search simple regret on Branin", "<= 2.0", grid_reg, 2.0, tier=1)
bsf_step = float(np.max(np.diff(baselines.best_so_far(R(19).normal(size=50)))))
check_le(S, "best_so_far maximum forward step (monotone non-increasing)", "<= 0.0", bsf_step, 0.0, tier=1)

# ------------------------------------------------------------------ constraints
S = "Constrained optimisation"
check(
    S,
    "probability of feasibility P(c <= 0) for N(-0.5, 1)",
    "scipy.stats.norm.cdf(0.5)",
    float(constraints.probability_feasible(np.array([-0.5]), np.array([1.0]))[0]),
    float(stats.norm.cdf(0.5)),
    atol=1e-12,
    tier=1,
)
rc = constraints.optimize_constrained(b["f"], [lambda x: x[0] ** 2 + x[1] ** 2 - 50.0], b["bounds"], 6, 20, R(20))
check_le(S, "constrained Branin (x1^2 + x2^2 <= 50): constraint value at best_x", "<= 0.0", float(rc["best_x"][0] ** 2 + rc["best_x"][1] ** 2 - 50.0), 1e-9, tier=1)
check_le(S, "constrained Branin: simple regret of feasible recommendation", "<= 0.5", float(rc["best_y"] - b["fmin"]), 0.5, tier=3)
lt = constraints.LogTransform(1e-4, 1e-1)
check(S, "LogTransform maps geometric midpoint 10^-2.5 to 0.5", "exact log10 midpoint", lt.to_unit(10**-2.5), 0.5, atol=1e-12, tier=1)

# ------------------------------------------------------------------ multi-objective
S = "Multi-objective optimisation"
Y = np.array([[1.0, 2.0], [2.0, 1.0], [1.5, 1.5], [3.0, 3.0], [0.5, 2.5]])
pm_err = maxerr(multiobjective.pareto_mask(Y).astype(float), [1.0, 1.0, 1.0, 0.0, 1.0])
check(S, "Pareto non-dominated mask on 5-point test set", "exact dominance definition", pm_err, 0.0, atol=0.0, tier=1)
check(
    S,
    "exact 2-D hypervolume by staircase sweep",
    "analytic rectangle sum",
    multiobjective.hypervolume_2d(Y, [4, 4]),
    (4 - 0.5) * (4 - 2.5) + (4 - 1.0) * (2.5 - 2.0) + (4 - 1.5) * (2.0 - 1.5) + (4 - 2.0) * (1.5 - 1.0),
    atol=1e-12,
    tier=1,
)
Y_with_outliers = np.vstack([Y, [6.0, 6.0], [-200.0, 9.0]])
check(
    S,
    "Monte Carlo hypervolume (with dominated & out-of-ref points) matches exact 2-D value",
    "exact 2-D hypervolume",
    multiobjective.hypervolume_mc(Y_with_outliers, [4, 4], R(21), 200_000),
    multiobjective.hypervolume_2d(Y, [4, 4]),
    rtol=0.01,
    tier=3,
)
check(
    S,
    "hypervolume of ZDT1 analytical front f2 = 1 - sqrt(f1) at ref (1, 1)",
    "exact integral 2/3",
    multiobjective.hypervolume_2d(multiobjective.zdt1_front(2000), [1.0, 1.0]),
    2.0 / 3.0,
    atol=2e-3,
    tier=1,
)
pg_ = multiobjective.parego(multiobjective.zdt1, [(0, 1)] * 3, 2, 6, 20, R(22))
check_ge(S, "ParEGO hypervolume gain on ZDT1 over 20 iterations", "> 0.0", float(pg_["hv_history"][-1] - pg_["hv_history"][0]), 1e-3, tier=3)
check_ge(S, "ParEGO non-dominated Pareto set cardinality on ZDT1", ">= 4 points", float(pg_["pareto"].sum()), 4.0, tier=3)
check(
    S,
    "augmented Chebyshev scalarisation with weights (1, 0), rho = 0",
    "exact projection",
    float(multiobjective.chebyshev_scalarization(np.array([[0.3, 0.9]]), [1.0, 0.0], rho=0.0)[0]),
    0.3,
    atol=1e-12,
    tier=1,
)

# ------------------------------------------------------------------ multi-fidelity
S = "Multi-fidelity co-kriging"
Xl = np.linspace(0, 1, 11)[:, None]
Xh = np.array([[0.1], [0.37], [0.7], [0.9], [0.55]])  # includes non-nested points 0.37 and 0.55
mf_exact = multifidelity.TwoFidelityGP(noise=1e-10, fit_noise=False).fit(
    Xl, [bm.forrester_low(x) for x in Xl], Xh, [bm.forrester(x) for x in Xh], R(23)
)
check(
    S,
    "non-nested noise-free TwoFidelityGP collapses std at all high-fidelity points",
    "Kennedy & O'Hagan (2000) Schur complement",
    float(np.max(mf_exact.predict(Xh, "high")["std"])),
    0.0,
    atol=1e-4,
    tier=1,
)
mf2 = multifidelity.TwoFidelityGP().fit(Xl, [bm.forrester_low(x) for x in Xl], Xh, [bm.forrester(x) for x in Xh], R(23))
xt = np.linspace(0.05, 0.95, 19)[:, None]
err_mf = float(np.sqrt(np.mean((mf2.predict(xt)["mean"] - np.array([bm.forrester(x) for x in xt])) ** 2)))
single = gpm.GP(kn.Matern(0.3, 1.0, 2.5), noise=1e-6).fit(Xh, [bm.forrester(x) for x in Xh], rng=R(24))
err_single = float(np.sqrt(np.mean((single.predict(xt)["mean"] - np.array([bm.forrester(x) for x in xt])) ** 2)))
check_le(S, "two-fidelity co-kriging RMSE / high-only GP RMSE on Forrester", "< 1.0", err_mf / max(err_single, 1e-12), 0.75, tier=3)
rmf = multifidelity.optimize_two_fidelity(bm.forrester_low, bm.forrester, [(0, 1)], (1.0, 10.0), 80, (8, 3), R(25))
check_le(S, "cost-aware two-fidelity BO simple regret on Forrester (budget 80)", "<= 0.05", float(rmf["best_y"] - bm.CATALOG["forrester"]["fmin"]), 0.05, tier=3)
used_both = float(len({"low", "high"} & {h["fidelity"].split(" ")[0] for h in rmf["history"]}))
check(S, "number of fidelity levels queried by cost-aware acquisition", "both low and high (2)", used_both, 2.0, atol=0.0, tier=3)

# ------------------------------------------------------------------ diagnostics and forest
S = "Diagnostics and the forest surrogate"
g = R(26)
Xc = g.random((100, 2))
yc = np.sin(5 * Xc[:, 0]) + Xc[:, 1] + 0.1 * g.normal(size=100)
mcal = gpm.GP(kn.Matern([0.3, 0.3], 1, 2.5), noise=0.01).fit(Xc, yc, rng=g)
Xtt = g.random((400, 2))
ytt = np.sin(5 * Xtt[:, 0]) + Xtt[:, 1] + 0.1 * g.normal(size=400)
pc = mcal.predict(Xtt, include_noise=True)
cal = diagnostics.calibration(pc["mean"], pc["std"], ytt)
check(S, "empirical coverage of nominal 90 % GP predictive intervals (400 test points)", "nominal 0.90", cal["coverage"][0.9], 0.9, atol=0.08, tier=3)
check(S, "standardised residual standard deviation on 400 test points", "nominal 1.00", cal["z_sd"], 1.0, atol=0.25, tier=3)
med_step = float(np.max(np.diff(diagnostics.regret_summary([R(k).normal(size=30) for k in range(5)], -5.0)["median"])))
check_le(S, "regret_summary median curve maximum step (monotone non-increasing)", "<= 0.0", med_step, 0.0, tier=1)
sens = diagnostics.hyperparameter_sensitivity(
    mcal,
    Xtt[:200],
    lambda m_, U_: acq.expected_improvement(m_.predict(U_)["mean"], m_.predict(U_)["std"], float(yc.min())),
)
check(S, "hyperparameter sensitivity argmax count across 5 lengthscale multipliers", "5 multipliers", float(len(sens["argmax"])), 5.0, atol=0.0, tier=1)
rf = forest.RandomForest(n_trees=30, min_leaf=3).fit(Xc, yc, R(27))
rf_r2 = float(np.corrcoef(rf.predict(Xc)["mean"], yc)[0, 1] ** 2)
check_ge(S, "random-forest training R^2", ">= 0.90", rf_r2, 0.90, tier=3)
rf1 = forest.RandomForest(n_trees=1, min_leaf=4).fit(Xc, yc, R(27))
check_ge(S, "single-tree (B=1) SMAC within-leaf predictive std minimum (> 0)", "law of total variance", float(rf1.predict(Xc)["std"].min()), 1e-4, tier=1)
fb = forest.forest_bo(bm.branin, b["bounds"], 10, 30, R(28), n_trees=30)
rs_med_40 = float(np.median([baselines.random_search(b["f"], b["bounds"], 40, R(300 + k))["best_y"] for k in range(20)]))
check_le(S, "forest-BO Branin best_y / median random-search best_y (40 evals)", "< 1.0", float(fb["best_y"] / rs_med_40), 0.95, tier=3)

# ------------------------------------------------------------------ models and course data
S = "Course black boxes and datasets"
opt = models.reactor_optimum(13)
sci_reactor = optimize.minimize(lambda z: -models.reactor(z), [190.0, 80.0, 2.2, 350.0], bounds=models.REACTOR_BOUNDS, method="L-BFGS-B")
check(S, "reactor_optimum continuous maximum matches SciPy L-BFGS-B", "scipy L-BFGS-B", opt["y"], float(-sci_reactor.fun), atol=1e-6, tier=2)
check(S, "reactor noise-free yield at box centre (170, 60, 1.5, 250)", "exact polynomial", models.reactor([170, 60, 1.5, 250]), 74.0, atol=1e-12, tier=1)
check_ge(S, "materials phase-purity constraint violation at (0.5, 0.9, 0.9, 0.5)", "c(x) > 0 infeasible", models.materials_feasible([0.5, 0.9, 0.9, 0.5]), 0.4, tier=1)
my_val = models.materials_yield([0.65, 0.4, 0.5, 1.0])
check_ge(S, "materials noise-free yield lower bound (>= 0)", "[0, 1] range", my_val, 0.0, tier=1)
check_le(S, "materials noise-free yield upper bound (<= 1)", "[0, 1] range", my_val, 1.0, tier=1)
cat_hi, cat_lo = models.catalyst([0.9, 0.5, 0.5]), models.catalyst([0.1, 0.5, 0.5])
check_le(S, "catalyst conversion trade-off: (-conv at x1=0.9) - (-conv at x1=0.1)", "< 0 (higher conversion)", float(cat_hi[0] - cat_lo[0]), -0.1, tier=1)
check_ge(S, "catalyst cost trade-off: (cost at x1=0.9) - (cost at x1=0.1)", "> 0 (higher cost)", float(cat_hi[1] - cat_lo[1]), 0.1, tier=1)
check(S, "hyperparameter loss divergence penalty at (lr=0.08, batch=32, dropout=0.3)", "exact penalty 2.0", models.hyperparameter_loss([0.08, 32, 0.3]), 2.0, atol=1e-12, tier=1)

rc_ = pd.read_csv(datasets.path("reactor_initial.csv"), comment="#")
check(S, "reactor_initial.csv row count", "12 LHS runs", float(len(rc_)), 12.0, atol=0.0, tier=1)
check(
    S,
    "reactor_initial.csv out-of-bounds row count",
    "all within REACTOR_BOUNDS",
    float((~rc_.temperature.between(140, 200) | ~rc_.time.between(30, 90) | ~rc_.catalyst.between(0.5, 2.5) | ~rc_.stirring.between(100, 400)).sum()),
    0.0,
    atol=0.0,
    tier=1,
)
mi_ = pd.read_csv(datasets.path("materials_initial.csv"), comment="#")
feas_mismatch = float(
    np.sum(
        mi_.feasible.to_numpy()
        != (np.array([models.materials_feasible(r_) for r_ in mi_[["x1", "x2", "x3", "x4"]].to_numpy()]) <= 0)
    )
)
check(S, "materials_initial.csv feasibility-flag mismatches vs materials_feasible", "exact match", feas_mismatch, 0.0, atol=0.0, tier=1)
cp_ = pd.read_csv(datasets.path("catalyst_pareto.csv"), comment="#")
cp_pareto = float(multiobjective.pareto_mask(np.column_stack([-cp_.conversion, cp_.cost])).sum())
check_ge(S, "catalyst_pareto.csv initial Pareto front size (>= 3)", "non-trivial front", cp_pareto, 3.0, tier=1)
check_le(S, "catalyst_pareto.csv initial Pareto front size (<= 12)", "non-trivial front", cp_pareto, 12.0, tier=1)
hl_ = pd.read_csv(datasets.path("hyperparam_log.csv"), comment="#")
hl_mismatch = float(np.sum((hl_.status == "diverged") != (hl_.val_loss >= 2.0)))
check(S, "hyperparam_log.csv diverged-status mismatches vs val_loss >= 2.0", "exact match", hl_mismatch, 0.0, atol=0.0, tier=1)

# ------------------------------------------------------------------ stratified report
passed = sum(r_[6] for r_ in RESULTS)
tier_counts = {t: (sum(r_[6] for r_ in RESULTS if r_[0] == t), sum(1 for r_ in RESULTS if r_[0] == t)) for t in (1, 2, 3)}
lines = [
    "# Validation Report",
    "",
    "Generated automatically by `python docs/validate.py --strict` and executed in CI on every push.",
    "Checks are stratified into three verification tiers:",
    "",
    f"- **{TIER_LABELS[1]}**: `{tier_counts[1][0]} / {tier_counts[1][1]}` pass (machine-precision analytic derivatives, closed-form integrals, leave-one-out identities, Schur-complement co-kriging variance collapse, and exact geometry).",
    f"- **{TIER_LABELS[2]}**: `{tier_counts[2][0]} / {tier_counts[2][1]}` pass (`scikit-learn` Gaussian-process posteriors and marginal-likelihood optima; `scipy.stats` extreme-tail quantiles; `scipy.optimize` L-BFGS-B optima).",
    f"- **{TIER_LABELS[3]}**: `{tier_counts[3][0]} / {tier_counts[3][1]}` pass (fixed-seed Bayesian optimization regret bounds, multi-seed comparisons against random search, Monte Carlo hypervolume / q-EI consistency, and empirical GP interval calibration).",
    "",
    f"**Total: {passed} / {len(RESULTS)} checks pass.**",
    "",
]
for tier in (1, 2, 3):
    lines += ["", f"## {TIER_LABELS[tier]}", ""]
    tier_rows = [r_ for r_ in RESULTS if r_[0] == tier]
    for section in dict.fromkeys(r_[1] for r_ in tier_rows):
        lines += [
            f"### {section}",
            "",
            "| Check | Reference / Bound | `engbayesopt` | Target / Threshold | Result |",
            "|---|---|---:|---:|:-:|",
        ]
        for _, s_, name, ref_, v, expected, ok in tier_rows:
            if s_ == section:
                lines.append(f"| {name} | {ref_} | {v:.10g} | {expected:.10g} | {'pass' if ok else 'FAIL'} |")
        lines.append("")

Path(__file__).with_name("VALIDATION.md").write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
print(f"{passed}/{len(RESULTS)} checks pass (Tier 1: {tier_counts[1][0]}/{tier_counts[1][1]}, Tier 2: {tier_counts[2][0]}/{tier_counts[2][1]}, Tier 3: {tier_counts[3][0]}/{tier_counts[3][1]})")
if "--strict" in sys.argv and passed < len(RESULTS):
    sys.exit(1)
