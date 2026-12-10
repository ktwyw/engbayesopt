"""Validation of engbayesopt against scikit-learn, SciPy, closed forms and the theory of Bayesian
optimisation. Run: python docs/validate.py [--strict] (writes docs/VALIDATION.md).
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
)
from engbayesopt import benchmarks as bm
from engbayesopt import gp as gpm
from engbayesopt import kernels as kn
from engbayesopt import special as sf

RESULTS: list[tuple] = []


def check(section, name, reference, value, expected, rtol=0.0, atol=0.0):
    ok = bool(np.isclose(float(value), float(expected), rtol=rtol, atol=atol))
    RESULTS.append((section, name, reference, float(value), float(expected), ok))
    if not ok:
        print(f"FAIL: {section} | {name}: computed {value!r}, expected {expected!r}")


def maxerr(a, b):
    return float(np.max(np.abs(np.asarray(a, float) - np.asarray(b, float))))


def R(seed):
    return np.random.default_rng(seed)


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
    check(S, f"{nm}: covariance matrix", "scikit-learn kernels", maxerr(k(X, Y), sk(X, Y)), 0, atol=1e-12)
    check(
        S,
        f"{nm}: analytic gradient w.r.t. log hyperparameters",
        "central differences",
        kn.check_gradients(k, X),
        0,
        atol=1e-7,
    )
check(
    S,
    "periodic: covariance",
    "scikit-learn ExpSineSquared",
    maxerr(kn.Periodic(0.7, 1.1, 0.9)(X[:, :1], Y[:, :1]), 1.1 * skk.ExpSineSquared(0.7, 0.9)(X[:, :1], Y[:, :1])),
    0,
    atol=1e-12,
)
check(
    S,
    "periodic: gradient",
    "central differences",
    kn.check_gradients(kn.Periodic(0.7, 1.1, 0.9), X[:, :1]),
    0,
    atol=1e-7,
)
comp = kn.RBF(0.3) * kn.Periodic(0.5, 1, 0.7) + kn.Linear(0.5)
check(S, "sum and product kernels: gradient", "central differences", kn.check_gradients(comp, X[:, :1]), 0, atol=1e-7)
check(
    S,
    "every kernel matrix is positive semi-definite",
    "theory",
    float(min(np.linalg.eigvalsh(k(X, X)).min() for _, k, _ in pairs) > -1e-10),
    1,
)
check(
    S,
    "Matern 5/2 is smoother than Matern 1/2 (larger correlation at r = 0.5 l)",
    "theory",
    float(
        kn.Matern(1.0, 1.0, 2.5)(np.zeros((1, 1)), np.full((1, 1), 0.5))[0, 0]
        > kn.Matern(1.0, 1.0, 0.5)(np.zeros((1, 1)), np.full((1, 1), 0.5))[0, 0]
    ),
    1,
)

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
check(
    S,
    "posterior mean (fixed hyperparameters)",
    "scikit-learn GaussianProcessRegressor",
    maxerr(p["mean"], mu),
    0,
    atol=1e-9,
)
check(
    S,
    "posterior std (latent, without noise)",
    "scikit-learn",
    maxerr(p["std"], np.sqrt(np.maximum(sd**2 - 0.01, 0))),
    0,
    atol=1e-9,
)
check(
    S,
    "posterior std (with observation noise)",
    "scikit-learn",
    maxerr(m.predict(Xt, include_noise=True)["std"], sd),
    0,
    atol=1e-9,
)
check(
    S,
    "log marginal likelihood",
    "scikit-learn",
    m.log_marginal_likelihood(),
    float(sk.log_marginal_likelihood()),
    atol=1e-7,
)
p0 = np.r_[m.kernel.params, [m.log_noise]]
f0, gr = m.lml_and_grad(p0)
check(
    S,
    "gradient of the log marginal likelihood (kernel and noise)",
    "central differences",
    maxerr(gr, optim.finite_difference_grad(lambda q: m.lml_and_grad(q)[0], p0)),
    0,
    atol=1e-6,
)
m2 = gpm.GP(kn.RBF([1.0, 1.0], 1.0), noise=0.01, mean="zero").fit(X, y, n_starts=5, rng=R(2))
sk2 = GaussianProcessRegressor(
    skk.ConstantKernel(1.0) * skk.RBF([1.0, 1.0]) + skk.WhiteKernel(0.01), n_restarts_optimizer=5, random_state=0
).fit(X, y)
check(
    S,
    "fitted hyperparameters maximise the marginal likelihood as well as scikit-learn's optimiser",
    "scikit-learn n_restarts_optimizer=5",
    m2.log_marginal_likelihood(),
    float(sk2.log_marginal_likelihood_value_),
    atol=1e-6,
)
h = m2.hyperparameters()
check(
    S,
    "fitted lengthscales agree",
    "scikit-learn",
    maxerr([h["lengthscale_0"], h["lengthscale_1"]], sk2.kernel_.k1.k2.length_scale),
    0,
    atol=1e-3,
)
Xg = np.linspace(0, 1, 8)[:, None]
yg = np.sin(2 * np.pi * Xg[:, 0])
mi = gpm.GP(kn.RBF(0.3), noise=1e-10, mean="zero", fit_noise=False).fit(Xg, yg, optimize=False)
check(S, "noise-free GP interpolates the data", "theory", maxerr(mi.predict(Xg)["mean"], yg), 0, atol=1e-6)
check(S, "... with zero posterior variance at the data", "theory", float(np.max(mi.predict(Xg)["std"])), 0, atol=1e-4)
far = mi.predict(np.array([[10.0]]))
check(
    S,
    "far from the data the posterior returns to the prior (mean 0, variance s^2)",
    "theory",
    abs(far["mean"][0]) + abs(far["var"][0] - 1.0),
    0,
    atol=1e-6,
)
loo = m2.loo()
refit = np.array(
    [
        gpm.GP(m2.kernel.copy(), noise=m2.noise, mean="zero", fit_noise=False)
        .fit(np.delete(X, i, 0), np.delete(y, i), optimize=False)
        .predict(X[i : i + 1])["mean"][0]
        for i in range(12)
    ]
)
check(
    S,
    "leave-one-out means from the closed form equal explicit refits",
    "Rasmussen & Williams 5.4.2",
    maxerr(loo["mean"], refit),
    0,
    atol=1e-8,
)
smp = m2.sample(Xt, 4000, R(3))
pp = m2.predict(Xt)
check(
    S,
    "posterior samples: mean and std match the predictive distribution",
    "sampling",
    maxerr(smp.mean(0), pp["mean"]) + maxerr(smp.std(0), pp["std"]),
    0,
    atol=0.03,
)
mc = gpm.GP(kn.RBF(0.3), noise=0.01).fit(Xg, yg + 5.0, optimize=False)
check(
    S,
    "constant mean: the sample mean is subtracted and added back",
    "definition",
    maxerr(
        mc.predict(Xg)["mean"],
        gpm.GP(kn.RBF(0.3), noise=0.01, mean="zero").fit(Xg, yg, optimize=False).predict(Xg)["mean"] + 5.0,
    ),
    0,
    atol=1e-10,
)
# Analytic spatial gradients GP.predict_grad across kernel families
_gx_pt = np.array([0.42, 0.67])
_gx_max = 0.0
for _k_test in (
    kn.RBF([0.3, 0.6], 1.4),
    kn.Matern(0.4, 1.1, 0.5),
    kn.Matern([0.3, 0.5], 1.2, 1.5),
    kn.Matern([0.35, 0.55], 1.3, 2.5),
    kn.RationalQuadratic(0.4, 1.2, 0.9),
    kn.Periodic(0.6, 1.1, 0.8),
    kn.Linear(0.7, center=0.3),
    kn.RBF(0.4, 0.8) * kn.Periodic(0.7, 1.0, 0.9) + kn.Linear(0.3),
):
    _mg = gpm.GP(_k_test, noise=0.02, fit_noise=False).fit(X, y, optimize=False)
    _pg = _mg.predict_grad(_gx_pt)
    _fd_m = optim.finite_difference_grad(lambda z, _m=_mg: float(_m.predict(z[None, :])["mean"][0]), _gx_pt)
    _fd_s = optim.finite_difference_grad(lambda z, _m=_mg: float(_m.predict(z[None, :])["std"][0]), _gx_pt)
    _gx_max = max(_gx_max, maxerr(_pg["dmean"], _fd_m), maxerr(_pg["dstd"], _fd_s))
check(
    S,
    "analytic spatial gradients predict_grad (mean and std across all kernels)",
    "central differences",
    _gx_max,
    0,
    atol=1e-7,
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
    0,
    atol=1e-4,
)
rbnd = optim.lbfgs(rb, np.array([0.0, 0.0]), bounds=[(-2, 0.5), (-2, 2)])
check(
    S,
    "L-BFGS with bounds respects them and finds the constrained optimum",
    "scipy L-BFGS-B",
    maxerr(
        rbnd["x"],
        optimize.minimize(
            lambda x: rb(x)[0], [0.0, 0.0], jac=lambda x: rb(x)[1], method="L-BFGS-B", bounds=[(-2, 0.5), (-2, 2)]
        ).x,
    ),
    0,
    atol=1e-6,
)
nm = optim.nelder_mead(lambda x: rb(x)[0], np.array([-1.2, 1.0]))
check(S, "Nelder-Mead minimises Rosenbrock", "scipy Nelder-Mead", maxerr(nm["x"], [1, 1]), 0, atol=1e-4)
check(
    S,
    "finite-difference gradient of a quadratic",
    "analytic",
    maxerr(optim.finite_difference_grad(lambda x: float(x @ x), np.array([1.0, -2.0])), [2, -4]),
    0,
    atol=1e-6,
)

# ------------------------------------------------------------------ acquisition
S = "Acquisition functions"
for mu_, sd_, best in ((0.3, 0.8, 0.5), (1.0, 0.2, 0.0), (-1.0, 1.5, 0.0)):
    num = integrate.quad(
        lambda t, b_=best, m_=mu_, s_=sd_: max(b_ - t, 0) * stats.norm.pdf(t, m_, s_), mu_ - 12 * sd_, mu_ + 12 * sd_
    )[0]
    check(
        S,
        f"expected improvement closed form (mu {mu_}, sd {sd_}, best {best})",
        "numerical integration",
        float(acq.expected_improvement(np.array([mu_]), np.array([sd_]), best)[0]),
        num,
        atol=1e-9,
    )
check(
    S,
    "EI at zero std is max(best - mu, 0)",
    "limit",
    float(acq.expected_improvement(np.array([0.2]), np.array([0.0]), 0.5)[0]),
    0.3,
    atol=1e-12,
)
check(
    S,
    "probability of improvement",
    "normal cdf",
    float(acq.probability_of_improvement(np.array([0.3]), np.array([0.8]), 0.5)[0]),
    float(stats.norm.cdf((0.5 - 0.3) / 0.8)),
    atol=1e-12,
)
check(
    S,
    "EI increases with std at fixed mean (exploration bonus)",
    "theory",
    float(
        acq.expected_improvement(np.array([0.5]), np.array([1.0]), 0.0)[0]
        > acq.expected_improvement(np.array([0.5]), np.array([0.5]), 0.0)[0]
    ),
    1,
)
check(
    S,
    "log_norm_cdf and mills_ratio agree with SciPy in the far left tail (z = -15)",
    "scipy.stats.norm",
    max(
        abs(sf.log_norm_cdf(-15.0) - float(stats.norm.logcdf(-15.0))),
        abs(sf.mills_ratio(-15.0) - float(stats.norm.pdf(-15.0) / stats.norm.cdf(-15.0))),
    ),
    0,
    atol=1e-11,
)
mm = gpm.GP(kn.RBF(0.2), noise=1e-4, fit_noise=False).fit(Xg, yg, optimize=False)
x0 = np.array([0.78])
pg = mm.predict_grad(x0)
ei0 = float(acq.expected_improvement(np.array([pg["mean"]]), np.array([pg["std"]]), best=-0.9)[0])
gei = acq.ei_grad(pg["mean"], pg["std"], pg["dmean"], pg["dstd"], best=-0.9)
fd_ei = optim.finite_difference_grad(
    lambda u: float(acq.expected_improvement(mm.predict(u[None, :])["mean"], mm.predict(u[None, :])["std"], -0.9)[0]),
    x0,
)
check(
    S,
    "gradient of EI through the GP (at a non-degenerate point with EI > 0.01)",
    "central differences",
    maxerr(gei, fd_ei) if (ei0 > 0.01 and abs(gei[0]) > 0.05) else 1.0,
    0,
    atol=1e-5,
)
x0_pi = np.array([0.68])
pg_pi = mm.predict_grad(x0_pi)
gpi = acq.pi_grad(pg_pi["mean"], pg_pi["std"], pg_pi["dmean"], pg_pi["dstd"], best=-0.9)
fd_pi = optim.finite_difference_grad(
    lambda u: float(
        acq.probability_of_improvement(mm.predict(u[None, :])["mean"], mm.predict(u[None, :])["std"], -0.9)[0]
    ),
    x0_pi,
)
check(
    S,
    "gradient of PI through the GP (at a non-degenerate point)",
    "central differences",
    maxerr(gpi, fd_pi) if abs(gpi[0]) > 0.05 else 1.0,
    0,
    atol=1e-5,
)
glcb = acq.lcb_grad(pg["dmean"], pg["dstd"], beta=2.0)
fd_lcb = optim.finite_difference_grad(
    lambda u: float(acq.lower_confidence_bound(mm.predict(u[None, :])["mean"], mm.predict(u[None, :])["std"], 2.0)[0]),
    x0,
)
check(S, "gradient of LCB through the GP", "central differences", maxerr(glcb, fd_lcb), 0, atol=1e-5)
check(
    S,
    "UCB beta schedule (Srinivas) at t = 10, d = 2, delta = 0.1",
    "formula",
    acq.ucb_beta(10, 2, 0.1),
    2 * math.log(2 * 100 * math.pi**2 / 0.6),
    atol=1e-12,
)
cand = np.linspace(0, 1, 50)[:, None]
ts = [acq.thompson_sample(mm, cand, R(k)) for k in range(200)]
check(
    S,
    "Thompson sampling concentrates near the posterior minimum (mode of chosen indices within 3 of argmin mean)",
    "theory",
    float(abs(int(np.bincount(ts).argmax()) - int(np.argmin(mm.predict(cand)["mean"]))) <= 3),
    1,
)
q1 = acq.q_ei_mc(mm, cand[[38]], best=-0.9, rng=R(5), n_mc=20000)
ei_q1 = float(acq.expected_improvement(mm.predict(cand[[38]])["mean"], mm.predict(cand[[38]])["std"], -0.9)[0])
check(
    S,
    "q-EI by Monte Carlo for a batch of one equals EI (non-zero EI > 0.01)",
    "consistency",
    q1 if ei_q1 > 0.01 else -1.0,
    ei_q1,
    rtol=0.05,
)
q2 = acq.q_ei_mc(mm, cand[[38, 39]], best=-0.9, rng=R(5), n_mc=20000)
ei_q2 = float(acq.expected_improvement(mm.predict(cand[[39]])["mean"], mm.predict(cand[[39]])["std"], -0.9)[0])
check(
    S,
    "q-EI of two nearby points is at least max(EI_1, EI_2) and at most EI_1 + EI_2",
    "theory",
    float(q2 >= 0.95 * max(ei_q1, ei_q2) and q2 <= 1.05 * (ei_q1 + ei_q2) and q1 > 0.01),
    1,
)
kg = acq.knowledge_gradient_discrete(mm, cand, cand[20], rng=R(6))
check(S, "discrete knowledge gradient is non-negative", "theory", float(kg >= -1e-9), 1)
mes = acq.max_value_entropy_lite(mm, cand, R(7))
check(
    S,
    "max-value entropy scores are finite and non-negative",
    "definition",
    float(np.all(np.isfinite(mes)) and mes.min() >= -1e-9),
    1,
)

# ------------------------------------------------------------------ benchmarks
S = "Benchmark functions"
for nm, b in bm.CATALOG.items():
    check(S, f"{nm}: catalogued minimum", "literature values", b["f"](b["xmin"]), b["fmin"], atol=2e-4)
    rr = optimize.minimize(b["f"], np.array(b["xmin"]), bounds=b["bounds"], method="L-BFGS-B")
    check(
        S,
        f"{nm}: the catalogued minimiser is a local minimum",
        "scipy L-BFGS-B refinement",
        float(rr.fun >= b["fmin"] - 1e-4),
        1,
    )
check(
    S,
    "unit-cube transforms are inverses",
    "definition",
    maxerr(
        bm.from_unit(bm.to_unit([2.0, 7.0], bm.CATALOG["branin"]["bounds"]), bm.CATALOG["branin"]["bounds"]), [2.0, 7.0]
    ),
    0,
    atol=1e-12,
)

# ------------------------------------------------------------------ BO loop
S = "The Bayesian-optimisation loop"
res = {}
for nm in ("forrester", "branin", "hartmann3"):
    b = bm.CATALOG[nm]
    r = bayesopt.optimize(b["f"], b["bounds"], n_init=5, n_iter=25, rng=R(10))
    res[nm] = r
    check(
        S,
        f"{nm}: EI-BO with 30 evaluations reaches regret < 0.1",
        "benchmark optimum",
        float(r["best_y"] - b["fmin"]),
        0,
        atol=0.1,
    )
b = bm.CATALOG["branin"]
rs_ = [baselines.random_search(b["f"], b["bounds"], 30, R(100 + k))["best_y"] for k in range(20)]
bo_ = [bayesopt.optimize(b["f"], b["bounds"], 5, 25, R(200 + k))["best_y"] for k in range(5)]
check(
    S,
    "Branin, 30 evaluations: BO's median regret is below a tenth of random search's",
    "comparison over seeds",
    float(np.median(bo_) - b["fmin"] < 0.1 * (np.median(rs_) - b["fmin"])),
    1,
)
check(
    S,
    "BO over 5 seeds never does worse than the best of 20 random searches",
    "comparison",
    float(max(bo_) <= min(rs_) + 0.05),
    1,
)
rl = bayesopt.optimize(b["f"], b["bounds"], 5, 20, R(11), kind="lcb", beta=2.0)
check(S, "LCB-BO also converges on Branin (regret < 0.1)", "benchmark", float(rl["best_y"] - b["fmin"]), 0, atol=0.1)
rp = bayesopt.optimize(b["f"], b["bounds"], 5, 25, R(12), kind="pi", xi=0.05)
check(
    S, "PI-BO (xi = 0.05) converges on Branin (regret < 1)", "benchmark", float(rp["best_y"] - b["fmin"]), 0, atol=1.0
)
rbatch = bayesopt.optimize(b["f"], b["bounds"], 5, 8, R(13), batch=3)
check(
    S,
    "batch BO (q = 3, local penalisation) evaluates 5 + 24 points and converges (regret < 0.1)",
    "benchmark",
    float(len(rbatch["y"]) == 29 and rbatch["best_y"] - b["fmin"] < 0.1),
    1,
)
rn = bayesopt.optimize(bm.noisy(b["f"], 2.0, R(14)), b["bounds"], 6, 30, R(15), noisy=True)
rec = bayesopt.recommend(rn)
check(
    S,
    "noisy Branin (sd 2): the recommended point (smallest posterior mean) has true regret < 1",
    "benchmark",
    float(b["f"](rec["x"]) - b["fmin"]),
    0,
    atol=1.0,
)
check(
    S,
    "the initial design is a Latin hypercube",
    "definition",
    float(
        all(
            sorted(np.floor(bayesopt.initial_design(9, 3, R(16))[:, j] * 9).astype(int)) == list(range(9))
            for j in range(3)
        )
    ),
    1,
)
check(
    S,
    "simple regret is non-increasing",
    "definition",
    float(np.all(np.diff(bayesopt.simple_regret(res["branin"]["y"], b["fmin"])) <= 0)),
    1,
)
check(
    S,
    "predictions in original units reproduce the observed values at the data (noise-free, up to fitted noise)",
    "consistency",
    float(
        np.sqrt(
            np.mean((bayesopt.predict_original(res["branin"], res["branin"]["X"])["mean"] - res["branin"]["y"]) ** 2)
        )
        < 0.5
    ),
    1,
)

# ------------------------------------------------------------------ baselines
S = "Baselines"
check(
    S,
    "Nelder-Mead reaches the Branin optimum in 60 evaluations from a random start",
    "benchmark",
    float(baselines.nelder_mead(b["f"], b["bounds"], rng=R(17), max_evals=60)["best_y"] - b["fmin"] < 0.05),
    1,
)
cm = [baselines.cma_es(bm.sphere, bm.CATALOG["sphere3"]["bounds"], 200, R(18 + k))["best_y"] for k in range(3)]
check(
    S, "CMA-ES-lite minimises the sphere to < 0.05 in 200 evaluations (3 seeds)", "benchmark", float(max(cm) < 0.05), 1
)
_cf = bm.counted(bm.sphere)
baselines.cma_es(_cf, bm.CATALOG["sphere3"]["bounds"], 25, R(19))
check(S, "CMA-ES-lite strictly respects n_evals calls to f (25)", "budget", float(_cf.count), 25.0)
_nmf = bm.counted(b["f"])
baselines.nelder_mead(_nmf, b["bounds"], rng=R(17), max_evals=60, n_restarts=3)
check(S, "restarted Nelder-Mead strictly respects max_evals (60)", "budget", float(_nmf.count <= 60), 1)
check(
    S,
    "grid search 10 x 10 on Branin",
    "exhaustive",
    float(baselines.grid_search(b["f"], b["bounds"], 10)["best_y"] - b["fmin"] < 2.0),
    1,
)
check(
    S,
    "best-so-far curve is monotone",
    "definition",
    float(np.all(np.diff(baselines.best_so_far(R(19).normal(size=50))) <= 0)),
    1,
)

# ------------------------------------------------------------------ constraints
S = "Constrained optimisation"
check(
    S,
    "probability of feasibility",
    "normal cdf",
    float(constraints.probability_feasible(np.array([-0.5]), np.array([1.0]))[0]),
    float(stats.norm.cdf(0.5)),
    atol=1e-12,
)
rc = constraints.optimize_constrained(b["f"], [lambda x: x[0] ** 2 + x[1] ** 2 - 50.0], b["bounds"], 6, 20, R(20))
check(
    S,
    "constrained Branin (x1^2 + x2^2 <= 50): the best point is feasible",
    "constraint",
    float(rc["best_x"][0] ** 2 + rc["best_x"][1] ** 2 <= 50.0 + 1e-6),
    1,
)
check(
    S,
    "... and within 0.5 of the constrained optimum 0.3979 (the global optimum at (pi, 2.275) is feasible)",
    "benchmark",
    float(rc["best_y"] - b["fmin"]),
    0,
    atol=0.5,
)
lt = constraints.LogTransform(1e-4, 1e-1)
check(
    S,
    "log transform maps 1e-2.5 to the middle of the unit interval",
    "definition",
    lt.to_unit(10**-2.5),
    0.5,
    atol=1e-12,
)
rc_inf = constraints.optimize_constrained(
    b["f"], [lambda x: (x[0] - 3.0) ** 2 + (x[1] - 2.5) ** 2 - 4.0], b["bounds"], 6, 16, R(21)
)
check(
    S,
    "infeasible-start constrained BO locates the feasible region via pure PF (Gardner et al. 2014)",
    "Gardner et al. (2014)",
    float(rc_inf["feasible"].any()),
    1,
)

# ------------------------------------------------------------------ multi-objective
S = "Multi-objective optimisation"
Y = np.array([[1.0, 2.0], [2.0, 1.0], [1.5, 1.5], [3.0, 3.0], [0.5, 2.5]])
check(
    S, "Pareto mask", "definition", float(multiobjective.pareto_mask(Y).tolist() == [True, True, True, False, True]), 1
)
check(
    S,
    "2-D hypervolume exact",
    "geometry",
    multiobjective.hypervolume_2d(Y, [4, 4]),
    (4 - 0.5) * (4 - 2.5) + (4 - 1.0) * (2.5 - 2.0) + (4 - 1.5) * (2.0 - 1.5) + (4 - 2.0) * (1.5 - 1.0),
    atol=1e-12,
)
check(
    S,
    "Monte Carlo hypervolume agrees with the exact value",
    "sampling",
    multiobjective.hypervolume_mc(Y, [4, 4], R(21), 200_000),
    multiobjective.hypervolume_2d(Y, [4, 4]),
    rtol=0.01,
)
check(
    S,
    "hypervolume of the ZDT1 front with ref (1, 1)",
    "exact integral 2/3",
    multiobjective.hypervolume_2d(multiobjective.zdt1_front(2000), [1.0, 1.0]),
    2.0 / 3.0,
    atol=2e-3,
)
pg_ = multiobjective.parego(multiobjective.zdt1, [(0, 1)] * 3, 2, 6, 20, R(22))
check(
    S,
    "ParEGO on ZDT1: hypervolume increases over iterations",
    "progress",
    float(pg_["hv_history"][-1] > pg_["hv_history"][0]),
    1,
)
check(S, "ParEGO: the Pareto set has several points", "progress", float(pg_["pareto"].sum() >= 4), 1)
pg_cat = multiobjective.parego(models.catalyst, models.CATALYST_BOUNDS, 2, 6, 14, R(22))
check(
    S,
    "ParEGO with negative objectives (catalyst): default reference strictly dominates all points and HV grows",
    "sign-safe reference",
    float(np.all(pg_cat["ref"] > pg_cat["Y"].max(axis=0)) and pg_cat["hv_history"][-1] > pg_cat["hv_history"][0]),
    1,
)
check(
    S,
    "Chebyshev scalarisation with weights (1, 0) reduces to the first objective (plus rho term)",
    "definition",
    float(multiobjective.chebyshev_scalarization(np.array([[0.3, 0.9]]), [1.0, 0.0], rho=0.0)[0]),
    0.3,
    atol=1e-12,
)

# ------------------------------------------------------------------ multi-fidelity
S = "Multi-fidelity"
Xl = np.linspace(0, 1, 11)[:, None]
Xh = np.array([[0.1], [0.4], [0.7], [0.9], [0.55]])
mf2 = multifidelity.TwoFidelityGP().fit(Xl, [bm.forrester_low(x) for x in Xl], Xh, [bm.forrester(x) for x in Xh], R(23))
xt = np.linspace(0.05, 0.95, 19)[:, None]
err_mf = float(np.sqrt(np.mean((mf2.predict(xt)["mean"] - np.array([bm.forrester(x) for x in xt])) ** 2)))
single = gpm.GP(kn.Matern(0.3, 1.0, 2.5), noise=1e-6).fit(Xh, [bm.forrester(x) for x in Xh], rng=R(24))
err_single = float(np.sqrt(np.mean((single.predict(xt)["mean"] - np.array([bm.forrester(x) for x in xt])) ** 2)))
check(
    S,
    "two-fidelity GP on Forrester predicts the high fidelity better than a GP on the 5 high-fidelity points alone",
    "Forrester et al. (2007)",
    float(err_mf < err_single),
    1,
)
rmf = multifidelity.optimize_two_fidelity(bm.forrester_low, bm.forrester, [(0, 1)], (1.0, 10.0), 70, (8, 3), R(25))
check(
    S,
    "cost-aware two-fidelity BO finds the Forrester minimum within 0.05 under a budget of 70",
    "benchmark",
    float(rmf["best_y"] - bm.CATALOG["forrester"]["fmin"]),
    0,
    atol=0.05,
)
check(
    S,
    "... using both fidelities and staying strictly within budget (spent <= 70)",
    "strategy & budget",
    float({"low", "high"} <= {h["fidelity"].split(" ")[0] for h in rmf["history"]} and rmf["spent"] <= 70.0),
    1,
)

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
check(
    S,
    "a well-specified GP's 90 % intervals cover about 90 % of new points",
    "calibration",
    cal["coverage"][0.9],
    0.9,
    atol=0.08,
)
check(S, "... standardised residuals have SD near 1", "calibration", cal["z_sd"], 1.0, atol=0.3)
check(
    S,
    "regret summary median is non-increasing",
    "definition",
    float(np.all(np.diff(diagnostics.regret_summary([R(k).normal(size=30) for k in range(5)], -5.0)["median"]) <= 0)),
    1,
)
sens = diagnostics.hyperparameter_sensitivity(
    mcal,
    Xtt[:200],
    lambda m_, U_: acq.expected_improvement(m_.predict(U_)["mean"], m_.predict(U_)["std"], float(yc.min())),
)
check(S, "hyperparameter sensitivity returns one argmax per scale", "definition", len(sens["argmax"]), 5)
m_rq = gpm.GP(kn.RationalQuadratic(0.3, 1.0, 1.0) + kn.Linear(0.2), noise=0.01, fit_noise=False).fit(
    Xc[:20], yc[:20], optimize=False
)
sens_rq = diagnostics.hyperparameter_sensitivity(
    m_rq,
    Xtt[:50],
    lambda m_, U_: acq.expected_improvement(m_.predict(U_)["mean"], m_.predict(U_)["std"], float(yc[:20].min())),
)
check(
    S,
    "hyperparameter sensitivity works on composite kernels (RationalQuadratic + Linear)",
    "generalisation",
    len(sens_rq["argmax"]),
    5,
)
rf = forest.RandomForest(n_trees=30, min_leaf=3).fit(Xc, yc, R(27))
check(
    S,
    "random forest fits the training data (R2 > 0.9)",
    "surrogate",
    float(np.corrcoef(rf.predict(Xc)["mean"], yc)[0, 1] ** 2 > 0.9),
    1,
)
check(
    S,
    "forest uncertainty (between-tree spread) is positive and finite at the data; far outside it collapses (all trees share a leaf)",
    "bootstrap spread",
    float(
        np.all(np.isfinite(rf.predict(Xc)["std"]))
        and rf.predict(Xc)["std"].max() > 0
        and rf.predict(np.array([[2.0, 2.0]]))["std"][0] <= rf.predict(Xc)["std"].max()
    ),
    1,
)
fb = forest.forest_bo(bm.branin, b["bounds"], 10, 30, R(28), n_trees=30)
check(
    S,
    "forest-BO on Branin beats random search with the same 40 evaluations (median of 20)",
    "comparison",
    float(
        fb["best_y"]
        < np.median([baselines.random_search(b["f"], b["bounds"], 40, R(300 + k))["best_y"] for k in range(20)])
    ),
    1,
)

# ------------------------------------------------------------------ models and course data
S = "Course black boxes and data"
opt = models.reactor_optimum(13)
check(S, "reactor optimum (grid, noise free) is above 80", "generator", float(opt["y"] > 80), 1)
check(S, "reactor at the centre of the box", "generator", models.reactor([170, 60, 1.5, 250]), 74.0, atol=1e-9)
check(
    S,
    "materials constraint is violated at high temperature and time",
    "generator",
    float(models.materials_feasible([0.5, 0.9, 0.9, 0.5]) > 0),
    1,
)
check(S, "materials yield in [0, 1]", "generator", float(0 <= models.materials_yield([0.65, 0.4, 0.5, 1.0]) <= 1), 1)
check(
    S,
    "catalyst objectives trade off: higher loading raises conversion and cost",
    "generator",
    float(
        models.catalyst([0.9, 0.5, 0.5])[0] < models.catalyst([0.1, 0.5, 0.5])[0]
        and models.catalyst([0.9, 0.5, 0.5])[1] > models.catalyst([0.1, 0.5, 0.5])[1]
    ),
    1,
)
check(
    S,
    "hyperparameter loss diverges for large learning rate and small batch",
    "generator",
    models.hyperparameter_loss([0.08, 32, 0.3]),
    2.0,
)
rc_ = pd.read_csv(datasets.path("reactor_initial.csv"), comment="#")
check(
    S,
    "reactor_initial.csv: 12 runs inside the bounds",
    "generator",
    float(len(rc_) == 12 and rc_.temperature.between(140, 200).all() and rc_.stirring.between(100, 400).all()),
    1,
)
mi_ = pd.read_csv(datasets.path("materials_initial.csv"), comment="#")
check(
    S,
    "materials_initial.csv: feasibility flag agrees with the constraint",
    "generator",
    float(
        np.all(
            mi_.feasible.to_numpy()
            == (np.array([models.materials_feasible(r_) for r_ in mi_[["x1", "x2", "x3", "x4"]].to_numpy()]) <= 0)
        )
    ),
    1,
)
cp_ = pd.read_csv(datasets.path("catalyst_pareto.csv"), comment="#")
check(
    S,
    "catalyst_pareto.csv: the Pareto set of 25 runs has between 3 and 12 points",
    "generator",
    float(3 <= multiobjective.pareto_mask(np.column_stack([-cp_.conversion, cp_.cost])).sum() <= 12),
    1,
)
hl_ = pd.read_csv(datasets.path("hyperparam_log.csv"), comment="#")
check(
    S,
    "hyperparam_log.csv: diverged trials are exactly those with loss 2.0",
    "generator",
    float(np.all((hl_.status == "diverged") == (hl_.val_loss >= 2.0))),
    1,
)

# ------------------------------------------------------------------ report
passed = sum(r_[5] for r_ in RESULTS)
lines = [
    "# Validation report",
    "",
    "Generated by `python docs/validate.py`; rerun in CI on every push. Checks compare engbayesopt with scikit-learn",
    "(kernels, GP posteriors, marginal likelihood and its optimum), SciPy (optimisers, distributions, benchmark minima,",
    "numerical integrals), closed forms (expected improvement, hypervolume) and the behaviour of the algorithms",
    "(convergence on benchmarks, regret against random search, calibration).",
    "",
    f"**{passed} / {len(RESULTS)} checks pass.**",
    "",
]
for section in dict.fromkeys(r_[0] for r_ in RESULTS):
    lines += [
        "",
        f"## {section}",
        "",
        "| Check | Reference | engbayesopt | Expected | Result |",
        "|---|---|---|---|:-:|",
    ]
    for s_, name, ref_, v, expected, ok in RESULTS:
        if s_ == section:
            lines.append(f"| {name} | {ref_} | {v:.10g} | {expected:.10g} | {'pass' if ok else 'FAIL'} |")
Path(__file__).with_name("VALIDATION.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"{passed}/{len(RESULTS)} checks pass")
if "--strict" in sys.argv and passed < len(RESULTS):
    sys.exit(1)
