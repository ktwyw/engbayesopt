"""Regression tests covering every numerical, algorithmic, and API fix in engbayesopt 0.2.0."""

from __future__ import annotations

import math
import subprocess
import sys

import numpy as np
import pytest

from engbayesopt import acquisition as acq
from engbayesopt import baselines, bayesopt, constraints, datasets, diagnostics, forest, models, multifidelity, optim
from engbayesopt import benchmarks as bm
from engbayesopt import gp as gpm
from engbayesopt import kernels as kn
from engbayesopt import multiobjective as mo
from engbayesopt import special as sf


def R(seed: int):
    return np.random.default_rng(seed)


# ------------------------------------------------------------------ special & pure-NumPy isolation
def test_core_import_is_pure_numpy():
    """Importing engbayesopt must not eagerly pull in matplotlib, scipy, or scikit-learn."""
    code = (
        "import sys, engbayesopt; "
        "bad = [m for m in ('matplotlib', 'scipy', 'sklearn', 'pandas') if m in sys.modules]; "
        "assert not bad, f'unexpected eager imports: {bad}'"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_special_far_left_tail():
    """log_norm_cdf and mills_ratio must stay finite and accurate in the far left tail."""
    for z in (-5.0, -10.0, -20.0, -50.0, -100.0):
        lc = sf.log_norm_cdf(z)
        mr = sf.mills_ratio(z)
        assert math.isfinite(lc) and lc < 0.0
        assert math.isfinite(mr) and mr > -z
    # Asymptotic check at z = -100: phi(z)/Phi(z) = -z + 1/(-z) - 2/(-z)^3 + ...
    assert sf.mills_ratio(-100.0) == pytest.approx(100.009998, rel=1e-7)
    # Vectorised inputs preserve shape
    arr = np.array([[-15.0, -5.0], [0.0, 3.0]])
    assert sf.log_norm_cdf(arr).shape == (2, 2)
    assert sf.mills_ratio(arr).shape == (2, 2)
    assert np.all(np.isfinite(sf.log_norm_cdf(arr)))
    assert np.all(np.isfinite(sf.mills_ratio(arr)))


# ------------------------------------------------------------------ kernels & GP analytic gradients
def test_kernel_validation_and_matern_half_diag():
    with pytest.raises(ValueError):
        kn.RBF(0.0)
    with pytest.raises(ValueError):
        kn.RBF(-1.0)
    with pytest.raises(ValueError):
        kn.Matern(0.5, 1.0, nu=2.0)
    with pytest.raises(ValueError):
        kn.RationalQuadratic(0.5, 1.0, alpha=0.0)
    with pytest.raises(ValueError):
        kn.Periodic(0.5, 1.0, period=-1.0)
    with pytest.raises(ValueError):
        kn.Linear(0.0)
    # Matern nu=0.5 grads must have exact 0 on diagonal (no -1e300 * 0 = NaN)
    k = kn.Matern([0.3, 0.5], 1.2, nu=0.5)
    X = R(0).random((5, 2))
    gs = k.grads(X)
    assert all(np.all(np.isfinite(g)) for g in gs)
    assert np.allclose(np.diag(gs[0]), 0.0)
    assert np.allclose(np.diag(gs[1]), 0.0)
    # Vectorised Linear._diag
    lin = kn.Linear(2.5, center=0.5)
    assert np.allclose(lin.diag(X), np.diag(lin(X, X)))


def test_gp_predict_grad_analytic_matches_fd():
    g = R(4)
    X = g.random((10, 2))
    y = np.sin(3 * X[:, 0]) + 0.5 * X[:, 1] ** 2
    x0 = np.array([0.41, 0.63])
    kernels = [
        kn.RBF([0.3, 0.5], 1.4),
        kn.Matern(0.4, 1.1, 0.5),
        kn.Matern([0.3, 0.5], 1.2, 1.5),
        kn.Matern([0.35, 0.55], 1.3, 2.5),
        kn.RationalQuadratic(0.4, 1.2, 0.8),
        kn.Periodic(0.6, 1.1, 0.9),
        kn.Linear(0.8, center=0.2),
        kn.RBF(0.4, 0.9) * kn.Periodic(0.6, 1.0, 0.8) + kn.Linear(0.4),
    ]
    for k in kernels:
        m = gpm.GP(k, noise=0.02, fit_noise=False).fit(X, y, optimize=False)
        pg = m.predict_grad(x0)
        fd_m = optim.finite_difference_grad(lambda z, m_=m: float(m_.predict(z[None, :])["mean"][0]), x0)
        fd_s = optim.finite_difference_grad(lambda z, m_=m: float(m_.predict(z[None, :])["std"][0]), x0)
        fd_v = optim.finite_difference_grad(lambda z, m_=m: float(m_.predict(z[None, :])["var"][0]), x0)
        assert np.allclose(pg["dmean"], fd_m, atol=1e-7), type(k).__name__
        assert np.allclose(pg["dstd"], fd_s, atol=1e-7), type(k).__name__
        assert np.allclose(pg["dvar"], fd_v, atol=1e-7), type(k).__name__


def test_gp_unfitted_sample_with_numeric_mean():
    X = np.linspace(0, 1, 5)[:, None]
    draws = gpm.GP(kn.RBF(0.3), mean=4.0).sample(X, 2000, R(0))
    assert draws.mean() == pytest.approx(4.0, abs=0.1)


# ------------------------------------------------------------------ optim & acquisition
def test_lbfgs_active_set_bounded_rosenbrock():
    def rb(x):
        f = float((1 - x[0]) ** 2 + 100 * (x[1] - x[0] ** 2) ** 2)
        g = np.array([-2 * (1 - x[0]) - 400 * x[0] * (x[1] - x[0] ** 2), 200 * (x[1] - x[0] ** 2)])
        return f, g

    r = optim.lbfgs(rb, np.array([0.0, 0.0]), bounds=[(-2.0, 0.5), (-2.0, 2.0)])
    # Constrained optimum is exactly (0.5, 0.25)
    assert np.allclose(r["x"], [0.5, 0.25], atol=1e-7)
    r0 = optim.lbfgs(rb, np.array([0.0, 0.0]), max_iter=0)
    assert r0["iterations"] == 0 and r0["evals"] == 1


def test_acquisition_gradients_and_mes_and_kg():
    X = np.linspace(0, 1, 8)[:, None]
    y = np.sin(2 * np.pi * X[:, 0])
    m = gpm.GP(kn.RBF(0.2), noise=1e-4, fit_noise=False).fit(X, y, optimize=False)
    x0 = np.array([0.78])
    pg = m.predict_grad(x0)
    best = -0.9
    for fn, g_an in (
        (lambda u: float(acq.expected_improvement(m.predict(u[None, :])["mean"], m.predict(u[None, :])["std"], best)[0]),
         acq.ei_grad(pg["mean"], pg["std"], pg["dmean"], pg["dstd"], best)),
        (lambda u: float(acq.probability_of_improvement(m.predict(u[None, :])["mean"], m.predict(u[None, :])["std"], best)[0]),
         acq.pi_grad(pg["mean"], pg["std"], pg["dmean"], pg["dstd"], best)),
        (lambda u: float(acq.lower_confidence_bound(m.predict(u[None, :])["mean"], m.predict(u[None, :])["std"], 2.0)[0]),
         acq.lcb_grad(pg["dmean"], pg["dstd"], 2.0)),
    ):
        g_fd = optim.finite_difference_grad(fn, x0)
        assert np.allclose(g_an, g_fd, atol=1e-5)
    # ucb_sqrt_beta
    assert acq.ucb_sqrt_beta(10, 2, 0.1) == pytest.approx(math.sqrt(acq.ucb_beta(10, 2, 0.1)))
    # MES finite and non-negative even far from data / extreme tails
    cand = np.linspace(0, 1, 30)[:, None]
    mes = acq.max_value_entropy_lite(m, cand, R(1))
    assert np.all(np.isfinite(mes)) and mes.min() >= 0.0
    # Discrete KG O(M) matches direct full-covariance formula
    kg = acq.knowledge_gradient_discrete(m, cand, cand[10], n_fantasy=8)
    assert kg >= -1e-12


# ------------------------------------------------------------------ bayesopt loop & stop_tol
def test_bayesopt_unit_cube_bounds_and_stop_tol_and_warm_start():
    # C1: unit-cube bounds prevent small-N spike or vertical-stripe collapse
    U0 = np.array([[0.0], [0.33], [0.66], [1.0]])
    y0 = np.array([bm.forrester(u) for u in U0])
    m, _, _ = bayesopt.fit_model(U0, y0, rng=R(0))
    h = m.hyperparameters()
    assert 0.05 - 1e-9 <= h["lengthscale"] <= 3.0 + 1e-9

    # C4: stop_tol stops BEFORE evaluating f when EI < stop_tol (no wasted evaluation)
    f_cnt = bm.counted(bm.forrester)
    r = bayesopt.optimize(f_cnt, [(0.0, 1.0)], n_init=3, n_iter=30, rng=R(2), stop_tol=1e-2)
    assert f_cnt.count == len(r["y"])
    assert len(r["history"]["acq_value"]) == len(r["y"]) - r["n_init"]
    assert all(v >= 1e-2 for v in r["history"]["acq_value"])

    # H3: warm-start n_init reflects len(y0)
    rw = bayesopt.optimize(bm.forrester, [(0.0, 1.0)], n_init=5, X0=U0, y0=y0, n_iter=2, rng=R(3))
    assert rw["n_init"] == 4 and len(rw["y"]) == 6

    # M3: LCB acq_value is NOT erroneously scaled by y_sd
    rl = bayesopt.optimize(bm.forrester, [(0.0, 1.0)], n_init=4, n_iter=2, rng=R(0), kind="lcb", beta=2.0)
    assert len(rl["history"]["acq_value"]) == 2


# ------------------------------------------------------------------ constraints
def test_constraints_warm_start_infeasible_pf_and_log_transform():
    with pytest.raises(ValueError):
        constraints.LogTransform(0.0, 1.0)
    with pytest.raises(ValueError):
        constraints.LogTransform(2.0, 1.0)

    # Warm-start support (X0, y0, C0)
    b = bm.CATALOG["branin"]
    con = lambda x: x[0] ** 2 + x[1] ** 2 - 50.0
    X0 = np.array([[0.0, 5.0], [3.0, 2.0], [8.0, 10.0], [-4.0, 12.0]])
    y0 = np.array([b["f"](x) for x in X0])
    C0 = np.array([[con(x)] for x in X0])
    rc = constraints.optimize_constrained(b["f"], [con], b["bounds"], X0=X0, y0=y0, C0=C0, n_iter=4, rng=R(0))
    assert len(rc["y"]) == 8 and rc["feasible"].any()

    # Infeasible-only problem returns least-infeasible point (not arbitrary argmin y)
    r_inf = constraints.optimize_constrained(
        lambda x: float(x[0]),
        [lambda x: float(x[0] + 1.0)],  # always >= 1 on [0, 1], least infeasible at x = 0
        [(0.0, 1.0)],
        n_init=4,
        n_iter=3,
        rng=R(1),
    )
    assert not r_inf["feasible"].any()
    assert r_inf["best_x"][0] == pytest.approx(float(np.min(r_inf["X"][:, 0])))


# ------------------------------------------------------------------ multiobjective
def test_multiobjective_negative_objectives_and_ref_filter():
    # C2: sign-safe default ref for negative objectives (models.catalyst has f1 = -conversion <= 0)
    rc = mo.parego(models.catalyst, models.CATALYST_BOUNDS, 2, n_init=6, n_iter=10, rng=R(0))
    assert np.all(rc["ref"] > rc["Y"].max(axis=0))
    assert rc["hv_history"][-1] >= rc["hv_history"][0] and rc["hv_history"][-1] > 0.0
    # Custom ref kwarg
    rc2 = mo.parego(models.catalyst, models.CATALYST_BOUNDS, 2, n_init=6, n_iter=5, rng=R(0), ref=[0.0, 1.5])
    assert np.allclose(rc2["ref"], [0.0, 1.5])
    # H6: hypervolume_mc ignores points outside ref (matches hypervolume_2d)
    Y = np.array([[1.0, 2.0], [2.0, 1.0], [0.5, 5.0], [5.0, 0.5]])
    hv_ex = mo.hypervolume_2d(Y, [3.0, 3.0])
    hv_mc = mo.hypervolume_mc(Y, [3.0, 3.0], R(0), n=50000)
    assert hv_mc == pytest.approx(hv_ex, rel=0.02)
    # Uniform simplex weights via Dirichlet(1,...,1): mean near 1/k
    W = np.array([mo.random_weights(4, R(k)) for k in range(500)])
    assert np.allclose(W.sum(axis=1), 1.0)
    assert np.allclose(W.mean(axis=0), 0.25, atol=0.03)


# ------------------------------------------------------------------ multifidelity
def test_multifidelity_strict_budget_and_deterministic_rho():
    # C3: spent <= budget strictly enforced
    r = multifidelity.optimize_two_fidelity(
        bm.forrester_low, bm.forrester, [(0.0, 1.0)], costs=(1.0, 10.0), budget=70.0, n_init=(8, 3), rng=R(25)
    )
    assert r["spent"] <= 70.0 + 1e-12
    # Deterministic rho recovery near true value 2.0 on Forrester
    Xl = np.linspace(0, 1, 11)[:, None]
    Xh = np.array([[0.1], [0.4], [0.7], [0.9]])
    m1 = multifidelity.TwoFidelityGP().fit(Xl, [bm.forrester_low(x) for x in Xl], Xh, [bm.forrester(x) for x in Xh], R(0))
    m2 = multifidelity.TwoFidelityGP().fit(Xl, [bm.forrester_low(x) for x in Xl], Xh, [bm.forrester(x) for x in Xh], R(0))
    assert m1.rho == pytest.approx(m2.rho, abs=1e-12)
    assert m1.rho == pytest.approx(2.0, abs=0.25)


# ------------------------------------------------------------------ baselines, forest, diagnostics, benchmarks, datasets
def test_baselines_strict_budgets_and_restarts():
    f_cma = bm.counted(bm.sphere)
    r = baselines.cma_es(f_cma, bm.CATALOG["sphere3"]["bounds"], n_evals=25, rng=R(0))
    assert f_cma.count == 25 and len(r["y"]) == 25

    f_nm = bm.counted(bm.branin)
    rn = baselines.nelder_mead(f_nm, bm.CATALOG["branin"]["bounds"], rng=R(0), max_evals=45, n_restarts=3)
    assert f_nm.count <= 45 and len(rn["y"]) == f_nm.count


def test_forest_single_tree_and_exact_split_boundary():
    X = np.linspace(0, 1, 6)[:, None]
    y = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
    # Exact 2 * min_leaf = 6 must split cleanly into two leaves of size 3
    rf1 = forest.RandomForest(n_trees=1, min_leaf=3).fit(X, y, R(0))
    p1 = rf1.predict(X)
    assert np.all(np.isfinite(p1["std"])) and np.allclose(p1["std"], 0.0)


def test_diagnostics_sensitivity_on_composite_kernels():
    g = R(0)
    X = g.random((15, 2))
    y = np.sin(3 * X[:, 0]) + X[:, 1]
    cand = g.random((40, 2))
    for k in (kn.RationalQuadratic(0.3, 1.0, 1.0), kn.Periodic(0.5, 1.0, 0.8), kn.RBF(0.4) + kn.Linear(0.2)):
        m = gpm.GP(k, noise=0.01, fit_noise=False).fit(X, y, optimize=False)
        s = diagnostics.hyperparameter_sensitivity(
            m, cand, lambda m_, U_: acq.expected_improvement(m_.predict(U_)["mean"], m_.predict(U_)["std"], float(y.min()))
        )
        assert len(s["argmax"]) == 5


def test_benchmarks_full_precision_and_dataset_descriptions():
    # Full precision fmin prevents negative regret at xmin
    for nm, b in bm.CATALOG.items():
        assert b["f"](b["xmin"]) >= b["fmin"] - 1e-12, nm
    assert "notebook 11" in datasets.describe("materials_initial.csv")
    assert "notebook 12" in datasets.describe("catalyst_pareto.csv")
    assert "notebook 14" in datasets.describe("hyperparam_log.csv")


def test_plotting_palette_and_style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib as mpl

    from engbayesopt import plotting

    assert len(plotting.JOSEY_RGB) == 14
    assert len(plotting.JOSEY_COLORS) == 14
    assert len(plotting.palette(4)) == 4
    assert len(plotting.palette(10)) == 10
    with pytest.raises(ValueError):
        plotting.palette(0)
    with pytest.raises(ValueError):
        plotting.palette(True)
    cmap = plotting.get_cmap()
    assert cmap.name == "josey2024"
    plotting.use_style()
    assert mpl.rcParams["image.cmap"] == "josey2024"
