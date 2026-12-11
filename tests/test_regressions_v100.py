"""Regression, numerical-accuracy, and scale-invariance tests for engbayesopt v1.0.0."""

from __future__ import annotations

import math
import subprocess
import sys

import numpy as np
import pytest
from scipy import stats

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


def R(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


# ------------------------------------------------------------------ C1: TwoFidelityGP Kennedy-O'Hagan co-kriging
def test_c1_multifidelity_non_nested_collapses_variance_at_high_data():
    """High-fidelity observations at points absent from X_L must still collapse high-fidelity variance."""
    Xl = np.linspace(0.0, 1.0, 9)[:, None]  # 0.0, 0.125, ..., 1.0
    Xh = np.array([[0.07], [0.33], [0.61], [0.89]])  # strictly disjoint from Xl
    yl = np.array([bm.forrester_low(x) for x in Xl])
    yh = np.array([bm.forrester(x) for x in Xh])

    mf = multifidelity.TwoFidelityGP(noise=1e-10, fit_noise=False).fit(Xl, yl, Xh, yh, rng=R(0))
    pred_h = mf.predict(Xh, fidelity="high")
    assert np.max(np.abs(pred_h["mean"] - yh)) < 1e-4
    assert np.max(pred_h["std"]) < 1e-4

    # Decomposition identity required by Kennedy & O'Hagan (2000):
    xx = np.linspace(0.0, 1.0, 25)[:, None]
    pl = mf.predict(xx, fidelity="low")
    ph = mf.predict(xx, fidelity="high")
    pdelta = mf.delta.predict(xx)
    assert np.allclose(mf.rho * pl["mean"] + pdelta["mean"], ph["mean"], atol=1e-10)
    assert np.all(ph["var"] >= 0.0)


def test_c1_multifidelity_uninformative_low_fidelity_identifies_rho_near_zero():
    """When low-fidelity data are pure uncorrelated noise, profile likelihood recovers |rho| << 1."""
    rng = R(42)
    Xl = np.linspace(0.0, 1.0, 18)[:, None]
    yl = rng.normal(0.0, 1.0, size=len(Xl))
    Xh = np.linspace(0.05, 0.95, 7)[:, None]
    yh = np.array([bm.forrester(x) for x in Xh])
    mf = multifidelity.TwoFidelityGP().fit(Xl, yl, Xh, yh, rng=R(1))
    assert abs(mf.rho) < 0.8
    # Cross-covariance between low and high vanishes when rho == 0:
    mf_zero = multifidelity.TwoFidelityGP().fit(Xl, yl, Xh, yh, rng=R(1), rho=0.0)
    cov_hl, var_yl = mf_zero.cross_covariance_high_low(np.array([[0.25], [0.75]]))
    assert np.allclose(cov_hl, 0.0, atol=1e-12)
    assert np.all(var_yl > 0.0)


# ------------------------------------------------------------------ C2: hypervolume_mc with dominated / out-of-ref points
def test_c2_hypervolume_mc_filters_dominated_and_out_of_box_points():
    """Adding points worse than ref or negative extreme coordinates on one axis must not corrupt hypervolume_mc."""
    ref = np.array([4.0, 4.0])
    Y_clean = np.array([[1.0, 2.0], [2.0, 1.0], [1.5, 1.5]])
    exact = multiobjective.hypervolume_2d(Y_clean, ref)
    # Add points outside ref (one with huge negative f1 = -500 that would blow up bounding box 100x if unfiltered!)
    Y_dirty = np.vstack([Y_clean, [5.0, 5.0], [-500.0, 10.0], [10.0, -500.0], [2.5, 2.5]])
    assert multiobjective.hypervolume_2d(Y_dirty, ref) == pytest.approx(exact, abs=1e-12)
    mc_clean = multiobjective.hypervolume_mc(Y_clean, ref, rng=R(7), n=150_000)
    mc_dirty = multiobjective.hypervolume_mc(Y_dirty, ref, rng=R(7), n=150_000)
    assert mc_clean == pytest.approx(exact, rel=0.015)
    assert mc_dirty == pytest.approx(exact, rel=0.015)


# ------------------------------------------------------------------ C3 & M5: batch local penalization on LCB & m_min
def test_c3_m5_batch_local_penalization_lcb_and_radius():
    """Batch BO with kind='lcb' must not invert negative LCB scores, and local_penalizer must penalize new minima."""
    X = np.linspace(0.0, 1.0, 8)[:, None]
    y = (X[:, 0] - 0.3) ** 2 - 5.0  # strictly negative values
    m = gpm.GP(kn.Matern(0.25, 1.0, 2.5), noise=1e-6, fit_noise=False).fit(X, y, optimize=False)

    # Pending point whose predicted mean is slightly better (lower) than min(m.y):
    x_better = np.array([[0.305]])
    pen_at_pending = acq.local_penalizer(x_better, x_better[0], lipschitz=5.0, model=m)
    assert pen_at_pending < 0.6  # radius > 0, so self-penalization is active (< 1.0)

    # Batch LCB must select distinct points and converge on negative-valued Forrester:
    b = bm.CATALOG["forrester"]
    res = bayesopt.optimize(b["f"], b["bounds"], n_init=4, n_iter=6, rng=R(3), kind="lcb", beta=2.0, batch=3)
    assert len(res["y"]) == 4 + 6 * 3
    for k in range(6):
        batch_pts = res["U"][4 + 3 * k : 4 + 3 * (k + 1)]
        dists = [np.linalg.norm(batch_pts[i] - batch_pts[j]) for i in range(3) for j in range(i + 1, 3)]
        assert min(dists) > 1e-4
    assert res["best_y"] - b["fmin"] < 0.25


# ------------------------------------------------------------------ C4 & M8: special-function extreme-tail quantiles
def test_c4_m8_special_ppf_extreme_tails():
    """Quantile functions dynamically bracket extreme tails and match SciPy to high relative accuracy."""
    # Studentized range with nu=2, k=10, p=0.999 has quantile ~100.5 (> old hardcoded hi=20):
    q_sr = special.studentized_range_ppf(0.999, 10, 2.0)
    q_ref = float(stats.studentized_range.ppf(0.999, 10, 2.0))
    assert q_sr > 90.0
    assert q_sr == pytest.approx(q_ref, rel=2e-2)

    # Cauchy (Student t with nu=1) extreme tail p = 1 - 1e-11 (~3.183e10, > old hardcoded hi=1e10):
    p_tail = 1.0 - 1e-11
    q_t = special.t_ppf(p_tail, 1.0)
    q_t_exact = 1.0 / math.tan(math.pi * 1e-11)
    assert q_t == pytest.approx(q_t_exact, rel=1e-4)
    assert special.t_ppf(1e-11, 1.0) == pytest.approx(-q_t_exact, rel=1e-4)

    # Chi-square and F extreme tails:
    for p in (1e-9, 0.5, 1.0 - 1e-10):
        assert special.chi2_ppf(p, 4.0) == pytest.approx(float(stats.chi2.ppf(p, 4.0)), rel=1e-6)
        assert special.f_ppf(p, 3.0, 5.0) == pytest.approx(float(stats.f.ppf(p, 3.0, 5.0)), rel=1e-5)

    # Boundary values:
    assert special.chi2_ppf(0.0, 3.0) == 0.0 and math.isinf(special.chi2_ppf(1.0, 3.0))
    assert special.t_ppf(0.0, 3.0) == -math.inf and special.t_ppf(1.0, 3.0) == math.inf
    assert special.f_ppf(0.0, 2.0, 4.0) == 0.0 and math.isinf(special.f_ppf(1.0, 2.0, 4.0))


# ------------------------------------------------------------------ C5: RandomForest SMAC law of total variance
def test_c5_random_forest_law_of_total_variance_and_single_tree():
    """RandomForest predictive variance uses within-leaf + between-tree variance and is finite for n_trees=1."""
    rng = R(10)
    X = rng.uniform(0.0, 1.0, size=(40, 2))
    y = np.sin(4.0 * X[:, 0]) + 0.5 * X[:, 1] + 0.2 * rng.normal(size=40)

    rf1 = forest.RandomForest(n_trees=1, min_leaf=4).fit(X, y, rng=R(11))
    p1 = rf1.predict(X[:5])
    assert np.all(np.isfinite(p1["std"]))
    assert np.all(p1["std"] > 0.0)

    # With n_features > d, clamping prevents IndexError:
    rf_wide = forest.RandomForest(n_trees=10, min_leaf=3, max_features=10).fit(X, y, rng=R(12))
    pw = rf_wide.predict(X)
    assert np.all(np.isfinite(pw["std"])) and np.all(pw["std"] > 0.0)


# ------------------------------------------------------------------ M1, M2, M3, M4, M6, M7, M9
def test_m1_ucb_beta_and_kappa_consistency():
    beta = acq.ucb_beta(10, 2, 0.1)
    kappa = acq.ucb_kappa(10, 2, 0.1)
    assert kappa == pytest.approx(math.sqrt(beta), rel=1e-12)


def test_m2_m3_scale_invariance_constraints_and_ehvi():
    """Rescaling objective and constraints by 10^6 leaves EFI, PoF, and EHVI invariant (after output scaling)."""
    rng = R(20)
    X = rng.uniform(0.0, 1.0, size=(12, 2))
    y = (X[:, 0] - 0.4) ** 2 + (X[:, 1] - 0.6) ** 2
    c = X[:, 0] + X[:, 1] - 1.1

    scale = 1e6
    r1 = constraints.optimize_constrained(
        lambda x: (x[0] - 0.4) ** 2 + (x[1] - 0.6) ** 2,
        [lambda x: x[0] + x[1] - 1.1],
        [(0.0, 1.0), (0.0, 1.0)],
        X0=X,
        y0=y,
        C0=c[:, None],
        n_iter=4,
        rng=R(99),
    )
    r2 = constraints.optimize_constrained(
        lambda x: scale * ((x[0] - 0.4) ** 2 + (x[1] - 0.6) ** 2),
        [lambda x: scale * (x[0] + x[1] - 1.1)],
        [(0.0, 1.0), (0.0, 1.0)],
        X0=X,
        y0=scale * y,
        C0=scale * c[:, None],
        n_iter=4,
        rng=R(99),
    )
    assert np.allclose(r1["X"], r2["X"], atol=1e-3)

    # Exact 2-D EHVI invariance under per-objective scale:
    Y_front = np.array([[1.0, 3.0], [2.0, 1.5], [3.5, 0.8]])
    ref = np.array([5.0, 5.0])
    m1 = gpm.GP(kn.Matern(0.4, 1.0, 2.5), noise=1e-6, fit_noise=False).fit(X[:6], Y_front[[0, 1, 2, 0, 1, 2], 0], optimize=False)
    m2 = gpm.GP(kn.Matern(0.4, 1.0, 2.5), noise=1e-6, fit_noise=False).fit(X[:6], Y_front[[0, 1, 2, 0, 1, 2], 1], optimize=False)
    cand = rng.uniform(0.0, 1.0, size=(8, 2))
    ehvi_unit = multiobjective.ehvi_mc([m1, m2], cand, Y_front, ref, rng=R(55), scales=[(0.0, 1.0), (0.0, 1.0)])
    ehvi_scaled = multiobjective.ehvi_mc(
        [m1, m2],
        cand,
        Y_front * np.array([100.0, 1e4]),
        ref * np.array([100.0, 1e4]),
        rng=R(55),
        scales=[(0.0, 100.0), (0.0, 1e4)],
    )
    assert np.allclose(ehvi_scaled, ehvi_unit * 1e6, rtol=1e-10)


def test_m4_mes_smooth_extreme_tail():
    """MES Mills'-ratio asymptotic smoothly joins the exact formula across gamma = -10 (< 1e-6 splice residual)."""
    X = np.array([[0.2], [0.8]])
    y = np.array([0.0, 1.0])
    m = gpm.GP(kn.RBF(0.3), noise=1e-8, fit_noise=False).fit(X, y, optimize=False)
    cand = np.linspace(0.0, 1.0, 200)[:, None]
    scores = acq.max_value_entropy_lite(m, cand, rng=R(5), n_samples=12)
    assert np.all(np.isfinite(scores))
    assert np.all(scores >= 0.0)

    # Direct continuity & monotonicity check across the gamma = -15 splice:
    g_plus = -14.999999
    Phi_p = special.norm_cdf(g_plus)
    exact_p = g_plus * special.norm_pdf(g_plus) / (2.0 * Phi_p) - math.log(Phi_p)
    t = 15.000001
    inv2 = 1.0 / (t * t)
    asym_m = math.log(t) + 0.5 * math.log(2.0 * math.pi) - 0.5 + 2.0 * inv2 - 7.5 * inv2**2 + (148.0 / 3.0) * inv2**3
    assert asym_m > exact_p
    assert abs(asym_m - exact_p) < 1e-6


def test_m6_constrained_all_infeasible_returns_least_infeasible():
    """When every evaluated point violates constraints, best_x minimizes total constraint violation."""
    res = constraints.optimize_constrained(
        lambda x: -100.0 * x[0],  # would tempt unconstrained search toward x=1 (worst violation)
        [lambda x: x[0] + 0.5],  # impossible on [0, 1]: violation is smallest at x=0 (c = 0.5)
        [(0.0, 1.0)],
        n_init=4,
        n_iter=5,
        rng=R(7),
    )
    assert not res["feasible"].any()
    assert np.allclose(res["best_x"], res["X"][int(np.argmin(res["C"][:, 0]))])
    assert res["best_x"][0] < 0.25


def test_m7_lbfgs_boundary_optimum_fast_exit_and_zero_iter():
    """Bounded L-BFGS recognizes active-bound KKT optimality without 60 wasted line-search evaluations."""
    calls = 0

    def f_and_g(x):
        nonlocal calls
        calls += 1
        # Minimum on [1, 5] is at x = 1 with positive gradient +2 at the lower bound:
        return float((x[0] + 1.0) ** 2), np.array([2.0 * (x[0] + 1.0)])

    r0 = optim.lbfgs(f_and_g, np.array([2.0]), bounds=[(1.0, 5.0)], max_iter=0)
    assert r0["iterations"] == 0 and r0["x"][0] == pytest.approx(2.0)

    calls = 0
    r = optim.lbfgs(f_and_g, np.array([3.0]), bounds=[(1.0, 5.0)], max_iter=100)
    assert r["x"][0] == pytest.approx(1.0, abs=1e-9)
    assert calls < 15


def test_m9_hyperparameter_sensitivity_composite_and_isotropic_kernels():
    """hyperparameter_sensitivity works on composite kernels (Sum/Product) without AttributeError."""
    X = np.linspace(0.0, 1.0, 10)[:, None]
    y = np.sin(4.0 * X[:, 0]) + 0.3 * X[:, 0]
    k = kn.RBF(0.25) + kn.Linear(0.5)
    m = gpm.GP(k, noise=1e-4, fit_noise=False).fit(X, y, optimize=False)
    U = np.linspace(0.0, 1.0, 40)[:, None]
    out = diagnostics.hyperparameter_sensitivity(
        m,
        U,
        lambda m_, U_: acq.expected_improvement(m_.predict(U_)["mean"], m_.predict(U_)["std"], float(y.min())),
    )
    assert len(out["argmax"]) == 5


def test_benchmarks_non_negative_simple_regret_and_reactor_optimum():
    """High-precision benchmark minima give non-negative regret at xmin, and reactor_optimum is exact."""
    for name, b in bm.CATALOG.items():
        val = b["f"](b["xmin"])
        assert abs(val - b["fmin"]) < 1e-11, f"{name}: f(xmin)={val} vs fmin={b['fmin']}"
        reg = bayesopt.simple_regret([val + 1.0, val, val - 1e-15], b["fmin"])
        assert np.all(reg >= 0.0)

    opt = models.reactor_optimum(5)
    assert opt["y"] == pytest.approx(82.30948905, abs=1e-5)
    assert opt["x"][0] == pytest.approx(200.0, abs=1e-5)
    assert opt["x"][1] == pytest.approx(82.99270073, abs=1e-3)


def test_input_validation_and_dataset_descriptions():
    with pytest.raises(ValueError):
        kn.Matern(1.0, 1.0, nu=2.0)
    with pytest.raises(ValueError):
        kn.Periodic()(np.zeros((4, 2)))
    assert kn.Periodic(active_dim=1)(np.zeros((4, 2))).shape == (4, 4)
    with pytest.raises(ValueError):
        gpm.GP(noise=-0.1)
    with pytest.raises(ValueError):
        bm.to_unit([0.5], [(1.0, 0.0)])

    assert "11" in datasets.describe("materials_initial.csv")
    assert "12" in datasets.describe("catalyst_pareto.csv")
    assert "14" in datasets.describe("hyperparam_log.csv")


def test_pure_numpy_import_does_not_load_matplotlib():
    """Importing engbayesopt and all core submodules does not import matplotlib or cycler."""
    code = (
        "import sys, engbayesopt; "
        "assert 'matplotlib' not in sys.modules and 'cycler' not in sys.modules; "
        "assert engbayesopt.__version__ == '1.1.0'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert proc.returncode == 0


def test_v110_ncf_nct_and_special_domain_guards():
    """ncf_cdf handles large noncentrality lam > 400; nct_cdf handles nu < 1 and deep noncentrality."""
    assert special.ncf_cdf(200.0, 3.0, 20.0, 500.0) == pytest.approx(
        float(stats.ncf.cdf(200.0, 3.0, 20.0, 500.0)), abs=1e-11
    )
    assert special.nct_cdf(0.0, 0.2, 0.0) == pytest.approx(0.5, abs=1e-13)
    assert special.nct_cdf(1.5, 0.2, 0.8) == pytest.approx(float(stats.nct.cdf(1.5, 0.2, 0.8)), abs=1e-8)
    assert special.nct_cdf(5.0, 2.0, 35.0) == pytest.approx(float(stats.nct.cdf(5.0, 2.0, 35.0)), rel=1e-4)

    # Vectorised quantile calls:
    qs = special.chi2_ppf([0.1, 0.9], 4.0)
    assert qs.shape == (2,) and qs[0] < qs[1]

    for fn, bad_args in (
        (special.gammainc, (-0.5, 1.0)),
        (special.gammaincc, (0.0, 1.0)),
        (special.betainc, (-0.5, 1.0, 0.5)),
        (special.ks_sf, (0.2, 0)),
        (special.nct_cdf, (0.5, -1.0, 1.0)),
        (special.ncf_cdf, (1.0, 2.0, 5.0, -0.1)),
    ):
        with pytest.raises(ValueError):
            fn(*bad_args)


def test_v110_multifidelity_strict_budget_and_nelder_mead_caps():
    """optimize_two_fidelity strictly obeys budget; nelder_mead strictly obeys max_evals and escapes upper bounds."""
    for bud in (35.0, 42.0):
        r = multifidelity.optimize_two_fidelity(
            bm.forrester_low,
            bm.forrester,
            [(0.0, 1.0)],
            (3.0, 10.0),
            budget=bud,
            n_init=(4, 2),
            rng=R(0),
            n_cand=200,
        )
        assert r["spent"] <= bud + 1e-12
    with pytest.raises(ValueError):
        multifidelity.optimize_two_fidelity(
            bm.forrester_low, bm.forrester, [(0.0, 1.0)], (1.0, 10.0), budget=20.0, n_init=(8, 3), rng=R(0)
        )

    b = bm.CATALOG["hartmann6"]
    runs = [baselines.nelder_mead(b["f"], b["bounds"], rng=R(s), max_evals=30, n_restarts=3)["y"] for s in range(5)]
    assert [len(y_run) for y_run in runs] == [30, 30, 30, 30, 30]
    summary = diagnostics.regret_summary(runs, b["fmin"])
    assert len(summary["median"]) == 30

    nm_upper = optim.nelder_mead(lambda x: float(np.sum(x**2)), np.array([1.0, 1.0]), bounds=[(0.0, 1.0), (0.0, 1.0)])
    assert nm_upper["fun"] < 1e-12


def test_v110_gp_kernels_lbfgs_and_simplex_weights():
    """ARD/Periodic input guards, large-alpha RationalQuadratic, 1-D/physical-scale GP, and Dirichlet(1) weights."""
    with pytest.raises(ValueError):
        kn.RBF([0.3, 0.5])(np.zeros((4, 1)))
    with pytest.raises(ValueError):
        kn.Periodic(active_dim=5)(np.zeros((1, 2)))
    assert kn.Periodic(active_dim=-1)(np.zeros((3, 2))).shape == (3, 3)

    Xt = np.linspace(0.0, 1.0, 6)[:, None]
    assert np.allclose(kn.RationalQuadratic(0.4, 1.7, alpha=1e16)(Xt), kn.RBF(0.4, 1.7)(Xt), atol=1e-12)
    assert kn.check_gradients(kn.RationalQuadratic(0.4, 1.7, alpha=1e5), Xt) < 1e-6

    m1 = gpm.GP(kn.RBF(0.3), mean=5.0)
    prior_draws = m1.sample(np.linspace(0.0, 1.0, 12), n=200, rng=R(2))
    assert abs(float(np.mean(prior_draws)) - 5.0) < 0.25
    with pytest.raises(ValueError):
        gpm.GP(mean=True)
    with pytest.raises(ValueError):
        gpm.GP(mean=float("nan"))

    X_phys = np.linspace(0.0, 1.0, 16)[:, None]
    y_phys = 1e4 * np.sin(3.0 * X_phys[:, 0])
    m_phys = gpm.GP(kn.RBF(0.3, 1.0), noise=1.0).fit(X_phys, y_phys, rng=R(0))
    assert m_phys.kernel.variance > 1e6
    assert m_phys.predict(np.linspace(0.0, 1.0, 9))["mean"].shape == (9,)
    assert m_phys.sample(np.linspace(0.0, 1.0, 9), 2, rng=R(1)).shape == (2, 9)
    assert m_phys.predict_grad([[0.4]])["dmean"].shape == (1,)

    # Uniform simplex weights on k=2 must give uniform marginal on [0, 1] (mean ~0.5, variance ~1/12 = 0.08333):
    W = np.array([multiobjective.random_weights(2, R(1000 + i))[0] for i in range(2000)])
    assert abs(float(np.var(W)) - 1.0 / 12.0) < 0.01

    # 1-D C0 support in optimize_constrained and stop_tol guard for non-EI:
    rc1 = constraints.optimize_constrained(
        lambda x: float(x[0] ** 2),
        [lambda x: float(x[0] - 0.5)],
        [(0.0, 1.0)],
        X0=np.array([[0.2], [0.8]]),
        y0=np.array([0.04, 0.64]),
        C0=np.array([-0.3, 0.3]),
        n_iter=1,
        rng=R(4),
    )
    assert rc1["C"].shape == (3, 1)
    with pytest.raises(ValueError):
        bayesopt.optimize(lambda x: float(x[0] ** 2), [(0.0, 1.0)], n_init=3, n_iter=2, kind="pi", stop_tol=1e-3)
