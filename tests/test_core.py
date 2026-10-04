import numpy as np
import pytest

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


def R(seed):
    return np.random.default_rng(seed)


def test_kernels_api():
    k = kn.RBF(0.5) + kn.Linear(1.0, center=0.5)
    assert len(k.params) == 3 and len(k.names) == 3
    k.params = np.zeros(3)
    assert np.allclose(k.params, 0)
    assert kn.Periodic().diag(np.zeros((3, 1))).shape == (3,)
    p = kn.RBF(0.5) * kn.RBF(0.5)
    assert np.allclose(p(np.zeros((2, 1))), 1.0)
    assert kn.Matern(1.0, 1.0, 0.5).grads(R(0).random((4, 1)))[0].shape == (4, 4)


def test_gp_options():
    X = np.linspace(0, 1, 5)[:, None]
    y = X[:, 0] ** 2
    m = gpm.GP(kn.RBF(0.3), noise=1e-4, mean=0.25, fit_noise=False).fit(X, y, optimize=False)
    assert m.m0 == 0.25
    with_cov = m.predict(X, full_cov=True, include_noise=True)
    assert with_cov["cov"].shape == (5, 5)
    assert m.sample(X, 3).shape == (3, 5)
    prior = gpm.GP(kn.RBF(0.3)).sample(X, 2, R(1))
    assert prior.shape == (2, 5)
    assert m.log_marginal_likelihood(np.array([-1.0, 0.0])) < 0
    ys, mu, sd = gpm.standardize_y([1.0, 1.0, 1.0])
    assert sd == 1.0
    g = m.predict_grad(np.array([0.5]))
    assert g["dmean"].shape == (1,)
    assert m.loo()["rmse"] >= 0
    assert "lengthscale" in m.hyperparameters()


def test_gp_fit_failure_path():
    X = np.array([[0.0], [0.0]])
    m = gpm.GP(kn.RBF(0.3), noise=1e-12, fit_noise=False)
    m.X, m.y = X, np.array([0.0, 1.0])
    f, g = m.lml_and_grad(np.array([-30.0, 0.0]))
    assert f >= 0 or np.isfinite(f)


def test_optim_edges():
    r = optim.lbfgs(lambda x: (float(x @ x), 2 * x), np.array([3.0, -1.0]), bounds=[(1, 5), (-5, 5)])
    assert r["x"][0] == pytest.approx(1.0, abs=1e-6) and abs(r["x"][1]) < 1e-5
    best = optim.multistart(lambda x: (float((x[0] - 2) ** 2), 2 * (x - 2)), [np.array([0.0]), np.array([5.0])])
    assert best["x"][0] == pytest.approx(2.0, abs=1e-5)
    nm = optim.nelder_mead(lambda x: float((x[0] - 1) ** 2), np.array([0.0]), bounds=[(0, 0.5)])
    assert nm["x"][0] == pytest.approx(0.5, abs=1e-6)


def test_acquisition_edges():
    assert acq.probability_of_improvement(np.array([0.0]), np.array([0.0]), 1.0)[0] == 1.0
    assert acq.ei_grad(0.0, 0.0, np.ones(2), np.ones(2), 1.0).tolist() == [0.0, 0.0]
    assert acq.lower_confidence_bound(np.array([1.0]), np.array([0.5]), 2.0)[0] == 0.0
    assert acq.expected_improvement_quantile(np.array([0.0]), np.array([1.0]), 1.0, 0.5)[0] == 1.0
    X = np.linspace(0, 1, 6)[:, None]
    m = gpm.GP(kn.RBF(0.3), noise=1e-4, fit_noise=False).fit(X, np.sin(3 * X[:, 0]), optimize=False)
    assert acq.noisy_ei_incumbent(m) <= max(m.y) + 1e-9
    assert acq.local_penalizer([], np.array([0.5]), 1.0, m) == 1.0
    assert 0 <= acq.local_penalizer(X[:2], np.array([0.05]), 1.0, m) <= 1
    assert acq.estimate_lipschitz(m, [(0, 1)], R(0), n=20) > 0


def test_bayesopt_options():
    b = bm.CATALOG["forrester"]
    r = bayesopt.optimize(b["f"], b["bounds"], n_init=3, n_iter=3, rng=R(0), kind="mes", refit_every=2)
    assert len(r["y"]) == 6
    r2 = bayesopt.optimize(
        b["f"], b["bounds"], X0=r["X"], y0=r["y"], n_iter=2, rng=R(1), stop_tol=1e-12, callback=lambda *a: None
    )
    assert len(r2["y"]) >= 6
    with pytest.raises(ValueError):
        bayesopt.optimize(b["f"], b["bounds"], 3, 1, R(0), kind="nope")
    rec = bayesopt.recommend(r)
    assert 0 <= rec["x"][0] <= 1
    assert bayesopt.initial_design(4, 2, R(0), kind="random").shape == (4, 2)


def test_baselines_and_benchmarks():
    b = bm.CATALOG["sphere3"]
    assert baselines.lhs_search(b["f"], b["bounds"], 5, R(0))["y"].shape == (5,)
    cm = baselines.cma_es(b["f"], b["bounds"], 30, R(0), popsize=6)
    assert len(cm["y"]) == 30
    f = bm.counted(b["f"])
    f([0, 0, 0])
    assert f.count == 1
    assert bm.six_hump_camel([0.0898, -0.7126]) == pytest.approx(-1.0316, abs=1e-3)
    assert bm.forrester_low(0.5) == pytest.approx(0.5 * bm.forrester(0.5) - 5)


def test_constraints_multiobjective():
    assert constraints.probability_feasible(np.array([1.0]), np.array([0.0]))[0] == 0.0
    lt = constraints.LogTransform(1e-3, 1.0)
    assert lt.from_unit(lt.to_unit(0.01)) == pytest.approx(0.01)
    assert multiobjective.hypervolume_2d(np.array([[5.0, 5.0]]), [4, 4]) == 0.0
    assert multiobjective.hypervolume(np.array([[1.0, 1.0, 1.0], [2.0, 0.5, 1.5]]), [3, 3, 3], R(0)) > 0
    w = multiobjective.random_weights(3, R(0))
    assert w.sum() == pytest.approx(1.0)
    e = multiobjective.ehvi_loop(multiobjective.zdt1, [(0, 1)] * 2, 2, n_init=4, n_iter=1, rng=R(0), n_cand=20)
    assert e["Y"].shape == (5, 2)


def test_multifidelity_and_forest():
    Xl = np.linspace(0, 1, 6)[:, None]
    Xh = Xl[::2]
    m = multifidelity.TwoFidelityGP().fit(
        Xl, [bm.forrester_low(x) for x in Xl], Xh, [bm.forrester(x) for x in Xh], R(0)
    )
    s = multifidelity.cost_aware_step(m, R(1).random((20, 1)), 0.0)
    assert s["fidelity"] in ("low", "high")
    assert m.predict(Xl, "low")["mean"].shape == (6,)
    rf = forest.RandomForest(n_trees=5, min_leaf=1, max_depth=2).fit(np.zeros((6, 1)), np.zeros(6), R(0))
    assert rf.predict([[0.0]])["mean"][0] == 0.0


def test_diagnostics_models_datasets():
    assert diagnostics.convergence_from_acquisition([1.0, 0.5, 0.01], 0.1) == 2
    assert diagnostics.convergence_from_acquisition([1.0], 0.1) is None
    assert len(diagnostics.cumulative_regret([1, 2, 3], 0)) == 3
    X = np.linspace(0, 1, 6)[:, None]
    m = gpm.GP(kn.RBF(0.3), noise=1e-4, fit_noise=False).fit(X, X[:, 0], optimize=False)
    assert len(diagnostics.lengthscale_table([m])) == 1
    assert models.reactor_optimum(3)["y"] > 70
    assert models.hyperparameter_loss([1e-3, 128, 0.3], R(0)) < 2
    assert datasets.available() == sorted(datasets.INFO) and "reactor" in datasets.describe("reactor_initial.csv")
    with pytest.raises(KeyError):
        datasets.path("nope.csv")
