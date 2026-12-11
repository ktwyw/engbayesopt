"""The Bayesian-optimisation loop: initial design, GP fit (with standardised targets), acquisition
maximisation by multi-start L-BFGS on the unit cube, optional batches, stopping rules, and a full history
for diagnostics. Minimises f over a box.

>>> import numpy as np
>>> from engbayesopt import bayesopt, benchmarks as bm
>>> r = bayesopt.optimize(bm.forrester, [(0.0, 1.0)], n_init=4, n_iter=10, rng=np.random.default_rng(0))
>>> bool(r["best_y"] < -5.5)
True
"""

from __future__ import annotations

import numpy as np

from . import acquisition as acq
from . import benchmarks as bm
from . import gp as gpm
from . import kernels as kn
from . import optim


def initial_design(n: int, d: int, rng, kind: str = "lhs") -> np.ndarray:
    """Points in the unit cube: a Latin hypercube (default) or uniform random."""
    if n < 1 or d < 1:
        raise ValueError("initial_design requires n >= 1 and d >= 1")
    if kind == "random":
        return rng.random((n, d))
    if kind != "lhs":
        raise ValueError(f"Unknown initial_design kind {kind!r}; expected 'lhs' or 'random'")
    X = np.empty((n, d))
    for j in range(d):
        X[:, j] = (rng.permutation(n) + rng.random(n)) / n
    return X


def fit_model(U, y, kernel=None, noise: float = 1e-4, fit_noise: bool = True, rng=None, n_starts: int = 4) -> tuple:
    """Fit a GP on the unit-cube inputs with standardised targets; returns (model, mean, sd of y)."""
    U = np.atleast_2d(np.asarray(U, float))
    ys, mu, sd = gpm.standardize_y(y)
    k = kernel.copy() if kernel is not None else kn.Matern(np.full(U.shape[1], 0.3), 1.0, 2.5)
    m = gpm.GP(k, noise=noise, mean="constant", fit_noise=fit_noise)
    m.fit(U, ys, n_starts=n_starts, rng=rng)
    return m, mu, sd


def _acq_values(model, U, kind, best_s, beta, xi, rng):
    p = model.predict(U)
    if kind == "ei":
        return acq.expected_improvement(p["mean"], p["std"], best_s, xi)
    if kind == "pi":
        return acq.probability_of_improvement(p["mean"], p["std"], best_s, xi)
    if kind == "lcb":
        return -acq.lower_confidence_bound(p["mean"], p["std"], beta)
    if kind == "mes":
        return acq.max_value_entropy_lite(model, U, rng)
    raise ValueError(f"Unknown acquisition kind {kind!r}")


def _positive_for_penalization(vals, kind: str):
    """Ensure strictly non-negative utility before multiplicative local penalisation (Gonzalez et al. 2016, §3.2)."""
    if kind == "lcb":
        return np.logaddexp(0.0, vals)
    return np.maximum(vals, 0.0)


def maximize_acquisition(
    model,
    d: int,
    rng,
    kind: str = "ei",
    best_s: float = 0.0,
    beta: float = 2.0,
    xi: float = 0.0,
    n_random: int = 1000,
    n_starts: int = 5,
    pending=None,
    lipschitz=None,
) -> dict:
    """Random candidates, then L-BFGS (with finite-difference gradients through the GP) from the best few."""
    if d < 1 or n_random < 1 or n_starts < 1:
        raise ValueError("Require d >= 1, n_random >= 1, and n_starts >= 1")
    U = rng.random((n_random, d))
    vals = _acq_values(model, U, kind, best_s, beta, xi, rng)
    has_pending = pending is not None and len(pending) > 0
    if has_pending:
        L = lipschitz if lipschitz is not None else acq.estimate_lipschitz(model, [(0.0, 1.0)] * d, rng)
        pt = model.predict(model.X)
        pp = model.predict(np.atleast_2d(pending))
        m_min = min(
            float(np.min(model.y)),
            float(np.min(pt["mean"] - 2.0 * np.maximum(pt["std"], 0.05))),
            float(np.min(pp["mean"] - 2.0 * np.maximum(pp["std"], 0.05))),
        )
        pen = np.array([acq.local_penalizer(pending, u, L, model, m_min=m_min) for u in U])
        vals = _positive_for_penalization(vals, kind) * pen
    order = np.argsort(-vals)[: min(n_starts, len(U))]

    def negacq(u):
        v = _acq_values(model, u[None, :], kind, best_s, beta, xi, rng)[0]
        if has_pending:
            v = float(_positive_for_penalization(v, kind)) * acq.local_penalizer(pending, u, L, model, m_min=m_min)
        return -float(v)

    best = None
    for i in order:
        if kind == "mes":
            r = {"x": U[i], "fun": -vals[i]}
        else:
            r = optim.lbfgs(
                lambda u: (negacq(u), optim.finite_difference_grad(negacq, u, 1e-5)),
                U[i],
                [(0.0, 1.0)] * d,
                max_iter=50,
            )
        if best is None or r["fun"] < best["fun"]:
            best = r
    return {"x": best["x"], "value": -best["fun"], "candidates": U, "candidate_values": vals}


def optimize(
    f,
    bounds,
    n_init: int = 5,
    n_iter: int = 30,
    rng=None,
    kind: str = "ei",
    kernel=None,
    noise: float = 1e-4,
    fit_noise: bool = True,
    beta: float = 2.0,
    xi: float = 0.0,
    batch: int = 1,
    noisy: bool = False,
    X0=None,
    y0=None,
    callback=None,
    stop_tol: float | None = None,
    refit_every: int = 1,
) -> dict:
    """Minimise f over `bounds`. Returns the history (X, y in original units), the best point, and the final model.
    Note: `xi` is applied in standardised target units; `stop_tol` stops early on physical-unit EI (`kind='ei'`)."""
    if len(bounds) == 0 or any(lo >= hi for lo, hi in bounds):
        raise ValueError("bounds must be a non-empty sequence of (lo, hi) with lo < hi")
    if n_iter < 0 or batch < 1 or refit_every < 1:
        raise ValueError("Require n_iter >= 0, batch >= 1, and refit_every >= 1")
    if stop_tol is not None and kind != "ei":
        raise ValueError("stop_tol is only supported when kind='ei'")
    rng = rng if rng is not None else np.random.default_rng(0)
    d = len(bounds)
    if X0 is None:
        if n_init < 1:
            raise ValueError("n_init must be >= 1 when X0 is not supplied")
        U = initial_design(n_init, d, rng)
        y = np.array([f(bm.from_unit(u, bounds)) for u in U], float)
        n_initial = int(n_init)
    else:
        X0_arr = np.atleast_2d(np.asarray(X0, float))
        y = np.asarray(y0, float)
        if len(X0_arr) == 0 or len(X0_arr) != len(y):
            raise ValueError("X0 and y0 must be non-empty and have matching length")
        U = bm.to_unit(X0_arr, bounds)
        n_initial = len(U)
    history = {"acq_value": [], "best_y": [], "x_new": []}
    model = None
    it = 0
    while it < n_iter:
        if model is None or it % refit_every == 0:
            model, mu, sd = fit_model(U, y, kernel, noise, fit_noise, rng)
        else:
            ys, mu, sd = gpm.standardize_y(y)
            model.fit(U, ys, optimize=False)
        best_s = acq.noisy_ei_incumbent(model) if noisy else float(np.min((y - mu) / sd))
        pending = []
        stopped = False
        for _b in range(batch):
            res = maximize_acquisition(
                model, d, rng, kind, best_s, beta, xi, pending=np.array(pending) if pending else None
            )
            if stop_tol is not None and kind == "ei" and res["value"] * sd < stop_tol:
                stopped = True
                break
            pending.append(res["x"])
            acq_phys = res["value"] * sd if kind == "ei" else res["value"]
            history["acq_value"].append(float(acq_phys))
        if not pending:
            break
        new_y = np.array([f(bm.from_unit(u, bounds)) for u in pending], float)
        U = np.vstack([U, pending])
        y = np.r_[y, new_y]
        history["x_new"].extend([bm.from_unit(u, bounds) for u in pending])
        history["best_y"].append(float(np.min(y)))
        if callback is not None:
            callback(it, bm.from_unit(U, bounds), y, model)
        if stopped:
            break
        it += 1
    model, mu, sd = fit_model(U, y, kernel, noise, fit_noise, rng)
    i = int(np.argmin(y))
    return {
        "X": bm.from_unit(U, bounds),
        "y": y,
        "U": U,
        "best_x": bm.from_unit(U[i], bounds),
        "best_y": float(y[i]),
        "model": model,
        "y_mean": mu,
        "y_sd": sd,
        "history": history,
        "n_init": n_initial,
        "bounds": bounds,
    }


def predict_original(result: dict, X_new) -> dict:
    """Posterior in original units at new points."""
    p = result["model"].predict(bm.to_unit(np.atleast_2d(X_new), result["bounds"]))
    return {"mean": result["y_mean"] + result["y_sd"] * p["mean"], "std": result["y_sd"] * p["std"]}


def recommend(result: dict) -> dict:
    """The point with the smallest posterior mean among the evaluated ones (robust to noise), and its mean."""
    p = predict_original(result, result["X"])
    i = int(np.argmin(p["mean"]))
    return {"x": result["X"][i], "mean": float(p["mean"][i]), "std": float(p["std"][i])}


def simple_regret(y, fmin: float) -> np.ndarray:
    """Best-so-far minus the true minimum, per evaluation."""
    return np.maximum(np.minimum.accumulate(np.asarray(y, float)) - fmin, 0.0)
