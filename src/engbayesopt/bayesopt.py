"""The Bayesian-optimisation loop: initial design, GP fit (with standardised targets and unit-cube
hyperparameter bounds), acquisition maximisation by multi-start L-BFGS with analytic GP/acquisition
gradients on the unit cube, optional batches, stopping rules, and a full history for diagnostics.
Minimises f over a box.

>>> import numpy as np
>>> from engbayesopt import bayesopt, benchmarks as bm
>>> r = bayesopt.optimize(bm.forrester, [(0.0, 1.0)], n_init=4, n_iter=10, rng=np.random.default_rng(0))
>>> bool(r["best_y"] < -5.5)
True
"""

from __future__ import annotations

import math

import numpy as np

from . import acquisition as acq
from . import benchmarks as bm
from . import gp as gpm
from . import kernels as kn
from . import optim


def initial_design(n: int, d: int, rng, kind: str = "lhs") -> np.ndarray:
    """Points in the unit cube: a Latin hypercube (default) or uniform random."""
    if kind == "random":
        return rng.random((n, d))
    X = np.empty((n, d))
    for j in range(d):
        X[:, j] = (rng.permutation(n) + rng.random(n)) / n
    return X


def _unit_cube_bounds(kernel, fit_noise: bool, noise_floor: float) -> list[tuple[float, float]]:
    """Principled log-hyperparameter bounds for unit-cube inputs [0, 1]^d and standardised targets.

    Keeping lengthscales in [0.05, 3.0] and signal variance in [0.05, 20.0] prevents small-N marginal-
    likelihood collapse into zero-lengthscale spikes or infinite-lengthscale vertical stripes while
    leaving enough headroom above 2.0 for ARD to mark inert dimensions clearly.
    """
    bounds = []
    for name in kernel.names:
        if "lengthscale" in name:
            bounds.append((math.log(0.05), math.log(3.0)))
        elif "variance" in name:
            bounds.append((math.log(0.05), math.log(20.0)))
        else:
            bounds.append((-4.0, 4.0))
    if fit_noise:
        bounds.append((math.log(noise_floor), math.log(2.0)))
    return bounds


def fit_model(
    U, y, kernel=None, noise: float = 1e-4, fit_noise: bool = True, rng=None, n_starts: int = 4, bounds=None
) -> tuple:
    """Fit a GP on the unit-cube inputs with standardised targets; returns (model, mean, sd of y)."""
    ys, mu, sd = gpm.standardize_y(y)
    k = kernel.copy() if kernel is not None else kn.Matern(np.full(U.shape[1], 0.3), 1.0, 2.5)
    m = gpm.GP(k, noise=noise, mean="constant", fit_noise=fit_noise)
    fit_bounds = _unit_cube_bounds(k, fit_noise, m.noise_floor) if bounds is None else bounds
    m.fit(U, ys, n_starts=n_starts, rng=rng, bounds=fit_bounds)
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
    raise ValueError(kind)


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
    """Random candidates, then multi-start L-BFGS (with analytic GP/acquisition gradients) from the best few."""
    U = rng.random((n_random, d))
    vals = _acq_values(model, U, kind, best_s, beta, xi, rng)
    has_pending = pending is not None and len(pending) > 0
    if has_pending:
        L = lipschitz if lipschitz is not None else acq.estimate_lipschitz(model, [(0, 1)] * d, rng)
        vals = vals * np.array([acq.local_penalizer(pending, u, L, model, best=best_s) for u in U])
    order = np.argsort(-vals)[:n_starts]

    def negacq_and_grad(u):
        if has_pending:
            def f_pen(z):
                v = _acq_values(model, z[None, :], kind, best_s, beta, xi, rng)[0]
                return -float(v * acq.local_penalizer(pending, z, L, model, best=best_s))

            return f_pen(u), optim.finite_difference_grad(f_pen, u, 1e-5)

        pg = model.predict_grad(u)
        mu_u, sd_u = pg["mean"], pg["std"]
        if kind == "ei":
            val = float(acq.expected_improvement(np.array([mu_u]), np.array([sd_u]), best_s, xi)[0])
            grad = acq.ei_grad(mu_u, sd_u, pg["dmean"], pg["dstd"], best_s, xi)
            return -val, -grad
        if kind == "pi":
            val = float(acq.probability_of_improvement(np.array([mu_u]), np.array([sd_u]), best_s, xi)[0])
            grad = acq.pi_grad(mu_u, sd_u, pg["dmean"], pg["dstd"], best_s, xi)
            return -val, -grad
        if kind == "lcb":
            val = float(acq.lower_confidence_bound(mu_u, sd_u, beta))
            grad = acq.lcb_grad(pg["dmean"], pg["dstd"], beta)
            return val, grad
        raise ValueError(kind)

    best = None
    for i in order:
        if kind == "mes":
            r = {"x": U[i], "fun": -float(vals[i])}
        else:
            r = optim.lbfgs(negacq_and_grad, U[i], [(0, 1)] * d, max_iter=50)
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
    """Minimise f over ``bounds``. Returns the history (X, y in original units), the best point, and the
    final model."""
    rng = rng if rng is not None else np.random.default_rng(0)
    d = len(bounds)
    if X0 is None:
        U = initial_design(n_init, d, rng)
        y = np.array([f(bm.from_unit(u, bounds)) for u in U])
        n_init_actual = n_init
    else:
        U = bm.to_unit(np.atleast_2d(X0), bounds)
        y = np.asarray(y0, float)
        n_init_actual = len(y)
    history = {"acq_value": [], "best_y": [], "x_new": []}
    model = None
    it = 0
    while it < n_iter:
        if model is None or it % refit_every == 0:
            model, mu, sd = fit_model(U, y, kernel, noise, fit_noise, rng)
        else:
            model.fit(U, (y - mu) / sd, optimize=False)
        best_s = acq.noisy_ei_incumbent(model) if noisy else float(np.min((y - mu) / sd))
        pending = []
        stopped = False
        for _b in range(batch):
            res = maximize_acquisition(
                model, d, rng, kind, best_s, beta, xi, pending=np.array(pending) if pending else None
            )
            acq_logged = res["value"] * sd if kind == "ei" else res["value"]
            if stop_tol is not None and kind == "ei" and acq_logged < stop_tol:
                stopped = True
                break
            pending.append(res["x"])
            history["acq_value"].append(float(acq_logged))
        if not pending:
            break
        new_y = np.array([f(bm.from_unit(u, bounds)) for u in pending])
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
        "n_init": n_init_actual,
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
    return np.minimum.accumulate(np.asarray(y, float)) - fmin
