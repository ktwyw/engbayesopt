"""What Bayesian optimisation must beat: random search, grid search, Latin hypercube sampling, Nelder-Mead
(single or multi-start), and a compact (mu, lambda) evolution strategy with covariance adaptation (CMA-ES-lite).
All minimise f over a box and return the same history format as bayesopt.optimize.

>>> import numpy as np
>>> from engbayesopt import baselines, benchmarks as bm
>>> r = baselines.random_search(bm.branin, bm.CATALOG["branin"]["bounds"], 20, np.random.default_rng(0))
>>> len(r["y"])
20
"""

from __future__ import annotations

import math

import numpy as np

from . import benchmarks as bm
from . import optim


def _pack(X, y, bounds):
    i = int(np.argmin(y))
    return {
        "X": np.asarray(X, float),
        "y": np.asarray(y, float),
        "best_x": np.asarray(X, float)[i],
        "best_y": float(y[i]),
        "bounds": bounds,
    }


def random_search(f, bounds, n: int, rng) -> dict:
    U = rng.random((n, len(bounds)))
    X = bm.from_unit(U, bounds)
    return _pack(X, [f(x) for x in X], bounds)


def lhs_search(f, bounds, n: int, rng) -> dict:
    from .bayesopt import initial_design

    X = bm.from_unit(initial_design(n, len(bounds), rng), bounds)
    return _pack(X, [f(x) for x in X], bounds)


def grid_search(f, bounds, levels: int) -> dict:
    import itertools

    axes = [np.linspace(lo, hi, levels) for lo, hi in bounds]
    X = np.array(list(itertools.product(*axes)))
    return _pack(X, [f(x) for x in X], bounds)


def nelder_mead(f, bounds, x0=None, rng=None, max_evals: int = 100, n_restarts: int = 1) -> dict:
    """Nelder-Mead with every evaluation logged (so that best-so-far curves are comparable).

    Pass ``n_restarts > 1`` to restart from fresh random points whenever a simplex converges or consumes
    its share of ``max_evals``.
    """
    if max_evals < 1:
        raise ValueError("max_evals must be >= 1")
    rng = rng if rng is not None else np.random.default_rng(0)
    log_X, log_y = [], []
    d = len(bounds)
    unit_bounds = [(0.0, 1.0)] * d
    restarts = max(1, int(n_restarts))

    def g(x):
        if len(log_y) >= max_evals:
            return float(np.min(log_y))
        v = float(f(x))
        log_X.append(np.array(x, float))
        log_y.append(v)
        return v

    for r_idx in range(restarts):
        remaining = max_evals - len(log_y)
        if remaining <= 0:
            break
        per_restart = (
            remaining
            if r_idx == restarts - 1
            else min(remaining, max(d + 2, remaining // (restarts - r_idx)))
        )
        if r_idx == 0 and x0 is not None:
            u0 = bm.to_unit(np.asarray(x0, float), bounds)
        else:
            u0 = rng.random(d)
        optim.nelder_mead(
            lambda u: g(bm.from_unit(u, bounds)),
            u0,
            unit_bounds,
            max_iter=5 * per_restart,
            step=0.15,
            max_evals=per_restart,
        )
    # If simplex converged early with budget remaining and restarts requested, top up with random restarts
    while len(log_y) < max_evals and restarts > 1:
        remaining = max_evals - len(log_y)
        u0 = rng.random(d)
        optim.nelder_mead(
            lambda u: g(bm.from_unit(u, bounds)),
            u0,
            unit_bounds,
            max_iter=5 * remaining,
            step=0.15,
            max_evals=remaining,
        )
    return _pack(log_X, log_y, bounds)


def cma_es(f, bounds, n_evals: int, rng, sigma0: float = 0.3, popsize: int | None = None) -> dict:
    """A compact CMA-ES (Hansen) on the unit cube: rank-mu covariance update, cumulative step-size
    adaptation; strictly respects ``n_evals`` calls to ``f``."""
    d = len(bounds)
    lam = popsize or 4 + int(3 * math.log(d))
    mu = max(1, lam // 2)
    w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    w /= w.sum()
    mueff = 1 / np.sum(w**2)
    cc, cs = (4 + mueff / d) / (d + 4 + 2 * mueff / d), (mueff + 2) / (d + mueff + 5)
    c1, cmu = (
        2 / ((d + 1.3) ** 2 + mueff),
        min(1 - 2 / ((d + 1.3) ** 2 + mueff), 2 * (mueff - 2 + 1 / mueff) / ((d + 2) ** 2 + mueff)),
    )
    damps = 1 + 2 * max(0, math.sqrt((mueff - 1) / (d + 1)) - 1) + cs
    chiN = math.sqrt(d) * (1 - 1 / (4 * d) + 1 / (21 * d * d))
    m = rng.random(d)
    sigma = float(sigma0)
    C = np.eye(d)
    pc = np.zeros(d)
    ps = np.zeros(d)
    log_X, log_y = [], []
    gen = 0
    while len(log_y) < n_evals:
        gen += 1
        C = 0.5 * (C + C.T)
        D2, B = np.linalg.eigh(C)
        D = np.sqrt(np.maximum(D2, 1e-20))
        k = min(lam, n_evals - len(log_y))
        Z = rng.standard_normal((k, d))
        Y = (Z * D) @ B.T
        Xg = np.clip(m + sigma * Y, 0.0, 1.0)
        vals = np.array([f(bm.from_unit(u, bounds)) for u in Xg], float)
        for u, v in zip(Xg, vals):
            log_X.append(bm.from_unit(u, bounds))
            log_y.append(v)
        if k < lam:
            break
        order = np.argsort(vals)[:mu]
        Yw = (Xg[order] - m) / max(sigma, 1e-12)
        m_new = m + sigma * (w @ Yw)
        y_mean = w @ Yw
        Cinvsqrt = (B * (1.0 / D)) @ B.T
        ps = (1 - cs) * ps + math.sqrt(cs * (2 - cs) * mueff) * (Cinvsqrt @ y_mean)
        hsig = float(np.linalg.norm(ps) / math.sqrt(1 - (1 - cs) ** (2 * gen)) / chiN < 1.4 + 2 / (d + 1))
        pc = (1 - cc) * pc + hsig * math.sqrt(cc * (2 - cc) * mueff) * y_mean
        C = (1 - c1 - cmu) * C + c1 * (np.outer(pc, pc) + (1 - hsig) * cc * (2 - cc) * C) + cmu * (Yw.T * w) @ Yw
        sigma = max(sigma * math.exp((cs / damps) * (np.linalg.norm(ps) / chiN - 1)), 1e-12)
        m = m_new
    return _pack(log_X[:n_evals], log_y[:n_evals], bounds)


def best_so_far(y) -> np.ndarray:
    return np.minimum.accumulate(np.asarray(y, float))
