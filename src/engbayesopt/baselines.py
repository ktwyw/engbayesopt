"""What Bayesian optimisation must beat: random search, grid search, Latin hypercube sampling, Nelder-Mead
from a start point, and a compact (mu, lambda) evolution strategy with covariance adaptation (CMA-ES-lite).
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


def nelder_mead(f, bounds, x0=None, rng=None, max_evals: int = 100) -> dict:
    """Nelder-Mead with every evaluation logged (so that best-so-far curves are comparable)."""
    rng = rng if rng is not None else np.random.default_rng(0)
    x0 = bm.from_unit(rng.random(len(bounds)), bounds) if x0 is None else np.asarray(x0, float)
    log_X, log_y = [], []

    def g(x):
        if len(log_y) >= max_evals:
            return np.inf
        v = f(x)
        log_X.append(np.array(x))
        log_y.append(v)
        return v

    optim.nelder_mead(
        lambda u: g(bm.from_unit(u, bounds)),
        bm.to_unit(x0, bounds),
        [(0, 1)] * len(bounds),
        max_iter=5 * max_evals,
        step=0.15,
    )
    return _pack(log_X, log_y, bounds)


def cma_es(f, bounds, n_evals: int, rng, sigma0: float = 0.3, popsize: int | None = None) -> dict:
    """A compact CMA-ES (Hansen) on the unit cube: rank-mu covariance update, cumulative step-size
    adaptation; enough to be a fair derivative-free competitor at a few hundred evaluations."""
    d = len(bounds)
    lam = popsize or 4 + int(3 * math.log(d))
    mu = lam // 2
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
    sigma = sigma0
    C = np.eye(d)
    pc = np.zeros(d)
    ps = np.zeros(d)
    log_X, log_y = [], []
    gen = 0
    while len(log_y) < n_evals:
        gen += 1
        B, D2, _ = np.linalg.svd(C)
        D = np.sqrt(np.maximum(D2, 1e-20))
        Z = rng.standard_normal((lam, d))
        Y = Z * D @ B.T
        Xg = np.clip(m + sigma * Y, 0, 1)
        vals = np.array([f(bm.from_unit(u, bounds)) for u in Xg])
        for u, v in zip(Xg, vals):
            log_X.append(bm.from_unit(u, bounds))
            log_y.append(v)
        order = np.argsort(vals)[:mu]
        Yw = (Xg[order] - m) / sigma
        m_new = m + sigma * (w @ Yw)
        y_mean = w @ Yw
        Cinvsqrt = B @ np.diag(1 / D) @ B.T
        ps = (1 - cs) * ps + math.sqrt(cs * (2 - cs) * mueff) * (Cinvsqrt @ y_mean)
        hsig = float(np.linalg.norm(ps) / math.sqrt(1 - (1 - cs) ** (2 * gen)) / chiN < 1.4 + 2 / (d + 1))
        pc = (1 - cc) * pc + hsig * math.sqrt(cc * (2 - cc) * mueff) * y_mean
        C = (1 - c1 - cmu) * C + c1 * (np.outer(pc, pc) + (1 - hsig) * cc * (2 - cc) * C) + cmu * (Yw.T * w) @ Yw
        sigma *= math.exp((cs / damps) * (np.linalg.norm(ps) / chiN - 1))
        m = m_new
    return _pack(log_X[:n_evals], log_y[:n_evals], bounds)


def best_so_far(y) -> np.ndarray:
    return np.minimum.accumulate(np.asarray(y, float))
