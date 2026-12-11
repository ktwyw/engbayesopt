"""Multi-objective Bayesian optimisation: Pareto fronts, the hypervolume indicator (exact in 2-D, Monte
Carlo in higher dimension), expected hypervolume improvement (exact 2-D sweep or common-random-numbers MC
in >= 3-D), and ParEGO's random scalarisation (Knowles 2006). All objectives are minimised.

>>> import numpy as np
>>> from engbayesopt import multiobjective as mo
>>> mo.hypervolume_2d(np.array([[1.0, 2.0], [2.0, 1.0]]), ref=[3.0, 3.0])
3.0
"""

from __future__ import annotations

import numpy as np

from . import bayesopt as bo
from . import benchmarks as bm


def pareto_mask(Y) -> np.ndarray:
    """True for non-dominated rows of Y (minimisation)."""
    Y = np.atleast_2d(np.asarray(Y, float))
    n = len(Y)
    mask = np.ones(n, bool)
    for i in range(n):
        if mask[i]:
            dominated = np.all(Y <= Y[i], axis=1) & np.any(Y < Y[i], axis=1)
            mask[i] = not dominated.any()
    return mask


def hypervolume_2d(Y, ref) -> float:
    """Area dominated by the non-dominated points of Y and bounded strictly above by ref (minimisation)."""
    Y = np.atleast_2d(np.asarray(Y, float))
    ref = np.asarray(ref, float)
    if len(Y) == 0:
        return 0.0
    P = Y[(Y < ref).all(axis=1)]
    if len(P) == 0:
        return 0.0
    P = P[pareto_mask(P)]
    P = P[np.argsort(P[:, 0])]
    hv = 0.0
    prev_y = ref[1]
    for x, y in P:
        hv += (ref[0] - x) * (prev_y - y)
        prev_y = y
    return float(hv)


def hypervolume_mc(Y, ref, rng, n: int = 20000) -> float:
    """Monte Carlo hypervolume for any number of objectives: dominated volume inside [min(P), ref]
    over the Pareto-filtered subset P = {y in Y : y < ref componentwise}."""
    Y = np.atleast_2d(np.asarray(Y, float))
    ref = np.asarray(ref, float)
    if len(Y) == 0:
        return 0.0
    P = Y[(Y < ref).all(axis=1)]
    if len(P) == 0:
        return 0.0
    P = P[pareto_mask(P)]
    lo = P.min(axis=0)
    box_vol = float(np.prod(ref - lo))
    if box_vol <= 0.0:
        return 0.0
    pts = lo + rng.random((n, Y.shape[1])) * (ref - lo)
    dom = np.zeros(n, bool)
    for p in P:
        dom |= np.all(pts >= p, axis=1)
    return float(dom.mean() * box_vol)


def hypervolume(Y, ref, rng=None) -> float:
    Y = np.atleast_2d(np.asarray(Y, float))
    if Y.shape[1] == 2:
        return hypervolume_2d(Y, ref)
    return hypervolume_mc(Y, ref, rng if rng is not None else np.random.default_rng(0))


def ehvi_mc(models, U, Y_obs, ref, rng, n_mc: int = 64, scales=None, n_grid_mc: int = 8192) -> np.ndarray:
    """Expected hypervolume improvement of each candidate in U by sampling independent objective GPs.

    For 2 objectives, uses exact `hypervolume_2d`. For >= 3 objectives, evaluates incremental dominance
    against a single shared common-random-numbers box so dominated fantasy draws produce identically zero gain.
    `scales` is an optional list of `(mean, sd)` tuples when `models` predict standardized targets.
    """
    U = np.atleast_2d(np.asarray(U, float))
    Y_obs = np.atleast_2d(np.asarray(Y_obs, float))
    ref = np.asarray(ref, float)
    m_obj = len(models)
    if scales is None:
        scales = [(0.0, 1.0)] * m_obj
    preds = [m.predict(U) for m in models]
    means = np.column_stack([mu + sd * p["mean"] for p, (mu, sd) in zip(preds, scales)])
    stds = np.column_stack([sd * p["std"] for p, (_, sd) in zip(preds, scales)])
    # Draw all fantasy observations shape (len(U), n_mc, m_obj)
    Z = rng.standard_normal((len(U), n_mc, m_obj))
    fantasies = means[:, None, :] + stds[:, None, :] * Z

    if m_obj == 2:
        hv0 = hypervolume_2d(Y_obs, ref)
        P0 = Y_obs[(Y_obs < ref).all(axis=1)]
        P0 = P0[pareto_mask(P0)] if len(P0) else P0.reshape(0, 2)
        out = np.zeros(len(U))
        for i in range(len(U)):
            gains = 0.0
            for s in range(n_mc):
                ynew = fantasies[i, s]
                if np.all(ynew < ref):
                    Y_aug = np.vstack([P0, ynew]) if len(P0) else ynew[None, :]
                    gains += max(hypervolume_2d(Y_aug, ref) - hv0, 0.0)
            out[i] = gains / n_mc
        return out

    # Common-random-numbers incremental dominance in >= 3 objectives
    P0 = Y_obs[(Y_obs < ref).all(axis=1)]
    P0 = P0[pareto_mask(P0)] if len(P0) else P0.reshape(0, m_obj)
    valid_f = fantasies.reshape(-1, m_obj)
    valid_f = valid_f[(valid_f < ref).all(axis=1)]
    if len(P0) == 0 and len(valid_f) == 0:
        return np.zeros(len(U))
    all_pts = np.vstack([P0, valid_f]) if (len(P0) and len(valid_f)) else (P0 if len(P0) else valid_f)
    lo = all_pts.min(axis=0)
    box_vol = float(np.prod(ref - lo))
    if box_vol <= 0.0:
        return np.zeros(len(U))
    grid = lo + rng.random((n_grid_mc, m_obj)) * (ref - lo)
    dom0 = np.zeros(n_grid_mc, bool)
    for p in P0:
        dom0 |= np.all(grid >= p, axis=1)
    undom = grid[~dom0]
    if len(undom) == 0:
        return np.zeros(len(U))
    unit_vol = box_vol / n_grid_mc
    out = np.zeros(len(U))
    for i in range(len(U)):
        cnt = 0
        for s in range(n_mc):
            ynew = fantasies[i, s]
            if np.all(ynew < ref):
                cnt += int(np.sum(np.all(undom >= ynew, axis=1)))
        out[i] = (cnt / n_mc) * unit_vol
    return out


def chebyshev_scalarization(Y, weights, rho: float = 0.05) -> np.ndarray:
    """ParEGO's augmented Tchebycheff: max_j w_j y_j + rho sum_j w_j y_j (on objectives scaled to [0, 1])."""
    Y = np.atleast_2d(np.asarray(Y, float))
    w = np.asarray(weights, float)
    return np.max(w * Y, axis=1) + rho * (Y @ w)


def random_weights(k: int, rng) -> np.ndarray:
    """Uniform draw on the (k - 1)-simplex via Dirichlet(1, ..., 1) exponential normalisation."""
    if k < 1:
        raise ValueError("k must be >= 1")
    w = rng.exponential(1.0, k)
    return w / w.sum()


def parego(
    f_multi,
    bounds,
    n_obj: int,
    n_init: int = 6,
    n_iter: int = 30,
    rng=None,
    kernel=None,
    X0=None,
    Y0=None,
    ref=None,
) -> dict:
    """ParEGO: each iteration draws a uniform simplex weight vector, scalarises the (normalised) objectives,
    fits a GP to the scalar and maximises EI. Supports warm-starting from `(X0, Y0)` and optional fixed `ref`."""
    if n_obj < 1 or n_iter < 0:
        raise ValueError("Require n_obj >= 1 and n_iter >= 0")
    rng = rng if rng is not None else np.random.default_rng(0)
    d = len(bounds)
    if X0 is None:
        U = bo.initial_design(n_init, d, rng)
        Y = np.atleast_2d(np.array([f_multi(bm.from_unit(u, bounds)) for u in U], float))
    else:
        U = bm.to_unit(np.atleast_2d(np.asarray(X0, float)), bounds)
        Y = np.atleast_2d(np.asarray(Y0, float))
        if len(U) == 0 or len(U) != len(Y):
            raise ValueError("X0 and Y0 must be non-empty with matching row counts")
    if Y.shape[1] != n_obj:
        raise ValueError(f"Objective matrix Y has {Y.shape[1]} columns, expected n_obj={n_obj}")
    hv_hist = []
    if ref is None:
        ref = Y.max(axis=0) + 0.1 * np.maximum(np.abs(Y.max(axis=0)), 1.0) + 1e-9
    else:
        ref = np.asarray(ref, float)
        if ref.shape != (n_obj,):
            raise ValueError(f"ref must have shape ({n_obj},), got {ref.shape}")
    for _it in range(n_iter):
        lo, hi = Y.min(axis=0), Y.max(axis=0)
        Yn = (Y - lo) / np.where(hi - lo > 0, hi - lo, 1.0)
        w = random_weights(n_obj, rng)
        s = chebyshev_scalarization(Yn, w)
        model, mu, sd = bo.fit_model(U, s, kernel, rng=rng)
        res = bo.maximize_acquisition(model, d, rng, "ei", float(np.min((s - mu) / sd)))
        U = np.vstack([U, res["x"]])
        Y = np.vstack([Y, f_multi(bm.from_unit(res["x"], bounds))])
        hv_hist.append(hypervolume(Y, ref, rng))
    return {
        "X": bm.from_unit(U, bounds),
        "Y": Y,
        "pareto": pareto_mask(Y),
        "hv_history": np.array(hv_hist),
        "ref": ref,
        "bounds": bounds,
    }


def ehvi_loop(
    f_multi,
    bounds,
    n_obj: int,
    n_init: int = 6,
    n_iter: int = 20,
    rng=None,
    kernel=None,
    n_cand: int = 300,
    X0=None,
    Y0=None,
    ref=None,
) -> dict:
    """One GP per objective and Monte Carlo EHVI over random candidates."""
    if n_obj < 2 or n_iter < 0:
        raise ValueError("Require n_obj >= 2 and n_iter >= 0")
    rng = rng if rng is not None else np.random.default_rng(0)
    d = len(bounds)
    if X0 is None:
        U = bo.initial_design(n_init, d, rng)
        Y = np.atleast_2d(np.array([f_multi(bm.from_unit(u, bounds)) for u in U], float))
    else:
        U = bm.to_unit(np.atleast_2d(np.asarray(X0, float)), bounds)
        Y = np.atleast_2d(np.asarray(Y0, float))
        if len(U) == 0 or len(U) != len(Y):
            raise ValueError("X0 and Y0 must be non-empty with matching row counts")
    if Y.shape[1] != n_obj:
        raise ValueError(f"Objective matrix Y has {Y.shape[1]} columns, expected n_obj={n_obj}")
    if ref is None:
        ref = Y.max(axis=0) + 0.1 * np.maximum(np.abs(Y.max(axis=0)), 1.0) + 1e-9
    else:
        ref = np.asarray(ref, float)
        if ref.shape != (n_obj,):
            raise ValueError(f"ref must have shape ({n_obj},), got {ref.shape}")
    hv_hist = []
    for _it in range(n_iter):
        models, scales = [], []
        for j in range(n_obj):
            m, mu, sd = bo.fit_model(U, Y[:, j], kernel, rng=rng)
            models.append(m)
            scales.append((mu, sd))
        cand = rng.random((n_cand, d))
        vals = ehvi_mc(models, cand, Y, ref, rng, n_mc=32, scales=scales)
        u = cand[int(np.argmax(vals))]
        U = np.vstack([U, u])
        Y = np.vstack([Y, f_multi(bm.from_unit(u, bounds))])
        hv_hist.append(hypervolume(Y, ref, rng))
    return {
        "X": bm.from_unit(U, bounds),
        "Y": Y,
        "pareto": pareto_mask(Y),
        "hv_history": np.array(hv_hist),
        "ref": ref,
        "bounds": bounds,
    }


def zdt1(x):
    """ZDT1 test problem on [0, 1]^d (d >= 2): two objectives, convex Pareto front f2 = 1 - sqrt(f1)."""
    x = np.asarray(x, float).ravel()
    if len(x) < 2:
        raise ValueError("zdt1 requires input dimension len(x) >= 2")
    f1 = x[0]
    g = 1.0 + 9.0 * float(np.mean(x[1:]))
    return np.array([f1, g * (1.0 - np.sqrt(f1 / g))])


def zdt1_front(n: int = 100) -> np.ndarray:
    f1 = np.linspace(0.0, 1.0, n)
    return np.column_stack([f1, 1.0 - np.sqrt(f1)])
