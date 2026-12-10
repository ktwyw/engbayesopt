"""Multi-objective Bayesian optimisation: Pareto fronts, the hypervolume indicator (exact in 2-D, Monte
Carlo in higher dimension), expected hypervolume improvement by Monte Carlo, and ParEGO's random
scalarisation (Knowles 2006). All objectives are minimised.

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
    Y = np.asarray(Y, float)
    n = len(Y)
    mask = np.ones(n, bool)
    for i in range(n):
        if mask[i]:
            dominated = np.all(Y <= Y[i], axis=1) & np.any(Y < Y[i], axis=1)
            mask[i] = not dominated.any()
    return mask


def hypervolume_2d(Y, ref) -> float:
    """Area dominated by the non-dominated points of Y and bounded by ref (minimisation)."""
    Y = np.asarray(Y, float)
    ref = np.asarray(ref, float)
    P = Y[pareto_mask(Y)]
    P = P[(P < ref).all(axis=1)]
    if len(P) == 0:
        return 0.0
    P = P[np.argsort(P[:, 0])]
    hv = 0.0
    prev_y = ref[1]
    for x, y in P:
        hv += (ref[0] - x) * (prev_y - y)
        prev_y = y
    return float(hv)


def hypervolume_mc(Y, ref, rng, n: int = 20000) -> float:
    """Monte Carlo hypervolume for any number of objectives: fraction of the box [min(P), ref] dominated
    by the Pareto points strictly below ``ref``."""
    Y = np.asarray(Y, float)
    ref = np.asarray(ref, float)
    P = Y[pareto_mask(Y)]
    P = P[(P < ref).all(axis=1)]
    if len(P) == 0:
        return 0.0
    lo = P.min(axis=0)
    pts = lo + rng.random((n, Y.shape[1])) * (ref - lo)
    dom = np.zeros(n, bool)
    for p in P:
        dom |= np.all(pts >= p, axis=1)
    return float(dom.mean() * np.prod(ref - lo))


def hypervolume(Y, ref, rng=None) -> float:
    Y = np.asarray(Y, float)
    if Y.shape[1] == 2:
        return hypervolume_2d(Y, ref)
    return hypervolume_mc(Y, ref, rng if rng is not None else np.random.default_rng(0))


def _default_ref(Y: np.ndarray) -> np.ndarray:
    """Sign-safe reference point strictly above every initial objective value."""
    ymax = Y.max(axis=0)
    span = np.maximum(ymax - Y.min(axis=0), 1.0)
    return ymax + 0.1 * span


def ehvi_mc(models, U, Y_obs, ref, rng, n_mc: int = 64) -> np.ndarray:
    """Expected hypervolume improvement of each candidate by sampling the objective GPs independently."""
    Y_obs = np.asarray(Y_obs, float)
    ref = np.asarray(ref, float)
    P_obs = Y_obs[pareto_mask(Y_obs)]
    P_obs = P_obs[(P_obs < ref).all(axis=1)]
    hv0 = hypervolume(P_obs, ref, rng) if len(P_obs) else 0.0
    out = np.zeros(len(U))
    preds = [m.predict(U) for m in models]
    for i in range(len(U)):
        gain = 0.0
        for _ in range(n_mc):
            ynew = np.array([p["mean"][i] + p["std"][i] * rng.standard_normal() for p in preds])
            if not np.all(ynew < ref):
                continue
            cand_front = np.vstack([P_obs, ynew]) if len(P_obs) else ynew[None, :]
            gain += max(hypervolume(cand_front, ref, rng) - hv0, 0.0)
        out[i] = gain / n_mc
    return out


def chebyshev_scalarization(Y, weights, rho: float = 0.05) -> np.ndarray:
    """ParEGO's augmented Tchebycheff: max_j w_j y_j + rho sum_j w_j y_j (on objectives scaled to [0, 1])."""
    Y = np.asarray(Y, float)
    w = np.asarray(weights, float)
    return np.max(w * Y, axis=1) + rho * (Y @ w)


def random_weights(k: int, rng) -> np.ndarray:
    """Uniform draw on the (k - 1)-simplex via Dirichlet(1, ..., 1)."""
    w = rng.exponential(1.0, k)
    return w / w.sum()


def parego(f_multi, bounds, n_obj: int, n_init: int = 6, n_iter: int = 30, rng=None, kernel=None, ref=None) -> dict:
    """ParEGO: each iteration draws a uniform simplex weight vector, scalarises the normalised objectives,
    fits a GP to the scalar and maximises EI. Returns all observations, the Pareto mask and the hypervolume
    history (evaluated against ``ref`` if supplied, or a sign-safe default above the initial observations)."""
    rng = rng if rng is not None else np.random.default_rng(0)
    d = len(bounds)
    U = bo.initial_design(n_init, d, rng)
    Y = np.array([f_multi(bm.from_unit(u, bounds)) for u in U])
    for _ in range(n_iter):
        lo, hi = Y.min(axis=0), Y.max(axis=0)
        Yn = (Y - lo) / np.where(hi - lo > 0, hi - lo, 1.0)
        w = random_weights(n_obj, rng)
        s = chebyshev_scalarization(Yn, w)
        model, mu, sd = bo.fit_model(U, s, kernel, rng=rng)
        res = bo.maximize_acquisition(model, d, rng, "ei", float(np.min((s - mu) / sd)))
        U = np.vstack([U, res["x"]])
        Y = np.vstack([Y, f_multi(bm.from_unit(res["x"], bounds))])
    ref_arr = _default_ref(Y) if ref is None else np.asarray(ref, float)
    hv_hist = [hypervolume(Y[: n_init + t + 1], ref_arr, rng) for t in range(n_iter)]
    return {
        "X": bm.from_unit(U, bounds),
        "Y": Y,
        "pareto": pareto_mask(Y),
        "hv_history": np.array(hv_hist),
        "ref": ref_arr,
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
    ref=None,
) -> dict:
    """One GP per objective and Monte Carlo EHVI over random candidates (small problems only)."""
    rng = rng if rng is not None else np.random.default_rng(0)
    d = len(bounds)
    U = bo.initial_design(n_init, d, rng)
    Y = np.array([f_multi(bm.from_unit(u, bounds)) for u in U])
    ref_arr = _default_ref(Y) if ref is None else np.asarray(ref, float)
    hv_hist = []
    for _ in range(n_iter):
        models, scales = [], []
        for j in range(n_obj):
            m, mu, sd = bo.fit_model(U, Y[:, j], kernel, rng=rng)
            models.append(m)
            scales.append((mu, sd))
        cand = rng.random((n_cand, d))
        preds = [m.predict(cand) for m in models]
        P_obs = Y[pareto_mask(Y)]
        P_obs = P_obs[(P_obs < ref_arr).all(axis=1)]
        hv0 = hypervolume(P_obs, ref_arr, rng) if len(P_obs) else 0.0
        vals = np.zeros(n_cand)
        for i in range(n_cand):
            gain = 0.0
            for _ in range(32):
                ynew = np.array(
                    [
                        mu + sd * (p["mean"][i] + p["std"][i] * rng.standard_normal())
                        for p, (mu, sd) in zip(preds, scales)
                    ]
                )
                if not np.all(ynew < ref_arr):
                    continue
                cand_front = np.vstack([P_obs, ynew]) if len(P_obs) else ynew[None, :]
                gain += max(hypervolume(cand_front, ref_arr, rng) - hv0, 0.0)
            vals[i] = gain / 32
        u = cand[int(np.argmax(vals))]
        U = np.vstack([U, u])
        Y = np.vstack([Y, f_multi(bm.from_unit(u, bounds))])
        hv_hist.append(hypervolume(Y, ref_arr, rng))
    return {
        "X": bm.from_unit(U, bounds),
        "Y": Y,
        "pareto": pareto_mask(Y),
        "hv_history": np.array(hv_hist),
        "ref": ref_arr,
        "bounds": bounds,
    }


def zdt1(x):
    """ZDT1 test problem on [0, 1]^d: two objectives, convex Pareto front f2 = 1 - sqrt(f1)."""
    x = np.asarray(x, float)
    f1 = x[0]
    g = 1 + 9 * np.mean(x[1:])
    return np.array([f1, g * (1 - np.sqrt(f1 / g))])


def zdt1_front(n: int = 100) -> np.ndarray:
    f1 = np.linspace(0, 1, n)
    return np.column_stack([f1, 1 - np.sqrt(f1)])
