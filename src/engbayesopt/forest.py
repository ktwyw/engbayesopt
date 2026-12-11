"""A random-forest surrogate (bootstrapped regression trees with SMAC's law-of-total-variance uncertainty,
Hutter et al. 2011), for inputs that include categorical, discrete, or conditional dimensions where a smooth
GP kernel is awkward. Axis-aligned splits, leaf mean + within-leaf variance, no pruning.

>>> import numpy as np
>>> from engbayesopt import forest
>>> g = np.random.default_rng(0); X = g.random((80, 2)); y = X[:, 0] ** 2
>>> f = forest.RandomForest(n_trees=20, min_leaf=3).fit(X, y, g)
>>> bool(np.corrcoef(f.predict(X)["mean"], y)[0, 1] > 0.95)
True
"""

from __future__ import annotations

import numpy as np

from . import acquisition as acq


def _build(X, y, idx, min_leaf, max_depth, rng, depth, n_feat):
    if len(idx) < 2 * min_leaf or depth >= max_depth or np.ptp(y[idx]) == 0:
        return {"leaf": float(y[idx].mean()), "var": float(y[idx].var())}
    feats = rng.choice(X.shape[1], min(n_feat, X.shape[1]), replace=False)
    best = None
    for j in feats:
        v = X[idx, j]
        order = np.argsort(v)
        vs, ys = v[order], y[idx][order]
        for k in range(min_leaf, len(idx) - min_leaf + 1):
            if vs[k] == vs[k - 1]:
                continue
            left, right = ys[:k], ys[k:]
            sse = left.var() * len(left) + right.var() * len(right)
            if best is None or sse < best[0]:
                best = (sse, j, 0.5 * (vs[k] + vs[k - 1]))
    if best is None:
        return {"leaf": float(y[idx].mean()), "var": float(y[idx].var())}
    _, j, thr = best
    li, ri = idx[X[idx, j] <= thr], idx[X[idx, j] > thr]
    if len(li) == 0 or len(ri) == 0:
        return {"leaf": float(y[idx].mean()), "var": float(y[idx].var())}
    return {
        "feature": j,
        "threshold": thr,
        "left": _build(X, y, li, min_leaf, max_depth, rng, depth + 1, n_feat),
        "right": _build(X, y, ri, min_leaf, max_depth, rng, depth + 1, n_feat),
    }


def _predict_leaf(tree, x) -> tuple[float, float]:
    while "leaf" not in tree:
        tree = tree["left"] if x[tree["feature"]] <= tree["threshold"] else tree["right"]
    return tree["leaf"], tree["var"]


class RandomForest:
    """Bootstrapped regression forest returning SMAC total predictive variance:
    sigma^2(x) = (1/B) sum_b (mu_b(x)^2 + sigma_b(x)^2) - mu(x)^2."""

    def __init__(self, n_trees: int = 50, min_leaf: int = 3, max_depth: int = 12, max_features=None):
        if n_trees < 1 or min_leaf < 1 or max_depth < 0:
            raise ValueError("Require n_trees >= 1, min_leaf >= 1, and max_depth >= 0")
        self.n_trees, self.min_leaf, self.max_depth, self.max_features = n_trees, min_leaf, max_depth, max_features

    def fit(self, X, y, rng=None):
        rng = rng if rng is not None else np.random.default_rng(0)
        X = np.atleast_2d(np.asarray(X, float))
        y = np.asarray(y, float)
        if len(X) == 0 or len(X) != len(y):
            raise ValueError("X and y must be non-empty with matching lengths")
        n, d = X.shape
        raw_feat = self.max_features if self.max_features is not None else (max(1, int(np.ceil(d / 3))) if d > 2 else d)
        n_feat = max(1, min(int(raw_feat), d))
        self.trees = []
        for _ in range(self.n_trees):
            idx = rng.integers(0, n, n)
            self.trees.append(_build(X, y, idx, self.min_leaf, self.max_depth, rng, 0, n_feat))
        self.X, self.y = X, y
        return self

    def predict(self, X_new) -> dict:
        Xn = np.atleast_2d(np.asarray(X_new, float))
        M = np.empty((len(self.trees), len(Xn)))
        V = np.empty((len(self.trees), len(Xn)))
        for b, t in enumerate(self.trees):
            for i, x in enumerate(Xn):
                M[b, i], V[b, i] = _predict_leaf(t, x)
        mean = M.mean(axis=0)
        var = np.maximum(np.mean(M * M + V, axis=0) - mean * mean, 0.0)
        return {"mean": mean, "std": np.sqrt(var), "var": var}


def forest_bo(
    f, bounds, n_init: int = 10, n_iter: int = 30, rng=None, n_cand: int = 2000, X0=None, y0=None, **forest_kw
) -> dict:
    """BO with the random-forest surrogate and EI over random candidates (supports warm-starting via X0, y0)."""
    from . import benchmarks as bm
    from .bayesopt import initial_design

    rng = rng if rng is not None else np.random.default_rng(0)
    d = len(bounds)
    if X0 is None:
        U = initial_design(n_init, d, rng)
        y = np.array([f(bm.from_unit(u, bounds)) for u in U], float)
    else:
        U = bm.to_unit(np.atleast_2d(np.asarray(X0, float)), bounds)
        y = np.asarray(y0, float)
        if len(U) == 0 or len(U) != len(y):
            raise ValueError("X0 and y0 must be non-empty with matching lengths")
    for _ in range(n_iter):
        rf = RandomForest(**forest_kw).fit(U, y, rng)
        cand = rng.random((n_cand, d))
        p = rf.predict(cand)
        ei = acq.expected_improvement(p["mean"], p["std"] + 1e-9, float(y.min()))
        u = cand[int(np.argmax(ei))]
        U = np.vstack([U, u])
        y = np.r_[y, f(bm.from_unit(u, bounds))]
    i = int(np.argmin(y))
    return {
        "X": bm.from_unit(U, bounds),
        "y": y,
        "best_x": bm.from_unit(U[i], bounds),
        "best_y": float(y[i]),
        "bounds": bounds,
    }
