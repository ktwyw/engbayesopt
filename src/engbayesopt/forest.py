"""A random-forest surrogate (bootstrapped regression trees with the between-tree spread as uncertainty),
in the spirit of SMAC, for inputs that include categorical or conditional dimensions where a GP kernel is
awkward. Deliberately small: axis-aligned splits, mean leaves, no pruning.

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
    n = len(idx)
    if n < 2 * min_leaf or depth >= max_depth or np.ptp(y[idx]) == 0:
        return {"leaf": float(y[idx].mean())}
    feats = rng.choice(X.shape[1], n_feat, replace=False)
    best = None
    for j in feats:
        v = X[idx, j]
        order = np.argsort(v)
        vs, ys = v[order], y[idx][order]
        # O(n) prefix sums for left/right sum of squared errors
        csum = np.cumsum(ys)
        csum2 = np.cumsum(ys * ys)
        tot = csum[-1]
        tot2 = csum2[-1]
        ks = np.arange(min_leaf, n - min_leaf + 1)
        valid = vs[ks] != vs[ks - 1]
        if not np.any(valid):
            continue
        ks = ks[valid]
        s_l = csum[ks - 1]
        s2_l = csum2[ks - 1]
        n_l = ks.astype(float)
        n_r = (n - ks).astype(float)
        s_r = tot - s_l
        s2_r = tot2 - s2_l
        sse_arr = np.maximum(s2_l - s_l * s_l / n_l, 0.0) + np.maximum(s2_r - s_r * s_r / n_r, 0.0)
        m_idx = int(np.argmin(sse_arr))
        sse = float(sse_arr[m_idx])
        if best is None or sse < best[0]:
            k_best = int(ks[m_idx])
            best = (sse, int(j), float(0.5 * (vs[k_best] + vs[k_best - 1])))
    if best is None:
        return {"leaf": float(y[idx].mean())}
    _, j, thr = best
    li, ri = idx[X[idx, j] <= thr], idx[X[idx, j] > thr]
    if len(li) == 0 or len(ri) == 0:
        return {"leaf": float(y[idx].mean())}
    return {
        "feature": j,
        "threshold": thr,
        "left": _build(X, y, li, min_leaf, max_depth, rng, depth + 1, n_feat),
        "right": _build(X, y, ri, min_leaf, max_depth, rng, depth + 1, n_feat),
    }


def _predict(tree, x):
    while "leaf" not in tree:
        tree = tree["left"] if x[tree["feature"]] <= tree["threshold"] else tree["right"]
    return tree["leaf"]


class RandomForest:
    def __init__(self, n_trees: int = 50, min_leaf: int = 3, max_depth: int = 12, max_features=None):
        self.n_trees, self.min_leaf, self.max_depth, self.max_features = n_trees, min_leaf, max_depth, max_features

    def fit(self, X, y, rng=None):
        rng = rng if rng is not None else np.random.default_rng(0)
        X, y = np.atleast_2d(np.asarray(X, float)), np.asarray(y, float)
        n, d = X.shape
        n_feat = self.max_features or max(1, int(np.ceil(d / 3)) if d > 2 else d)
        self.trees = []
        for _ in range(self.n_trees):
            idx = rng.integers(0, n, n)
            self.trees.append(_build(X, y, idx, self.min_leaf, self.max_depth, rng, 0, n_feat))
        self.X, self.y = X, y
        return self

    def predict(self, X_new) -> dict:
        Xn = np.atleast_2d(np.asarray(X_new, float))
        P = np.array([[_predict(t, x) for x in Xn] for t in self.trees])
        ddof = 1 if len(self.trees) > 1 else 0
        return {"mean": P.mean(axis=0), "std": P.std(axis=0, ddof=ddof), "var": P.var(axis=0, ddof=ddof)}


def forest_bo(f, bounds, n_init: int = 10, n_iter: int = 30, rng=None, n_cand: int = 2000, **forest_kw) -> dict:
    """BO with the forest surrogate and EI over random candidates (no gradients needed)."""
    from . import benchmarks as bm
    from .bayesopt import initial_design

    rng = rng if rng is not None else np.random.default_rng(0)
    d = len(bounds)
    U = initial_design(n_init, d, rng)
    y = np.array([f(bm.from_unit(u, bounds)) for u in U])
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
