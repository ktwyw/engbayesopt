"""Constrained Bayesian optimisation: unknown inequality constraints c_j(x) <= 0 modelled by their own GPs,
the probability of feasibility, expected feasible improvement (Gardner et al. 2014), and input transforms
for bounded and log-scaled variables.

>>> import numpy as np
>>> from engbayesopt import constraints as cn
>>> float(cn.probability_feasible(np.array([-1.0]), np.array([1.0]))[0]) > 0.8
True
"""

from __future__ import annotations

import numpy as np

from . import acquisition as acq
from . import bayesopt as bo
from . import benchmarks as bm
from . import optim
from .special import norm_cdf


def probability_feasible(mean, std) -> np.ndarray:
    """P(c(x) <= 0) under the constraint GP."""
    mean, std = np.asarray(mean, float), np.asarray(std, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(std > 0, -mean / std, np.where(mean <= 0, np.inf, -np.inf))
    return norm_cdf(z)


def expected_feasible_improvement(obj_model, con_models, U, best_s: float) -> np.ndarray:
    """EI under the objective GP times the probability that every constraint GP is non-positive."""
    p = obj_model.predict(U)
    ei = acq.expected_improvement(p["mean"], p["std"], best_s)
    pf = np.ones(len(U))
    for m in con_models:
        q = m.predict(U)
        pf *= probability_feasible(q["mean"], q["std"])
    return ei * pf


def optimize_constrained(
    f,
    constraints,
    bounds,
    n_init: int = 6,
    n_iter: int = 30,
    rng=None,
    kernel=None,
    X0=None,
    y0=None,
    C0=None,
) -> dict:
    """Minimise f subject to c_j(x) <= 0, each c_j a black box evaluated with f. ``constraints`` is a list of
    functions. Infeasible points are still used to train the constraint models. Before any feasible point is
    observed, the acquisition maximises the pure probability of feasibility (Gardner et al. 2014); once at
    least one feasible point exists, it maximises expected feasible improvement (EI * PF). Optional warm-start
    data ``(X0, y0, C0)`` may be supplied."""
    rng = rng if rng is not None else np.random.default_rng(0)
    d = len(bounds)
    if X0 is None:
        U = bo.initial_design(n_init, d, rng)
        X = bm.from_unit(U, bounds)
        y = np.array([f(x) for x in X], float)
        C = np.array([[c(x) for c in constraints] for x in X], float)
    else:
        X = np.atleast_2d(np.asarray(X0, float))
        U = bm.to_unit(X, bounds)
        y = np.asarray(y0, float)
        if C0 is None:
            C = np.array([[c(x) for c in constraints] for x in X], float)
        else:
            C = np.asarray(C0, float)
            if C.ndim == 1:
                C = C[:, None]
    hist = []
    for it in range(n_iter):
        feas = np.all(C <= 0, axis=1)
        obj_model, mu, sd = bo.fit_model(U, y, kernel, rng=rng)
        con_models, con_scale = [], []
        for j in range(len(constraints)):
            cm_gp, cm_mu, cm_sd = bo.fit_model(U, C[:, j], kernel, rng=rng)
            con_models.append(cm_gp)
            con_scale.append((cm_mu, cm_sd))
        has_feas = bool(feas.any())
        best_s = float(np.min((y[feas] - mu) / sd)) if has_feas else None

        def score(
            Ucand,
            obj_model=obj_model,
            best_s=best_s,
            has_feas=has_feas,
            con_models=con_models,
            con_scale=con_scale,
        ):
            pf = np.ones(len(Ucand))
            for m, (cm, cs) in zip(con_models, con_scale):
                q = m.predict(Ucand)
                pf *= probability_feasible(cm + cs * q["mean"], cs * q["std"])
            if not has_feas:
                return pf
            p = obj_model.predict(Ucand)
            ei = acq.expected_improvement(p["mean"], p["std"], best_s)
            return ei * pf

        cand = rng.random((2000, d))
        vals = score(cand)
        best = None
        for i in np.argsort(-vals)[:6]:
            r = optim.lbfgs(
                lambda u: (
                    -float(score(u[None, :])[0]),
                    optim.finite_difference_grad(lambda v: -float(score(v[None, :])[0]), u, 1e-5),
                ),
                cand[i],
                [(0, 1)] * d,
                max_iter=40,
            )
            if best is None or r["fun"] < best["fun"]:
                best = r
        u = best["x"]
        x = bm.from_unit(u, bounds)
        U = np.vstack([U, u])
        X = np.vstack([X, x])
        y = np.r_[y, f(x)]
        C = np.vstack([C, [c(x) for c in constraints]])
        hist.append(
            {"iteration": it, "x": x, "y": float(y[-1]), "feasible": bool(np.all(C[-1] <= 0)), "efi": -best["fun"]}
        )
    feas = np.all(C <= 0, axis=1)
    if feas.any():
        i = int(np.argmin(np.where(feas, y, np.inf)))
    else:
        # Least-infeasible fallback: minimise total positive constraint violation
        violation = np.sum(np.maximum(C, 0.0), axis=1)
        i = int(np.argmin(violation))
    return {
        "X": X,
        "y": y,
        "C": C,
        "feasible": feas,
        "best_x": X[i],
        "best_y": float(y[i]),
        "history": hist,
        "bounds": bounds,
    }


class LogTransform:
    """Map a positive variable that lives on a log scale (concentrations, learning rates) to [0, 1]."""

    def __init__(self, lo: float, hi: float):
        if lo <= 0 or hi <= lo:
            raise ValueError(f"LogTransform requires 0 < lo < hi, got ({lo!r}, {hi!r})")
        self.lo, self.hi = float(np.log(lo)), float(np.log(hi))

    def to_unit(self, x):
        return (np.log(x) - self.lo) / (self.hi - self.lo)

    def from_unit(self, u):
        return np.exp(self.lo + u * (self.hi - self.lo))
