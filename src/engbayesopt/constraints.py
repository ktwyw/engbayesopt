"""Constrained Bayesian optimisation: unknown inequality constraints c_j(x) <= 0 modelled by their own GPs,
the probability of feasibility, expected feasible improvement (Gardner et al. 2014; Gelbart et al. 2014),
and input transforms for bounded and log-scaled variables.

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
    """P(c(x) <= 0) under the constraint GP (in original constraint units where 0 is the feasibility threshold)."""
    mean, std = np.asarray(mean, float), np.asarray(std, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(std > 0, -mean / std, np.where(mean <= 0, np.inf, -np.inf))
    return norm_cdf(z)


def joint_probability_feasible(con_models, U, con_scales=None) -> np.ndarray:
    """Joint feasibility probability prod_j P(c_j(x) <= 0) assuming conditionally independent constraint GPs."""
    U = np.atleast_2d(np.asarray(U, float))
    if con_scales is None:
        con_scales = [(0.0, 1.0)] * len(con_models)
    pf = np.ones(len(U))
    for m, (cm, cs) in zip(con_models, con_scales):
        q = m.predict(U)
        pf *= probability_feasible(cm + cs * q["mean"], cs * q["std"])
    return pf


def expected_feasible_improvement(obj_model, con_models, U, best_s: float, con_scales=None) -> np.ndarray:
    """EI under the objective GP times prod_j P(c_j(x) <= 0) under the constraint GPs.

    `con_scales` is an optional sequence of `(mean, sd)` tuples when `con_models` were fitted to standardised
    constraint values (as returned by `bayesopt.fit_model`).
    """
    U = np.atleast_2d(np.asarray(U, float))
    p = obj_model.predict(U)
    ei = acq.expected_improvement(p["mean"], p["std"], best_s)
    return ei * joint_probability_feasible(con_models, U, con_scales=con_scales)


def _least_infeasible_index(C: np.ndarray) -> int:
    """Index minimising total positive constraint violation sum_j max(c_j(x), 0)."""
    violation = np.sum(np.maximum(C, 0.0), axis=1)
    return int(np.argmin(violation))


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
    """Minimise f subject to c_j(x) <= 0, each c_j a black box evaluated alongside f.

    When at least one feasible observation exists, maximises Expected Feasible Improvement relative to the
    best feasible observation. When no feasible point has been found yet, maximises the joint probability of
    feasibility prod_j P(c_j(x) <= 0) (Gelbart et al. 2014) to locate the feasible region without infeasible-y bias,
    and falls back to the least-infeasible observation if the budget ends with zero feasible points.
    Supports warm-starting from logged `(X0, y0, C0)` observations.
    """
    if len(bounds) == 0 or any(lo >= hi for lo, hi in bounds):
        raise ValueError("bounds must be non-empty with lo < hi")
    if len(constraints) == 0:
        raise ValueError("constraints must be a non-empty sequence of callables")
    if n_iter < 0 or (X0 is None and n_init < 1):
        raise ValueError("Require n_iter >= 0 and n_init >= 1")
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
        if C0 is not None:
            C0_arr = np.asarray(C0, float)
            C = C0_arr[:, None] if (C0_arr.ndim == 1 and len(constraints) == 1) else np.atleast_2d(C0_arr)
        else:
            C = np.array([[c(x) for c in constraints] for x in X], float)
        if len(X) == 0 or len(X) != len(y) or C.shape != (len(X), len(constraints)):
            raise ValueError("X0, y0, and C0 must be non-empty with matching shapes")

    hist = []
    for it in range(n_iter):
        feas = np.all(C <= 0, axis=1)
        obj_model, mu, sd = bo.fit_model(U, y, kernel, rng=rng)
        con_fits = [bo.fit_model(U, C[:, j], kernel, rng=rng) for j in range(len(constraints))]
        con_models = [fit[0] for fit in con_fits]
        con_scale = [(fit[1], fit[2]) for fit in con_fits]
        has_feas = bool(feas.any())
        best_s = float(np.min((y[feas] - mu) / sd)) if has_feas else 0.0

        def score(
            Ucand, obj_model=obj_model, best_s=best_s, con_models=con_models, con_scale=con_scale, has_feas=has_feas
        ):
            if has_feas:
                return expected_feasible_improvement(obj_model, con_models, Ucand, best_s, con_scales=con_scale)
            return joint_probability_feasible(con_models, Ucand, con_scales=con_scale)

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
                [(0.0, 1.0)] * d,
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
    i = int(np.argmin(np.where(feas, y, np.inf))) if feas.any() else _least_infeasible_index(C)
    # Posterior-mean denoised recommendation among feasible observations (guards against noisy winner's curse)
    obj_final, mu_f, sd_f = bo.fit_model(U, y, kernel, rng=rng)
    p_obs = mu_f + sd_f * obj_final.predict(U)["mean"]
    i_rec = int(np.argmin(np.where(feas, p_obs, np.inf))) if feas.any() else i
    return {
        "X": X,
        "y": y,
        "C": C,
        "feasible": feas,
        "best_x": X[i],
        "best_y": float(y[i]),
        "recommend_x": X[i_rec],
        "recommend_mean": float(p_obs[i_rec]),
        "history": hist,
        "bounds": bounds,
    }


class LogTransform:
    """Map a strictly positive variable on a log scale (concentrations, learning rates) to [0, 1]."""

    def __init__(self, lo: float, hi: float):
        if not (0.0 < lo < hi):
            raise ValueError("LogTransform requires 0 < lo < hi")
        self.lo, self.hi = float(np.log(lo)), float(np.log(hi))

    def to_unit(self, x):
        xa = np.asarray(x, float)
        if np.any(xa <= 0):
            raise ValueError("LogTransform.to_unit requires strictly positive x > 0")
        out = (np.log(xa) - self.lo) / (self.hi - self.lo)
        return out if out.ndim else float(out)

    def from_unit(self, u):
        ua = np.asarray(u, float)
        out = np.exp(self.lo + ua * (self.hi - self.lo))
        return out if out.ndim else float(out)
