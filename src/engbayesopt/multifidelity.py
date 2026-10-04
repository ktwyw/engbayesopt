"""Two-fidelity Gaussian processes (Kennedy & O'Hagan 2000 autoregressive model) fitted recursively as in
Le Gratiet (2013): a GP for the cheap source, then a GP for the discrepancy d(x) = f_high(x) - rho f_low(x);
predictions at the high fidelity combine both. A cost-aware acquisition picks the fidelity by expected
improvement per unit cost, with the low fidelity's value discounted by its correlation with the high.

>>> import numpy as np
>>> from engbayesopt import multifidelity as mf, benchmarks as bm
>>> Xl = np.linspace(0, 1, 11)[:, None]; Xh = np.array([[0.1], [0.4], [0.7], [0.9]])
>>> m = mf.TwoFidelityGP().fit(Xl, [bm.forrester_low(x) for x in Xl], Xh, [bm.forrester(x) for x in Xh])
>>> bool(m.rho > 0) and len(m.predict(Xl)["mean"]) == 11
True
"""

from __future__ import annotations

import numpy as np

from . import acquisition as acq
from . import benchmarks as bm
from . import gp as gpm
from . import kernels as kn


class TwoFidelityGP:
    """f_high(x) = rho f_low(x) + d(x), with independent GPs for f_low and d; rho by maximum marginal
    likelihood of the discrepancy GP (a grid then golden-section search)."""

    def __init__(self, kernel_low=None, kernel_delta=None, noise: float = 1e-6):
        self.kl = kernel_low if kernel_low is not None else kn.Matern(0.3, 1.0, 2.5)
        self.kd = kernel_delta if kernel_delta is not None else kn.Matern(0.3, 1.0, 2.5)
        self.noise = noise

    def fit(self, X_low, y_low, X_high, y_high, rng=None):
        X_low, X_high = np.atleast_2d(np.asarray(X_low, float)), np.atleast_2d(np.asarray(X_high, float))
        y_low, y_high = np.asarray(y_low, float), np.asarray(y_high, float)
        self.low = gpm.GP(self.kl.copy(), noise=self.noise, mean="constant").fit(X_low, y_low, rng=rng)
        fl = self.low.predict(X_high)["mean"]

        def fit_delta(rho):
            m = gpm.GP(self.kd.copy(), noise=self.noise, mean="constant").fit(
                X_high, y_high - rho * fl, rng=rng, n_starts=3
            )
            return m, m.log_marginal_likelihood()

        # rho by maximum marginal likelihood of the discrepancy GP (profile over a grid, then refine)
        grid = np.linspace(-3, 3, 25)
        scores = [fit_delta(r)[1] for r in grid]
        r0 = grid[int(np.argmax(scores))]
        lo_, hi_ = r0 - 0.25, r0 + 0.25
        for _ in range(12):
            a, b = lo_ + 0.382 * (hi_ - lo_), hi_ - 0.382 * (hi_ - lo_)
            if fit_delta(a)[1] < fit_delta(b)[1]:
                lo_ = a
            else:
                hi_ = b
        self.rho = float(0.5 * (lo_ + hi_))
        self.delta = fit_delta(self.rho)[0]
        self.X_low, self.X_high, self.y_low, self.y_high = X_low, X_high, y_low, y_high
        return self

    def predict(self, X_new, fidelity: str = "high") -> dict:
        pl = self.low.predict(X_new)
        if fidelity == "low":
            return pl
        pd_ = self.delta.predict(X_new)
        return {
            "mean": self.rho * pl["mean"] + pd_["mean"],
            "var": self.rho**2 * pl["var"] + pd_["var"],
            "std": np.sqrt(self.rho**2 * pl["var"] + pd_["var"]),
        }


def cost_aware_step(model: TwoFidelityGP, U_cand, best_high: float, costs=(1.0, 10.0)) -> dict:
    """Choose (x, fidelity) maximising expected improvement per unit cost: at the high fidelity plain EI; at
    the low fidelity, EI of the induced high-fidelity prediction scaled by the fraction of high-fidelity
    variance the low source would remove (rho^2 var_low / var_high)."""
    ph = model.predict(U_cand, "high")
    ei_h = acq.expected_improvement(ph["mean"], ph["std"], best_high)
    pl = model.predict(U_cand, "low")
    frac = np.clip(model.rho**2 * pl["var"] / np.maximum(ph["var"], 1e-12), 0, 1)
    ei_l = ei_h * frac
    i_h, i_l = int(np.argmax(ei_h / costs[1])), int(np.argmax(ei_l / costs[0]))
    if ei_l[i_l] / costs[0] > ei_h[i_h] / costs[1]:
        return {
            "x": U_cand[i_l],
            "fidelity": "low",
            "score": ei_l[i_l] / costs[0],
            "ei_high": ei_h[i_h],
            "ei_low": ei_l[i_l],
        }
    return {
        "x": U_cand[i_h],
        "fidelity": "high",
        "score": ei_h[i_h] / costs[1],
        "ei_high": ei_h[i_h],
        "ei_low": ei_l[i_l],
    }


def optimize_two_fidelity(
    f_low, f_high, bounds, costs=(1.0, 10.0), budget: float = 60.0, n_init=(8, 3), rng=None, n_cand: int = 1000
) -> dict:
    """Spend a cost budget across the two sources; returns the history of (x, fidelity, y, cumulative cost)."""
    rng = rng if rng is not None else np.random.default_rng(0)
    d = len(bounds)
    from .bayesopt import initial_design

    Ul, Uh = initial_design(n_init[0], d, rng), initial_design(n_init[1], d, rng)
    yl = np.array([f_low(bm.from_unit(u, bounds)) for u in Ul])
    yh = np.array([f_high(bm.from_unit(u, bounds)) for u in Uh])
    spent = n_init[0] * costs[0] + n_init[1] * costs[1]
    hist = []
    while spent < budget:
        m = TwoFidelityGP().fit(Ul, yl, Uh, yh, rng)
        cand = rng.random((n_cand, d))
        step = cost_aware_step(m, cand, float(yh.min()), costs)
        x = bm.from_unit(step["x"], bounds)
        if step["fidelity"] == "low":
            Ul = np.vstack([Ul, step["x"]])
            yl = np.r_[yl, f_low(x)]
            spent += costs[0]
        else:
            Uh = np.vstack([Uh, step["x"]])
            yh = np.r_[yh, f_high(x)]
            spent += costs[1]
        hist.append({"x": x, "fidelity": step["fidelity"], "spent": spent, "best_high": float(yh.min()), "rho": m.rho})
    # finish with one high-fidelity run at the model's predicted optimum if nothing was evaluated there
    m = TwoFidelityGP().fit(Ul, yl, Uh, yh, rng)
    cand = rng.random((n_cand, d))
    u_star = cand[int(np.argmin(m.predict(cand, "high")["mean"]))]
    if np.min(np.linalg.norm(Uh - u_star, axis=1)) > 0.02:
        Uh = np.vstack([Uh, u_star])
        yh = np.r_[yh, f_high(bm.from_unit(u_star, bounds))]
        spent += costs[1]
        hist.append(
            {
                "x": bm.from_unit(u_star, bounds),
                "fidelity": "high (final)",
                "spent": spent,
                "best_high": float(yh.min()),
                "rho": m.rho,
            }
        )
    i = int(np.argmin(yh))
    return {
        "X_low": bm.from_unit(Ul, bounds),
        "y_low": yl,
        "X_high": bm.from_unit(Uh, bounds),
        "y_high": yh,
        "best_x": bm.from_unit(Uh[i], bounds),
        "best_y": float(yh[i]),
        "history": hist,
        "spent": spent,
        "model": m,
    }
