"""Two-fidelity Gaussian processes (Kennedy & O'Hagan 2000 autoregressive co-kriging model), reducing to
Le Gratiet's (2013) decoupled recursion when high-fidelity points are a noise-free subset of low-fidelity points:
a GP for the cheap source f_low(x), and a conditional Schur-complement discrepancy GP for
f_high(x) | y_low = rho f_low(x) + d(x) whose effective covariance kernel includes the propagated low-fidelity
posterior covariance rho^2 K_{low|y_low}(x, x'). A cost-aware acquisition selects (x, fidelity) by expected
improvement per unit cost, discounting low-fidelity candidates by the exact conditional variance-reduction ratio.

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


class _ConditionalDiscrepancyKernel(kn.Kernel):
    """Effective high-fidelity covariance given y_low: k_delta(A, B) + rho^2 Cov(f_low(A), f_low(B) | y_low)."""

    def __init__(
        self,
        kd: kn.Kernel,
        low_gp: gpm.GP,
        rho: float,
        cached_X: np.ndarray | None = None,
        cached_cov: np.ndarray | None = None,
    ):
        self.kd = kd
        self.low_gp = low_gp
        self.rho = float(rho)
        self.names = list(kd.names)
        self._cached_X = cached_X
        self._cached_cov = cached_cov

    @property
    def params(self):
        return self.kd.params

    @params.setter
    def params(self, v):
        arr = np.asarray(v, float).ravel()
        if len(arr) != len(self.kd.params):
            raise ValueError(f"Expected {len(self.kd.params)} kernel parameters, got {len(arr)}")
        self.kd.params = arr.copy()

    def copy(self):
        return _ConditionalDiscrepancyKernel(
            self.kd.copy(), self.low_gp, self.rho, self._cached_X, self._cached_cov
        )

    def _low_post_cov(self, X1, X2):
        X1 = np.atleast_2d(np.asarray(X1, float))
        X2 = np.atleast_2d(np.asarray(X2, float))
        if (
            self._cached_X is not None
            and self._cached_cov is not None
            and X1.shape == self._cached_X.shape
            and X2.shape == self._cached_X.shape
            and np.array_equal(X1, self._cached_X)
            and (X1 is X2 or np.array_equal(X2, self._cached_X))
        ):
            return self._cached_cov
        v1 = np.linalg.solve(self.low_gp.L, self.low_gp.kernel(self.low_gp.X, X1))
        v2 = v1 if X1 is X2 else np.linalg.solve(self.low_gp.L, self.low_gp.kernel(self.low_gp.X, X2))
        return self.low_gp.kernel(X1, X2) - v1.T @ v2

    def diag(self, X):
        X = np.atleast_2d(np.asarray(X, float))
        return self.kd.diag(X) + (self.rho**2) * self.low_gp.predict(X)["var"]

    def k(self, X1, X2):
        if self.rho == 0.0:
            return self.kd.k(X1, X2)
        return self.kd.k(X1, X2) + (self.rho**2) * self._low_post_cov(X1, X2)

    def grads(self, X):
        return self.kd.grads(X)


class TwoFidelityGP:
    """Autoregressive co-kriging f_high(x) = rho f_low(x) + d(x), fitted via conditional marginal likelihood
    p(y_high | y_low, rho) with a scale-matched weakly informative Gaussian prior on rho over a profile grid
    refined by golden-section search."""

    def __init__(self, kernel_low=None, kernel_delta=None, noise: float = 1e-6, fit_noise: bool = True):
        if noise < 0:
            raise ValueError("noise must be non-negative")
        self.kl = kernel_low if kernel_low is not None else kn.Matern(0.3, 1.0, 2.5)
        self.kd = kernel_delta if kernel_delta is not None else kn.Matern(0.3, 1.0, 2.5)
        self.noise = float(noise)
        self.fit_noise = bool(fit_noise)

    @staticmethod
    def _scaled_bounds(
        kernel: kn.Kernel, y: np.ndarray, fit_noise: bool, noise_floor: float
    ) -> list[tuple[float, float]]:
        import math

        y_var = max(float(np.var(y)), 1e-6)
        log_v = math.log(y_var)
        bnds = []
        for nm in kernel.names:
            if "variance" in nm:
                bnds.append((log_v - 8.0, log_v + 6.0))
            else:
                bnds.append((-3.5, 2.5))
        if fit_noise:
            bnds.append((math.log(noise_floor), log_v + 2.0))
        return bnds

    def fit(self, X_low, y_low, X_high, y_high, rng=None, rho: float | None = None):
        import math

        X_low = np.atleast_2d(np.asarray(X_low, float))
        X_high = np.atleast_2d(np.asarray(X_high, float))
        y_low = np.asarray(y_low, float)
        y_high = np.asarray(y_high, float)
        if len(X_low) == 0 or len(X_high) == 0:
            raise ValueError("X_low and X_high must be non-empty")
        if len(X_low) != len(y_low) or len(X_high) != len(y_high):
            raise ValueError("Input/target lengths must match at both fidelities")

        low_gp = gpm.GP(self.kl.copy(), noise=self.noise, mean="constant", fit_noise=self.fit_noise)
        low_bounds = self._scaled_bounds(low_gp.kernel, y_low, self.fit_noise, low_gp.noise_floor)
        self.low = low_gp.fit(X_low, y_low, rng=rng, bounds=low_bounds)
        fl = self.low.predict(X_high)["mean"]
        v_hh = np.linalg.solve(self.low.L, self.low.kernel(self.low.X, X_high))
        cov_hh = self.low.kernel(X_high, X_high) - v_hh.T @ v_hh
        # Scale-matched weakly informative Gaussian prior rho ~ N(0, tau_rho^2) regularises unidentifiable flat plateaus
        sd_h = max(float(np.std(y_high)), 1e-6)
        sd_l = max(float(np.std(y_low)), 1e-6)
        tau_rho = max(2.0 * sd_h / sd_l, 1.0)
        base_seed = int(rng.integers(0, 2**31 - 1)) if rng is not None else 0

        def fit_delta(r_val: float, starts: int = 2):
            k_eff = _ConditionalDiscrepancyKernel(
                self.kd.copy(), self.low, float(r_val), cached_X=X_high, cached_cov=cov_hh
            )
            sub_rng = np.random.default_rng(base_seed)
            resid = y_high - float(r_val) * fl
            m = gpm.GP(k_eff, noise=self.noise, mean="constant", fit_noise=self.fit_noise)
            d_bounds = self._scaled_bounds(
                self.kd, resid if np.var(resid) > 1e-9 else y_high, self.fit_noise, m.noise_floor
            )
            m.fit(X_high, resid, rng=sub_rng, n_starts=starts, bounds=d_bounds)
            prior = -0.5 * ((float(r_val) / tau_rho) ** 2) - 0.5 * math.log(2.0 * math.pi * tau_rho * tau_rho)
            score = m.log_marginal_likelihood() + prior
            return m, score

        if rho is not None:
            self.rho = float(rho)
            self.delta = fit_delta(self.rho, starts=3)[0]
        else:
            r_max = max(3.0, 2.5 * sd_h / sd_l)
            grid = np.linspace(-r_max, r_max, 25)
            scores = [fit_delta(r, starts=3)[1] for r in grid]
            idx = int(np.argmax(scores))
            step = float(grid[1] - grid[0])
            lo_ = float(grid[max(idx - 1, 0)]) if idx > 0 else float(grid[0]) - 0.5 * step
            hi_ = float(grid[min(idx + 1, len(grid) - 1)]) if idx < len(grid) - 1 else float(grid[-1]) + 0.5 * step
            for _ in range(12):
                a, b = lo_ + 0.382 * (hi_ - lo_), hi_ - 0.382 * (hi_ - lo_)
                if fit_delta(a, starts=3)[1] < fit_delta(b, starts=3)[1]:
                    lo_ = a
                else:
                    hi_ = b
            self.rho = float(0.5 * (lo_ + hi_))
            self.delta = fit_delta(self.rho, starts=3)[0]
        self.X_low, self.X_high, self.y_low, self.y_high = X_low, X_high, y_low, y_high
        return self

    def predict(self, X_new, fidelity: str = "high") -> dict:
        """Posterior moments at `X_new`: `fidelity='high'` returns the full two-fidelity Schur-complement posterior
        f_high | (y_low, y_high); `fidelity='low'` returns the Stage-1 marginal low-fidelity surrogate f_low | y_low."""
        if fidelity not in ("low", "high"):
            raise ValueError(f"Unknown fidelity {fidelity!r}; expected 'low' or 'high'")
        pl = self.low.predict(X_new)
        if fidelity == "low":
            return pl
        pd_ = self.delta.predict(X_new)
        var = np.maximum(pd_["var"], 0.0)
        return {
            "mean": self.rho * pl["mean"] + pd_["mean"],
            "var": var,
            "std": np.sqrt(var),
        }

    def cross_covariance_high_low(self, X_new) -> tuple[np.ndarray, np.ndarray]:
        """Pointwise Cov(f_high(x), f_low(x) | y_low, y_high) and Var(y_low(x) | y_low, y_high) at X_new."""
        Xn = np.atleast_2d(np.asarray(X_new, float))
        pl = self.low.predict(Xn)
        var_l_given_l = pl["var"]
        if self.rho == 0.0:
            return np.zeros(len(Xn)), var_l_given_l + self.low.noise
        # K_{L|L}(X_high, Xn) shape (n_high, n_cand)
        v_h = np.linalg.solve(self.low.L, self.low.kernel(self.low.X, self.X_high))
        v_n = np.linalg.solve(self.low.L, self.low.kernel(self.low.X, Xn))
        k_ll_hn = self.low.kernel(self.X_high, Xn) - v_h.T @ v_n
        k_hl_hn = self.delta.kernel(self.X_high, Xn)
        # Solve S_H^{-1} (rho K_{L|L}(X_H, Xn)) via self.delta.L
        w_hl = np.linalg.solve(self.delta.L, k_hl_hn)
        w_ll = np.linalg.solve(self.delta.L, self.rho * k_ll_hn)
        cov_hl = self.rho * var_l_given_l - np.sum(w_hl * w_ll, axis=0)
        var_yl_cond = np.maximum(var_l_given_l - np.sum(w_ll * w_ll, axis=0), 0.0) + self.low.noise
        return cov_hl, var_yl_cond


def cost_aware_step(model: TwoFidelityGP, U_cand, best_high: float, costs=(1.0, 10.0)) -> dict:
    """Choose (x, fidelity) maximising expected improvement per unit cost: at the high fidelity plain EI; at
    the low fidelity, EI of the high-fidelity posterior scaled by the conditional variance-reduction fraction
    Cov(f_high(x), f_low(x) | data)^2 / (Var(y_low(x) | data) Var(f_high(x) | data))."""
    if len(costs) != 2 or costs[0] <= 0 or costs[1] <= 0:
        raise ValueError("costs must be a pair of positive numbers (cost_low, cost_high)")
    U_cand = np.atleast_2d(np.asarray(U_cand, float))
    ph = model.predict(U_cand, "high")
    ei_h = acq.expected_improvement(ph["mean"], ph["std"], best_high)
    cov_hl, var_yl = model.cross_covariance_high_low(U_cand)
    denom = np.maximum(var_yl * ph["var"], 1e-18)
    frac = np.where(ph["var"] > 1e-15, np.clip((cov_hl**2) / denom, 0.0, 1.0), 0.0)
    ei_l = ei_h * frac
    i_h, i_l = int(np.argmax(ei_h / costs[1])), int(np.argmax(ei_l / costs[0]))
    if ei_l[i_l] / costs[0] > ei_h[i_h] / costs[1]:
        return {
            "x": U_cand[i_l],
            "fidelity": "low",
            "score": float(ei_l[i_l] / costs[0]),
            "ei_high": float(ei_h[i_h]),
            "ei_low": float(ei_l[i_l]),
        }
    return {
        "x": U_cand[i_h],
        "fidelity": "high",
        "score": float(ei_h[i_h] / costs[1]),
        "ei_high": float(ei_h[i_h]),
        "ei_low": float(ei_l[i_l]),
    }


def optimize_two_fidelity(
    f_low, f_high, bounds, costs=(1.0, 10.0), budget: float = 60.0, n_init=(8, 3), rng=None, n_cand: int = 1000
) -> dict:
    """Spend at most `budget` cost units across the two sources; returns (X_low, y_low, X_high, y_high, history)."""
    if len(costs) != 2 or costs[0] <= 0 or costs[1] <= 0:
        raise ValueError("costs must be a pair of positive numbers (cost_low, cost_high)")
    if n_init[0] < 1 or n_init[1] < 1:
        raise ValueError("n_init must have at least 1 evaluation at each fidelity")
    init_cost = n_init[0] * costs[0] + n_init[1] * costs[1]
    if budget < init_cost - 1e-12:
        raise ValueError(f"budget ({budget}) must be at least initial design cost ({init_cost})")
    rng = rng if rng is not None else np.random.default_rng(0)
    d = len(bounds)
    from .bayesopt import initial_design

    Ul, Uh = initial_design(n_init[0], d, rng), initial_design(n_init[1], d, rng)
    yl = np.array([f_low(bm.from_unit(u, bounds)) for u in Ul])
    yh = np.array([f_high(bm.from_unit(u, bounds)) for u in Uh])
    spent = float(init_cost)
    hist = []
    # Reserve one high-fidelity confirmation slot inside `budget` whenever sequential budget >= costs[1]
    has_confirm_slot = budget >= init_cost + costs[1] - 1e-12
    explore_cap = (budget - costs[1]) if has_confirm_slot else budget
    min_cost = min(float(costs[0]), float(costs[1]))

    while spent + min_cost <= explore_cap + 1e-12:
        m = TwoFidelityGP().fit(Ul, yl, Uh, yh, rng)
        cand = rng.random((n_cand, d))
        step = cost_aware_step(m, cand, float(yh.min()), costs)
        if step["fidelity"] == "low" and spent + costs[0] <= explore_cap + 1e-12:
            x = bm.from_unit(step["x"], bounds)
            Ul = np.vstack([Ul, step["x"]])
            yl = np.r_[yl, f_low(x)]
            spent += float(costs[0])
            hist.append({"x": x, "fidelity": "low", "spent": spent, "best_high": float(yh.min()), "rho": m.rho})
        elif step["fidelity"] == "high" and spent + costs[1] <= explore_cap + 1e-12:
            x = bm.from_unit(step["x"], bounds)
            Uh = np.vstack([Uh, step["x"]])
            yh = np.r_[yh, f_high(x)]
            spent += float(costs[1])
            hist.append({"x": x, "fidelity": "high", "spent": spent, "best_high": float(yh.min()), "rho": m.rho})
        elif (
            spent + costs[0] <= explore_cap + 1e-12
            and step["ei_low"] / costs[0] >= 0.15 * (step["ei_high"] / costs[1])
            and step["ei_low"] > 0.0
        ):
            # Sub-high exploration remainder: spend cheap probes before final confirmation when proxy is informative
            ph = m.predict(cand, "high")
            ei_h = acq.expected_improvement(ph["mean"], ph["std"], float(yh.min()))
            cov_hl, var_yl = m.cross_covariance_high_low(cand)
            denom = np.maximum(var_yl * ph["var"], 1e-18)
            frac = np.where(ph["var"] > 1e-15, np.clip((cov_hl**2) / denom, 0.0, 1.0), 0.0)
            u_l = cand[int(np.argmax(ei_h * frac))]
            x = bm.from_unit(u_l, bounds)
            Ul = np.vstack([Ul, u_l])
            yl = np.r_[yl, f_low(x)]
            spent += float(costs[0])
            hist.append({"x": x, "fidelity": "low", "spent": spent, "best_high": float(yh.min()), "rho": m.rho})
        else:
            # Uninformative low-fidelity proxy or exploration cap reached
            break

    if has_confirm_slot and spent + costs[1] <= budget + 1e-12:
        m = TwoFidelityGP().fit(Ul, yl, Uh, yh, rng)
        cand = rng.random((n_cand, d))
        ph = m.predict(cand, "high")
        u_star = cand[int(np.argmin(ph["mean"]))]
        if float(np.min(np.linalg.norm(Uh - u_star, axis=1))) > 0.02:
            u_h = u_star
            fid_label = "high (final)"
        else:
            ei_h = acq.expected_improvement(ph["mean"], ph["std"], float(yh.min()))
            u_h = cand[int(np.argmax(ei_h))] if float(np.max(ei_h)) > 0.0 else u_star
            fid_label = "high"
        x = bm.from_unit(u_h, bounds)
        Uh = np.vstack([Uh, u_h])
        yh = np.r_[yh, f_high(x)]
        spent += float(costs[1])
        hist.append({"x": x, "fidelity": fid_label, "spent": spent, "best_high": float(yh.min()), "rho": m.rho})

    # Spend any residual sub-high-cost remainder ONLY when cost_aware_step still prefers low fidelity
    while spent + costs[0] <= budget + 1e-12:
        m = TwoFidelityGP().fit(Ul, yl, Uh, yh, rng)
        cand = rng.random((n_cand, d))
        step = cost_aware_step(m, cand, float(yh.min()), costs)
        if step["fidelity"] != "low":
            break
        x = bm.from_unit(step["x"], bounds)
        Ul = np.vstack([Ul, step["x"]])
        yl = np.r_[yl, f_low(x)]
        spent += float(costs[0])
        hist.append({"x": x, "fidelity": "low", "spent": spent, "best_high": float(yh.min()), "rho": m.rho})

    m = TwoFidelityGP().fit(Ul, yl, Uh, yh, rng)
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
