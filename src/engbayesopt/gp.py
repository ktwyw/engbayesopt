"""Gaussian-process regression: the posterior by Cholesky factorisation, the log marginal likelihood and
its gradient with respect to the kernel hyperparameters and the noise, hyperparameter fitting by L-BFGS
from several starts, prediction with and without observation noise, analytic spatial gradients of the
posterior mean and standard deviation, sampling from the prior and posterior, leave-one-out predictions,
and a constant mean function. Everything the acquisition functions need.

>>> import numpy as np
>>> from engbayesopt import gp, kernels as kn
>>> X = np.linspace(0, 1, 6)[:, None]; y = np.sin(2 * np.pi * X[:, 0])
>>> m = gp.GP(kn.RBF(0.3), noise=1e-8).fit(X, y)
>>> bool(np.max(np.abs(m.predict(X)["mean"] - y)) < 1e-4)
True
"""

from __future__ import annotations

import math

import numpy as np

from . import kernels as kn
from . import optim


class GP:
    """y = m + f(x) + e, f ~ GP(0, k), e ~ N(0, noise). ``noise`` is a variance; ``fit_noise`` learns it.
    ``mean`` is 'zero', 'constant' (the sample mean, re-estimated) or a number."""

    def __init__(
        self, kernel=None, noise: float = 1e-6, mean="constant", fit_noise: bool = True, noise_floor: float = 1e-10
    ):
        self.kernel = kernel if kernel is not None else kn.Matern(1.0, 1.0, 2.5)
        self.log_noise = math.log(max(noise, noise_floor))
        self.mean_mode = mean
        self.fit_noise = fit_noise
        self.noise_floor = noise_floor
        self.X = self.y = None

    # ------------------------------------------------------------------ core
    @property
    def noise(self) -> float:
        return math.exp(self.log_noise)

    def _mean_value(self, y):
        if self.mean_mode == "zero":
            return 0.0
        if self.mean_mode == "constant":
            return float(np.mean(y))
        return float(self.mean_mode)

    def _factor(self, X, y, kernel=None, log_noise=None):
        kernel = self.kernel if kernel is None else kernel
        ln = self.log_noise if log_noise is None else log_noise
        K = kernel(X, X) + (math.exp(ln) + 1e-12) * np.eye(len(X))
        L = np.linalg.cholesky(K)
        r = y - self._mean_value(y)
        alpha = np.linalg.solve(L.T, np.linalg.solve(L, r))
        return K, L, alpha, r

    def fit(self, X, y, optimize: bool = True, n_starts: int = 5, rng=None, bounds=None):
        """Store the data and (optionally) maximise the log marginal likelihood over the hyperparameters."""
        self.X = np.atleast_2d(np.asarray(X, float))
        self.y = np.asarray(y, float)
        if optimize:
            self.optimize_hyperparameters(n_starts=n_starts, rng=rng, bounds=bounds)
        K, self.L, self.alpha, self.r = self._factor(self.X, self.y)
        self.m0 = self._mean_value(self.y)
        return self

    def log_marginal_likelihood(self, params=None) -> float:
        """log p(y | X, theta) = -1/2 r'K^-1 r - 1/2 log|K| - n/2 log 2 pi."""
        if params is not None:
            k = self.kernel.copy()
            k.params = params[: len(self.kernel.params)]
            ln = params[-1] if self.fit_noise else self.log_noise
        else:
            k, ln = self.kernel, self.log_noise
        try:
            K, L, alpha, r = self._factor(self.X, self.y, k, ln)
        except np.linalg.LinAlgError:
            return -math.inf
        return float(-0.5 * r @ alpha - np.sum(np.log(np.diag(L))) - 0.5 * len(r) * math.log(2 * math.pi))

    def lml_and_grad(self, params):
        """Negative log marginal likelihood and its gradient w.r.t. [log kernel params, log noise]."""
        k = self.kernel.copy()
        k.params = params[: len(self.kernel.params)]
        ln = params[-1] if self.fit_noise else self.log_noise
        try:
            K, L, alpha, r = self._factor(self.X, self.y, k, ln)
        except np.linalg.LinAlgError:
            return 1e300, np.zeros(len(params))
        n = len(r)
        lml = -0.5 * r @ alpha - np.sum(np.log(np.diag(L))) - 0.5 * n * math.log(2 * math.pi)
        Kinv = np.linalg.solve(L.T, np.linalg.solve(L, np.eye(n)))
        W = np.outer(alpha, alpha) - Kinv  # d lml / dK = 1/2 W
        grads = [0.5 * np.sum(W * G) for G in k.grads(self.X)]
        if self.fit_noise:
            grads.append(0.5 * np.trace(W) * math.exp(ln))  # dK/dlog noise = noise I
        return float(-lml), -np.array(grads)

    def optimize_hyperparameters(self, n_starts: int = 5, rng=None, bounds=None) -> dict:
        """Multi-start L-BFGS on the negative log marginal likelihood. Default bounds: log parameters in
        [-6, 6] (lengthscales relative to the data scale), log noise >= log noise_floor."""
        rng = rng if rng is not None else np.random.default_rng(0)
        p0 = np.r_[self.kernel.params, [self.log_noise]] if self.fit_noise else self.kernel.params.copy()
        d = len(p0)
        if bounds is None:
            bounds = [(-6.0, 6.0)] * (d - (1 if self.fit_noise else 0))
            if self.fit_noise:
                bounds.append((math.log(self.noise_floor), 2.0))
        starts = [p0] + [np.array([rng.uniform(lo, hi) for lo, hi in bounds]) for _ in range(n_starts - 1)]
        best = optim.multistart(self.lml_and_grad, starts, bounds)
        self.kernel.params = best["x"][: len(self.kernel.params)]
        if self.fit_noise:
            self.log_noise = float(best["x"][-1])
        return {"lml": -best["fun"], "params": best["x"]}

    # ------------------------------------------------------------------ prediction
    def predict(self, X_new, include_noise: bool = False, full_cov: bool = False) -> dict:
        """Posterior mean and variance (or covariance) at new points; include_noise adds the observation noise."""
        Xn = np.atleast_2d(np.asarray(X_new, float))
        Ks = self.kernel(self.X, Xn)
        mean = self.m0 + Ks.T @ self.alpha
        v = np.linalg.solve(self.L, Ks)
        if full_cov:
            cov = self.kernel(Xn, Xn) - v.T @ v
            if include_noise:
                cov = cov + self.noise * np.eye(len(Xn))
            return {
                "mean": mean,
                "cov": cov,
                "var": np.maximum(np.diag(cov), 0.0),
                "std": np.sqrt(np.maximum(np.diag(cov), 0.0)),
            }
        var = self.kernel.diag(Xn) - np.sum(v * v, axis=0)
        if include_noise:
            var = var + self.noise
        var = np.maximum(var, 0.0)
        return {"mean": mean, "var": var, "std": np.sqrt(var)}

    def predict_grad(self, x, eps: float = 1e-6) -> dict:
        """Posterior mean, std, variance and their spatial gradients at a single point.

        Uses analytic kernel gradients ``kernel.grad_x`` when available, falling back to central
        differences for custom kernels that do not implement ``grad_x``.
        """
        x = np.asarray(x, float).ravel()
        x2 = x[None, :]
        try:
            J = self.kernel.grad_x(x, self.X)  # shape (n, d): row i = d k(x, X_i) / d x
            dk_diag = self.kernel.grad_diag_x(x)
        except NotImplementedError:
            p0 = self.predict(x2)
            d = len(x)
            gm, gs, gv = np.empty(d), np.empty(d), np.empty(d)
            for j in range(d):
                xp, xm = x.copy(), x.copy()
                xp[j] += eps
                xm[j] -= eps
                pp, pm = self.predict(xp[None, :]), self.predict(xm[None, :])
                gm[j] = (pp["mean"][0] - pm["mean"][0]) / (2 * eps)
                gs[j] = (pp["std"][0] - pm["std"][0]) / (2 * eps)
                gv[j] = (pp["var"][0] - pm["var"][0]) / (2 * eps)
            return {
                "mean": float(p0["mean"][0]),
                "std": float(p0["std"][0]),
                "var": float(p0["var"][0]),
                "dmean": gm,
                "dstd": gs,
                "dvar": gv,
            }
        k_vec = self.kernel(self.X, x2)[:, 0]
        mean = float(self.m0 + k_vec @ self.alpha)
        w = np.linalg.solve(self.L, k_vec)
        var = max(float(self.kernel.diag(x2)[0] - w @ w), 0.0)
        std = math.sqrt(var)
        Kinv_k = np.linalg.solve(self.L.T, w)
        dmean = J.T @ self.alpha
        dvar = dk_diag - 2.0 * (J.T @ Kinv_k)
        dstd = dvar / (2.0 * std) if std > 1e-12 else np.zeros_like(dmean)
        return {"mean": mean, "std": std, "var": var, "dmean": dmean, "dstd": dstd, "dvar": dvar}

    def sample(self, X_new, n: int = 1, rng=None, jitter: float = 1e-9) -> np.ndarray:
        """Draws from the posterior (or the prior if unfitted) at X_new, shape (n, len(X_new))."""
        rng = rng if rng is not None else np.random.default_rng(0)
        Xn = np.atleast_2d(np.asarray(X_new, float))
        if self.X is None:
            m_prior = 0.0 if self.mean_mode in ("zero", "constant") else float(self.mean_mode)
            mean, cov = np.full(len(Xn), m_prior), self.kernel(Xn, Xn)
        else:
            p = self.predict(Xn, full_cov=True)
            mean, cov = p["mean"], p["cov"]
        L = np.linalg.cholesky(cov + jitter * np.eye(len(Xn)))
        return mean + (L @ rng.standard_normal((len(Xn), n))).T

    def loo(self) -> dict:
        """Leave-one-out predictive means and variances without refitting (holding the mean offset m0 fixed;
        Rasmussen & Williams 5.4.2)."""
        n = len(self.y)
        Kinv = np.linalg.solve(self.L.T, np.linalg.solve(self.L, np.eye(n)))
        diag = np.diag(Kinv)
        mu = self.y - self.alpha / diag
        var = 1.0 / diag
        ll = -0.5 * np.log(2 * math.pi * var) - 0.5 * (self.y - mu) ** 2 / var
        return {
            "mean": mu,
            "var": var,
            "log_pred_density": float(ll.sum()),
            "rmse": float(np.sqrt(np.mean((self.y - mu) ** 2))),
        }

    def hyperparameters(self) -> dict:
        out = {n: float(math.exp(v)) for n, v in zip(self.kernel.names, self.kernel.params)}
        out["noise"] = self.noise
        out["mean"] = getattr(self, "m0", None)
        return out


def standardize_y(y) -> tuple:
    y = np.asarray(y, float)
    mu, sd = float(y.mean()), float(y.std()) if y.std() > 0 else 1.0
    return (y - mu) / sd, mu, sd
