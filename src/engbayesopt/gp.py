"""Gaussian-process regression: the posterior by Cholesky factorisation, the log marginal likelihood and
its gradient with respect to the kernel hyperparameters and the noise, hyperparameter fitting by L-BFGS
from several starts, prediction with and without observation noise, sampling from the prior and posterior,
leave-one-out predictions, and a constant mean function. Everything the acquisition functions need.

>>> import numpy as np
>>> from engbayesopt import gp, kernels as kn
>>> X = np.linspace(0, 1, 6)[:, None]; y = np.sin(2 * np.pi * X[:, 0])
>>> m = gp.GP(kn.RBF(0.3), noise=1e-8).fit(X, y)
>>> bool(np.max(np.abs(m.predict(X)["mean"] - y)) < 1e-4)
True
"""

from __future__ import annotations

import math
import numbers

import numpy as np

from . import kernels as kn
from . import optim


class GP:
    """y = m + f(x) + e, f ~ GP(0, k), e ~ N(0, noise). `noise` is a variance; `fit_noise` learns it.
    `mean` is 'zero', 'constant' (the sample mean, re-estimated) or a number."""

    def __init__(
        self, kernel=None, noise: float = 1e-6, mean="constant", fit_noise: bool = True, noise_floor: float = 1e-10
    ):
        if noise < 0 or not math.isfinite(noise):
            raise ValueError("noise variance must be finite and non-negative")
        if noise_floor <= 0 or not math.isfinite(noise_floor):
            raise ValueError("noise_floor must be finite and strictly positive")
        is_real_mean = (
            isinstance(mean, numbers.Real) and not isinstance(mean, bool) and math.isfinite(float(mean))
        )
        if not (mean in ("zero", "constant") or is_real_mean):
            raise ValueError("mean must be 'zero', 'constant', or a finite numeric scalar")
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
        X_arr = np.asarray(X, float)
        if X_arr.ndim == 1:
            X_arr = X_arr[:, None]
        if X_arr.ndim != 2 or len(X_arr) < 1:
            raise ValueError("X must be a non-empty 1-D or 2-D array of observations")
        y_arr = np.asarray(y, float)
        if y_arr.ndim != 1 or len(y_arr) != len(X_arr):
            raise ValueError("y must be a 1-D array with the same number of rows as X")
        if not (np.all(np.isfinite(X_arr)) and np.all(np.isfinite(y_arr))):
            raise ValueError("X and y must contain finite values")
        self.X = X_arr
        self.y = y_arr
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
        """Multi-start L-BFGS on the negative log marginal likelihood. Default bounds use [-6, 6] for unit-scale
        log parameters, expanding variance and noise bounds automatically when targets have large or tiny scale."""
        rng = rng if rng is not None else np.random.default_rng(0)
        p0 = np.r_[self.kernel.params, [self.log_noise]] if self.fit_noise else self.kernel.params.copy()
        if bounds is None:
            y_var = float(np.var(self.y)) if (self.y is not None and len(self.y) > 1) else 1.0
            log_yv = math.log(max(y_var, 1e-12))
            bounds = []
            for idx, nm in enumerate(self.kernel.names):
                p_init = float(p0[idx])
                if "variance" in nm:
                    lo = min(-6.0, log_yv - 8.0, p_init - 2.0)
                    hi = max(6.0, log_yv + 4.0, p_init + 2.0)
                else:
                    lo = min(-6.0, p_init - 2.0)
                    hi = max(6.0, p_init + 2.0)
                bounds.append((lo, hi))
            if self.fit_noise:
                bounds.append((math.log(self.noise_floor), max(2.0, log_yv + 2.0, float(p0[-1]) + 2.0)))
        starts = [p0] + [np.array([rng.uniform(lo, hi) for lo, hi in bounds]) for _ in range(n_starts - 1)]
        best = optim.multistart(self.lml_and_grad, starts, bounds)
        self.kernel.params = best["x"][: len(self.kernel.params)]
        if self.fit_noise:
            self.log_noise = float(best["x"][-1])
        return {"lml": -best["fun"], "params": best["x"]}

    # ------------------------------------------------------------------ prediction
    def _coerce_X_new(self, X_new) -> np.ndarray:
        arr = np.asarray(X_new, float)
        d_exp = self.X.shape[1] if self.X is not None else getattr(self.kernel, "d", None)
        if arr.ndim == 0:
            if d_exp not in (None, 1):
                raise ValueError(f"Scalar X_new invalid for fitted dimension d={d_exp}")
            arr = arr.reshape(1, 1)
        elif arr.ndim == 1:
            if d_exp is None or d_exp == 1:
                arr = arr[:, None]
            elif len(arr) == d_exp:
                arr = arr[None, :]
            else:
                raise ValueError(f"1-D X_new of length {len(arr)} does not match input dimension d={d_exp}")
        elif arr.ndim != 2:
            raise ValueError(f"Expected 1-D or 2-D X_new, got shape {arr.shape}")
        if d_exp is not None and arr.shape[1] != d_exp:
            raise ValueError(f"X_new has {arr.shape[1]} columns, expected {d_exp}")
        return arr

    def predict(self, X_new, include_noise: bool = False, full_cov: bool = False) -> dict:
        """Posterior mean and variance (or covariance) at new points; include_noise adds the observation noise."""
        Xn = self._coerce_X_new(X_new)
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
        """Spatial gradients of the posterior mean and std at a single point by central differences
        (pair with `acquisition.ei_grad`)."""
        xv = np.asarray(x, float).ravel()
        if self.X is not None and len(xv) != self.X.shape[1]:
            raise ValueError(f"Expected point of dimension {self.X.shape[1]}, got {len(xv)}")
        d = len(xv)
        gm, gs = np.empty(d), np.empty(d)
        for j in range(d):
            h = eps * max(1.0, abs(xv[j]))
            xp, xm = xv.copy(), xv.copy()
            xp[j] += h
            xm[j] -= h
            pp, pm = self.predict(xp[None, :]), self.predict(xm[None, :])
            gm[j] = (pp["mean"][0] - pm["mean"][0]) / (2.0 * h)
            gs[j] = (pp["std"][0] - pm["std"][0]) / (2.0 * h)
        return {"dmean": gm, "dstd": gs}

    def sample(self, X_new, n: int = 1, rng=None, jitter: float = 1e-9) -> np.ndarray:
        """Draws from the posterior (or the prior if unfitted) at X_new, shape (n, len(X_new))."""
        rng = rng if rng is not None else np.random.default_rng(0)
        Xn = self._coerce_X_new(X_new)
        if self.X is None:
            m_prior = 0.0 if self.mean_mode in ("zero", "constant") else float(self.mean_mode)
            mean, cov = np.full(len(Xn), m_prior), self.kernel(Xn, Xn)
        else:
            p = self.predict(Xn, full_cov=True)
            mean, cov = p["mean"], p["cov"]
        cov = 0.5 * (cov + cov.T)
        prior_diag = self.kernel.diag(Xn) if len(Xn) else np.ones(1)
        scale = max(1.0, float(np.max(prior_diag)), float(np.max(np.diag(cov))) if len(Xn) else 1.0)
        eye = np.eye(len(Xn))
        L = None
        for mult in (1.0, 10.0, 100.0, 1e4):
            try:
                L = np.linalg.cholesky(cov + (jitter * mult * scale) * eye)
                break
            except np.linalg.LinAlgError:
                continue
        if L is None:
            eig_vals, eig_vecs = np.linalg.eigh(cov)
            L = eig_vecs * np.sqrt(np.maximum(eig_vals, 0.0))
        return mean + (L @ rng.standard_normal((len(Xn), n))).T

    def loo(self) -> dict:
        """Fast analytic leave-one-out predictive means and variances holding hyperparameters and plug-in
        mean m0 fixed (Rasmussen & Williams 2006, Section 5.4.2, Eq. 5.12)."""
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
