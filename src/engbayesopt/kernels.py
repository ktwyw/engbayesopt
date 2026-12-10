"""Covariance kernels for Gaussian processes, with analytic gradients with respect to both their
hyperparameters (stored on the log scale so unconstrained optimisation keeps them positive) and
their spatial inputs (used for analytic posterior and acquisition gradients).

Every kernel has ``k(X1, X2)`` returning the covariance matrix, ``params`` (log values), ``names``,
``grads(X)`` returning the list of dK/d(log theta_j) for X against itself, and ``grad_x(x, X)``
returning the (len(X), len(x)) spatial gradient matrix d k(x, X_i) / d x. Kernels can be added
and multiplied.

>>> import numpy as np
>>> from engbayesopt import kernels as kn
>>> k = kn.RBF(lengthscale=0.5, variance=2.0)
>>> float(k(np.array([[0.0]]), np.array([[0.0]]))[0, 0])
2.0
"""

from __future__ import annotations

import copy
import math

import numpy as np


def sqdist(X1, X2, lengthscale) -> np.ndarray:
    """Squared scaled distances ||(x - x')/l||^2 (l scalar or per dimension)."""
    A = np.asarray(X1, float) / lengthscale
    B = np.asarray(X2, float) / lengthscale
    d = (A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2 * A @ B.T
    return np.maximum(d, 0.0)


def _check_positive(name: str, value) -> np.ndarray:
    arr = np.atleast_1d(np.asarray(value, float))
    if np.any(arr <= 0) or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be finite and strictly positive, got {value!r}")
    return arr


class Kernel:
    names: list[str] = []

    def __init__(self):
        self.params = np.zeros(0)

    def __call__(self, X1, X2=None):
        return self.k(X1, X1 if X2 is None else X2)

    def __add__(self, other):
        return Sum(self, other)

    def __mul__(self, other):
        return Product(self, other)

    def copy(self):
        return copy.deepcopy(self)

    def set_params(self, log_params):
        self.params = np.array(log_params, float)

    def diag(self, X) -> np.ndarray:
        """k(x, x) for each row of X, without forming the full matrix."""
        X = np.atleast_2d(np.asarray(X, float))
        return self._diag(X)

    def _diag(self, X: np.ndarray) -> np.ndarray:
        return np.array([self.k(x[None, :], x[None, :])[0, 0] for x in X])

    def grad_diag_x(self, x: np.ndarray) -> np.ndarray:
        """Spatial gradient of k(x, x) with respect to x (zero for stationary kernels)."""
        return np.zeros(len(x), float)

    def grad_x(self, x: np.ndarray, X: np.ndarray) -> np.ndarray:
        """Spatial gradient matrix of shape (len(X), len(x)) with row i equal to d k(x, X_i) / d x."""
        raise NotImplementedError


class RBF(Kernel):
    """Squared-exponential: s^2 exp(-r^2/2) with r = ||x - x'||/l (ARD when lengthscale is a vector)."""

    def __init__(self, lengthscale=1.0, variance=1.0):
        ls = _check_positive("lengthscale", lengthscale)
        var = float(_check_positive("variance", variance)[0])
        self.params = np.r_[np.log(ls), math.log(var)]
        self.d = len(ls)
        self.names = [f"lengthscale_{i}" for i in range(self.d)] if self.d > 1 else ["lengthscale"]
        self.names += ["variance"]

    @property
    def lengthscale(self):
        return np.exp(self.params[: self.d])

    @property
    def variance(self):
        return float(math.exp(self.params[-1]))

    def _diag(self, X: np.ndarray) -> np.ndarray:
        return np.full(len(X), self.variance)

    def k(self, X1, X2):
        return self.variance * np.exp(-0.5 * sqdist(X1, X2, self.lengthscale))

    def grads(self, X):
        X = np.asarray(X, float)
        K = self.k(X, X)
        out = []
        for i in range(self.d):
            di = (
                sqdist(X, X, self.lengthscale)
                if self.d == 1
                else ((X[:, i : i + 1] - X[:, i : i + 1].T) / self.lengthscale[i]) ** 2
            )
            out.append(K * di)  # d/dlog l_i: K * r_i^2 (isotropic: K r^2)
        out.append(K)  # d/dlog s^2
        return out

    def grad_x(self, x: np.ndarray, X: np.ndarray) -> np.ndarray:
        x = np.asarray(x, float)
        X = np.atleast_2d(np.asarray(X, float))
        ls = self.lengthscale
        k_vec = self.k(X, x[None, :])[:, 0]
        diff = x[None, :] - X
        return -k_vec[:, None] * (diff / (ls * ls))


class Matern(Kernel):
    """Matérn kernel with nu = 0.5, 1.5 or 2.5 (ARD when lengthscale is a vector)."""

    def __init__(self, lengthscale=1.0, variance=1.0, nu=2.5):
        if nu not in (0.5, 1.5, 2.5):
            raise ValueError(f"nu must be 0.5, 1.5, or 2.5, got {nu!r}")
        ls = _check_positive("lengthscale", lengthscale)
        var = float(_check_positive("variance", variance)[0])
        self.params = np.r_[np.log(ls), math.log(var)]
        self.d = len(ls)
        self.nu = float(nu)
        self.names = ([f"lengthscale_{i}" for i in range(self.d)] if self.d > 1 else ["lengthscale"]) + ["variance"]

    @property
    def lengthscale(self):
        return np.exp(self.params[: self.d])

    @property
    def variance(self):
        return float(math.exp(self.params[-1]))

    def _diag(self, X: np.ndarray) -> np.ndarray:
        return np.full(len(X), self.variance)

    def _f(self, r):
        if self.nu == 0.5:
            return np.exp(-r)
        if self.nu == 1.5:
            a = math.sqrt(3) * r
            return (1 + a) * np.exp(-a)
        a = math.sqrt(5) * r
        return (1 + a + a * a / 3) * np.exp(-a)

    def _df_dr_over_r(self, r):
        """(1/r) d f/d r, finite at r = 0 for nu in {1.5, 2.5} and zeroed at r = 0 for nu = 0.5."""
        if self.nu == 0.5:
            with np.errstate(divide="ignore", invalid="ignore"):
                return np.where(r > 0, -np.exp(-r) / r, 0.0)
        if self.nu == 1.5:
            return -3 * np.exp(-math.sqrt(3) * r)
        a = math.sqrt(5) * r
        return -(5 / 3) * (1 + a) * np.exp(-a)

    def k(self, X1, X2):
        r = np.sqrt(sqdist(X1, X2, self.lengthscale))
        return self.variance * self._f(r)

    def grads(self, X):
        X = np.asarray(X, float)
        r = np.sqrt(sqdist(X, X, self.lengthscale))
        g = self.variance * self._df_dr_over_r(r)  # (1/r) dK/dr
        out = []
        for i in range(self.d):
            di = r * r if self.d == 1 else ((X[:, i : i + 1] - X[:, i : i + 1].T) / self.lengthscale[i]) ** 2
            out.append(-g * di)  # dK/dlog l_i = (dK/dr / r) * (-r_i^2)
        out.append(self.k(X, X))
        return out

    def grad_x(self, x: np.ndarray, X: np.ndarray) -> np.ndarray:
        x = np.asarray(x, float)
        X = np.atleast_2d(np.asarray(X, float))
        ls = self.lengthscale
        r = np.sqrt(sqdist(X, x[None, :], ls))[:, 0]
        g = self.variance * self._df_dr_over_r(r)
        diff = x[None, :] - X
        return g[:, None] * (diff / (ls * ls))


class RationalQuadratic(Kernel):
    """s^2 (1 + r^2/(2 alpha))^(-alpha): a scale mixture of RBFs."""

    def __init__(self, lengthscale=1.0, variance=1.0, alpha=1.0):
        ls = float(_check_positive("lengthscale", lengthscale)[0])
        var = float(_check_positive("variance", variance)[0])
        al = float(_check_positive("alpha", alpha)[0])
        self.params = np.array([math.log(ls), math.log(var), math.log(al)])
        self.names = ["lengthscale", "variance", "alpha"]

    def _diag(self, X: np.ndarray) -> np.ndarray:
        return np.full(len(X), float(math.exp(self.params[1])))

    def k(self, X1, X2):
        ls, v, a = np.exp(self.params)
        return v * (1 + sqdist(X1, X2, ls) / (2 * a)) ** (-a)

    def grads(self, X):
        ls, v, a = np.exp(self.params)
        d2 = sqdist(X, X, ls)
        base = 1 + d2 / (2 * a)
        K = v * base ** (-a)
        dl = K * d2 / base  # d/dlog l
        da = K * (-a * np.log(base) + d2 / (2 * base))  # d/dlog alpha
        return [dl, K, da]

    def grad_x(self, x: np.ndarray, X: np.ndarray) -> np.ndarray:
        x = np.asarray(x, float)
        X = np.atleast_2d(np.asarray(X, float))
        ls, v, a = np.exp(self.params)
        d2 = sqdist(X, x[None, :], ls)[:, 0]
        base = 1.0 + d2 / (2.0 * a)
        k_vec = v * base ** (-a)
        diff = x[None, :] - X
        return -(k_vec / base)[:, None] * (diff / (ls * ls))


class Periodic(Kernel):
    """s^2 exp(-2 sin^2(pi |x - x'| / p) / l^2), acting on the first input coordinate."""

    def __init__(self, lengthscale=1.0, variance=1.0, period=1.0):
        ls = float(_check_positive("lengthscale", lengthscale)[0])
        var = float(_check_positive("variance", variance)[0])
        per = float(_check_positive("period", period)[0])
        self.params = np.array([math.log(ls), math.log(var), math.log(per)])
        self.names = ["lengthscale", "variance", "period"]

    def _diag(self, X: np.ndarray) -> np.ndarray:
        return np.full(len(X), float(math.exp(self.params[1])))

    def k(self, X1, X2):
        ls, v, p = np.exp(self.params)
        d = np.abs(np.asarray(X1, float)[:, :1] - np.asarray(X2, float)[:, :1].T)
        return v * np.exp(-2 * np.sin(math.pi * d / p) ** 2 / ls**2)

    def grads(self, X):
        ls, v, p = np.exp(self.params)
        d = np.abs(np.asarray(X, float)[:, :1] - np.asarray(X, float)[:, :1].T)
        s = np.sin(math.pi * d / p)
        K = v * np.exp(-2 * s**2 / ls**2)
        dl = K * 4 * s**2 / ls**2
        dp = K * (-4 * s * np.cos(math.pi * d / p) / ls**2) * (-math.pi * d / p)
        return [dl, K, dp]

    def grad_x(self, x: np.ndarray, X: np.ndarray) -> np.ndarray:
        x = np.asarray(x, float)
        X = np.atleast_2d(np.asarray(X, float))
        ls, v, p = np.exp(self.params)
        diff0 = x[0] - X[:, 0]
        k_vec = v * np.exp(-2.0 * np.sin(math.pi * diff0 / p) ** 2 / (ls * ls))
        out = np.zeros((len(X), len(x)), float)
        out[:, 0] = -k_vec * (2.0 * math.pi / (p * ls * ls)) * np.sin(2.0 * math.pi * diff0 / p)
        return out


class Linear(Kernel):
    """s^2 (x - c)'(x' - c): a Bayesian linear model as a kernel."""

    def __init__(self, variance=1.0, center=0.0):
        var = float(_check_positive("variance", variance)[0])
        self.params = np.array([math.log(var)])
        self.center = center
        self.names = ["variance"]

    def _diag(self, X: np.ndarray) -> np.ndarray:
        diff = X - self.center
        return math.exp(self.params[0]) * np.sum(diff * diff, axis=1)

    def grad_diag_x(self, x: np.ndarray) -> np.ndarray:
        return 2.0 * math.exp(self.params[0]) * (np.asarray(x, float) - self.center)

    def k(self, X1, X2):
        return (
            math.exp(self.params[0]) * (np.asarray(X1, float) - self.center) @ (np.asarray(X2, float) - self.center).T
        )

    def grads(self, X):
        return [self.k(X, X)]

    def grad_x(self, x: np.ndarray, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, float))
        return math.exp(self.params[0]) * (X - self.center)


class Sum(Kernel):
    def __init__(self, a, b):
        self.a, self.b = a, b
        self.names = [f"a.{n}" for n in a.names] + [f"b.{n}" for n in b.names]

    @property
    def params(self):
        return np.r_[self.a.params, self.b.params]

    @params.setter
    def params(self, v):
        n = len(self.a.params)
        self.a.params, self.b.params = np.array(v[:n], float), np.array(v[n:], float)

    def _diag(self, X: np.ndarray) -> np.ndarray:
        return self.a.diag(X) + self.b.diag(X)

    def grad_diag_x(self, x: np.ndarray) -> np.ndarray:
        return self.a.grad_diag_x(x) + self.b.grad_diag_x(x)

    def k(self, X1, X2):
        return self.a.k(X1, X2) + self.b.k(X1, X2)

    def grads(self, X):
        return self.a.grads(X) + self.b.grads(X)

    def grad_x(self, x: np.ndarray, X: np.ndarray) -> np.ndarray:
        return self.a.grad_x(x, X) + self.b.grad_x(x, X)


class Product(Kernel):
    def __init__(self, a, b):
        self.a, self.b = a, b
        self.names = [f"a.{n}" for n in a.names] + [f"b.{n}" for n in b.names]

    @property
    def params(self):
        return np.r_[self.a.params, self.b.params]

    @params.setter
    def params(self, v):
        n = len(self.a.params)
        self.a.params, self.b.params = np.array(v[:n], float), np.array(v[n:], float)

    def _diag(self, X: np.ndarray) -> np.ndarray:
        return self.a.diag(X) * self.b.diag(X)

    def grad_diag_x(self, x: np.ndarray) -> np.ndarray:
        x2 = np.atleast_2d(np.asarray(x, float))
        return self.a.grad_diag_x(x) * self.b.diag(x2)[0] + self.a.diag(x2)[0] * self.b.grad_diag_x(x)

    def k(self, X1, X2):
        return self.a.k(X1, X2) * self.b.k(X1, X2)

    def grads(self, X):
        Ka, Kb = self.a.k(X, X), self.b.k(X, X)
        return [g * Kb for g in self.a.grads(X)] + [Ka * g for g in self.b.grads(X)]

    def grad_x(self, x: np.ndarray, X: np.ndarray) -> np.ndarray:
        x2 = np.atleast_2d(np.asarray(x, float))
        X = np.atleast_2d(np.asarray(X, float))
        ka = self.a.k(X, x2)[:, 0]
        kb = self.b.k(X, x2)[:, 0]
        return self.a.grad_x(x, X) * kb[:, None] + ka[:, None] * self.b.grad_x(x, X)


def check_gradients(kernel, X, eps: float = 1e-6) -> float:
    """Max error between analytic and central-difference gradients of K(X, X) w.r.t. the log parameters."""
    X = np.asarray(X, float)
    kernel = kernel.copy()
    p0 = kernel.params.copy()
    errs = []
    for j, g in enumerate(kernel.grads(X)):
        kernel.params = p0 + eps * np.eye(len(p0))[j]
        Kp = kernel.k(X, X)
        kernel.params = p0 - eps * np.eye(len(p0))[j]
        Km = kernel.k(X, X)
        kernel.params = p0
        errs.append(float(np.max(np.abs((Kp - Km) / (2 * eps) - g))))
    return max(errs)
