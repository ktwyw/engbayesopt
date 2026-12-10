"""Acquisition functions for minimisation on a fitted GP, as functions of (mean, std) with their
analytic gradients where closed forms exist, plus the sampling-based ones (Thompson, max-value, batch).

All functions assume MINIMISATION of the objective; use -y for maximisation. ``best`` is the incumbent value
(the smallest observed y, or the smallest posterior mean for noisy problems).

>>> import numpy as np
>>> from engbayesopt import acquisition as acq
>>> round(float(acq.expected_improvement(np.array([0.0]), np.array([1.0]), best=0.0)[0]), 6)
0.398942
"""

from __future__ import annotations

import math

import numpy as np

from .special import log_norm_cdf, mills_ratio, norm_cdf, norm_pdf, norm_ppf


def expected_improvement(mean, std, best: float, xi: float = 0.0) -> np.ndarray:
    """EI(x) = (best - xi - mu) Phi(z) + sigma phi(z), z = (best - xi - mu)/sigma;
    equals max(best - xi - mu, 0) where sigma = 0."""
    mean, std = np.asarray(mean, float), np.asarray(std, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        imp = best - xi - mean
        z = np.where(std > 0, imp / std, 0.0)
        ei = np.where(std > 0, imp * norm_cdf(z) + std * norm_pdf(z), np.maximum(imp, 0.0))
    return ei


def ei_grad(mean, std, dmean, dstd, best: float, xi: float = 0.0) -> np.ndarray:
    """Gradient of EI at one point from the gradients of mean and std: dEI = -Phi(z) dmu + phi(z) dsigma."""
    if std <= 0:
        return np.zeros_like(dmean)
    z = (best - xi - mean) / std
    return -norm_cdf(z) * dmean + norm_pdf(z) * dstd


def probability_of_improvement(mean, std, best: float, xi: float = 0.0) -> np.ndarray:
    mean, std = np.asarray(mean, float), np.asarray(std, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(std > 0, (best - xi - mean) / std, np.where(best - xi - mean > 0, np.inf, -np.inf))
    return norm_cdf(z)


def pi_grad(mean, std, dmean, dstd, best: float, xi: float = 0.0) -> np.ndarray:
    """Gradient of PI at one point from the gradients of mean and std: dPI = -(phi(z)/sigma)(dmu + z dsigma)."""
    if std <= 0:
        return np.zeros_like(dmean)
    z = (best - xi - mean) / std
    return -(norm_pdf(z) / std) * (dmean + z * dstd)


def lower_confidence_bound(mean, std, beta: float = 2.0) -> np.ndarray:
    """LCB = mu - beta * sigma (minimise it); ``beta`` is the exploration multiplier on sigma."""
    return np.asarray(mean, float) - beta * np.asarray(std, float)


def lcb_grad(dmean, dstd, beta: float = 2.0) -> np.ndarray:
    """Gradient of LCB = mu - beta * sigma with respect to x."""
    return np.asarray(dmean, float) - beta * np.asarray(dstd, float)


def ucb_beta(t: int, d: int, delta: float = 0.1) -> float:
    """Srinivas et al. (2010) schedule beta_t = 2 log(d t^2 pi^2 / (6 delta)).

    Note that GP-UCB / GP-LCB multiplies sigma by ``sqrt(beta_t)`` (use ``ucb_sqrt_beta`` to pass
    directly as ``beta`` to ``lower_confidence_bound``); in practice the factor is often scaled down.
    """
    return 2 * math.log(d * t**2 * math.pi**2 / (6 * delta))


def ucb_sqrt_beta(t: int, d: int, delta: float = 0.1) -> float:
    """Square root of the Srinivas et al. (2010) schedule, sqrt(beta_t), for ``lower_confidence_bound``."""
    return math.sqrt(max(ucb_beta(t, d, delta), 0.0))


def noisy_ei_incumbent(model) -> float:
    """For noisy observations, the incumbent is the smallest posterior mean at the observed points."""
    return float(np.min(model.predict(model.X)["mean"]))


def thompson_sample(model, X_cand, rng) -> int:
    """Index of the candidate minimising one draw from the posterior over the candidate set."""
    f = model.sample(X_cand, 1, rng)[0]
    return int(np.argmin(f))


def max_value_entropy_lite(model, X_cand, rng, n_samples: int = 20) -> np.ndarray:
    """A lightweight max-value entropy search (Wang & Jegelka 2017): sample optimal values y* from Thompson
    draws over the candidates and score each candidate by the expected information about y*:
    alpha(x) = mean over y* of [ gamma phi(gamma)/(2 Phi(gamma)) - log Phi(gamma) ], with
    gamma = (mu - y*)/sigma (minimisation form, using exact asymptotic Mills-ratio cancellation for
    large negative gamma). Larger is better."""
    p = model.predict(X_cand)
    mu, sd = p["mean"], np.maximum(p["std"], 1e-9)
    F = model.sample(X_cand, n_samples, rng)
    ystars = F.min(axis=1)
    out = np.zeros(len(X_cand))
    for ys in ystars:
        gamma = (mu - ys) / sd  # minimisation: how far above the sampled optimum
        out += 0.5 * gamma * mills_ratio(gamma) - log_norm_cdf(gamma)
    return np.maximum(out / n_samples, 0.0)


def knowledge_gradient_discrete(model, X_cand, x, rng=None, n_fantasy: int = 16) -> float:
    """Discrete knowledge gradient of evaluating x: expected reduction in the minimum posterior mean over the
    candidate set after observing y(x), by averaging over fantasised observations (Gauss-Hermite nodes)."""
    from numpy.polynomial.hermite_e import hermegauss

    nodes, weights = hermegauss(n_fantasy)
    weights = weights / weights.sum()
    Xc = np.atleast_2d(np.asarray(X_cand, float))
    x2 = np.atleast_2d(np.asarray(x, float))
    p0 = model.predict(Xc)
    current = float(np.min(p0["mean"]))
    px = model.predict(x2, include_noise=True)
    mu_x, sd_x = float(px["mean"][0]), float(px["std"][0])
    # O(M) posterior cross-covariance between X_cand and x: k(Xc, x) - v_c^T v_x
    vc = np.linalg.solve(model.L, model.kernel(model.X, Xc))
    vx = np.linalg.solve(model.L, model.kernel(model.X, x2))
    cov_cx = model.kernel(Xc, x2)[:, 0] - (vc.T @ vx)[:, 0]
    gain = 0.0
    denom = max(sd_x**2, 1e-12)
    for z, w in zip(nodes, weights):
        y = mu_x + sd_x * z
        new_means = p0["mean"] + cov_cx / denom * (y - mu_x)
        gain += w * (current - float(np.min(new_means)))
    return float(gain)


def q_ei_mc(model, X_batch, best: float, rng, n_mc: int = 512) -> float:
    """Monte Carlo q-EI of a batch: E[max(0, best - min_j f(x_j))] over joint posterior draws."""
    F = model.sample(np.atleast_2d(X_batch), n_mc, rng)
    return float(np.mean(np.maximum(best - F.min(axis=1), 0.0)))


def local_penalizer(X_batch, x, lipschitz: float, model, best: float | None = None) -> float:
    """Local penalisation (Gonzalez et al. 2016): multiply the acquisition at x by the product over
    pending points of Phi((||x - x_j|| - r_j) / s_j) where r_j = (mu_j - M) / L and s_j = sigma_j / L."""
    if len(X_batch) == 0:
        return 1.0
    Xb = np.atleast_2d(np.asarray(X_batch, float))
    p = model.predict(Xb)
    M = float(np.min(model.y)) if best is None else float(best)
    M = min(M, float(np.min(p["mean"])))
    L_eff = max(float(lipschitz), 1e-9)
    xv = np.asarray(x, float)
    pen = 1.0
    for xj, mj, sj in zip(Xb, p["mean"], p["std"]):
        r = max(mj - M, 0.0) / L_eff
        s = sj / L_eff
        pen *= norm_cdf((np.linalg.norm(xv - xj) - r) / max(s, 1e-9))
    return float(pen)


def estimate_lipschitz(model, bounds, rng, n: int = 500) -> float:
    """Max norm of the posterior-mean gradient over ``n`` random points, as a Lipschitz constant estimate."""
    pts = np.column_stack([rng.uniform(lo, hi, n) for lo, hi in bounds])
    return float(max(np.linalg.norm(model.predict_grad(x)["dmean"]) for x in pts))


def expected_improvement_quantile(mean, std, best: float, q: float = 0.5) -> np.ndarray:
    """A quantile-based improvement: improvement of the q-quantile of the predictive distribution over best."""
    return np.maximum(best - (np.asarray(mean) + norm_ppf(q) * np.asarray(std)), 0.0)
