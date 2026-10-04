"""Acquisition functions for minimisation on a fitted GP, as functions of (mean, std) with their
gradients where closed forms exist, plus the sampling-based ones (Thompson, max-value, batch).

All functions assume MINIMISATION of the objective; use -y for maximisation. `best` is the incumbent value
(the smallest observed y, or the smallest posterior mean for noisy problems).

>>> import numpy as np
>>> from engbayesopt import acquisition as acq
>>> round(float(acq.expected_improvement(np.array([0.0]), np.array([1.0]), best=0.0)[0]), 6)
0.398942
"""

from __future__ import annotations

import math

import numpy as np

from .special import norm_cdf, norm_pdf, norm_ppf


def expected_improvement(mean, std, best: float, xi: float = 0.0) -> np.ndarray:
    """EI(x) = (best - xi - mu) Phi(z) + sigma phi(z), z = (best - xi - mu)/sigma; zero where sigma = 0."""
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


def lower_confidence_bound(mean, std, beta: float = 2.0) -> np.ndarray:
    """LCB = mu - beta sigma (minimise it); beta trades exploration for exploitation."""
    return np.asarray(mean, float) - beta * np.asarray(std, float)


def ucb_beta(t: int, d: int, delta: float = 0.1) -> float:
    """Srinivas et al. (2010) schedule beta_t = 2 log(d t^2 pi^2 / (6 delta)), often scaled down in practice."""
    return 2 * math.log(d * t**2 * math.pi**2 / (6 * delta))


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
    alpha(x) = mean over y* of [ gamma phi(gamma)/(2 Phi(gamma)) - log Phi(gamma) ], gamma = (y* - mu)/sigma
    (minimisation form). Larger is better."""
    p = model.predict(X_cand)
    mu, sd = p["mean"], np.maximum(p["std"], 1e-9)
    F = model.sample(X_cand, n_samples, rng)
    ystars = F.min(axis=1)
    out = np.zeros(len(X_cand))
    for ys in ystars:
        gamma = (mu - ys) / sd  # minimisation: how far above the sampled optimum
        Phi = np.maximum(norm_cdf(gamma), 1e-12)
        out += gamma * norm_pdf(gamma) / (2 * Phi) - np.log(Phi)
    return out / n_samples


def knowledge_gradient_discrete(model, X_cand, x, rng=None, n_fantasy: int = 16) -> float:
    """Discrete knowledge gradient of evaluating x: expected reduction in the minimum posterior mean over the
    candidate set after observing y(x), by averaging over fantasised observations (Gauss-Hermite nodes)."""
    from numpy.polynomial.hermite_e import hermegauss

    nodes, weights = hermegauss(n_fantasy)
    weights = weights / weights.sum()
    p0 = model.predict(X_cand)
    current = float(np.min(p0["mean"]))
    px = model.predict(np.atleast_2d(x), include_noise=True)
    mu_x, sd_x = float(px["mean"][0]), float(px["std"][0])
    # posterior covariance between candidates and x
    Xn = np.vstack([X_cand, np.atleast_2d(x)])
    pc = model.predict(Xn, full_cov=True)
    cov_cx = pc["cov"][:-1, -1]
    # after observing y at x, the candidate means move by cov_cx / (var_x + noise) * (y - mu_x)
    gain = 0.0
    for z, w in zip(nodes, weights):
        y = mu_x + sd_x * z
        new_means = p0["mean"] + cov_cx / max(sd_x**2, 1e-12) * (y - mu_x)
        gain += w * (current - float(np.min(new_means)))
    return float(gain)


def q_ei_mc(model, X_batch, best: float, rng, n_mc: int = 512) -> float:
    """Monte Carlo q-EI of a batch: E[max(0, best - min_j f(x_j))] over joint posterior draws."""
    F = model.sample(np.atleast_2d(X_batch), n_mc, rng)
    return float(np.mean(np.maximum(best - F.min(axis=1), 0.0)))


def local_penalizer(X_batch, x, lipschitz: float, model) -> float:
    """Local penalisation (Gonzalez et al. 2016): multiply the acquisition at x by the product over
    pending points of Phi((||x - x_j|| L - r_j)/..., approximated by a soft radius around each pending point."""
    if len(X_batch) == 0:
        return 1.0
    p = model.predict(np.atleast_2d(X_batch))
    best = float(np.min(model.y))
    pen = 1.0
    for xj, mj, sj in zip(np.atleast_2d(X_batch), p["mean"], p["std"]):
        r = max(mj - best, 0.0) / max(lipschitz, 1e-9)
        s = sj / max(lipschitz, 1e-9)
        pen *= norm_cdf((np.linalg.norm(np.asarray(x) - xj) - r) / max(s, 1e-9))
    return float(pen)


def estimate_lipschitz(model, bounds, rng, n: int = 500) -> float:
    """Max norm of the posterior-mean gradient over random points, as a Lipschitz constant estimate."""
    pts = np.column_stack([rng.uniform(lo, hi, n) for lo, hi in bounds])
    return float(max(np.linalg.norm(model.predict_grad(x)["dmean"]) for x in pts[: min(n, 100)]))


def expected_improvement_quantile(mean, std, best: float, q: float = 0.5) -> np.ndarray:
    """A quantile-based improvement: improvement of the q-quantile of the predictive distribution over best."""
    return np.maximum(best - (np.asarray(mean) + norm_ppf(q) * np.asarray(std)), 0.0)
