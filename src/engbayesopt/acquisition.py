"""Acquisition functions for minimisation on a fitted GP, as functions of (mean, std) with their
gradients where closed forms exist, plus sampling-based and batch acquisitions (Thompson, max-value entropy,
discrete knowledge gradient, Monte Carlo q-EI, and local penalisation).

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
    return np.maximum(ei, 0.0)


def ei_grad(mean, std, dmean, dstd, best: float, xi: float = 0.0) -> np.ndarray:
    """Gradient of EI at one point from the gradients of mean and std: dEI = -Phi(z) dmu + phi(z) dsigma."""
    dmean, dstd = np.asarray(dmean, float), np.asarray(dstd, float)
    if std <= 0:
        return np.zeros_like(dmean)
    z = (best - xi - mean) / std
    return -norm_cdf(z) * dmean + norm_pdf(z) * dstd


def probability_of_improvement(mean, std, best: float, xi: float = 0.0) -> np.ndarray:
    """PI(x) = P(f(x) <= best - xi) = Phi((best - xi - mu) / sigma)."""
    mean, std = np.asarray(mean, float), np.asarray(std, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(std > 0, (best - xi - mean) / std, np.where(best - xi - mean > 0, np.inf, -np.inf))
    return norm_cdf(z)


def lower_confidence_bound(mean, std, beta: float = 2.0) -> np.ndarray:
    """LCB(x) = mu(x) - beta * sigma(x) (minimise it).

    Here `beta` is the direct standard-deviation weight kappa >= 0; under Srinivas et al. (2010),
    LCB(x) = mu(x) - sqrt(beta_t) * sigma(x), so pass `beta = ucb_kappa(t, domain_size, delta)`
    (i.e. `math.sqrt(ucb_beta(t, domain_size, delta))`) when using their theoretical schedule.
    """
    return np.asarray(mean, float) - beta * np.asarray(std, float)


def ucb_beta(t: int, d: int, delta: float = 0.1) -> float:
    """Srinivas et al. (2010, Theorem 1) squared confidence parameter beta_t = 2 log(|D| t^2 pi^2 / (6 delta))
    for a finite decision set of cardinality `d = |D|` (note: enters LCB as sqrt(beta_t) * sigma; see `ucb_kappa`)."""
    if t < 1 or d < 1 or not (0.0 < delta < 1.0):
        raise ValueError("Require t >= 1, domain cardinality d >= 1, and 0 < delta < 1")
    return 2.0 * math.log(d * (t**2) * (math.pi**2) / (6.0 * delta))


def ucb_kappa(t: int, domain_size: int, delta: float = 0.1) -> float:
    """Standard-deviation multiplier kappa_t = sqrt(beta_t) for `lower_confidence_bound` (Srinivas et al. 2010)."""
    return math.sqrt(ucb_beta(t, domain_size, delta))


def noisy_ei_incumbent(model) -> float:
    """For noisy observations, the incumbent is the smallest posterior mean at the observed points."""
    return float(np.min(model.predict(model.X)["mean"]))


def thompson_sample(model, X_cand, rng) -> int:
    """Index of the candidate minimising one draw from the posterior over the candidate set."""
    f = model.sample(X_cand, 1, rng)[0]
    return int(np.argmin(f))


def max_value_entropy_lite(model, X_cand, rng, n_samples: int = 20) -> np.ndarray:
    """Lightweight min-value entropy search (Wang & Jegelka 2017): sample optimal values y* from Thompson
    draws over the candidates and score each candidate by the expected differential-entropy reduction:
    alpha(x) = mean over y* of [ gamma * phi(gamma) / (2 Phi(gamma)) - log Phi(gamma) ],
    with gamma = (mu(x) - y*) / sigma(x) (minimisation form). Larger is better."""
    if n_samples < 1:
        raise ValueError("n_samples must be >= 1")
    X_cand = np.atleast_2d(np.asarray(X_cand, float))
    p = model.predict(X_cand)
    mu, sd = p["mean"], np.maximum(p["std"], 1e-9)
    F = model.sample(X_cand, n_samples, rng)
    ystars = F.min(axis=1)
    out = np.zeros(len(X_cand))
    half_log_2pi_m1 = 0.5 * math.log(2.0 * math.pi) - 0.5
    for ys in ystars:
        gamma = (mu - ys) / sd
        # Exact formula for gamma >= -15; smooth 5-term Mills'-ratio asymptotic expansion in the deep left tail
        deep = gamma < -15.0
        g_safe = np.where(deep, -15.0, gamma)
        Phi = norm_cdf(g_safe)
        exact_branch = g_safe * norm_pdf(g_safe) / (2.0 * Phi) - np.log(Phi)
        g_tail = np.where(deep, -gamma, 15.0)
        inv_g2 = 1.0 / (g_tail * g_tail)
        asymp_branch = (
            np.log(g_tail)
            + half_log_2pi_m1
            + 2.0 * inv_g2
            - 7.5 * (inv_g2 * inv_g2)
            + (148.0 / 3.0) * (inv_g2 * inv_g2 * inv_g2)
        )
        out += np.where(deep, asymp_branch, exact_branch)
    return out / n_samples


def knowledge_gradient_discrete(model, X_cand, x, rng=None, n_fantasy: int = 16) -> float:
    """Discrete knowledge gradient of evaluating x: expected reduction in the minimum posterior mean over the
    candidate set after observing y(x), by averaging over fantasised observations (Gauss-Hermite nodes)."""
    from numpy.polynomial.hermite_e import hermegauss

    X_cand = np.atleast_2d(np.asarray(X_cand, float))
    nodes, weights = hermegauss(n_fantasy)
    weights = weights / weights.sum()
    p0 = model.predict(X_cand)
    current = float(np.min(p0["mean"]))
    px = model.predict(np.atleast_2d(x), include_noise=True)
    mu_x, sd_x = float(px["mean"][0]), float(px["std"][0])
    Xn = np.vstack([X_cand, np.atleast_2d(x)])
    pc = model.predict(Xn, full_cov=True)
    cov_cx = pc["cov"][:-1, -1]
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


def local_penalizer(X_batch, x, lipschitz: float, model, m_min: float | None = None) -> float:
    """Local penalisation (Gonzalez et al. 2016): product over pending points x_j of
    Phi((L ||x - x_j|| - (mu(x_j) - m_min)) / sigma(x_j)), where m_min bounds min f(x) from below so the
    exclusion ball radius r_j = (mu(x_j) - m_min) / L remains strictly positive even at promising pending points."""
    if len(X_batch) == 0:
        return 1.0
    Xb = np.atleast_2d(np.asarray(X_batch, float))
    p = model.predict(Xb)
    if m_min is None:
        pt = model.predict(model.X)
        # Ensure m_min lies strictly below both observed data and pending posterior lower confidence bounds
        m_min = min(
            float(np.min(model.y)),
            float(np.min(pt["mean"] - 2.0 * np.maximum(pt["std"], 0.05))),
            float(np.min(p["mean"] - 2.0 * np.maximum(p["std"], 0.05))),
        )
    L = max(float(lipschitz), 1e-9)
    pen = 1.0
    xv = np.asarray(x, float).ravel()
    for xj, mj, sj in zip(Xb, p["mean"], p["std"]):
        r = max(float(mj) - m_min, 0.0) / L
        s = max(float(sj), 1e-6) / L
        dist = float(np.linalg.norm(xv - xj.ravel()))
        pen *= float(norm_cdf((dist - r) / max(s, 1e-9)))
    return float(pen)


def estimate_lipschitz(model, bounds, rng, n: int = 500) -> float:
    """Max norm of the posterior-mean gradient over `n` random points in `bounds`, as a Lipschitz estimate."""
    if n < 1:
        raise ValueError("n must be >= 1")
    pts = np.column_stack([rng.uniform(lo, hi, n) for lo, hi in bounds])
    eps = 1e-6
    d = pts.shape[1]
    grad_sq = np.zeros(n)
    for j in range(d):
        step = eps * max(1.0, abs(bounds[j][1] - bounds[j][0]))
        xp, xm = pts.copy(), pts.copy()
        xp[:, j] += step
        xm[:, j] -= step
        dm = (model.predict(xp)["mean"] - model.predict(xm)["mean"]) / (2.0 * step)
        grad_sq += dm * dm
    return float(max(np.max(np.sqrt(grad_sq)), 1e-6))


def expected_improvement_quantile(mean, std, best: float, q: float = 0.5) -> np.ndarray:
    """Quantile-based improvement: improvement of the q-quantile of the predictive distribution over best."""
    return np.maximum(best - (np.asarray(mean, float) + norm_ppf(q) * np.asarray(std, float)), 0.0)
