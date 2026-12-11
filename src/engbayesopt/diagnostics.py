"""Diagnostics for surrogates and optimisers: simple and cumulative regret curves, best-so-far summaries over
seeds, calibration of GP predictive intervals, hyperparameter sensitivity of the acquisition, and a
convergence check on the acquisition value.

>>> import numpy as np
>>> from engbayesopt import diagnostics as dg
>>> dg.best_so_far_matrix([[3, 2, 2, 1], [4, 1, 1, 1]]).tolist()
[[3.0, 2.0, 2.0, 1.0], [4.0, 1.0, 1.0, 1.0]]
"""

from __future__ import annotations

import numpy as np

from .special import norm_cdf, norm_ppf


def best_so_far_matrix(runs) -> np.ndarray:
    """Rows: runs; columns: evaluations; entries: best value so far."""
    return np.array([np.minimum.accumulate(np.asarray(r, float)) for r in runs])


def regret_summary(runs, fmin: float) -> dict:
    """Median and interquartile range of the simple regret over runs, per evaluation."""
    B = np.maximum(best_so_far_matrix(runs) - fmin, 0.0)
    return {
        "median": np.median(B, axis=0),
        "q25": np.quantile(B, 0.25, axis=0),
        "q75": np.quantile(B, 0.75, axis=0),
        "mean": B.mean(axis=0),
    }


def cumulative_regret(y, fmin: float) -> np.ndarray:
    return np.cumsum(np.maximum(np.asarray(y, float) - fmin, 0.0))


def calibration(mean, std, y_true, levels=(0.5, 0.8, 0.9, 0.95)) -> dict:
    """Fraction of true values inside central predictive intervals of each nominal level, and the
    standardised residuals' SD (1 if the model's uncertainty is well calibrated)."""
    mean, std, y = np.asarray(mean, float), np.asarray(std, float), np.asarray(y_true, float)
    z = (y - mean) / np.maximum(std, 1e-12)
    cov = {lv: float(np.mean(np.abs(z) <= norm_ppf(0.5 + lv / 2))) for lv in levels}
    return {"coverage": cov, "z_sd": float(z.std()), "pit_mean": float(np.mean(norm_cdf(z)))}


def hyperparameter_sensitivity(model, U, acq_fn, log_scales=(-1.0, -0.5, 0.0, 0.5, 1.0)) -> dict:
    """Recompute an acquisition over U with every kernel lengthscale parameter multiplied by exp(s); report
    how much the argmax moves — a measure of how sensitive the next evaluation is to the lengthscale fit."""
    base = model.kernel.params.copy()
    ls_idx = [i for i, nm in enumerate(model.kernel.names) if "lengthscale" in nm]
    out = []
    for s in log_scales:
        m = model.__class__(model.kernel.copy(), noise=model.noise, mean=model.mean_mode, fit_noise=False)
        p = base.copy()
        if ls_idx:
            p[ls_idx] += s
        m.kernel.params = p
        m.fit(model.X, model.y, optimize=False)
        a = acq_fn(m, U)
        out.append((s, int(np.argmax(a)), float(np.max(a))))
    return {
        "scale": [o[0] for o in out],
        "argmax": [o[1] for o in out],
        "max_value": [o[2] for o in out],
        "n_distinct_argmax": len({o[1] for o in out}),
    }


def convergence_from_acquisition(acq_values, tol: float) -> int | None:
    """First iteration at which the maximum acquisition value falls below tol (None if never)."""
    for i, v in enumerate(acq_values):
        if v < tol:
            return i
    return None


def lengthscale_table(models, names=None) -> list:
    """Hyperparameters of a sequence of fitted models (to watch them drift as data accumulate)."""
    rows = []
    for i, m in enumerate(models):
        h = m.hyperparameters()
        rows.append((names[i] if names else i, *[round(h[k], 4) for k in h if k != "mean"]))
    return rows
