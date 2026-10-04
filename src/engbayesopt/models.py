"""The course's black boxes: a noisy reactor with a run cost, a materials-synthesis landscape with an
unknown feasibility constraint, a two-objective catalyst problem, and a hyperparameter-tuning surface
with a log-scaled axis and occasional failures. Students treat them as black boxes until the project's end.

>>> from engbayesopt import models
>>> round(models.reactor([170.0, 60.0, 1.5, 250.0]), 2)
74.0
"""

from __future__ import annotations

import math

import numpy as np

REACTOR_BOUNDS = [(140.0, 200.0), (30.0, 90.0), (0.5, 2.5), (100.0, 400.0)]
REACTOR_COST = 1.0


def reactor(x, rng=None, noise: float = 1.5) -> float:
    """Yield (%) of a batch reactor: temperature, time, catalyst loading, stirring. A ridge in
    temperature-time, an interaction with catalyst, and a weak stirring effect; maximise it."""
    T, t, c, s = np.asarray(x, float)
    u = np.array([(T - 170) / 30, (t - 60) / 30, (c - 1.5) / 1.0, (s - 250) / 150])
    mu = (
        74
        + 6 * u[0]
        + 3 * u[1]
        - 2 * u[2]
        + 1.0 * u[3]
        + 4 * u[0] * u[2]
        - 2.5 * u[1] ** 2
        - 1.5 * (u[0] - 0.4 * u[1]) ** 2
        - 0.8 * u[2] ** 2
    )
    return float(mu + (rng.normal(0, noise) if rng is not None else 0.0))


MATERIALS_BOUNDS = [(0.0, 1.0)] * 4


def materials_yield(x, rng=None, noise: float = 0.02) -> float:
    """Synthesis yield (0-1) over four normalised process variables (precursor ratio, temperature, time, pH)."""
    x = np.asarray(x, float)
    mu = (
        0.9
        * math.exp(-8 * ((x[0] - 0.65) ** 2 + 0.5 * (x[1] - 0.4) ** 2))
        * (0.6 + 0.4 * math.sin(3 * x[2]))
        * (0.7 + 0.3 * x[3])
        + 0.05
    )
    return float(np.clip(mu + (rng.normal(0, noise) if rng is not None else 0.0), 0, 1))


def materials_feasible(x) -> float:
    """Constraint c(x) <= 0: the product decomposes when temperature and time are both high (phase purity)."""
    x = np.asarray(x, float)
    return float(x[1] + 0.8 * x[2] - 1.15)


CATALYST_BOUNDS = [(0.0, 1.0)] * 3


def catalyst(x, rng=None, noise: float = 0.01) -> np.ndarray:
    """Two objectives to minimise: negative conversion and cost (loading and temperature drive both)."""
    x = np.asarray(x, float)
    conv = 0.95 * (1 - math.exp(-4 * x[0])) * (0.6 + 0.4 * x[1]) * (1 - 0.3 * (x[2] - 0.5) ** 2)
    cost = 0.2 + 0.6 * x[0] + 0.3 * x[1] ** 2 + 0.1 * x[2]
    out = np.array([-conv, cost])
    if rng is not None:
        out = out + noise * rng.standard_normal(2)
    return out


HYPER_BOUNDS = [(1e-4, 1e-1), (16, 512), (0.0, 0.9)]


def hyperparameter_loss(x, rng=None, noise: float = 0.01) -> float:
    """Validation loss of a model: learning rate (log scale), batch size, dropout; diverges (returns 2.0)
    when the learning rate is too high for the batch size."""
    lr, bs, dr = np.asarray(x, float)
    L = (math.log10(lr) + 2.5) ** 2 * 0.25 + 0.15 * (math.log2(bs) / 9 - 0.6) ** 2 + 0.3 * (dr - 0.3) ** 2 + 0.2
    if lr > 0.05 and bs < 64:
        return 2.0
    return float(L + (rng.normal(0, noise) if rng is not None else 0.0))


def reactor_optimum(n_grid: int = 25) -> dict:
    """Grid search over the reactor's box for the noise-free maximum (used only to grade the project)."""
    axes = [np.linspace(lo, hi, n_grid) for lo, hi in REACTOR_BOUNDS]
    best = (-np.inf, None)
    for T in axes[0]:
        for t in axes[1]:
            for c in axes[2]:
                for s in axes[3][[0, -1]]:
                    v = reactor([T, t, c, s])
                    if v > best[0]:
                        best = (v, np.array([T, t, c, s]))
    return {"x": best[1], "y": best[0]}
