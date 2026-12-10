"""Standard test functions for optimisation, with bounds and known minima, and noisy / cost-aware wrappers.
All are minimised.

>>> from engbayesopt import benchmarks as bm
>>> round(bm.branin([3.14159265, 2.275]), 4)
0.3979
"""

from __future__ import annotations

import math

import numpy as np


def branin(x):
    x1, x2 = np.asarray(x, float)[:2]
    a, b, c, r, s, t = 1, 5.1 / (4 * math.pi**2), 5 / math.pi, 6, 10, 1 / (8 * math.pi)
    return float(a * (x2 - b * x1**2 + c * x1 - r) ** 2 + s * (1 - t) * math.cos(x1) + s)


def forrester(x):
    x = float(np.asarray(x, float).ravel()[0])
    return (6 * x - 2) ** 2 * math.sin(12 * x - 4)


def forrester_low(x):
    """Low-fidelity Forrester (Forrester et al. 2007): A f(x) + B (x - 0.5) + C."""
    x = float(np.asarray(x, float).ravel()[0])
    return 0.5 * forrester(x) + 10 * (x - 0.5) - 5


def six_hump_camel(x):
    x1, x2 = np.asarray(x, float)[:2]
    return float((4 - 2.1 * x1**2 + x1**4 / 3) * x1**2 + x1 * x2 + (-4 + 4 * x2**2) * x2**2)


def ackley(x):
    x = np.asarray(x, float)
    d = len(x)
    return float(
        -20 * math.exp(-0.2 * math.sqrt(np.sum(x**2) / d)) - math.exp(np.sum(np.cos(2 * math.pi * x)) / d) + 20 + math.e
    )


def rosenbrock(x):
    x = np.asarray(x, float)
    return float(np.sum(100 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2))


def levy(x):
    x = np.asarray(x, float)
    w = 1 + (x - 1) / 4
    return float(
        math.sin(math.pi * w[0]) ** 2
        + np.sum((w[:-1] - 1) ** 2 * (1 + 10 * np.sin(math.pi * w[:-1] + 1) ** 2))
        + (w[-1] - 1) ** 2 * (1 + math.sin(2 * math.pi * w[-1]) ** 2)
    )


_H3_A = np.array([[3, 10, 30], [0.1, 10, 35], [3, 10, 30], [0.1, 10, 35]])
_H3_P = 1e-4 * np.array([[3689, 1170, 2673], [4699, 4387, 7470], [1091, 8732, 5547], [381, 5743, 8828]])
_H6_A = np.array(
    [[10, 3, 17, 3.5, 1.7, 8], [0.05, 10, 17, 0.1, 8, 14], [3, 3.5, 1.7, 10, 17, 8], [17, 8, 0.05, 10, 0.1, 14]]
)
_H6_P = 1e-4 * np.array(
    [
        [1312, 1696, 5569, 124, 8283, 5886],
        [2329, 4135, 8307, 3736, 1004, 9991],
        [2348, 1451, 3522, 2883, 3047, 6650],
        [4047, 8828, 8732, 5743, 1091, 381],
    ]
)
_ALPHA = np.array([1.0, 1.2, 3.0, 3.2])


def hartmann3(x):
    x = np.asarray(x, float)
    return float(-np.sum(_ALPHA * np.exp(-np.sum(_H3_A * (x - _H3_P) ** 2, axis=1))))


def hartmann6(x):
    x = np.asarray(x, float)
    return float(-np.sum(_ALPHA * np.exp(-np.sum(_H6_A * (x - _H6_P) ** 2, axis=1))))


def sphere(x):
    return float(np.sum(np.asarray(x, float) ** 2))


CATALOG = {
    "forrester": {"f": forrester, "bounds": [(0.0, 1.0)], "fmin": -6.020740055767083, "xmin": [0.7572487581239532]},
    "branin": {
        "f": branin,
        "bounds": [(-5.0, 10.0), (0.0, 15.0)],
        "fmin": 0.39788735772973816,
        "xmin": [math.pi, 2.275],
    },
    "six_hump_camel": {
        "f": six_hump_camel,
        "bounds": [(-3.0, 3.0), (-2.0, 2.0)],
        "fmin": -1.0316284534898774,
        "xmin": [0.08984201368301331, -0.7126564032704135],
    },
    "hartmann3": {
        "f": hartmann3,
        "bounds": [(0.0, 1.0)] * 3,
        "fmin": -3.862779787332663,
        "xmin": [0.11458889185258933, 0.5556488942903921, 0.8525469844278624],
    },
    "hartmann6": {
        "f": hartmann6,
        "bounds": [(0.0, 1.0)] * 6,
        "fmin": -3.322368011415515,
        "xmin": [
            0.20168951217866576,
            0.15001069049929244,
            0.4768739748431832,
            0.2753324301413831,
            0.3116516167291433,
            0.6573005340324836,
        ],
    },
    "ackley5": {"f": ackley, "bounds": [(-5.0, 5.0)] * 5, "fmin": 0.0, "xmin": [0.0] * 5},
    "rosenbrock4": {"f": rosenbrock, "bounds": [(-2.0, 2.0)] * 4, "fmin": 0.0, "xmin": [1.0] * 4},
    "levy4": {"f": levy, "bounds": [(-10.0, 10.0)] * 4, "fmin": 0.0, "xmin": [1.0] * 4},
    "sphere3": {"f": sphere, "bounds": [(-2.0, 2.0)] * 3, "fmin": 0.0, "xmin": [0.0] * 3},
}


def noisy(f, sd: float, rng):
    """Wrap f with additive Gaussian noise."""
    return lambda x: f(x) + sd * rng.standard_normal()


def counted(f):
    """Wrap f to count evaluations (the wrapper has a .count attribute)."""

    def wrapped(x):
        wrapped.count += 1
        return f(x)

    wrapped.count = 0
    return wrapped


def to_unit(x, bounds):
    lo = np.array([b[0] for b in bounds], float)
    hi = np.array([b[1] for b in bounds], float)
    return (np.asarray(x, float) - lo) / (hi - lo)


def from_unit(u, bounds):
    lo = np.array([b[0] for b in bounds], float)
    hi = np.array([b[1] for b in bounds], float)
    return lo + np.asarray(u, float) * (hi - lo)
