"""Bundled course data (see tools/make_course_data.py).

>>> from engbayesopt import datasets
>>> len(datasets.available())
4
"""

from __future__ import annotations

from importlib import resources

INFO = {
    "reactor_initial.csv": "12-run Latin hypercube on the noisy reactor: the project's starting data (notebooks 05, 19).",
    "materials_initial.csv": "15 syntheses with a phase-purity flag: constrained BO (notebook 13).",
    "catalyst_pareto.csv": "25 catalyst runs with two objectives: multi-objective BO (notebook 14).",
    "hyperparam_log.csv": "40 hyperparameter trials with a log-scaled axis and failures (notebook 16).",
}


def path(name: str):
    if name not in INFO:
        raise KeyError(f"Unknown dataset {name!r}. Available: {', '.join(sorted(INFO))}")
    return resources.files("engbayesopt.data") / name


def available() -> list[str]:
    return sorted(INFO)


def describe(name: str) -> str:
    return INFO[name]
