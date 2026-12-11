# Contributing

Contributions to `engbayesopt` are welcome — bug reports, new validation cases, notebooks, exercises, and methods.

- **Bugs:** Please open an issue with a minimal reproducible example (seed, code, expected result, and actual result).
- **New methods:** Include a docstring stating the algorithm and its primary literature reference (also listed in `docs/references.md`), unit tests in `tests/`, and at least one stratified validation check in `docs/validate.py` against an independent reference (closed form, published benchmark value, SciPy, or scikit-learn). Statistical checks require a fixed seed and a tolerance of several standard errors.
- **Notebooks & Worked Solutions:** Canonical percent-format sources live in `lessons/00_*.py .. 19_*.py` and `solution_lessons/00_solutions.py .. 19_solutions.py` (with shared helpers in `lessons/_preamble.py`). Edit those source files—never the `.ipynb` files directly—and run `python tools/build_notebooks.py` followed by `python tools/check_notebooks.py --execute` (or use the convenience wrappers `python notebooks/build_notebooks.py` and `python solutions/build_solutions.py`).
- **Course data:** Bundled CSV logs in `src/engbayesopt/data/` are generated deterministically by `tools/make_course_data.py` (seed `2026`); modify the generator script rather than editing CSV rows by hand.
- **Pre-submission checks:** Run `pytest -q`, `python docs/validate.py --strict`, `python tools/build_notebooks.py --check`, `python tools/check_notebooks.py`, and `ruff check .`.
