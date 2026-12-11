# Content, Figures, and Synthetic Course Data License (CC BY 4.0)

This repository uses a dual-license structure separating executable software from educational prose, figures, and bundled datasets:

1. **Software and Source Code (`src/engbayesopt/`, `tests/`, `tools/`, `lessons/`, `solution_lessons/`)**:
   Licensed under the **MIT License** (see [`LICENSE`](LICENSE)).

2. **Educational Text, Rendered Notebook Outputs, Figures, and Synthetic Course Datasets (`docs/`, `notebooks/*.ipynb`, `solutions/*.ipynb`, `src/engbayesopt/data/*.csv`)**:
   © 2026 Yanwei Wang (School of Engineering, Nazarbayev University, Astana, Kazakhstan).
   Licensed under the **Creative Commons Attribution 4.0 International License (CC BY 4.0)**:
   https://creativecommons.org/licenses/by/4.0/

   You are free to share (copy and redistribute the material in any medium or format) and adapt (remix, transform, and build upon the material for any purpose, even commercially), provided that appropriate credit is given to **Yanwei Wang**, a link to the license is provided, and any changes made are indicated.

## Provenance of Bundled Datasets and Benchmark Definitions

- **Bundled CSV logs (`src/engbayesopt/data/*.csv`)**: `reactor_initial.csv`, `materials_initial.csv`, `catalyst_pareto.csv`, and `hyperparam_log.csv` are synthetic datasets generated deterministically by `tools/make_course_data.py` from the closed-form algebraic response surfaces in `engbayesopt.models`. No proprietary or unpublished third-party experimental measurements are redistributed.
- **Standard literature test functions (`engbayesopt.benchmarks`, `engbayesopt.multiobjective.zdt1`)**: Standard analytical test definitions (Branin, Forrester two-fidelity, Six-Hump Camel, Hartmann 3-D and 6-D, Ackley, Rosenbrock, Levy, and ZDT1) follow their published mathematical definitions credited in [`docs/references.md`](docs/references.md).
