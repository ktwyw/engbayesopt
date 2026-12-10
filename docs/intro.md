# engbayesopt — Bayesian Optimisation from Scratch

**A validated pure-NumPy library, black-box engineering problems, and a 20-notebook course with 60 worked solutions.**

Welcome to *engbayesopt*. This open book builds Bayesian optimisation from the ground up in **20 executed course notebooks** and **20 executed worked-solution notebooks**, backed by `engbayesopt`, a compact pure-NumPy library whose core requires no external optimisation or Gaussian-process dependencies and is verified by **122 automated reference checks** against scikit-learn, SciPy, closed forms, and multi-seed benchmarks.

![Bayesian optimisation in motion on Forrester's 1-D benchmark](images/hero.gif)

*Notebooks 00–05 in motion: starting from 4 evaluations on Forrester's 1-D benchmark, a Matérn-5/2 GP surrogate and Expected Improvement explore uncertain gaps, lock onto the global well, and drive simple regret down to $6.8 \times 10^{-5}$ in 10 iterations — orders of magnitude below random search.*

## How every notebook works

Every notebook starts with explicit learning objectives, develops one concrete computational idea from first principles before wrapping it in the library, verifies the key equation in an **Inside the algorithm** cell with assertions, and ends with **three exercises** (including one *Implement it yourself* challenge) whose full executed solutions live in the **Worked Solutions** section.

Four synthetic engineering black boxes — a noisy batch reactor (`models.reactor`), a materials synthesis with an unknown phase-purity boundary (`models.materials_*`), a two-objective catalyst (`models.catalyst`), and a neural-network hyperparameter log with diverged runs (`models.hyperparameter_loss`) — are treated as black boxes throughout the course and graded against the hidden ground truth only at the end.

## Structure of the book

- **Part I — Surrogates & Acquisition (Notebooks 00–04):** Expensive sequential decisions, Cholesky GP regression from scratch, kernel smoothness and ARD, log marginal likelihood optimisation with multi-start projected L-BFGS, and Expected Improvement alongside PI, LCB, and noisy incumbents.
- **Part II — The Loop, Noise & Dimensions (Notebooks 05–09):** Watching the 1-D loop and stopping rules, exploration versus exploitation over seeds, noisy observations and the winner's curse, higher dimensions and ARD on inert inputs, and inner acquisition optimisation with analytic GP and EI gradients.
- **Part III — Practical Extensions (Notebooks 10–14):** Parallel batches (Monte Carlo q-EI, Kriging believer, local penalisation), unknown constraints and expected feasible improvement, multi-objective Pareto fronts (EHVI and ParEGO), two-fidelity autoregressive GPs under strict cost budgets, and discrete, categorical, and log-scaled inputs with random-forest surrogates.
- **Part IV — Failures, Diagnostics & Capstone (Notebooks 15–19):** Five failure modes and remedies, Bayesian optimisation versus response-surface methodology (`engdoe`), uncertainty calibration and hyperparameter sensitivity, fair multi-seed benchmarking with rank tests, and a 40-run noisy reactor optimisation capstone.
- **Worked Solutions (Solutions 00–19):** Executed solutions to all 60 exercises.
- **Reference & Validation:** Mathematical theory with primary citations ([Theory](THEORY.md)) and the full 122-check reference audit ([Validation](VALIDATION.md)).

## Running locally or in Google Colab

Every notebook in this book includes an **Open in Colab** badge at the top. To run locally with Python 3.10 or later:

```bash
git clone https://github.com/ktwyw/engbayesopt.git
cd engbayesopt
pip install -e ".[notebooks]"
jupyter lab notebooks/00_why_sequential_design.ipynb
```

## Author

**Yanwei Wang** · Department of Chemical and Materials Engineering, School of Engineering, Nazarbayev University, Astana, Kazakhstan
[yanwei.wang@nu.edu.kz](mailto:yanwei.wang@nu.edu.kz) · [NU Research Portal](https://research.nu.edu.kz/en/persons/yanwei-wang) · ORCID [0000-0002-8488-9833](https://orcid.org/0000-0002-8488-9833) · [GitHub @ktwyw](https://github.com/ktwyw)
