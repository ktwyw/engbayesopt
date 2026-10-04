# Course notebooks

Twenty executed notebooks on Bayesian optimisation. Every notebook states its learning objectives,
prerequisites and study time, rebuilds a key algorithm in plain Python ("Inside the algorithm", checked
against the library), and ends with exercises including an "Implement it yourself" task; worked solutions
are in [`../solutions`](../solutions).

| # | Notebook | Time |
|---|---|---|
| 00 | Why sequential design? | 45 min |
| 01 | Gaussian processes from scratch | 60 min |
| 02 | Kernels and what they assume | 60 min |
| 03 | Fitting hyperparameters: the marginal likelihood | 60 min |
| 04 | Expected improvement, derived | 60 min |
| 05 | The loop in one dimension | 60 min |
| 06 | Exploration versus exploitation | 60 min |
| 07 | Noisy observations | 60 min |
| 08 | Higher dimensions and ARD | 75 min |
| 09 | Optimising the acquisition function | 60 min |
| 10 | Batch and parallel evaluations | 60 min |
| 11 | Unknown constraints | 60 min |
| 12 | Multi-objective optimisation | 60 min |
| 13 | Multi-fidelity optimisation | 60 min |
| 14 | Discrete, categorical and log-scaled inputs | 60 min |
| 15 | When Bayesian optimisation fails | 60 min |
| 16 | Bayesian optimisation versus designed experiments | 60 min |
| 17 | Diagnostics and reporting | 60 min |
| 18 | Comparing optimisers fairly | 60 min |
| 19 | Project: optimising the reactor with 40 runs | 4 h |

**Suggested order:** the surrogate (00-03), the acquisition and the loop (04-05), what makes it hard
(06-09), extensions (10-14), judgement (15-18), and the project (19).

The notebooks are generated from `build_notebooks.py` (`python notebooks/build_notebooks.py` rebuilds and
executes them; pass notebook numbers to rebuild only some). Several notebooks run many optimisation
campaigns over seeds and take a few minutes each. They open in Google Colab, where the first cell installs
`engbayesopt` from GitHub.
