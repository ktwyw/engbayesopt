"""Build the worked solutions to every exercise of the course, as executed notebooks.

The exercise texts are taken from ../notebooks/build_notebooks.py, so questions and solutions cannot
drift apart; the build fails if a notebook's number of solutions differs from its number of exercises.

    python solutions/build_solutions.py            # build and execute all solution notebooks
    python solutions/build_solutions.py 05 12      # only those whose names start with 05 or 12
    python solutions/build_solutions.py --no-run   # write without executing
    python solutions/build_solutions.py --jobs 4   # execute in parallel across 4 workers
"""

from __future__ import annotations

import importlib.util
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import nbformat
from nbformat.v4 import new_notebook

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("course", HERE.parent / "notebooks" / "build_notebooks.py")
course = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(course)
md, code = course.md, course.code
SOLUTIONS: dict[str, dict] = {}


def solutions(name, setup="", imports=()):
    """Register the solutions of one course notebook: a function returning one list of cells per exercise."""

    def deco(fn):
        SOLUTIONS[name] = {"setup": setup, "imports": list(imports), "answers": fn()}
        return fn

    return deco


def exercises(name) -> list[str]:
    cells = course.apply_extras(name, list(course.NOTEBOOKS[name]))
    text = [c.source for c in cells if c.cell_type == "markdown" and "## Exercises" in c.source][0]
    items = re.split(r"\n(?=\d+\. )", text.split("## Exercises")[1].strip())
    return [re.sub(r"^\d+\.\s*", "", it).strip() for it in items]


def notebook_cells(name) -> list:
    title = re.sub(r"^#\s*", "", course.NOTEBOOKS[name][0].source.strip().splitlines()[0])
    entry = SOLUTIONS[name]
    ex = exercises(name)
    if len(ex) != len(entry["answers"]):
        raise ValueError(f"{name}: {len(ex)} exercises but {len(entry['answers'])} solutions")
    rel_sol = f"solutions/{name[:2]}_solutions.ipynb"
    intro = course.with_colab_badge(
        md(f"""
# Solutions · {title}

Worked solutions to the exercises of [notebook {name[:2]}](../notebooks/{name}.ipynb). Try each exercise
yourself before reading its solution - the learning happens in the attempt. Solutions are one way to
answer each question; other correct approaches exist.
"""),
        rel_sol,
    )
    cells = [intro, course.setup_cell(entry["imports"])] + ([code(entry["setup"])] if entry["setup"] else [])
    for i, (text, answer) in enumerate(zip(ex, entry["answers"]), 1):
        cells.append(md(f"## Exercise {i}\n\n{text}"))
        cells.extend(answer)
    return course.assign_cell_ids(f"sol_{name[:2]}", cells)


def _build_one(args: tuple[str, bool]) -> str:
    name, run = args
    import nbclient

    os.environ.pop("MPLBACKEND", None)
    nb = new_notebook(
        cells=notebook_cells(name),
        metadata={
            "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
            "language_info": {"name": "python"},
        },
    )
    nb.nbformat = 4
    nb.nbformat_minor = 5
    if run:
        nbclient.NotebookClient(nb, timeout=1200, kernel_name="python3", resources={"metadata": {"path": str(HERE)}}).execute()
    course.clean_executed_notebook(nb)
    path = HERE / f"{name[:2]}_solutions.ipynb"
    nbformat.write(nb, path)
    return path.name


def write_all(run: bool = True, only=(), jobs: int = 1):
    targets = [name for name in SOLUTIONS if not only or name.startswith(tuple(only))]
    if jobs > 1 and run and len(targets) > 1:
        with ProcessPoolExecutor(max_workers=jobs) as ex:
            futs = {ex.submit(_build_one, (n, run)): n for n in targets}
            for fut in as_completed(futs):
                fname = fut.result()
                print("wrote", fname, flush=True)
    else:
        for name in targets:
            fname = _build_one((name, run))
            print("wrote", fname, flush=True)


@solutions("00_why_sequential_design", imports=["from engbayesopt import benchmarks as bm, baselines, bayesopt as bo, gp, kernels as kn, acquisition as acq"])
def _():
    return [
        [code(r"""b = bm.CATALOG["six_hump_camel"]; rows = []
for s in range(5):
    rows.append((s, baselines.lhs_search(b["f"], b["bounds"], 12, R(s))["best_y"], bo.optimize(b["f"], b["bounds"], 4, 8, R(s))["best_y"]))
import itertools; grid12 = min(b["f"](x) for x in itertools.product(np.linspace(-3, 3, 3), np.linspace(-2, 2, 4)))
print(f"grid 3 x 4: {grid12:.3f}"); print(pd.DataFrame(rows, columns=["seed", "LHS of 12", "BO 4 + 8"]).round(3).to_string(index=False)); print("true minimum -1.0316")"""),
         md(r"""
In two dimensions twelve evaluations are very few: the 3 x 4 grid lands far from both minima, the Latin
hypercube varies widely with seed, and BO with 4 initial + 8 sequential choices reaches near the global
minimum much more consistently across seeds.
""")],
        [code(r"""X4 = np.array([[0.1], [0.4], [0.6], [0.95]]); y4 = np.array([bm.forrester(x) for x in X4]); xx = np.linspace(0, 1, 400)[:, None]
X, y = X4.copy(), y4.copy()
for step in range(3):
    m = gp.GP(kn.Matern(0.2, 1.0, 2.5), noise=1e-6, fit_noise=False).fit(X, y, rng=R(step)); p = m.predict(xx)
    ei = acq.expected_improvement(p["mean"], p["std"], y.min()); xn = xx[int(np.argmax(ei))]
    print(f"step {step + 1}: EI argmax at {xn[0]:.3f} (by eye one would pick the wide band near {xx[int(np.argmax(p['std'])), 0]:.2f} or the low mean near {xx[int(np.argmin(p['mean'])), 0]:.2f})")
    X = np.vstack([X, xn]); y = np.r_[y, bm.forrester(xn)]
print("best after 3 steps:", round(float(y.min()), 3))"""),
         md(r"""
By eye one is drawn either to the widest band or to the lowest mean; EI combines them and, after the
first evaluation, moves towards the well between 0.6 and 0.95 where both conditions hold.
""")],
        [code(r"""f = bm.forrester; X0 = np.array([[0.0], [0.33], [0.66], [1.0]]); y0 = np.array([f(x) for x in X0]); xx = np.linspace(0, 1, 2001)[:, None]
X, y = X0.copy(), y0.copy(); mine = []
for it in range(8):
    m, mu, sd = bo.fit_model(X, y, rng=R(it)); p = m.predict(xx); ei = acq.expected_improvement(p["mean"], p["std"], float((y.min() - mu) / sd)); xn = xx[int(np.argmax(ei))]
    mine.append(round(float(xn[0]), 3)); X = np.vstack([X, xn]); y = np.r_[y, f(xn)]
r_lib = bo.optimize(f, [(0.0, 1.0)], X0=X0, y0=y0, n_iter=8, rng=R(0))
print("hand-written loop sequence:", mine, " best", round(float(y.min()), 4))
print("library bo.optimize best from same X0:", round(r_lib["best_y"], 4))
assert abs(float(y.min()) - r_lib["best_y"]) < 0.05"""),
         md(r"""
The hand-written loop (fit, EI on a fine grid, argmax, evaluate) reproduces the library's behaviour; it
differs only in the inner optimiser (grid against L-BFGS), which matters in more dimensions.
""")],
    ]


@solutions("01_gaussian_processes_from_scratch", imports=["from engbayesopt import gp, kernels as kn"])
def _():
    return [
        [code(r"""g = R(0); X = g.random((10, 1)); y = np.sin(2 * np.pi * X[:, 0]); xx = np.linspace(0, 1, 500)[:, None]
m = gp.GP(kn.RBF(0.2), noise=1e-6, mean="zero", fit_noise=False).fit(X, y, optimize=False); p = m.predict(xx); i = int(np.argmax(p["var"]))
print(f"largest posterior variance at x = {xx[i, 0]:.3f} (the biggest gap between data points: {np.sort(X[:, 0]).round(2).tolist()})")
X2 = np.vstack([X, xx[i]]); y2 = np.r_[y, np.sin(2 * np.pi * xx[i, 0])]; p2 = gp.GP(kn.RBF(0.2), noise=1e-6, mean="zero", fit_noise=False).fit(X2, y2, optimize=False).predict(xx)
print(f"max variance before {p['var'].max():.4f}, after adding that point {p2['var'].max():.4f}")"""),
         md(r"""
The posterior variance is largest in the widest gap between observations; adding a point there removes
it, and the next largest gap takes over - the logic of pure exploration.
""")],
        [code(r"""m = gp.GP(kn.RBF(0.25), noise=1e-6, mean="zero", fit_noise=False).fit(np.array([[0.1], [0.35], [0.6], [0.9]]), np.array([0.5, 0.9, -0.6, -0.1]), optimize=False)
xs = np.linspace(0, 1, 50)[:, None]; pc = m.predict(xs, full_cov=True); S = m.sample(xs, 2000, R(1))
print("max |sample covariance - posterior covariance| =", round(float(np.max(np.abs(np.cov(S.T) - pc["cov"]))), 4), " (sampling error with 2000 draws)")"""),
         md(r"""
The sample covariance of 2000 posterior draws matches the posterior covariance to sampling error, as it
must: the draws are generated from exactly that covariance.
""")],
        [code(r"""X = np.array([[0.1], [0.35], [0.6], [0.9]]); y = np.sin(2 * np.pi * X[:, 0]) + 0.5 * X[:, 0]; k = kn.RBF(0.25); noise = 1e-6
K = k(X, X) + noise * np.eye(4); L = np.linalg.cholesky(K); alpha = np.linalg.solve(L.T, np.linalg.solve(L, y))
def predict_mine(Xn, full=False):
    Ks = k(X, Xn); mean = Ks.T @ alpha; v = np.linalg.solve(L, Ks)
    if full: return mean, k(Xn, Xn) - v.T @ v
    return mean, k.diag(Xn) - np.sum(v * v, axis=0)
xx = np.linspace(0, 1, 200)[:, None]; m = gp.GP(k, noise=noise, mean="zero", fit_noise=False).fit(X, y, optimize=False); p = m.predict(xx); pf = m.predict(xx, full_cov=True)
mu_, var_ = predict_mine(xx); _, cov_ = predict_mine(xx, True)
assert np.max(np.abs(mu_ - p["mean"])) < 1e-10 and np.max(np.abs(var_ - p["var"])) < 1e-10 and np.max(np.abs(cov_ - pf["cov"])) < 1e-10
print("mean", np.max(np.abs(mu_ - p["mean"])), "var", np.max(np.abs(var_ - p["var"])), "cov", np.max(np.abs(cov_ - pf["cov"])))"""),
         md(r"""
Mean, variance and covariance from the stored Cholesky factor reproduce the library to 1e-10.
""")],
    ]


@solutions("02_kernels_and_what_they_assume", imports=["from engbayesopt import gp, kernels as kn"])
def _():
    return [
        [code(r"""g = R(0); t = np.sort(g.random(60) * 6)[:, None]; y = np.sin(2 * np.pi * t[:, 0]) + 0.3 * t[:, 0] + 0.1 * g.normal(size=60)
rows = []
for nm, k in (("RBF", kn.RBF(1.0)), ("periodic", kn.Periodic(1.0, 1.0, 1.0)), ("periodic + linear", kn.Periodic(1.0, 1.0, 1.0) + kn.Linear(0.1))):
    m = gp.GP(k, noise=0.01).fit(t, y, n_starts=6, rng=g); rows.append((nm, m.log_marginal_likelihood(), m.hyperparameters().get("period", m.hyperparameters().get("a.period", np.nan))))
print(pd.DataFrame(rows, columns=["kernel", "log marginal likelihood", "fitted period"]).round(3).to_string(index=False))"""),
         md(r"""
The periodic + linear kernel has the highest marginal likelihood and recovers the period of 1; the RBF
must use a short lengthscale to follow the oscillation and pays in complexity; the periodic kernel alone
cannot follow the drift.
""")],
        [code(r"""for n in (20, 60):
    g = R(2); X = g.random((n, 3)); y = np.sin(4 * X[:, 0]) + 0.3 * X[:, 1] + 0.05 * g.normal(size=n)
    m = gp.GP(kn.Matern([0.3, 0.3, 0.3], 1.0, 2.5), noise=1e-3).fit(X, y, rng=g); h = m.hyperparameters()
    print(f"n = {n}: lengthscales {[round(h[f'lengthscale_{j}'], 2) for j in range(3)]}")"""),
         md(r"""
Both n = 20 and n = 60 push the inert third input's lengthscale to the upper bound, while n = 60
estimates the active lengthscales more tightly; on smaller samples ARD can either suppress an inert input
immediately or mis-rank weak inputs depending on where the points fall.
""")],
        [code(r"""def matern52(X1, X2, l, v):
    r = np.sqrt(kn.sqdist(X1, X2, l)); a = np.sqrt(5) * r; return v * (1 + a + a**2 / 3) * np.exp(-a)
def dmatern52_dlogl(X, l, v):
    r = np.sqrt(kn.sqdist(X, X, l)); a = np.sqrt(5) * r; return v * (5 / 3) * (1 + a) * np.exp(-a) * r**2     # r = ||x-x'||/l so dK/dlog l = v (5/3) r^2 (1 + a) e^-a
Xg = R(3).random((6, 2)); k = kn.Matern(0.4, 1.3, 2.5)
assert np.allclose(matern52(Xg, Xg, 0.4, 1.3), k(Xg, Xg)) and np.allclose(dmatern52_dlogl(Xg, 0.4, 1.3), k.grads(Xg)[0])
print("kernel:", np.max(np.abs(matern52(Xg, Xg, 0.4, 1.3) - k(Xg, Xg))), " gradient:", np.max(np.abs(dmatern52_dlogl(Xg, 0.4, 1.3) - k.grads(Xg)[0])))
eps = 1e-6; fd = (matern52(Xg, Xg, 0.4 * np.exp(eps), 1.3) - matern52(Xg, Xg, 0.4 * np.exp(-eps), 1.3)) / (2 * eps); print("finite differences:", np.max(np.abs(fd - dmatern52_dlogl(Xg, 0.4, 1.3))))"""),
         md(r"""
Differentiating $(1 + a + a^2/3)e^{-a}$ with scaled distance $r = \|x - x'\| / l$ and $a = \sqrt{5}\,r$
with respect to $\log l$ gives $v (5/3)(r)^2 (1 + a)e^{-a} = v (5/3)(\|x - x'\|/l)^2(1 + a)e^{-a}$ -
matching both the library and finite differences.
""")],
    ]


@solutions("03_fitting_hyperparameters", imports=["from engbayesopt import gp, kernels as kn, optim"])
def _():
    return [
        [code(r"""g = R(0); X = g.random((20, 1)); y = np.sin(2 * np.pi * X[:, 0]) + 0.2 * g.normal(size=20)
m = gp.GP(kn.RBF(0.3, 1.0), noise=0.04, mean="zero").fit(X, y, optimize=False)
ls, ns = np.logspace(-2, 0.5, 50), np.logspace(-4, 0, 50); Z = np.array([[-m.lml_and_grad(np.array([np.log(l), 0.0, np.log(n_)]))[0] for l in ls] for n_ in ns])
fig, ax = plt.subplots(figsize=(6, 4)); cs = ax.contour(np.log10(ls), np.log10(ns), np.maximum(Z, Z.max() - 40), 30); ax.set_xlabel("log10 lengthscale"); ax.set_ylabel("log10 noise"); ax.set_title("log marginal likelihood (variance fixed at 1)"); plt.show()
from scipy.ndimage import maximum_filter
peaks = np.argwhere((Z == maximum_filter(Z, 7)) & (Z > Z.max() - 20)); print("local maxima (log10 l, log10 noise, lml):", [(round(float(np.log10(ls[j])), 2), round(float(np.log10(ns[i])), 2), round(float(Z[i, j]), 2)) for i, j in peaks])"""),
         md(r"""
With the variance fixed at 1 this slice shows a single maximum (lengthscale about 0.27, noise about
0.013); the interpolating ridge at short lengthscales and tiny noise lies below the contour threshold
here and becomes a competing local maximum when the variance is also free and the data are fewer, as in
the notebook's twelve-point example.
""")],
        [code(r"""m2 = gp.GP(kn.RBF(0.3, 1.0), noise=1e-6, mean="zero", fit_noise=False).fit(X, y, n_starts=6, rng=g); h = m2.hyperparameters()
xx = np.linspace(0, 1, 300)[:, None]; p = m2.predict(xx)
print(f"with noise fixed at 1e-6: lengthscale {h['lengthscale']:.3f}, variance {h['variance']:.3f} - the GP interpolates every noisy point")
fig, ax = plt.subplots(figsize=(6, 3)); ax.plot(xx, p["mean"]); ax.scatter(X, y, color="k", s=10); plt.show()"""),
         md(r"""
Forced to interpolate, the GP shortens its lengthscale to pass through every noisy point and the posterior
mean wiggles between them; the noise term is what lets the model disbelieve individual observations.
""")],
        [code(r"""p = np.array([np.log(0.5), 0.0, np.log(0.01)]); lr = 0.01
for it in range(3000):
    f, gr = m.lml_and_grad(p); p = p - lr * gr
    if np.linalg.norm(gr) < 1e-6: break
r = optim.lbfgs(m.lml_and_grad, np.array([np.log(0.5), 0.0, np.log(0.01)]))
assert abs(-f - (-r["fun"])) < 1e-3
print(f"gradient ascent: {it + 1} iterations, lengthscale {np.exp(p[0]):.4f}, variance {np.exp(p[1]):.4f}, noise {np.exp(p[2]):.4f}, lml {-f:.4f}")
print(f"L-BFGS: {r['iterations']} iterations, lml {-r['fun']:.4f}")"""),
         md(r"""
Plain gradient ascent reaches the same optimum in hundreds of iterations where L-BFGS needs a few tens;
the curvature information L-BFGS accumulates is what makes the difference on an ill-conditioned surface.
""")],
    ]


@solutions("04_expected_improvement", imports=["from engbayesopt import gp, kernels as kn, acquisition as acq, benchmarks as bm, special as sf"])
def _():
    return [
        [code(r"""mu, sd, best = 0.3, 0.8, 0.5
ei_max = (mu - best) * sf.norm_cdf((mu - best) / sd) + sd * sf.norm_pdf((mu - best) / sd)          # E[max(Y - best, 0)] for maximisation
ei_min_on_neg = acq.expected_improvement(np.array([-mu]), np.array([sd]), -best)[0]                   # minimisation form applied to -Y with incumbent -best
print(f"EI for maximisation {ei_max:.6f}; minimisation form on -y {ei_min_on_neg:.6f}")"""),
         md(r"""
For maximisation EI = (μ − best)Φ(z) + σφ(z) with z = (μ − best)/σ; applying the minimisation form to −Y
with incumbent −best gives the same number, which is why a single implementation suffices.
""")],
        [code(r"""X = np.array([[0.05], [0.3], [0.55], [0.8]]); y = np.array([bm.forrester(x) for x in X]); xx = np.linspace(0, 1, 101)[:, None]
m = gp.GP(kn.Matern(0.2, 1.0, 2.5), noise=1e-6, fit_noise=False).fit(X, y, optimize=False); p = m.predict(xx)
ei = acq.expected_improvement(p["mean"], p["std"], y.min()); kg = np.array([acq.knowledge_gradient_discrete(m, xx, x) for x in xx])
print(f"EI argmax {xx[int(np.argmax(ei)), 0]:.2f}; KG argmax {xx[int(np.argmax(kg)), 0]:.2f}")
fig, ax = plt.subplots(figsize=(6, 3)); ax.plot(xx, ei / ei.max(), label="EI"); ax.plot(xx, kg / kg.max(), label="KG"); ax.legend(); plt.show()"""),
         md(r"""
The knowledge gradient values an evaluation by how much it would lower the *minimum posterior mean*
anywhere, so it can prefer a point whose observation would move the model's belief about a different
location; it differs from EI where observing one place teaches most about another.
""")],
        [code(r"""def ei_mine(mean, std, best, xi=0.0):
    mean, std = np.asarray(mean, float), np.asarray(std, float); imp = best - xi - mean; out = np.maximum(imp, 0.0)
    pos = std > 0; z = imp[pos] / std[pos]; out[pos] = imp[pos] * sf.norm_cdf(z) + std[pos] * sf.norm_pdf(z); return out
g = R(0); mu = g.normal(size=1000); sd = np.abs(g.normal(size=1000)); sd[::10] = 0; best = g.normal(size=1000)
err0 = float(np.max(np.abs(ei_mine(mu, sd, best, xi=0.0) - np.array([acq.expected_improvement(m_, s_, b_, xi=0.0) for m_, s_, b_ in zip(mu, sd, best)]))))
err1 = float(np.max(np.abs(ei_mine(mu, sd, best, xi=0.1) - np.array([acq.expected_improvement(m_, s_, b_, xi=0.1) for m_, s_, b_ in zip(mu, sd, best)]))))
assert err0 < 1e-12 and err1 < 1e-12
print(f"max |mine - library| over 1000 random (mu, sd, best) triples: xi=0 -> {err0:.2e}, xi=0.1 -> {err1:.2e}")"""),
         md(r"""
With the zero-std guard (improvement is deterministic there) the hand-written EI matches the library on
a thousand random cases including the degenerate ones.
""")],
    ]


@solutions("05_the_loop_in_one_dimension", imports=["from engbayesopt import gp, kernels as kn, acquisition as acq, bayesopt as bo, benchmarks as bm, datasets, models"])
def _():
    return [
        [code(r"""f = bm.forrester; xx = np.linspace(0, 1, 400)[:, None]
for kind in ("ei", "lcb"):
    X = np.array([[0.0], [0.33], [0.66], [1.0]]); y = np.array([f(x) for x in X]); seq = []
    for it in range(6):
        m, mu, sd = bo.fit_model(X, y, noise=1e-6, fit_noise=False, rng=R(it)); p = m.predict(xx)
        a = acq.expected_improvement(p["mean"], p["std"], float((y.min() - mu) / sd)) if kind == "ei" else -acq.lower_confidence_bound(p["mean"], p["std"], 2.0)
        xn = xx[int(np.argmax(a))]; seq.append(round(float(xn[0]), 3)); X = np.vstack([X, xn]); y = np.r_[y, f(xn)]
    print(f"{kind}: {seq}, best {y.min():.4f}")"""),
         md(r"""
LCB with β = 2 explores the edges more before settling; both reach the well within six iterations on this
easy function, by different routes.
""")],
        [code(r"""rc = pd.read_csv(datasets.path("reactor_initial.csv"), comment="#"); X0 = rc[["temperature", "time", "catalyst", "stirring"]].to_numpy(); y0 = -rc["yield"].to_numpy()
for nz, fit in ((1e-4, True), (1e-6, False)):
    noise_rng = R(99)
    f_reactor = lambda x, nr=noise_rng: -models.reactor(x, nr)
    r = bo.optimize(f_reactor, models.REACTOR_BOUNDS, X0=X0, y0=y0, n_iter=10, rng=R(2), noisy=True, noise=nz, fit_noise=fit); rec = bo.recommend(r)
    print(f"noise {'fitted' if fit else 'fixed at 1e-6'}: recommended yield {-rec['mean']:.1f} +- {rec['std']:.2f}, true {models.reactor(rec['x']):.1f}; fitted noise variance {r['model'].noise * r['y_sd']**2:.2f}")"""),
         md(r"""
With the noise fixed near zero the GP interpolates the noisy yields, its posterior-mean recommendation is
the luckiest observation, and the stated uncertainty at that point is nearly zero - overconfident and
biased. Fitting the noise lets the model smooth the measurements and report an honest uncertainty.
""")],
        [code(r"""f = bm.forrester; r_lib = bo.optimize(f, [(0, 1)], n_init=4, n_iter=30, rng=R(1), noise=1e-8, fit_noise=False, stop_tol=1e-4)
rng = R(1); U = bo.initial_design(4, 1, rng); y = np.array([f(u) for u in U]); below = 0; it = 0
while it < 30:
    m, mu, sd = bo.fit_model(U, y, noise=1e-8, fit_noise=False, rng=rng); res = bo.maximize_acquisition(m, 1, rng, "ei", float((y.min() - mu) / sd)); below = below + 1 if res["value"] * sd < 1e-4 else 0
    if below >= 3: break
    U = np.vstack([U, res["x"]]); y = np.r_[y, f(res["x"])]; it += 1
print(f"library (one iteration below tol): stopped after {len(r_lib['y']) - 4} iterations; three-consecutive rule: {it} iterations, best {y.min():.5f}")"""),
         md(r"""
Requiring three consecutive sub-threshold acquisition values guards against a single iteration where the
acquisition is momentarily small; it costs a couple of extra evaluations.
""")],
    ]


@solutions("06_exploration_versus_exploitation", imports=["from engbayesopt import bayesopt as bo, benchmarks as bm, baselines, diagnostics as dg, acquisition as acq"])
def _():
    return [
        [code(r"""def trap(x):
    x = np.asarray(x, float).ravel()[0]; return -0.8 * np.exp(-((x - 0.25) / 0.12) ** 2) - 1.0 * np.exp(-((x - 0.8) / 0.05) ** 2) + 0.1 * np.sin(12 * x)
xx = np.linspace(0, 1, 500); fmin = min(trap(x) for x in xx); grid = np.linspace(0, 1, 400)[:, None]
ts_runs, ei_runs, rnd_runs = [], [], []
for k in range(12):
    rng = R(100 + k); U = bo.initial_design(3, 1, rng); y = np.array([trap(u) for u in U])
    for _ in range(20):
        m, mu, sd = bo.fit_model(U, y, rng=rng); i = acq.thompson_sample(m, grid, rng); U = np.vstack([U, grid[i]]); y = np.r_[y, trap(grid[i])]
    ts_runs.append(y)
    ei_runs.append(bo.optimize(trap, [(0, 1)], n_init=3, n_iter=20, rng=R(100 + k), kind="ei")["y"])
    rnd_runs.append(baselines.random_search(trap, [(0, 1)], 23, R(100 + k))["y"])
fig, ax = plt.subplots(figsize=(7, 3.6))
for nm, ys, col in (("Thompson sampling", ts_runs, C["plum"]), ("EI", ei_runs, C["crimson"]), ("random", rnd_runs, C["cerulean"])):
    s = dg.regret_summary(ys, fmin); ax.semilogy(np.arange(1, 24), s["median"] + 1e-6, color=col, lw=1.9, label=nm)
ax.set_xlabel("evaluations"); ax.set_ylabel("median simple regret"); ax.set_title("Trap function: Thompson sampling vs EI and random search (12 seeds)"); ax.legend(); plt.show()
for nm, ys in (("Thompson sampling", ts_runs), ("EI", ei_runs), ("random", rnd_runs)):
    fin = np.array([min(y) - fmin for y in ys])
    print(f"{nm:<18}: mean final regret {fin.mean():.3f}, fraction finding global minimum {np.mean(fin < 0.05):.2f}")"""),
         md(r"""
Thompson sampling - evaluate the minimiser of one posterior draw - explores naturally in proportion to
posterior uncertainty and plots cleanly alongside EI on the regret curve, trading slightly slower final
refinement for randomised exploration across the domain.
""")],
        [code(r"""for beta in (2.0, 4.0, 6.0, 8.0):
    frac = np.mean([bo.optimize(trap, [(0, 1)], n_init=3, n_iter=20, rng=R(300 + k), kind="lcb", beta=beta)["best_y"] - fmin < 0.05 for k in range(20)])
    print(f"beta = {beta}: fraction finding the global minimum (20 runs) = {frac:.2f}")"""),
         md(r"""
Raising $\beta$ pushes LCB to inspect more of the domain, eventually crossing 90 % discovery once $\beta$
is large enough that LCB sweeps across the unvisited gaps despite the broad local well; the price is slow
refinement once the narrow well is found.
""")],
        [code(r"""def eps_greedy(eps, seed):
    rng = R(seed); U = bo.initial_design(3, 1, rng); y = np.array([trap(u) for u in U])
    for t in range(20):
        if rng.random() < eps: u = rng.random(1)
        else:
            m, mu, sd = bo.fit_model(U, y, rng=rng); u = bo.maximize_acquisition(m, 1, rng, "ei", float((y.min() - mu) / sd))["x"]
        U = np.vstack([U, u]); y = np.r_[y, trap(u)]
    return y.min() - fmin
for eps in (0.0, 0.1, 0.3):
    r = [eps_greedy(eps, 400 + k) for k in range(10)]; print(f"epsilon = {eps}: mean regret {np.mean(r):.3f}, found global {np.mean(np.array(r) < 0.05):.2f}")"""),
         md(r"""
Adding random exploration ($\varepsilon > 0$) breaks EI out of the broad local trap by occasionally probing
unvisited intervals; on this deceptive 1-D landscape, higher $\varepsilon$ improves global discovery while
trading off some local precision once inside the well.
""")],
    ]


@solutions("07_noisy_observations", imports=["from engbayesopt import gp, kernels as kn, acquisition as acq, bayesopt as bo, benchmarks as bm"])
def _():
    return [
        [code(r"""b = bm.CATALOG["branin"]
def hetero(x, g=R(0)): return b["f"](x) + 0.15 * abs(b["f"](x)) * g.normal()
rows = []
for k in range(5):
    r = bo.optimize(hetero, b["bounds"], 6, 24, R(100 + k), noisy=True); rec = bo.recommend(r)
    reps = np.mean([hetero(rec["x"]) for _ in range(5)]); rows.append((b["f"](rec["x"]) - b["fmin"], rec["mean"], reps))
print(pd.DataFrame(rows, columns=["true regret of recommendation", "predicted value", "mean of 5 replicates"]).round(3).to_string(index=False))"""),
         md(r"""
Heteroscedastic noise is small near the minimum (where the function is small), so the recommendation is
good; replicating it confirms the predicted value where the GP's single noise level is wrong.
""")],
        [code(r"""rows = []
for n in (6, 12, 24):
    est = []
    for k in range(10):
        g = R(k); U = bo.initial_design(n, 2, g); y = np.array([b["f"](bm.from_unit(u, b["bounds"])) + 3.0 * g.normal() for u in U]); m, mu, sd = bo.fit_model(U, y, rng=g); est.append(sd**2 * m.noise)
    rows.append((n, np.median(est), np.min(est), np.max(est)))
print(pd.DataFrame(rows, columns=["points", "median fitted noise variance (true 9)", "min", "max"]).round(2).to_string(index=False))"""),
         md(r"""
With six or twelve points on Branin (whose signal range is ~300, dwarfing the noise SD of 3), the GP can
either pin noise to near zero or absorb unmodelled curvature into noise; even at 24 points the spread
across seeds remains wide. Early in a noisy run the noise hyperparameter deserves a sensible floor or prior.
""")],
        [code(r"""def incumbent_mine(model): return float(np.min(model.predict(model.X)["mean"]))
def recommend_mine(r):
    p = bo.predict_original(r, r["X"]); i = int(np.argmin(p["mean"])); return r["X"][i]
rows = []
for k in range(5):
    r = bo.optimize(bm.noisy(b["f"], 3.0, R(200 + k)), b["bounds"], 6, 24, R(300 + k), noisy=True)
    rows.append((b["f"](recommend_mine(r)) - b["fmin"], b["f"](r["best_x"]) - b["fmin"]))
print("incumbent matches library:", incumbent_mine(r["model"]) == acq.noisy_ei_incumbent(r["model"])); print(pd.DataFrame(rows, columns=["posterior-mean recommendation", "best observation"]).round(3).to_string(index=False))"""),
         md(r"""
The posterior-mean recommendation has lower true regret than the best observation on most seeds; the
observation that looked best was partly luck.
""")],
    ]


@solutions("08_higher_dimensions_and_ard", imports=["from engbayesopt import gp, kernels as kn, bayesopt as bo, benchmarks as bm, baselines"])
def _():
    return [
        [code(r"""h3 = bm.CATALOG["hartmann3"]
def f10(x): return h3["f"](np.asarray(x)[:3])
rows = []
for nm, kern in (("isotropic", kn.Matern(0.3, 1.0, 2.5)), ("ARD", kn.Matern(np.full(10, 0.3), 1.0, 2.5))):
    reg = [bo.optimize(f10, [(0, 1)] * 10, 12, 48, R(k), kernel=kern)["best_y"] - h3["fmin"] for k in range(4)]; rows.append((nm, np.median(reg), np.min(reg)))
print(pd.DataFrame(rows, columns=["kernel", "median regret (60 evals)", "best of 4"]).round(3).to_string(index=False))"""),
         md(r"""
ARD finds the three active inputs among ten and solves the problem; the isotropic kernel, averaging over
seven inert directions, cannot.
""")],
        [code(r"""h6 = bm.CATALOG["hartmann6"]; rows = []
for n_init in (6, 12, 24):
    reg = [bo.optimize(h6["f"], h6["bounds"], n_init, 60 - n_init, R(k))["best_y"] - h6["fmin"] for k in range(3)]; rows.append((n_init, np.median(reg), np.max(reg)))
print(pd.DataFrame(rows, columns=["initial design", "median regret", "worst"]).round(3).to_string(index=False))"""),
         md(r"""
On Hartmann-6 with 60 total evaluations, starting with 6 or 12 points leaves plenty of sequential budget
for ARD to refine the best basin, while spending 24 upfront reduces the sequential refinement phase; the
moderate 2d = 12 rule of thumb balances early coverage and sequential adaptation.
""")],
        [code(r"""def f_embedded(x):
    x = np.asarray(x, float); return bm.branin([-5 + 15 * x[0], 15 * x[1]])
def rembo(seed, n_eval=50):
    rng = R(seed); A = rng.normal(size=(8, 2)) / np.sqrt(2)
    g = lambda z: f_embedded(np.clip(0.5 + A @ z, 0, 1))
    r = bo.optimize(g, [(-1.0, 1.0)] * 2, 6, n_eval - 6, rng); return r["best_y"] - bm.CATALOG["branin"]["fmin"]
print("REMBO-style 2-D embedding over [-1, 1]^2 of the 8-D problem, regret over 4 seeds:", np.round([rembo(k) for k in range(4)], 3).tolist())"""),
         md(r"""
A random two-dimensional embedding of the eight-dimensional space contains a point close to the optimum
with high probability when the effective dimension is two; the search in the embedding is then as easy
as the original Branin - though the clipping at the box boundary can hide the optimum on some seeds.
""")],
    ]


@solutions("09_optimising_the_acquisition", imports=["from engbayesopt import gp, kernels as kn, acquisition as acq, bayesopt as bo, benchmarks as bm, optim"])
def _():
    return [
        [code(r"""b = bm.CATALOG["branin"]; g = R(0); U = bo.initial_design(10, 2, g); y = np.array([b["f"](bm.from_unit(u, b["bounds"])) for u in U]); m, mu, sd = bo.fit_model(U, y, rng=g); best_s = float((y.min() - mu) / sd)
def negei(u): q = m.predict(u[None, :]); return -float(acq.expected_improvement(q["mean"], q["std"], best_s)[0])
ends = np.array([optim.lbfgs(lambda u: (negei(u), optim.finite_difference_grad(negei, u, 1e-5)), g.random(2), [(0, 1)] * 2, max_iter=60)["x"] for _ in range(100)])
clusters = []
for e in ends:
    if not any(np.linalg.norm(e - c) < 0.03 for c in clusters): clusters.append(e)
print(f"{len(clusters)} distinct local maxima of EI from 100 starts; the best three by EI:", sorted([(round(-negei(c), 4), c.round(2).tolist()) for c in clusters], reverse=True)[:3])"""),
         md(r"""
EI on a ten-point posterior has a handful of local maxima (one per promising region, plus edges); a
multi-start optimiser needs enough starts to cover them, which the candidate-set pre-screening provides.
""")],
        [code(r"""import time
xx, yy = np.meshgrid(np.linspace(0, 1, 120), np.linspace(0, 1, 120)); gridc = np.column_stack([xx.ravel(), yy.ravel()])
rng2 = R(2); rows_lcb = []
for n_c in (200, 5000):
    t = time.time(); c_ = rng2.random((n_c, 2)); q_ = m.predict(c_); v_ = -acq.lower_confidence_bound(q_["mean"], q_["std"], 2.0)
    rows_lcb.append((f"{n_c} random candidates", float(v_.max()), time.time() - t))
t = time.time(); qg = m.predict(gridc); vg = -acq.lower_confidence_bound(qg["mean"], qg["std"], 2.0)
rows_lcb.append(("120 x 120 grid (14 400 points)", float(vg.max()), time.time() - t))
t = time.time(); rl = bo.maximize_acquisition(m, 2, rng2, "lcb", beta=2.0, n_random=500, n_starts=5)
rows_lcb.append(("500 candidates + 5 L-BFGS starts (analytic)", rl["value"], time.time() - t))
print(pd.DataFrame(rows_lcb, columns=["inner optimiser (maximising -LCB)", "max -LCB found", "seconds"]).round(4).to_string(index=False))
cand = g.random((500, 2)); qc = m.predict(cand)
v_ei = acq.expected_improvement(qc["mean"], qc["std"], best_s); v_lcb = -acq.lower_confidence_bound(qc["mean"], qc["std"], 2.0)
print(f"fraction within 5% of peak: EI = {np.mean(v_ei > 0.95 * v_ei.max()):.3f}; -LCB = {np.mean(v_lcb > v_lcb.max() - 0.05 * np.ptp(v_lcb)):.3f}")"""),
         md(r"""
LCB is easier to optimise: it is smooth and never has zero-gradient plateaus, whereas EI vanishes to
machine precision over most of the domain once data accumulate, leaving gradient methods without a signal
outside the peaks.
""")],
        [code(r"""def maximize_analytic(model, best_s, rng, n_random=300, n_starts=4):
    cand = rng.random((n_random, 2)); q = model.predict(cand); vals = acq.expected_improvement(q["mean"], q["std"], best_s)
    def fg(u):
        pg = model.predict_grad(u); return -float(acq.expected_improvement(np.array([pg["mean"]]), np.array([pg["std"]]), best_s)[0]), -acq.ei_grad(pg["mean"], pg["std"], pg["dmean"], pg["dstd"], best_s)
    return min((optim.lbfgs(fg, cand[i], [(0, 1)] * 2, max_iter=50) for i in np.argsort(-vals)[:n_starts]), key=lambda r_: r_["fun"])
def maximize_fd(model, best_s, rng, n_random=300, n_starts=4):
    cand = rng.random((n_random, 2)); q = model.predict(cand); vals = acq.expected_improvement(q["mean"], q["std"], best_s)
    def f_only(u): q_ = model.predict(u[None, :]); return -float(acq.expected_improvement(q_["mean"], q_["std"], best_s)[0])
    return min((optim.lbfgs(lambda u: (f_only(u), optim.finite_difference_grad(f_only, u, 1e-5)), cand[i], [(0, 1)] * 2, max_iter=50) for i in np.argsort(-vals)[:n_starts]), key=lambda r_: r_["fun"])
t = time.time(); r1 = maximize_analytic(m, best_s, R(1)); t1 = time.time() - t
t = time.time(); r2 = maximize_fd(m, best_s, R(1)); t2 = time.time() - t
r_lib = bo.maximize_acquisition(m, 2, R(1), "ei", best_s, n_random=300, n_starts=4)
assert abs(-r1["fun"] - r_lib["value"]) < 1e-6
print(f"analytic GP + EI gradient: EI {-r1['fun']:.5f} in {t1:.3f} s; finite-difference EI: EI {-r2['fun']:.5f} in {t2:.3f} s; library: {r_lib['value']:.5f}")"""),
         md(r"""
Both reach the same maximum, and because `gp.predict_grad` computes analytic spatial gradients via
`kernel.grad_x`, the analytic version avoids 2d extra GP evaluations per L-BFGS step and matches
`bo.maximize_acquisition` to machine precision.
""")],
    ]


@solutions("10_batch_and_parallel_evaluations", imports=["from engbayesopt import gp, kernels as kn, acquisition as acq, bayesopt as bo, benchmarks as bm"])
def _():
    return [
        [code(r"""b = bm.CATALOG["hartmann3"]; rows = []
for q in (2, 4, 8):
    reg = [bo.optimize(b["f"], b["bounds"], n_init=8, n_iter=32 // q, rng=R(100 + k), batch=q)["best_y"] - b["fmin"] for k in range(4)]; rows.append((q, 32 // q, np.median(reg)))
print(pd.DataFrame(rows, columns=["batch size", "rounds", "median regret (40 evaluations, 4 seeds)"]).round(4).to_string(index=False))"""),
         md(r"""
Larger batches lose a little per evaluation; eight points per round with only four rounds is noticeably
worse than two per round with sixteen - the information from each round arrives too late to shape the
next.
""")],
        [code(r"""b2 = bm.CATALOG["branin"]; g = R(1); U = bo.initial_design(10, 2, g); y = np.array([b2["f"](bm.from_unit(u, b2["bounds"])) for u in U])
def batch_liar(U, y, rng, q=4, lie="min"):
    Uf, yf, chosen = U.copy(), y.copy(), []
    for _ in range(q):
        mf, muf, sdf = bo.fit_model(Uf, yf, rng=rng, n_starts=2); res = bo.maximize_acquisition(mf, 2, rng, "ei", float((yf.min() - muf) / sdf), n_random=300, n_starts=3)
        chosen.append(res["x"]); Uf = np.vstack([Uf, res["x"]])
        fant = yf.min() if lie == "min" else (yf.max() if lie == "max" else muf + sdf * mf.predict(res["x"][None, :])["mean"][0])
        yf = np.r_[yf, fant]
    return np.array(chosen)
m, mu, sd = bo.fit_model(U, y, rng=g); best_s = float((y.min() - mu) / sd)
for lie, label in (("min", "constant liar CL-min (optimistic, best value)"), ("mean", "Kriging believer (posterior mean)"), ("max", "constant liar CL-max (pessimistic, worst value)")):
    B = batch_liar(U, y, R(1), lie=lie); mind = min(np.linalg.norm(B[i] - B[j]) for i in range(4) for j in range(i + 1, 4))
    print(f"{label:<48}: q-EI {acq.q_ei_mc(m, B, best_s, R(9)):.4f}, min pairwise dist {mind:.3f}")"""),
         md(r"""
Under minimisation, pretending a pending point returned the **best** value (`CL-min`) is optimistic: it
pulls the posterior mean down around that point and encourages subsequent batch members to cluster nearby.
Pretending it returned the **worst** value (`CL-max`) is pessimistic: it pushes the posterior mean up and
strongly repels subsequent points into unexplored basins. Kriging believer (fantasising the posterior mean)
sits naturally between the two.
""")],
        [code(r"""def qei_mine(model, Xb, best, rng, n_mc=20000):
    p = model.predict(np.atleast_2d(Xb), full_cov=True); L = np.linalg.cholesky(p["cov"] + 1e-9 * np.eye(len(Xb)))
    F = p["mean"] + (L @ rng.standard_normal((len(Xb), n_mc))).T; return float(np.mean(np.maximum(best - F.min(axis=1), 0)))
cand = R(4).random((500, 2)); qc = m.predict(cand); x1 = cand[[int(np.argmax(acq.expected_improvement(qc["mean"], qc["std"], best_s)))]]      # a point with positive EI
q1 = qei_mine(m, x1, best_s, R(2)); ei1 = float(acq.expected_improvement(m.predict(x1)["mean"], m.predict(x1)["std"], best_s)[0])
x2 = np.vstack([x1, [[0.5, 0.5]]]); print(f"batch of one: q-EI {q1:.4f} vs EI {ei1:.4f}; batch of two: {qei_mine(m, x2, best_s, R(3)):.4f} (library {acq.q_ei_mc(m, x2, best_s, R(3), 20000):.4f})")"""),
         md(r"""
Joint samples from the full posterior covariance give q-EI; for a single point it reduces to EI up to
Monte Carlo error.
""")],
    ]


@solutions("11_unknown_constraints", imports=["from engbayesopt import gp, kernels as kn, acquisition as acq, bayesopt as bo, benchmarks as bm, constraints as cn, models, optim"])
def _():
    return [
        [code(r"""b = bm.CATALOG["branin"]; con = lambda x: x[0] ** 2 + x[1] ** 2 - 50.0
def constrained_threshold(seed, n_init=6, n_iter=24):
    rng = R(seed); d = 2; U = bo.initial_design(n_init, d, rng); X = bm.from_unit(U, b["bounds"]); y = np.array([b["f"](x) for x in X]); C = np.array([con(x) for x in X])
    for it in range(n_iter):
        feas = C <= 0; om, mu, sd = bo.fit_model(U, y, rng=rng); cm, cmu, csd = bo.fit_model(U, C, rng=rng)
        cand = rng.random((2000, d)); p = om.predict(cand); q = cm.predict(cand); pf = cn.probability_feasible(cmu + csd * q["mean"], csd * q["std"])
        ei = acq.expected_improvement(p["mean"], p["std"], float(np.min((y[feas] - mu) / sd)) if feas.any() else float(np.max((y - mu) / sd))); ei[pf < 0.5] = 0
        u = cand[int(np.argmax(ei))]; x = bm.from_unit(u, b["bounds"]); U = np.vstack([U, u]); X = np.vstack([X, x]); y = np.r_[y, b["f"](x)]; C = np.r_[C, con(x)]
    feas = C <= 0; return float(np.min(y[feas])) if feas.any() else np.nan, int((~feas).sum())
rows = [("hard threshold P > 0.5", *np.median([constrained_threshold(k) for k in range(3)], axis=0))]
rr = [cn.optimize_constrained(b["f"], [con], b["bounds"], 6, 24, R(k)) for k in range(3)]; rows.append(("EFI (product)", np.median([r["best_y"] for r in rr]), np.median([(~r["feasible"]).sum() for r in rr])))
print(pd.DataFrame(rows, columns=["rule", "median best feasible value", "median infeasible evaluations"]).round(3).to_string(index=False))"""),
         md(r"""
The hard threshold evaluates a different number of infeasible points and learns the boundary more
cautiously (and can stall whenever no candidate exceeds 50 % feasibility); the smooth product EFI = EI x PF
automatically balances high expected improvement against feasibility probability right along the boundary.
""")],
        [code(r"""seedbox = [0]
def f_mat(x): seedbox[0] += 1; return -models.materials_yield(x, R(seedbox[0]))
r = cn.optimize_constrained(f_mat, [models.materials_feasible, lambda x: x[0] + x[3] - 1.3], models.MATERIALS_BOUNDS, n_init=15, n_iter=25, rng=R(1))
print(f"two constraints: best feasible yield {-r['best_y']:.3f} at {r['best_x'].round(2)}; infeasible attempts {int((~r['feasible']).sum())}")"""),
         md(r"""
A second constraint cutting through the high-pH, high-precursor corner moves the optimum along the new
boundary; the loop handles any number of constraint GPs, at the cost of more infeasible probes.
""")],
        [code(r"""def mine(seed, n_init=6, n_iter=24):
    rng = R(seed); U = bo.initial_design(n_init, 2, rng); X = bm.from_unit(U, b["bounds"]); y = np.array([b["f"](x) for x in X]); C = np.array([con(x) for x in X])
    for it in range(n_iter):
        feas = C <= 0; om, mu, sd = bo.fit_model(U, y, rng=rng); cm, cmu, csd = bo.fit_model(U, C, rng=rng)
        cand = rng.random((3000, 2)); q = cm.predict(cand); pf = cn.probability_feasible(cmu + csd * q["mean"], csd * q["std"])
        if feas.any():
            p = om.predict(cand)
            score = acq.expected_improvement(p["mean"], p["std"], float(np.min((y[feas] - mu) / sd))) * pf
        else:
            score = pf
        u = cand[int(np.argmax(score))]; x = bm.from_unit(u, b["bounds"]); U = np.vstack([U, u]); X = np.vstack([X, x]); y = np.r_[y, b["f"](x)]; C = np.r_[C, con(x)]
    feas = C <= 0; return float(np.min(y[feas]))
print("hand-written EFI loop, best feasible over 3 seeds:", np.round([mine(k) for k in range(3)], 3).tolist(), " (optimum 0.398)")"""),
         md(r"""
Two GPs and a product acquisition over random candidates reproduce the library's constrained loop; the
library adds L-BFGS refinement of the candidate.
""")],
    ]


@solutions("12_multi_objective_optimisation", imports=["from engbayesopt import bayesopt as bo, benchmarks as bm, multiobjective as mo, models"])
def _():
    return [
        [code(r"""hv = []; ref_shared = [1.1, 7.5]
for k in range(3):
    r = mo.parego(mo.zdt1, [(0, 1)] * 5, 2, n_init=8, n_iter=52, rng=R(k), ref=ref_shared); hv.append(r["hv_history"])
hv = np.array(hv); fig, ax = plt.subplots(figsize=(6.4, 3.3))
for k, (h, col) in enumerate(zip(hv, plotting.palette(3))):
    ax.plot(np.arange(1, len(h) + 1), h, color=col, lw=1.8, label=f"seed {k}")
ax.set_xlabel("iteration"); ax.set_ylabel("hypervolume (shared ref [1.1, 7.5])"); ax.set_title("ParEGO on 5-D ZDT1 over 3 seeds"); ax.legend(); plt.show()
print("final hypervolumes (shared ref [1.1, 7.5]):", hv[:, -1].round(3).tolist())"""),
         md(r"""
In five inputs ParEGO's hypervolume keeps rising through sixty evaluations; using a **shared fixed reference
point** across seeds makes the curves directly comparable, and the three seeds agree closely on the trend.
""")],
        [code(r"""seedbox = [0]
def f_cat(x): seedbox[0] += 1; return models.catalyst(x, R(seedbox[0]))
rc = mo.parego(f_cat, models.CATALYST_BOUNDS, 2, n_init=6, n_iter=24, rng=R(4)); P = rc["Y"][rc["pareto"]]
Pn = (P - P.min(0)) / np.ptp(P, 0); knee = P[int(np.argmin(np.linalg.norm(Pn, axis=1)))]
print(f"knee of the front (closest to the ideal point after normalisation): conversion {-knee[0]:.3f}, cost {knee[1]:.3f}")"""),
         md(r"""
The knee is the point of the front closest to the (unattainable) ideal of best conversion and lowest
cost; it is the natural single recommendation when no preference between the objectives is stated.
""")],
        [code(r"""def hv3_mc(Y, ref, rng, n=200000):
    Y = np.asarray(Y, float); lo = Y.min(0); pts = lo + rng.random((n, 3)) * (np.asarray(ref) - lo); dom = np.zeros(n, bool)
    for p in Y[mo.pareto_mask(Y)]: dom |= np.all(pts >= p, axis=1)
    return float(dom.mean() * np.prod(np.asarray(ref) - lo))
Y2 = np.array([[1.0, 2.0], [2.0, 1.0], [1.5, 1.5], [0.5, 2.5]]); Y3 = np.column_stack([Y2, np.ones(4)])
print(f"2-D exact {mo.hypervolume_2d(Y2, [4, 4]):.3f}; 3-D Monte Carlo with a constant third objective and ref 3: {hv3_mc(Y3, [4, 4, 3], R(0)):.3f} = exact x (3 - 1) = {2 * mo.hypervolume_2d(Y2, [4, 4]):.3f}")"""),
         md(r"""
With a constant third objective the three-dimensional hypervolume is the two-dimensional one times the
extra extent; Monte Carlo recovers it to sampling error.
""")],
    ]


@solutions("13_multi_fidelity_optimisation", imports=["from engbayesopt import gp, kernels as kn, multifidelity as mf, benchmarks as bm, bayesopt as bo"])
def _():
    return [
        [code(r"""g = R(0); noise_low = lambda x: float(g.normal())
r = mf.optimize_two_fidelity(noise_low, bm.forrester, [(0, 1)], (1.0, 10.0), 70, (8, 3), R(1))
print(f"useless low fidelity: fitted rho at the end {r['history'][-1]['rho']:.3f}; fidelities chosen: {''.join('L' if h['fidelity'] == 'low' else 'H' for h in r['history'])}; best {r['best_y']:.3f}")"""),
         md(r"""
This is a failure mode, not graceful degradation. With a noise-only cheap source the low-fidelity GP fits
a constant plus noise, ρ is meaningless (the discrepancy GP absorbs the whole high-fidelity function), and
the cost-aware rule - which discounts by ρ²Var_low/Var_high and assumes the sources are correlated - still
rates cheap evaluations highly and keeps buying them. The run still finds a reasonable point through the
final high-fidelity confirmations, but the budget was largely wasted. A guard is needed: check the
correlation between the two sources' values at the high-fidelity points and fall back to single-fidelity
BO when it is weak.
""")],
        [code(r"""rows = []
for ratio in (3.0, 10.0, 30.0):
    budget = 8.0 + 3.0 * ratio + 4.0 * ratio
    r = mf.optimize_two_fidelity(bm.forrester_low, bm.forrester, [(0, 1)], (1.0, ratio), budget, (8, 3), R(2))
    n_low_tot = len(r["y_low"]); n_high_tot = len(r["y_high"])
    frac_low = n_low_tot * 1.0 / r["spent"]; frac_high = n_high_tot * ratio / r["spent"]
    rows.append((ratio, n_low_tot, n_high_tot, frac_low, frac_high, r["best_y"] - bm.CATALOG["forrester"]["fmin"]))
print(pd.DataFrame(rows, columns=["cost ratio high:low", "total low runs", "total high runs", "low budget frac", "high budget frac", "final regret"]).round(4).to_string(index=False))"""),
         md(r"""
Because each high-fidelity run costs `ratio` times a low-fidelity run, high-fidelity runs still dominate the
**cost fraction** even when the loop performs many cheap runs; increasing the cost ratio encourages more
cheap evaluations per expensive run, and the reserved final confirmation pins down the minimum cleanly.
""")],
        [code(r"""Xl = np.linspace(0, 1, 11)[:, None]; Xh = np.array([[0.1], [0.4], [0.7], [0.9]]); yl = np.array([bm.forrester_low(x) for x in Xl]); yh = np.array([bm.forrester(x) for x in Xh])
low = gp.GP(kn.Matern(0.3, 1.0, 2.5), noise=1e-6).fit(Xl, yl, rng=R(0)); fl = low.predict(Xh)["mean"]
rho_ls = np.linalg.lstsq(np.column_stack([fl, np.ones(4)]), yh, rcond=None)[0][0]; delta = gp.GP(kn.Matern(0.3, 1.0, 2.5), noise=1e-6).fit(Xh, yh - rho_ls * fl, rng=R(1))
xt = np.linspace(0.05, 0.95, 19)[:, None]; truth = np.array([bm.forrester(x) for x in xt]); pred_ls = rho_ls * low.predict(xt)["mean"] + delta.predict(xt)["mean"]
m = mf.TwoFidelityGP().fit(Xl, yl, Xh, yh, R(0)); pred_ml = m.predict(xt)["mean"]
print(f"rho by least squares {rho_ls:.3f} (RMSE {np.sqrt(np.mean((pred_ls - truth) ** 2)):.3f}); rho by marginal likelihood {m.rho:.3f} (RMSE {np.sqrt(np.mean((pred_ml - truth) ** 2)):.3f}); true rho 2")"""),
         md(r"""
Least squares for ρ is biased when the discrepancy has a trend correlated with the cheap source; the
marginal-likelihood estimate lets the discrepancy GP absorb the trend and recovers ρ = 2.
""")],
    ]


@solutions("14_discrete_and_categorical_inputs", imports=["from engbayesopt import gp, kernels as kn, bayesopt as bo, constraints as cn, forest, models, datasets"])
def _():
    return [
        [code(r"""lt = cn.LogTransform(1e-4, 1e-1)
def decode(u): return [lt.from_unit(u[0]), int(2 ** round(4 + 5 * u[1])), 0.9 * u[2]]
hl = pd.read_csv(datasets.path("hyperparam_log.csv"), comment="#")
X0_h = np.column_stack([lt.to_unit(hl.learning_rate.to_numpy()), (np.log2(hl.batch_size.to_numpy()) - 4.0) / 5.0, hl.dropout.to_numpy() / 0.9])
y0_raw = hl.val_loss.to_numpy()
ok_max = float(y0_raw[hl.status == "ok"].max())
rows = []
for fail_value in ("2.0", "worst + margin"):
    seedbox = [0]; cap = 2.0 if fail_value == "2.0" else ok_max + 0.15
    y0_use = np.where(hl.status == "diverged", cap, y0_raw)
    def f(u, cap_=cap):
        seedbox[0] += 1; v = models.hyperparameter_loss(decode(u), R(seedbox[0]))
        return cap_ if v >= 2.0 else v
    r = bo.optimize(f, [(0, 1)] * 3, X0=X0_h, y0=y0_use, n_iter=12, rng=R(0), noisy=True); rec = bo.recommend(r)
    h = r["model"].hyperparameters()
    rows.append((fail_value, int(np.sum(hl.status == "diverged")), rec["mean"], models.hyperparameter_loss(decode(rec["x"])), h["variance"] * r["y_sd"] ** 2))
print(pd.DataFrame(rows, columns=["diverged trials recorded as", "diverged in init", "predicted loss", "true loss", "fitted signal var"]).round(4).to_string(index=False))"""),
         md(r"""
Starting from all 40 logged trials (including the two real diverged runs), capping failures at `worst ok + 0.15`
instead of `2.0` reduces the vertical cliff that the GP must fit, lowering the fitted signal variance and
yielding a noticeably better-calibrated recommendation closer to the true 0.200 optimum while still steering
away from the unstable high-learning-rate corner.
""")],
        [code(r"""cats = ["Pd", "Pt", "Ni", "Cu", "Ru"]; cat_eff = {"Pd": 0.0, "Pt": -0.3, "Ni": 1.2, "Cu": 0.8, "Ru": 0.4}
def f_int(u):
    c = cats[min(int(u[1] * 5), 4)]; T = u[0]; return (T - 0.6) ** 2 * 3 + cat_eff[c] + 0.5 * (T - 0.3) ** 2 * (c == "Ni")
def f_oh(u):
    c = cats[int(np.argmax(u[1:6]))]; T = u[0]; return (T - 0.6) ** 2 * 3 + cat_eff[c] + 0.5 * (T - 0.3) ** 2 * (c == "Ni")
res_int = [bo.optimize(f_int, [(0, 1)] * 2, 10, 25, R(s))["best_y"] for s in range(4)]
res_oh = [bo.optimize(f_oh, [(0, 1)] * 6, 10, 25, R(s), kernel=kn.Matern(np.full(6, 0.5), 1.0, 2.5))["best_y"] for s in range(4)]
print(f"4 seeds, 35 evals (optimum -0.300): integer median {np.median(res_int):.3f} (worst {np.max(res_int):.3f}); one-hot median {np.median(res_oh):.3f} (worst {np.max(res_oh):.3f})")"""),
         md(r"""
An integer code imposes an order (Pd < Pt < Ni < Cu < Ru) that the categories do not have; the GP then
assumes Pt is "between" Pd and Ni. It can still find the best level here, but on problems where the
order is misleading the one-hot encoding is safer.
""")],
        [code(r"""def tree_fit(X, y, min_leaf=3, depth=0, max_depth=10):
    if len(y) <= 2 * min_leaf or depth >= max_depth or np.ptp(y) == 0: return ("leaf", float(y.mean()))
    best = None
    for j in range(X.shape[1]):
        order = np.argsort(X[:, j]); xs, ys = X[order, j], y[order]
        for k in range(min_leaf, len(y) - min_leaf):
            if xs[k] == xs[k - 1]: continue
            sse = ys[:k].var() * k + ys[k:].var() * (len(y) - k)
            if best is None or sse < best[0]: best = (sse, j, 0.5 * (xs[k] + xs[k - 1]))
    if best is None: return ("leaf", float(y.mean()))
    _, j, thr = best; L, Rr = X[:, j] <= thr, X[:, j] > thr; return ("split", j, thr, tree_fit(X[L], y[L], min_leaf, depth + 1, max_depth), tree_fit(X[Rr], y[Rr], min_leaf, depth + 1, max_depth))
def tree_predict(t, x):
    while t[0] == "split": t = t[3] if x[t[1]] <= t[2] else t[4]
    return t[1]
def f_cond(u): return (u[0] - 0.7) ** 2 + (0.5 * (u[1] - 0.2) ** 2 if u[0] > 0.5 else 0.3) + 0.1 * abs(u[2] - 0.4)
g = R(0); X = g.random((80, 3)); y = np.array([f_cond(x) for x in X]); Xt = g.random((50, 3)); yt = np.array([f_cond(x) for x in Xt])
P = np.array([[tree_predict(tree_fit(X[idx], y[idx]), x) for x in Xt] for idx in (g.integers(0, 80, 80) for _ in range(20))])
rf = forest.RandomForest(n_trees=20, min_leaf=3).fit(X, y, R(1)); pr = rf.predict(Xt)
print(f"my bagged trees: RMSE {np.sqrt(np.mean((P.mean(0) - yt) ** 2)):.4f}, mean spread {P.std(0).mean():.4f}; library forest: RMSE {np.sqrt(np.mean((pr['mean'] - yt) ** 2)):.4f}, spread {pr['std'].mean():.4f}")"""),
         md(r"""
Twenty bagged trees that consider every feature at each split are more accurate here than the library
forest, which subsamples one feature per split (max_features = d/3 for d = 3) - feature subsampling
decorrelates the trees but costs accuracy on a low-dimensional smooth problem; pass max_features=3 to the
library to match.
""")],
    ]


@solutions("15_when_bayesian_optimisation_fails", imports=["from engbayesopt import gp, kernels as kn, acquisition as acq, bayesopt as bo, benchmarks as bm"])
def _():
    return [
        [code(r"""def plateau(x):
    x = np.asarray(x, float).ravel()[0]; return 0.0 if x < 0.5 else -2 * np.exp(-((x - 0.8) / 0.08) ** 2)
xx = np.linspace(0, 1, 300)[:, None]; r = bo.optimize(plateau, [(0, 1)], 4, 12, R(0)); p = r["model"].predict(xx)
fig, ax = plt.subplots(figsize=(6, 3)); ax.plot(xx, [plateau(x) for x in xx], "k:"); ax.plot(xx, r["y_mean"] + r["y_sd"] * p["mean"]); ax.scatter(r["X"], r["y"], color="k", s=12); plt.show()
print(f"best {r['best_y']:.3f} (minimum -2); fitted noise {r['model'].noise * r['y_sd']**2:.4f}; evaluations on the plateau: {int(np.sum(r['X'][:, 0] < 0.5))} of 16")"""),
         md(r"""
A plateau gives the GP identical values over half the domain, so the lengthscale adjusts to bridge the flat
half and the narrow well; EI drops near zero on the plateau and focuses evaluations inside the well.
""")],
        [code(r"""b = bm.CATALOG["branin"]
def heavy(x, g=R(0)): return b["f"](x) + (8.0 * g.standard_t(2) if g.random() < 0.15 else 1.0 * g.normal())
rows = []
for k in range(3):
    r = bo.optimize(heavy, b["bounds"], 6, 30, R(100 + k), noisy=True); rec = bo.recommend(r)
    # Use leave-one-out standardised residuals so extreme outliers cannot mask themselves by pulling the fit
    loo = r["model"].loo(); y_std = (r["y"] - r["y_mean"]) / r["y_sd"]
    z_loo = (y_std - loo["mean"]) / np.sqrt(np.maximum(loo["var"], 1e-12))
    keep = np.abs(z_loo) < 3.5
    if keep.sum() >= 6:
        r2 = bo.optimize(heavy, b["bounds"], X0=r["X"][keep], y0=r["y"][keep], n_iter=0, rng=R(200 + k), noisy=True); rec2 = bo.recommend(r2)
    else:
        rec2 = rec
    rows.append((b["f"](rec["x"]) - b["fmin"], b["f"](rec2["x"]) - b["fmin"], int((~keep).sum())))
print(pd.DataFrame(rows, columns=["posterior-mean recommendation", "after LOO outlier filter & refit", "points dropped"]).round(3).to_string(index=False))"""),
         md(r"""
Leave-one-out residuals expose heavy-tailed outliers even when an outlier has pulled the in-sample posterior
mean towards itself; dropping observations with $|z_{\text{LOO}}| \ge 3.5$ and refitting removes extreme
mirages cleanly.
""")],
        [code(r"""def checklist(r, expect_noise=False):
    h = r["model"].hyperparameters(); d = r["U"].shape[1]; warnings = []
    ls = [h[k] for k in h if k.startswith("lengthscale")]
    spans = [hi - lo for lo, hi in r["bounds"]]
    if max(spans) / max(min(spans), 1e-12) > 100 and not np.all((r["U"] >= -1e-9) & (r["U"] <= 1.0 + 1e-9)):
        warnings.append("inputs do not appear normalised to the unit cube")
    if any(l > 2.8 for l in ls): warnings.append("a lengthscale is near its upper bound: that input looks inert (or data are too few)")
    if any(l < 0.055 for l in ls): warnings.append("a lengthscale is pinned at its lower bound: the model may be fitting noise as signal")
    if expect_noise and h["noise"] < 1e-6: warnings.append("fitted noise is near zero on a noisy problem")
    rec_u = bm.to_unit(bo.recommend(r)["x"], r["bounds"])
    if np.any((rec_u < 0.02) | (rec_u > 0.98)): warnings.append("the recommendation sits on a boundary: consider extending the range")
    if r["n_init"] < 2 * d: warnings.append("initial design smaller than two points per dimension")
    return warnings or ["no warnings"]
for nm, r in (("Branin, 5 + 25", bo.optimize(b["f"], b["bounds"], 5, 25, R(0))), ("edge function", bo.optimize(lambda x: float(-(x[0] ** 1.5) + 0.3 * (x[1] - 0.5) ** 2), [(0, 1)] * 2, 5, 15, R(1)))):
    print(nm, "->", checklist(r))"""),
         md(r"""
Five mechanical checks on the result dictionary catch the common failure signatures; the edge function
trips the boundary warning, Branin passes.
""")],
    ]


@solutions("16_bayesian_optimisation_versus_designed_experiments", imports=["from engbayesopt import bayesopt as bo, benchmarks as bm, models"])
def _():
    return [
        [code(r"""bounds = models.REACTOR_BOUNDS; seedbox = [0]
def f_noisy(x): seedbox[0] += 1; return -models.reactor(x, R(seedbox[0]))
def bo_strategy(seed, budget): r = bo.optimize(f_noisy, bounds, n_init=8, n_iter=budget - 8, rng=R(seed), noisy=True); return models.reactor(bo.recommend(r)["x"])
def rsm_25(seed):
    '''25-run RSM: 2^(4-1) + 2 centre screen (10), steepest-ascent climb (up to 4), then reduced 11-run face-centred design in the 3 active factors.'''
    rng = R(seed); lo, hi = np.array([b_[0] for b_ in bounds]), np.array([b_[1] for b_ in bounds]); c, h = (lo + hi) / 2, (hi - lo) / 4
    base = np.array([[a, b_, c_] for a in (-1, 1) for b_ in (-1, 1) for c_ in (-1, 1)], float)
    X1 = np.vstack([np.column_stack([base, base[:, 0] * base[:, 1] * base[:, 2]]), np.zeros((2, 4))])
    y1 = np.array([models.reactor(c + h * x, rng) for x in X1]); used = len(y1)
    coef = np.linalg.lstsq(np.column_stack([np.ones(8), X1[:8]]), y1[:8], rcond=None)[0][1:]
    best, bestc = y1.max(), np.zeros(4); step = coef / np.abs(coef).max()
    for i in range(1, 5):
        xn = c + h * i * step
        if np.any(xn < lo) or np.any(xn > hi): break
        yv = models.reactor(xn, rng); used += 1
        if yv > best: best, bestc = yv, i * step
        elif i >= 2: break
    # Spend remaining runs on a reduced second-stage design around bestc
    rem = 25 - used; c2 = np.clip(c + h * bestc, lo + 0.5 * h, hi - 0.5 * h); h2 = 0.5 * h
    pts = np.vstack([np.zeros((1, 4)), np.eye(4), -np.eye(4), base[:max(0, rem - 9), [0, 1, 2, 0]]])[:rem]
    y2 = np.array([models.reactor(np.clip(c2 + h2 * p, lo, hi), rng) for p in pts])
    all_X = np.vstack([c + h * X1, np.clip(c2 + h2 * pts, lo, hi)]); all_y = np.r_[y1, y2]
    return models.reactor(all_X[int(np.argmax(all_y))])
for budget in (25, 40):
    print(f"BO with {budget} runs: median true yield {np.median([bo_strategy(s, budget) for s in range(3)]):.2f}")
print(f"RSM with 25 runs (screen + climb + reduced star): median true yield {np.median([rsm_25(s) for s in range(3)]):.2f}")"""),
         md(r"""
BO degrades gracefully from 40 to 25 runs because every evaluation adapts to the posterior; RSM loses its
full 20-run central composite stage at budget 25 and has to fall back on a reduced local design, dropping
further below the optimum.
""")],
        [code(r"""r = bo.optimize(f_noisy, bounds, n_init=10, n_iter=30, rng=R(0), noisy=True); m = r["model"]; g = R(1); pts = g.random((300, 4))
grads = np.array([m.predict_grad(u)["dmean"] for u in pts]) * r["y_sd"]                                 # d(-yield)/du per full factor range
# Compute the actual 2^(4-1) factorial screen coefficients on the reactor (coded [-1, 1] covers half the full box, so 4x converts half-effect to full-range slope)
lo, hi = np.array([b_[0] for b_ in bounds]), np.array([b_[1] for b_ in bounds]); c, h = (lo + hi) / 2, (hi - lo) / 4
base = np.array([[a, b_, c_] for a in (-1, 1) for b_ in (-1, 1) for c_ in (-1, 1)], float)
X1 = np.column_stack([base, base[:, 0] * base[:, 1] * base[:, 2]])
y1 = np.array([models.reactor(c + h * x) for x in X1])
screen_full = 4.0 * np.linalg.lstsq(np.column_stack([np.ones(8), X1]), y1, rcond=None)[0][1:]
print("GP mean gradient over full box [T, t, cat, stir]:       ", (-grads.mean(0)).round(2).tolist())
print("Factorial screen full-range slope [T, t, cat, stir]:    ", screen_full.round(2).tolist())"""),
         md(r"""
The GP's average gradient over the unit cube matches the factorial screen closely on temperature, time,
and stirring. On catalyst, note that `models.reactor` has a strong temperature-catalyst interaction
(`+4 u_T u_cat`), so the true catalyst slope flips from negative at low temperature to positive at high
temperature where BO concentrates its samples — explaining why the GP's estimated average slope can shift
towards positive values relative to a centre-box screen.
""")],
        [code(r"""def hybrid(seed):
    rng = R(seed); lo, hi = np.array([b_[0] for b_ in bounds]), np.array([b_[1] for b_ in bounds]); c, h = (lo + hi) / 2, (hi - lo) / 4
    base = np.array([[a, b_, c_] for a in (-1, 1) for b_ in (-1, 1) for c_ in (-1, 1)], float); X1 = np.column_stack([base, base[:, 0] * base[:, 1] * base[:, 2]])
    Xn = c + h * X1; y1 = np.array([f_noisy(x) for x in Xn]); coef = np.linalg.lstsq(np.column_stack([np.ones(8), X1]), y1, rcond=None)[0][1:]
    inert = int(np.argmin(np.abs(coef))); keep = [j for j in range(4) if j != inert]
    f3 = lambda x3: f_noisy(np.insert(x3, inert, c[inert]))
    r = bo.optimize(f3, [bounds[j] for j in keep], X0=Xn[:, keep], y0=y1, n_iter=32, rng=rng, noisy=True); rec = bo.recommend(r)
    return models.reactor(np.insert(rec["x"], inert, c[inert])), inert
names_r = ["T", "t", "cat", "stir"]
res = [hybrid(s) for s in range(4)]; print("hybrid (screen, drop weakest factor, BO in 3): true yields", [round(t, 1) for t, _ in res], "; factor dropped:", [names_r[i] for _, i in res])
print("pure BO (40 runs) over the same seeds:", [round(bo_strategy(s, 40), 1) for s in range(4)])"""),
         md(r"""
The hybrid drops whichever factor had the smallest noisy screen effect (usually stirring, though noise on
an 8-run screen can occasionally drop catalyst instead) and runs 3-D BO on the remaining three factors;
it performs comparably to pure 4-D ARD BO while providing an interpretable first-stage screen.
""")],
    ]


@solutions("17_diagnostics_and_reporting", imports=["from engbayesopt import gp, kernels as kn, bayesopt as bo, benchmarks as bm, diagnostics as dg, special as sf"])
def _():
    return [
        [code(r"""g = R(0); b = bm.CATALOG["hartmann3"]; U = g.random((60, 3)); y = np.array([b["f"](bm.from_unit(u, b["bounds"])) for u in U]) + 0.05 * g.normal(size=60)
Ut = g.random((500, 3)); yt = np.array([b["f"](bm.from_unit(u, b["bounds"])) for u in Ut]) + 0.05 * g.normal(size=500)
for nm, m in (("fitted Matern ARD", bo.fit_model(U, y, rng=g)[0]), ("RBF, fixed lengthscale 1.0", None)):
    if m is None:
        ys, mu, sd = gp.standardize_y(y); m = gp.GP(kn.RBF(1.0), noise=1e-4, fit_noise=False).fit(U, ys, optimize=False)
    else: ys, mu, sd = gp.standardize_y(y)
    p = m.predict(Ut, include_noise=True); cal = dg.calibration(mu + sd * p["mean"], sd * p["std"], yt); print(f"{nm:<28}: coverage of 90 % intervals {cal['coverage'][0.9]:.2f}, z SD {cal['z_sd']:.2f}")"""),
         md(r"""
The misspecified kernel is far too smooth for Hartmann-3: its intervals are both narrow and wrong, the
90 % coverage collapses and the standardised residuals have an SD of several units.
""")],
        [code(r"""from engbayesopt import models, datasets
rc = pd.read_csv(datasets.path("reactor_initial.csv"), comment="#"); X0 = rc[["temperature", "time", "catalyst", "stirring"]].to_numpy(); y0 = rc["yield"].to_numpy(); counter = [0]
def run_reactor(x): counter[0] += 1; return models.reactor(x, R(1000 + counter[0]))
r = bo.optimize(lambda x: -run_reactor(x), models.REACTOR_BOUNDS, X0=X0, y0=-y0, n_iter=40, rng=R(1), noisy=True)
g = R(5); Xf = bm.from_unit(g.random((100, 4)), models.REACTOR_BOUNDS); yf = np.array([-models.reactor(x, R(9000 + i)) for i, x in enumerate(Xf)])
p = bo.predict_original(r, Xf); cal = dg.calibration(p["mean"], np.sqrt(p["std"] ** 2 + r["model"].noise * r["y_sd"] ** 2), yf)
print("coverage of the reactor model at 100 fresh noisy points:", {k: round(v, 2) for k, v in cal["coverage"].items()}, " z SD", round(cal["z_sd"], 2))"""),
         md(r"""
The reactor model is reasonably calibrated across the box, with slight over-coverage: its intervals are
honest where it was never asked to be accurate.
""")],
        [code(r"""def calibration_mine(mean, std, y, levels=(0.5, 0.8, 0.9, 0.95)):
    z = (np.asarray(y) - np.asarray(mean)) / np.asarray(std); return {lv: float(np.mean(np.abs(z) <= sf.norm_ppf(0.5 + lv / 2))) for lv in levels}, float(z.std())
m = bo.fit_model(U, y, rng=R(0))[0]; ys, mu, sd = gp.standardize_y(y); p = m.predict(Ut, include_noise=True)
cov_m, zsd_m = calibration_mine(mu + sd * p["mean"], sd * p["std"], yt)
cal_lib = dg.calibration(mu + sd * p["mean"], sd * p["std"], yt)
assert all(abs(cov_m[lv] - cal_lib["coverage"][lv]) < 1e-12 for lv in cov_m) and abs(zsd_m - cal_lib["z_sd"]) < 1e-12
print("mine:", cov_m, "z_sd:", round(zsd_m, 4), "; library:", cal_lib["coverage"])"""),
         md(r"""
Coverage is the fraction of standardised residuals inside the normal quantile of each level; the
hand-written version matches the library.
""")],
    ]


@solutions("18_comparing_optimisers_fairly", imports=["from engbayesopt import bayesopt as bo, benchmarks as bm, baselines, forest"])
def _():
    return [
        [code(r"""funcs = ["branin", "hartmann3", "six_hump_camel"]; budget = 40; n_seeds = 4
study = {
    "BO-EI": lambda bb, s: bo.optimize(bb["f"], bb["bounds"], n_init=2 * len(bb["bounds"]) + 1, n_iter=budget - 2 * len(bb["bounds"]) - 1, rng=R(s))["y"],
    "forest-BO": lambda bb, s: forest.forest_bo(bb["f"], bb["bounds"], n_init=10, n_iter=budget - 10, rng=R(s), n_trees=30)["y"],
    "random": lambda bb, s: baselines.random_search(bb["f"], bb["bounds"], budget, R(s))["y"],
}
fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.5))
rows = []
for ax, fn in zip(axes, funcs):
    bb = bm.CATALOG[fn]
    for (mn, fm), col in zip(study.items(), (C["crimson"], C["plum"], C["cerulean"])):
        ys = [np.minimum.accumulate(fm(bb, s))[:budget] for s in range(n_seeds)]
        Y = np.array(ys) - bb["fmin"]; med = np.median(Y, 0)
        ax.semilogy(np.arange(1, budget + 1), med + 1e-8, color=col, lw=1.9, label=mn)
        ax.fill_between(np.arange(1, budget + 1), np.quantile(Y, 0.25, 0) + 1e-8, np.quantile(Y, 0.75, 0) + 1e-8, color=col, alpha=0.14)
        rows.append((fn, mn, float(np.median(Y[:, -1])), float(np.max(Y[:, -1]))))
    ax.set_title(fn); ax.set_xlabel("evaluations")
axes[0].set_ylabel("simple regret (median, IQR)"); axes[-1].legend(fontsize=8); fig.tight_layout(); plt.show()
b = bm.CATALOG["branin"]
print(pd.DataFrame(rows, columns=["function", "method", "median final regret", "worst"]).round(4).to_string(index=False))"""),
         md(r"""
Forest-BO sits between GP-BO and random search on a smooth function: its surrogate is piecewise
constant and its uncertainty crude, so it finds the right region but refines it slowly.
""")],
        [code(r"""rows = []
for nm, fn in (("BO-EI", lambda s, n: bo.optimize(b["f"], b["bounds"], 5, n - 5, R(s))["best_y"]), ("CMA-ES", lambda s, n: baselines.cma_es(b["f"], b["bounds"], n, R(s), sigma0=0.3)["best_y"]), ("random", lambda s, n: baselines.random_search(b["f"], b["bounds"], n, R(s))["best_y"])):
    rows.append((nm, *[np.median([fn(s, n) for s in range(3)]) - b["fmin"] for n in (40, 80)]))
print(pd.DataFrame(rows, columns=["method", "regret at 40", "regret at 80"]).round(4).to_string(index=False))"""),
         md(r"""
CMA-ES gains most from the extra evaluations - it needs them to adapt its covariance - while BO was
already near the floor at forty. The ranking at a given budget is not the ranking at every budget.
""")],
        [code(r"""def protocol(funcs, methods, n_seeds, budget):
    rows = []
    for fn in funcs:
        bb = bm.CATALOG[fn]
        for mn, fm in methods.items():
            fin = np.array([np.min(fm(bb, s)) for s in range(n_seeds)]) - bb["fmin"]; rows.append((fn, mn, np.median(fin), np.quantile(fin, 0.25), np.quantile(fin, 0.75), fin.max()))
    return pd.DataFrame(rows, columns=["function", "method", "median", "q25", "q75", "worst"])
methods = {f"BO-EI, {n} initial": (lambda n: lambda bb, s: bo.optimize(bb["f"], bb["bounds"], n, 40 - n, R(s))["y"])(n) for n in (3, 8, 16)}
print(protocol(["branin", "hartmann3"], methods, 3, 40).round(4).to_string(index=False))"""),
         md(r"""
A protocol function makes the comparison repeatable; here it shows that the initial-design size matters
little at forty evaluations on these two functions.
""")],
    ]


PROJECT_SETUP = r'''from engbayesopt import bayesopt as bo, benchmarks as bm, models, datasets
rc = pd.read_csv(datasets.path("reactor_initial.csv"), comment="#"); names = ["temperature", "time", "catalyst", "stirring"]; X0 = rc[names].to_numpy(); y0 = rc["yield"].to_numpy(); bounds = models.REACTOR_BOUNDS
def campaign(budget, batch, seed):
    counter = [0]
    def run(x): counter[0] += 1; return models.reactor(x, R(seed * 10000 + counter[0]))
    r = bo.optimize(lambda x: -run(x), bounds, X0=X0, y0=-y0, n_iter=budget // batch, rng=R(seed), noisy=True, batch=batch); rec = bo.recommend(r)
    return {"true": models.reactor(rec["x"]), "pred": -rec["mean"], "sd": rec["std"], "x": rec["x"]}
'''


@solutions("19_project_optimising_the_reactor_with_40_runs", setup=PROJECT_SETUP)
def _():
    return [
        [code(r"""res = [campaign(20, 1, s) for s in range(3)]
print(pd.DataFrame([(r["true"], r["pred"], r["sd"]) for r in res], columns=["true yield", "predicted", "stated sd"]).round(2).to_string(index=False))
print("truth inside predicted +- 2 sd:", [abs(r["true"] - r["pred"]) < 2 * r["sd"] for r in res])"""),
         md(r"""
With twenty runs the recommendation is a point or two lower and the stated uncertainty wider; the truth
stays inside the stated interval, which is what an honest model should do when it has less data.
""")],
        [code(r"""bounds3 = [bounds[0], bounds[1], bounds[2]]
def campaign3(seed):
    counter = [0]
    def run3(x3): counter[0] += 1; return models.reactor(np.r_[x3, 250.0], R(seed * 10000 + counter[0]))
    r = bo.optimize(lambda x: -run3(x), bounds3, X0=X0[:, :3], y0=-y0, n_iter=40, rng=R(seed), noisy=True); rec = bo.recommend(r); return models.reactor(np.r_[rec["x"], 250.0])
print("stirring fixed at 250 rpm, 40 runs, true yield over 3 seeds:", [round(campaign3(s), 2) for s in range(3)])
print("four factors, 40 runs:", [round(campaign(40, 1, s)["true"], 2) for s in range(3)]); print("stirring is worth about 1 yield point at its maximum, so fixing it at the centre costs that much but makes the search three-dimensional")"""),
         md(r"""
Fixing the nearly inert factor makes the problem three-dimensional but costs about a yield point: the
stirring effect is small, not zero, and the full search exploits it at the top of its range. (Note also that
reusing `X0[:, :3]` treats the 12 logged runs — whose actual stirring varied between 100 and 400 rpm — as if
they had been run at 250 rpm, adding a small extra model mismatch.) The trade — a simpler search against the
last point of yield — is one an experimenter can make knowingly.
""")],
        [code(r"""rows = []
for budget in (20, 40):
    for batch in (1, 4):
        t = [campaign(budget, batch, s)["true"] for s in range(6)]; rows.append((budget, batch, np.mean(t), np.min(t), np.max(t)))
print(pd.DataFrame(rows, columns=["budget", "batch", "mean true yield (6 seeds)", "worst", "best"]).round(2).to_string(index=False))"""),
         md(r"""
Budget matters more than batch size: forty runs in batches of four beat twenty runs one at a time across
the six seeds. The distribution over seeds, not a single campaign, is what a strategy should be judged on.
""")],
    ]


if __name__ == "__main__":
    args = sys.argv[1:]
    jobs = 1
    only = []
    i = 0
    while i < len(args):
        if args[i] == "--jobs" and i + 1 < len(args):
            jobs = int(args[i + 1])
            i += 2
        elif args[i].startswith("--"):
            i += 1
        else:
            only.append(args[i])
            i += 1
    write_all(run="--no-run" not in args, only=only, jobs=jobs)
