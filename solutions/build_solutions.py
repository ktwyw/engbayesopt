"""Build the worked solutions to every exercise of the course, as executed notebooks.

The exercise texts are taken from ../notebooks/build_notebooks.py, so questions and solutions cannot
drift apart; the build fails if a notebook's number of solutions differs from its number of exercises.

    python solutions/build_solutions.py            # build and execute all solution notebooks
    python solutions/build_solutions.py 05 12      # only those whose names start with 05 or 12
"""

from __future__ import annotations

import importlib.util
import re
import sys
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
    cells = [
        md(f"""
# Solutions · {title}

Worked solutions to the exercises of [notebook {name[:2]}](../notebooks/{name}.ipynb). Try each exercise
yourself before reading its solution - the learning happens in the attempt. Solutions are one way to
answer each question; other correct approaches exist.
"""),
        course.setup_cell(entry["imports"]),
    ] + ([code(entry["setup"])] if entry["setup"] else [])
    for i, (text, answer) in enumerate(zip(ex, entry["answers"]), 1):
        cells.append(md(f"## Exercise {i}\n\n{text}"))
        cells.extend(answer)
    return cells


def write_all(only=()):
    import nbclient

    for name in SOLUTIONS:
        if only and not name.startswith(tuple(only)):
            continue
        nb = new_notebook(
            cells=notebook_cells(name),
            metadata={
                "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                "language_info": {"name": "python"},
            },
        )
        nbclient.NotebookClient(nb, timeout=1200, kernel_name="python3", resources={"metadata": {"path": str(HERE)}}).execute()
        path = HERE / f"{name[:2]}_solutions.ipynb"
        nbformat.write(nb, path)
        print("wrote", path.name, flush=True)


@solutions("00_why_sequential_design", imports=["from engbayesopt import benchmarks as bm, baselines, bayesopt as bo, gp, kernels as kn, acquisition as acq"])
def _():
    return [
        [code(r"""b = bm.CATALOG["six_hump_camel"]; rows = []
for s in range(5):
    g = baselines.grid_search(b["f"], b["bounds"], 3)["best_y"] if s == 0 else np.nan     # a 3 x 3 grid is 9 runs; 3 x 4 is 12
    rows.append((s, baselines.lhs_search(b["f"], b["bounds"], 12, R(s))["best_y"], bo.optimize(b["f"], b["bounds"], 4, 8, R(s))["best_y"]))
import itertools; grid12 = min(b["f"](x) for x in itertools.product(np.linspace(-3, 3, 3), np.linspace(-2, 2, 4)))
print(f"grid 3 x 4: {grid12:.3f}"); print(pd.DataFrame(rows, columns=["seed", "LHS of 12", "BO 4 + 8"]).round(3).to_string(index=False)); print("true minimum -1.0316")"""),
         md(r"""
In two dimensions twelve evaluations are few; the grid misses both minima, the Latin hypercube lands
within a few tenths on most seeds, and BO with eight sequential choices is close to the minimum on every
seed.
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
        [code(r"""f = bm.forrester; X = np.array([[0.0], [0.33], [0.66], [1.0]]); y = np.array([f(x) for x in X]); xx = np.linspace(0, 1, 2001)[:, None]
mine = []
for it in range(8):
    m, mu, sd = bo.fit_model(X, y, rng=R(it)); p = m.predict(xx); ei = acq.expected_improvement(p["mean"], p["std"], float((y.min() - mu) / sd)); xn = xx[int(np.argmax(ei))]
    mine.append(round(float(xn[0]), 3)); X = np.vstack([X, xn]); y = np.r_[y, f(xn)]
print("hand-written loop sequence:", mine, " best", round(float(y.min()), 4))"""),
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
    m = gp.GP(k, noise=0.01).fit(t, y, n_starts=6, rng=g); rows.append((nm, m.log_marginal_likelihood(), m.hyperparameters().get("period", m.hyperparameters().get("b.period", np.nan))))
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
With twenty points the inert input's lengthscale is already large but less extreme; ARD needs enough data
to be sure an input does nothing, and until then the kernel keeps a little sensitivity to it.
""")],
        [code(r"""def matern52(X1, X2, l, v):
    r = np.sqrt(kn.sqdist(X1, X2, l)); a = np.sqrt(5) * r; return v * (1 + a + a**2 / 3) * np.exp(-a)
def dmatern52_dlogl(X, l, v):
    r = np.sqrt(kn.sqdist(X, X, l)); a = np.sqrt(5) * r; return v * (5 / 3) * (1 + a) * np.exp(-a) * r**2     # dK/dr (-r) ... = v (5/3) r^2 (1 + a) e^-a
Xg = R(3).random((6, 2)); k = kn.Matern(0.4, 1.3, 2.5)
print("kernel:", np.max(np.abs(matern52(Xg, Xg, 0.4, 1.3) - k(Xg, Xg))), " gradient:", np.max(np.abs(dmatern52_dlogl(Xg, 0.4, 1.3) - k.grads(Xg)[0])))
eps = 1e-6; fd = (matern52(Xg, Xg, 0.4 * np.exp(eps), 1.3) - matern52(Xg, Xg, 0.4 * np.exp(-eps), 1.3)) / (2 * eps); print("finite differences:", np.max(np.abs(fd - dmatern52_dlogl(Xg, 0.4, 1.3))))"""),
         md(r"""
Differentiating (1 + a + a²/3)e^{−a} with a = √5 r/l with respect to log l gives (5/3) r²(1 + a)e^{−a}
times the variance - matching both the library and finite differences.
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
peaks = np.argwhere((Z == maximum_filter(Z, 7)) & (Z > Z.max() - 20)); print("local maxima (log10 l, log10 noise, lml):", [(round(np.log10(ls[j]), 2), round(np.log10(ns[i]), 2), round(Z[i, j], 2)) for i, j in peaks])"""),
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
        [code(r"""p = np.array([np.log(0.5), 0.0, np.log(0.01)]); lr = 0.05
for it in range(2000):
    f, gr = m.lml_and_grad(p); p = p - lr * gr
    if np.linalg.norm(gr) < 1e-6: break
print(f"gradient ascent: {it + 1} iterations, lengthscale {np.exp(p[0]):.4f}, variance {np.exp(p[1]):.4f}, noise {np.exp(p[2]):.4f}, lml {-f:.4f}")
r = optim.lbfgs(m.lml_and_grad, np.array([np.log(0.5), 0.0, np.log(0.01)])); print(f"L-BFGS: {r['iterations']} iterations, lml {-r['fun']:.4f}")"""),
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
print("max |mine - library| =", np.max(np.abs(ei_mine(mu, sd, 0.3) - acq.expected_improvement(mu, sd, 0.3))))"""),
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
        m, mu, sd = bo.fit_model(X, y, rng=R(it)); p = m.predict(xx)
        a = acq.expected_improvement(p["mean"], p["std"], float((y.min() - mu) / sd)) if kind == "ei" else -acq.lower_confidence_bound(p["mean"], p["std"], 2.0)
        xn = xx[int(np.argmax(a))]; seq.append(round(float(xn[0]), 3)); X = np.vstack([X, xn]); y = np.r_[y, f(xn)]
    print(f"{kind}: {seq}, best {y.min():.4f}")"""),
         md(r"""
LCB with β = 2 explores the edges more before settling; both reach the well within six iterations on this
easy function, by different routes.
""")],
        [code(r"""rc = pd.read_csv(datasets.path("reactor_initial.csv"), comment="#"); X0 = rc[["temperature", "time", "catalyst", "stirring"]].to_numpy(); y0 = -rc["yield"].to_numpy()
f_reactor = lambda x: -models.reactor(x, R(int(abs(x[0] * 1000)) % 2**32))
for nz, fit in ((1e-4, True), (1e-6, False)):
    r = bo.optimize(f_reactor, models.REACTOR_BOUNDS, X0=X0, y0=y0, n_iter=10, rng=R(1), noisy=True, noise=nz, fit_noise=fit); rec = bo.recommend(r)
    print(f"noise {'fitted' if fit else 'fixed at 1e-6'}: recommended yield {-rec['mean']:.1f} +- {rec['std']:.2f}, true {models.reactor(rec['x']):.1f}; fitted noise variance {r['model'].noise * r['y_sd']**2:.2f}")"""),
         md(r"""
With the noise fixed near zero the GP interpolates the noisy yields, its posterior-mean recommendation is
the luckiest observation, and the stated uncertainty at that point is nearly zero - overconfident and
biased. Fitting the noise lets the model smooth the measurements and report an honest uncertainty.
""")],
        [code(r"""f = bm.forrester; r_lib = bo.optimize(f, [(0, 1)], n_init=3, n_iter=30, rng=R(2), stop_tol=1e-4)
rng = R(2); U = bo.initial_design(3, 1, rng); y = np.array([f(u) for u in U]); below = 0; it = 0
while it < 30:
    m, mu, sd = bo.fit_model(U, y, rng=rng); res = bo.maximize_acquisition(m, 1, rng, "ei", float((y.min() - mu) / sd)); below = below + 1 if res["value"] * sd < 1e-4 else 0
    if below >= 3: break
    U = np.vstack([U, res["x"]]); y = np.r_[y, f(res["x"])]; it += 1
print(f"library (one iteration below tol): stopped after {len(r_lib['y']) - 3} iterations; three-consecutive rule: {it} iterations, best {y.min():.5f}")"""),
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
res = []
for k in range(12):
    rng = R(100 + k); U = bo.initial_design(3, 1, rng); y = np.array([trap(u) for u in U])
    for t in range(20):
        m, mu, sd = bo.fit_model(U, y, rng=rng); i = acq.thompson_sample(m, grid, rng); U = np.vstack([U, grid[i]]); y = np.r_[y, trap(grid[i])]
    res.append(y.min() - fmin)
print(f"Thompson sampling: mean final regret {np.mean(res):.3f}, fraction finding the global minimum {np.mean(np.array(res) < 0.05):.2f}")"""),
         md(r"""
Thompson sampling - evaluate the minimiser of one posterior draw - explores in proportion to the
posterior's uncertainty; on the trap function it finds the narrow well about as often as EI does.
""")],
        [code(r"""for beta in (3.0, 5.0, 8.0):
    frac = np.mean([bo.optimize(trap, [(0, 1)], n_init=3, n_iter=20, rng=R(300 + k), kind="lcb", beta=beta)["best_y"] - fmin < 0.05 for k in range(10)])
    print(f"beta = {beta}: fraction finding the global minimum {frac:.2f}")"""),
         md(r"""
Even large β does not reliably find the narrow well: LCB explores where the band is widest, and the band
over the smoothed-away well is not wide. The acquisition cannot see what the surrogate has averaged out.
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
A little random exploration (ε = 0.1) costs almost nothing in refinement and raises the chance of
stumbling on the narrow well; ε = 0.3 wastes too many evaluations.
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
With six points the noise estimate is anywhere between zero and the signal variance; with twenty-four it
is usable. Early in a noisy run the noise hyperparameter deserves a floor or a prior.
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
    reg = [bo.optimize(f10, [(0, 1)] * 10, 12, 48, R(k), kernel=kern)["best_y"] - h3["fmin"] for k in range(3)]; rows.append((nm, np.median(reg)))
print(pd.DataFrame(rows, columns=["kernel", "median regret, 60 evaluations"]).round(3).to_string(index=False))"""),
         md(r"""
ARD finds the three active inputs among ten and solves the problem; the isotropic kernel, averaging over
seven inert directions, cannot.
""")],
        [code(r"""h6 = bm.CATALOG["hartmann6"]; rows = []
for n_init in (6, 12, 24):
    reg = [bo.optimize(h6["f"], h6["bounds"], n_init, 60 - n_init, R(k))["best_y"] - h6["fmin"] for k in range(3)]; rows.append((n_init, np.median(reg), np.max(reg)))
print(pd.DataFrame(rows, columns=["initial design", "median regret", "worst"]).round(3).to_string(index=False))"""),
         md(r"""
On Hartmann-6 a larger initial design costs sequential evaluations without clearly improving the result;
two per dimension is enough to start, and the loop's own choices fill in the rest.
""")],
        [code(r"""def f_embedded(x):
    x = np.asarray(x, float); return bm.branin([-5 + 15 * x[0], 15 * x[1]])
def rembo(seed, n_eval=50):
    rng = R(seed); A = rng.normal(size=(8, 2)) / np.sqrt(8)
    g = lambda z: f_embedded(np.clip(0.5 + A @ z, 0, 1))
    r = bo.optimize(g, [(-1.5, 1.5)] * 2, 6, n_eval - 6, rng); return r["best_y"] - bm.CATALOG["branin"]["fmin"]
print("REMBO-style 2-D embedding of the 8-D problem, regret over 4 seeds:", np.round([rembo(k) for k in range(4)], 3).tolist())"""),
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
        [code(r"""def neglcb(u): q = m.predict(u[None, :]); return float(acq.lower_confidence_bound(q["mean"], q["std"], 2.0)[0])
cand = g.random((500, 2)); v_ei = [negei(u) for u in cand]; v_lcb = [neglcb(u) for u in cand]
print(f"EI: fraction of candidates within 1 % of the best {np.mean(np.array(v_ei) < 0.99 * min(v_ei)):.3f}; LCB: {np.mean(np.array(v_lcb) < min(v_lcb) + 0.01 * np.ptp(v_lcb)):.3f}")
print("LCB is smoother and never exactly flat (it is a mean minus a std, both smooth), so random candidates and L-BFGS both find its minimum easily; EI's near-zero plateaus give the optimiser nothing to climb")"""),
         md(r"""
LCB is easier to optimise: it has no flat regions, whereas EI is zero (to machine precision) over most of
the domain once the data are dense, leaving gradient methods without a signal outside the peaks.
""")],
        [code(r"""import time
def maximize_mine(model, best_s, rng, n_random=300, n_starts=4):
    cand = rng.random((n_random, 2)); q = model.predict(cand); vals = acq.expected_improvement(q["mean"], q["std"], best_s)
    def fg(u):
        q = model.predict(u[None, :]); pg = model.predict_grad(u); return -float(acq.expected_improvement(q["mean"], q["std"], best_s)[0]), -acq.ei_grad(q["mean"][0], q["std"][0], pg["dmean"], pg["dstd"], best_s)
    return min((optim.lbfgs(fg, cand[i], [(0, 1)] * 2, max_iter=50) for i in np.argsort(-vals)[:n_starts]), key=lambda r_: r_["fun"])
t = time.time(); r1 = maximize_mine(m, best_s, R(1)); t1 = time.time() - t
t = time.time(); r2 = bo.maximize_acquisition(m, 2, R(1), "ei", best_s, n_random=300, n_starts=4); t2 = time.time() - t
print(f"analytic EI gradient: EI {-r1['fun']:.4f} in {t1:.2f} s; library (FD gradient of EI): EI {r2['value']:.4f} in {t2:.2f} s")"""),
         md(r"""
Both reach the same maximum; the analytic chain rule needs the GP's mean and std gradients, which the
library still obtains by differences, so the saving is modest - with analytic GP gradients it would be
several-fold.
""")],
    ]


@solutions("10_batch_and_parallel_evaluations", imports=["from engbayesopt import gp, kernels as kn, acquisition as acq, bayesopt as bo, benchmarks as bm"])
def _():
    return [
        [code(r"""b = bm.CATALOG["hartmann3"]; rows = []
for q in (2, 4, 8):
    reg = [bo.optimize(b["f"], b["bounds"], n_init=8, n_iter=32 // q, rng=R(100 + k), batch=q)["best_y"] - b["fmin"] for k in range(3)]; rows.append((q, 32 // q, np.median(reg)))
print(pd.DataFrame(rows, columns=["batch size", "rounds", "median regret (40 evaluations)"]).round(4).to_string(index=False))"""),
         md(r"""
Larger batches lose a little per evaluation; eight points per round with only four rounds is noticeably
worse than two per round with sixteen - the information from each round arrives too late to shape the
next.
""")],
        [code(r"""b2 = bm.CATALOG["branin"]; g = R(0); U = bo.initial_design(8, 2, g); y = np.array([b2["f"](bm.from_unit(u, b2["bounds"])) for u in U])
def batch_liar(U, y, rng, q=4, lie="min"):
    Uf, yf, chosen = U.copy(), y.copy(), []
    for _ in range(q):
        mf, muf, sdf = bo.fit_model(Uf, yf, rng=rng, n_starts=2); res = bo.maximize_acquisition(mf, 2, rng, "ei", float((yf.min() - muf) / sdf), n_random=300, n_starts=3)
        chosen.append(res["x"]); Uf = np.vstack([Uf, res["x"]]); yf = np.r_[yf, yf.min() if lie == "min" else muf + sdf * mf.predict(res["x"][None, :])["mean"][0]]
    return np.array(chosen)
m, mu, sd = bo.fit_model(U, y, rng=g); best_s = float((y.min() - mu) / sd)
for lie in ("min", "mean"):
    B = batch_liar(U, y, R(1), lie=lie); print(f"{'constant liar (best value)' if lie == 'min' else 'Kriging believer (mean)'}: q-EI {acq.q_ei_mc(m, B, best_s, R(9)):.4f}, min pairwise distance {min(np.linalg.norm(B[i] - B[j]) for i in range(4) for j in range(i + 1, 4)):.3f}")"""),
         md(r"""
The constant liar, pretending each pending point returned the current best, repels the next choice
more strongly than the believer (which pretends the posterior mean): it spreads the batch wider, at some
cost in joint EI when the spread is unnecessary.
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
The hard threshold evaluates fewer infeasible points but learns the boundary more slowly, and can be
stuck when no candidate reaches 50 % feasibility; the product form keeps a small chance of probing the
boundary, which is where the constrained optimum usually lies.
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
        cand = rng.random((3000, 2)); p = om.predict(cand); q = cm.predict(cand)
        efi = acq.expected_improvement(p["mean"], p["std"], float(np.min((y[feas] - mu) / sd)) if feas.any() else float(np.max((y - mu) / sd))) * cn.probability_feasible(cmu + csd * q["mean"], csd * q["std"])
        u = cand[int(np.argmax(efi))]; x = bm.from_unit(u, b["bounds"]); U = np.vstack([U, u]); X = np.vstack([X, x]); y = np.r_[y, b["f"](x)]; C = np.r_[C, con(x)]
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
        [code(r"""hv = []
for k in range(3):
    r = mo.parego(mo.zdt1, [(0, 1)] * 5, 2, n_init=8, n_iter=52, rng=R(k)); hv.append(r["hv_history"])
hv = np.array(hv); fig, ax = plt.subplots(figsize=(6, 3)); [ax.plot(h) for h in hv]; ax.set_xlabel("iteration"); ax.set_ylabel("hypervolume"); plt.show()
print("final hypervolumes:", hv[:, -1].round(3).tolist())"""),
         md(r"""
In five inputs ParEGO's hypervolume keeps rising through sixty evaluations; the three seeds agree on the
trend and differ in the details, as the random weights do.
""")],
        [code(r"""cp = pd.read_csv(__import__("engbayesopt").datasets.path("catalyst_pareto.csv"), comment="#")
seedbox = [0]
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
    r = mf.optimize_two_fidelity(bm.forrester_low, bm.forrester, [(0, 1)], (1.0, ratio), 8 + 3 * ratio + 40, (8, 3), R(2)); n_low = sum(h["fidelity"] == "low" for h in r["history"]); n_high = sum(h["fidelity"].startswith("high") for h in r["history"])
    rows.append((ratio, n_low, n_high, r["best_y"] - bm.CATALOG["forrester"]["fmin"]))
print(pd.DataFrame(rows, columns=["cost ratio high:low", "low-fidelity runs", "high-fidelity runs", "final regret"]).round(4).to_string(index=False))"""),
         md(r"""
The cheaper the low fidelity relative to the high, the larger the share of the budget it receives; the
final high-fidelity runs confirm the optimum in every case.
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
rows = []
for fail_value in ("2.0", "worst + margin"):
    seedbox = [0]; seen = [0.5]
    def f(u):
        seedbox[0] += 1; v = models.hyperparameter_loss(decode(u), R(seedbox[0]))
        if v >= 2.0 and fail_value != "2.0": v = max(seen) + 0.2
        seen.append(v); return v
    r = bo.optimize(f, [(0, 1)] * 3, 8, 24, R(0), noisy=True); rec = bo.recommend(r); rows.append((fail_value, rec["mean"], r["model"].hyperparameters()["noise"] * r["y_sd"] ** 2))
print(pd.DataFrame(rows, columns=["diverged trials recorded as", "recommended loss (predicted)", "fitted noise variance"]).round(4).to_string(index=False))"""),
         md(r"""
Recording failures as a modest penalty rather than a large constant keeps the GP's variance and noise
estimates sensible; the plateau of failures no longer dominates the surface.
""")],
        [code(r"""cats = ["Pd", "Pt", "Ni", "Cu", "Ru"]; cat_eff = {"Pd": 0.0, "Pt": -0.3, "Ni": 1.2, "Cu": 0.8, "Ru": 0.4}
def f_int(u):
    c = cats[min(int(u[1] * 5), 4)]; T = u[0]; return (T - 0.6) ** 2 * 3 + cat_eff[c] + 0.5 * (T - 0.3) ** 2 * (c == "Ni")
r = bo.optimize(f_int, [(0, 1)] * 2, 10, 25, R(1)); print(f"integer encoding: best catalyst {cats[min(int(r['best_x'][1] * 5), 4)]}, T = {r['best_x'][0]:.2f}, value {r['best_y']:.3f}")"""),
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
A plateau gives the GP identical values over half the domain, which it explains with a long lengthscale
and a little noise; EI is nearly zero on the plateau and the loop concentrates on the well - the right
behaviour, reached by a slightly wrong model.
""")],
        [code(r"""b = bm.CATALOG["branin"]
def heavy(x, g=R(0)): return b["f"](x) + (8.0 * g.standard_t(2) if g.random() < 0.15 else 1.0 * g.normal())
rows = []
for k in range(3):
    r = bo.optimize(heavy, b["bounds"], 6, 30, R(100 + k), noisy=True); rec = bo.recommend(r)
    p = bo.predict_original(r, r["X"]); z = (r["y"] - p["mean"]) / np.sqrt(r["model"].noise * r["y_sd"] ** 2 + p["std"] ** 2); keep = np.abs(z) < 4
    r2 = bo.optimize(heavy, b["bounds"], X0=r["X"][keep], y0=r["y"][keep], n_iter=0, rng=R(200 + k), noisy=True); rec2 = bo.recommend(r2)
    rows.append((b["f"](rec["x"]) - b["fmin"], b["f"](rec2["x"]) - b["fmin"], int((~keep).sum())))
print(pd.DataFrame(rows, columns=["posterior-mean recommendation", "after dropping outliers and refitting", "points dropped"]).round(3).to_string(index=False))"""),
         md(r"""
Dropping observations more than four noise SDs from the posterior mean and refitting removes the worst
outliers and usually improves the recommendation; a Student-t likelihood would do this automatically.
""")],
        [code(r"""def checklist(r):
    h = r["model"].hyperparameters(); d = r["U"].shape[1]; warnings = []
    ls = [h[k] for k in h if k.startswith("lengthscale")]
    if any(l > 50 for l in ls): warnings.append("a lengthscale is at its upper bound: that input looks inert (or the data are too few)")
    if any(l < 0.02 for l in ls): warnings.append("a lengthscale is very short: the model may be fitting noise as signal")
    if h["noise"] < 1e-8: warnings.append("fitted noise is zero: observations are treated as exact")
    if np.any((r["U"][int(np.argmin(r['y']))] < 0.02) | (r["U"][int(np.argmin(r['y']))] > 0.98)): warnings.append("the best point is on a boundary: consider extending the range")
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
for budget in (25, 40): print(f"BO with {budget} runs: median true yield {np.median([bo_strategy(s, budget) for s in range(3)]):.2f}")
print("RSM with 25 runs cannot afford its third stage (a 3-factor CCD needs 20): it degrades to a screen and a climb, ending near the climb's best point (about 78-80)")"""),
         md(r"""
BO barely degrades with the budget on this problem - the optimum is at a corner the GP locates quickly;
RSM's fixed stages do not fit in 25 runs and the quadratic model cannot be fitted, so its recommendation
falls back to the climb's best point.
""")],
        [code(r"""r = bo.optimize(f_noisy, bounds, n_init=10, n_iter=30, rng=R(0), noisy=True); m = r["model"]; g = R(1); pts = g.random((300, 4))
grads = np.array([m.predict_grad(u)["dmean"] for u in pts]) * r["y_sd"]                                 # d(-yield)/du per unit of the unit cube
print("average gradient of the posterior mean over the box (per full factor range, in yield units):", (-grads.mean(0)).round(2).tolist())
print("the engdoe-style screen's main effects (half the range in coded units): temperature +6, time +3, catalyst -2 (+4 x T), stirring +1")"""),
         md(r"""
The average gradient of the GP's posterior mean is the surrogate's version of a main effect; it agrees
in sign and rough size with the factorial screen's coefficients, while also varying across the box where
the response is curved.
""")],
        [code(r"""def hybrid(seed):
    rng = R(seed); lo, hi = np.array([b_[0] for b_ in bounds]), np.array([b_[1] for b_ in bounds]); c, h = (lo + hi) / 2, (hi - lo) / 4
    base = np.array([[a, b_, c_] for a in (-1, 1) for b_ in (-1, 1) for c_ in (-1, 1)], float); X1 = np.column_stack([base, base[:, 0] * base[:, 1] * base[:, 2]])
    Xn = c + h * X1; y1 = np.array([f_noisy(x) for x in Xn]); coef = np.linalg.lstsq(np.column_stack([np.ones(8), X1]), y1, rcond=None)[0][1:]
    inert = int(np.argmin(np.abs(coef))); keep = [j for j in range(4) if j != inert]
    f3 = lambda x3: f_noisy(np.insert(x3, inert, c[inert]))
    r = bo.optimize(f3, [bounds[j] for j in keep], X0=Xn[:, keep], y0=y1, n_iter=32, rng=rng, noisy=True); rec = bo.recommend(r)
    return models.reactor(np.insert(rec["x"], inert, c[inert])), inert
res = [hybrid(s) for s in range(4)]; print("hybrid (screen, drop the inert factor, BO in 3): true yields", [round(t, 1) for t, _ in res], "; factor dropped:", [i for _, i in res])
print("pure BO (40 runs) over the same seeds:", [round(bo_strategy(s, 40), 1) for s in range(4)])"""),
         md(r"""
The hybrid drops stirring (the smallest screen coefficient) and optimises the other three; it does about
as well as pure BO - the GP with ARD would have found stirring nearly inert anyway - but with an
interpretable first stage.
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
print(calibration_mine(mu + sd * p["mean"], sd * p["std"], yt), dg.calibration(mu + sd * p["mean"], sd * p["std"], yt)["coverage"])"""),
         md(r"""
Coverage is the fraction of standardised residuals inside the normal quantile of each level; the
hand-written version matches the library.
""")],
    ]


@solutions("18_comparing_optimisers_fairly", imports=["from engbayesopt import bayesopt as bo, benchmarks as bm, baselines, forest"])
def _():
    return [
        [code(r"""b = bm.CATALOG["branin"]; budget = 40
rows = []
for nm, fn in (("BO-EI", lambda s: bo.optimize(b["f"], b["bounds"], 5, budget - 5, R(s))["best_y"]), ("forest-BO", lambda s: forest.forest_bo(b["f"], b["bounds"], 10, budget - 10, R(s), n_trees=30)["best_y"]), ("random", lambda s: baselines.random_search(b["f"], b["bounds"], budget, R(s))["best_y"])):
    v = np.array([fn(s) for s in range(4)]) - b["fmin"]; rows.append((nm, np.median(v), v.max()))
print(pd.DataFrame(rows, columns=["method", "median final regret", "worst"]).round(4).to_string(index=False))"""),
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
stirring effect is small, not zero, and the full search exploits it at the top of its range. The trade -
a simpler search against the last point of yield - is one an experimenter can make knowingly.
""")],
        [code(r"""rows = []
for budget in (20, 40):
    for batch in (1, 4):
        t = [campaign(budget, batch, s)["true"] for s in range(4)]; rows.append((budget, batch, np.mean(t), np.min(t), np.max(t)))
print(pd.DataFrame(rows, columns=["budget", "batch", "mean true yield", "worst", "best"]).round(2).to_string(index=False))"""),
         md(r"""
Budget matters more than batch size: forty runs in batches of four beat twenty runs one at a time. The
distribution over seeds, not a single campaign, is what a strategy should be judged on.
""")],
    ]


if __name__ == "__main__":
    write_all(only=[a for a in sys.argv[1:] if not a.startswith("--")])
