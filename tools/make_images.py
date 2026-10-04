"""README images: the hero animation and the gallery, computed with engbayesopt. Run: python tools/make_images.py"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from engbayesopt import acquisition as acq  # noqa: E402
from engbayesopt import baselines, bayesopt, diagnostics, multiobjective  # noqa: E402
from engbayesopt import benchmarks as bm  # noqa: E402
from engbayesopt import gp as gpm  # noqa: E402
from engbayesopt import kernels as kn  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "docs" / "images"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 110, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
R = np.random.default_rng


def hero():
    f = bm.forrester
    xx = np.linspace(0, 1, 300)[:, None]
    X = np.array([[0.0], [0.33], [0.66], [1.0]])
    y = np.array([f(x) for x in X])
    frames = []
    for it in range(8):
        m, mu, sd = bayesopt.fit_model(X, y, rng=R(it))
        p = m.predict(xx)
        mean, std = mu + sd * p["mean"], sd * p["std"]
        ei = acq.expected_improvement(p["mean"], p["std"], float((y.min() - mu) / sd)) * sd
        xn = xx[int(np.argmax(ei))]
        frames.append((X.copy(), y.copy(), mean, std, ei, xn))
        X = np.vstack([X, xn])
        y = np.r_[y, f(xn)]
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=80)
    ax2 = ax.twinx()
    truth = np.array([f(x) for x in xx])

    def update(k):
        ax.clear()
        ax2.clear()
        Xk, yk, mean, std, ei, xn = frames[min(k, len(frames) - 1)]
        ax.plot(xx, truth, "k:", lw=0.8)
        ax.plot(xx, mean, "C0")
        ax.fill_between(xx[:, 0], mean - 2 * std, mean + 2 * std, color="C0", alpha=0.2)
        ax.scatter(Xk, yk, color="k", s=25, zorder=3)
        ax2.plot(xx, ei, "C3", lw=1)
        ax2.set_yticks([])
        ax.axvline(xn[0], color="C3", ls=":")
        ax.set_ylim(-8, 18)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"iteration {min(k, len(frames) - 1) + 1}: posterior, 95 % band, expected improvement (red)")
        return []

    anim = FuncAnimation(fig, update, frames=len(frames) + 4)
    anim.save(OUT / "hero.gif", writer=PillowWriter(fps=1.2))
    plt.close(fig)


def posterior():
    X = np.array([[0.1], [0.35], [0.6], [0.9]])
    y = np.sin(2 * np.pi * X[:, 0]) + 0.5 * X[:, 0]
    xx = np.linspace(0, 1, 300)[:, None]
    m = gpm.GP(kn.RBF(0.25), noise=1e-6, mean="zero", fit_noise=False).fit(X, y, optimize=False)
    p = m.predict(xx)
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ax.plot(xx, p["mean"], "C0")
    ax.fill_between(xx[:, 0], p["mean"] - 2 * p["std"], p["mean"] + 2 * p["std"], color="C0", alpha=0.2)
    ax.plot(xx, m.sample(xx, 3, R(1)).T, lw=0.7, alpha=0.8)
    ax.scatter(X, y, color="k", zorder=3)
    ax.set_title("GP posterior: mean, 95 % band, three samples")
    fig.tight_layout()
    fig.savefig(OUT / "posterior.png")
    plt.close(fig)


def acquisitions():
    X = np.array([[0.05], [0.3], [0.55], [0.8]])
    y = np.array([bm.forrester(x) for x in X])
    xx = np.linspace(0, 1, 400)[:, None]
    m = gpm.GP(kn.Matern(0.2, 1.0, 2.5), noise=1e-6, fit_noise=False).fit(X, y, optimize=False)
    p = m.predict(xx)
    best = y.min()
    ei = acq.expected_improvement(p["mean"], p["std"], best)
    pi = acq.probability_of_improvement(p["mean"], p["std"], best)
    lcb = acq.lower_confidence_bound(p["mean"], p["std"], 2.0)
    fig, ax = plt.subplots(2, 1, figsize=(5.2, 4.6), sharex=True)
    ax[0].plot(xx, p["mean"], "C0")
    ax[0].fill_between(xx[:, 0], p["mean"] - 2 * p["std"], p["mean"] + 2 * p["std"], color="C0", alpha=0.2)
    ax[0].scatter(X, y, color="k", zorder=3)
    ax[0].axhline(best, ls=":", color="k")
    ax[0].set_title("posterior and incumbent")
    ax[1].plot(xx, ei / ei.max(), label="EI")
    ax[1].plot(xx, pi, label="PI")
    ax[1].plot(xx, (lcb.max() - lcb) / np.ptp(lcb), label="-LCB")
    ax[1].legend(fontsize=8)
    ax[1].set_title("acquisition functions (scaled)")
    fig.tight_layout()
    fig.savefig(OUT / "acquisitions.png")
    plt.close(fig)


def regret():
    b = bm.CATALOG["hartmann6"]
    runs = {
        "BO (EI, ARD)": [bayesopt.optimize(b["f"], b["bounds"], n_init=10, n_iter=40, rng=R(k))["y"] for k in range(3)],
        "random": [baselines.random_search(b["f"], b["bounds"], 50, R(100 + k))["y"] for k in range(8)],
        "CMA-ES": [baselines.cma_es(b["f"], b["bounds"], 50, R(200 + k))["y"] for k in range(3)],
    }
    fig, ax = plt.subplots(figsize=(5.2, 3.5))
    for nm, ys in runs.items():
        s = diagnostics.regret_summary(ys, b["fmin"])
        ax.plot(np.arange(1, 51), s["median"], label=nm)
        ax.fill_between(np.arange(1, 51), s["q25"], s["q75"], alpha=0.15)
    ax.set_yscale("log")
    ax.set_xlabel("evaluations")
    ax.set_ylabel("simple regret")
    ax.set_title("Hartmann-6: median and IQR over seeds")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "regret.png")
    plt.close(fig)


def pareto():
    r = multiobjective.ehvi_loop(
        lambda x: multiobjective.zdt1(x), [(0, 1)] * 2, 2, n_init=6, n_iter=12, rng=R(2), n_cand=120
    )
    front = multiobjective.zdt1_front()
    fig, ax = plt.subplots(figsize=(5.2, 3.5))
    ax.plot(*front.T, "k:", label="true front")
    ax.scatter(*r["Y"][:6].T, color="0.6", label="initial")
    ax.scatter(*r["Y"][6:].T, c=range(12), cmap="viridis", label="EHVI choices")
    ax.scatter(*r["Y"][r["pareto"]].T, facecolors="none", edgecolors="C3", s=80)
    ax.set_xlabel("f1")
    ax.set_ylabel("f2")
    ax.legend(fontsize=8)
    ax.set_title("ZDT1: expected hypervolume improvement")
    fig.tight_layout()
    fig.savefig(OUT / "pareto.png")
    plt.close(fig)


def batch():
    b = bm.CATALOG["branin"]
    g = R(0)
    U = bayesopt.initial_design(8, 2, g)
    y = np.array([b["f"](bm.from_unit(u, b["bounds"])) for u in U])
    m, mu, sd = bayesopt.fit_model(U, y, rng=g)
    best_s = float((y.min() - mu) / sd)
    chosen = []
    for _ in range(4):
        res = bayesopt.maximize_acquisition(
            m, 2, g, "ei", best_s, n_random=300, n_starts=3, pending=np.array(chosen) if chosen else None
        )
        chosen.append(res["x"])
    xx, yy = np.meshgrid(np.linspace(0, 1, 120), np.linspace(0, 1, 120))
    grid = np.column_stack([xx.ravel(), yy.ravel()])
    q = m.predict(grid)
    ei = acq.expected_improvement(q["mean"], q["std"], best_s).reshape(xx.shape)
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.contourf(xx, yy, np.log10(ei + 1e-12), 20)
    ax.scatter(*U.T, color="w", s=14, edgecolor="k")
    ax.scatter(*np.array(chosen).T, color="C3", s=50, zorder=3)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("log EI with a batch of four (local penalisation)")
    fig.tight_layout()
    fig.savefig(OUT / "batch.png")
    plt.close(fig)


if __name__ == "__main__":
    hero()
    posterior()
    acquisitions()
    regret()
    pareto()
    batch()
    for f in sorted(OUT.iterdir()):
        print(f"{f.name:<18} {f.stat().st_size / 1024:7.1f} kB")
