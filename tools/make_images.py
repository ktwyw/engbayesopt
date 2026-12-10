"""README images: the flagship hero animation and 6-panel gallery, computed with engbayesopt.

Run: python tools/make_images.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from engbayesopt import acquisition as acq  # noqa: E402
from engbayesopt import baselines, bayesopt, diagnostics, multifidelity, multiobjective, plotting  # noqa: E402
from engbayesopt import benchmarks as bm  # noqa: E402
from engbayesopt import gp as gpm  # noqa: E402
from engbayesopt import kernels as kn  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "docs" / "images"
OUT.mkdir(parents=True, exist_ok=True)
plotting.use_style(dpi=120)
C = plotting.COLORS
R = np.random.default_rng


def hero():
    """Two-side flagship animation: GP posterior + EI (left) and simple-regret convergence (right)."""
    f = bm.forrester
    fmin = bm.CATALOG["forrester"]["fmin"]
    xx = np.linspace(0.0, 1.0, 400)[:, None]
    truth = np.array([f(x) for x in xx])

    # Random-search reference band over 30 seeds (14 total evaluations)
    rs_runs = [baselines.random_search(f, [(0.0, 1.0)], 14, R(500 + k))["y"] for k in range(30)]
    rs_sum = diagnostics.regret_summary(rs_runs, fmin)

    X = np.array([[0.08], [0.38], [0.62], [0.92]])
    y = np.array([f(x) for x in X])
    n_init = len(y)
    frames = []
    n_steps = 10
    for it in range(n_steps):
        m, mu, sd = bayesopt.fit_model(X, y, rng=R(it))
        p = m.predict(xx)
        mean, std = mu + sd * p["mean"], sd * p["std"]
        best_s = float((y.min() - mu) / sd)
        ei = acq.expected_improvement(p["mean"], p["std"], best_s) * sd
        xn = xx[int(np.argmax(ei))]
        reg_hist = np.maximum(bayesopt.simple_regret(y, fmin), 1e-6)
        frames.append((X.copy(), y.copy(), mean, std, ei, xn, reg_hist, float(ei.max())))
        X = np.vstack([X, xn])
        y = np.r_[y, f(xn)]
    # Final settled state after the 10th evaluation
    m, mu, sd = bayesopt.fit_model(X, y, rng=R(n_steps))
    p = m.predict(xx)
    mean, std = mu + sd * p["mean"], sd * p["std"]
    best_s = float((y.min() - mu) / sd)
    ei = acq.expected_improvement(p["mean"], p["std"], best_s) * sd
    xn = xx[int(np.argmax(ei))]
    reg_hist = np.maximum(bayesopt.simple_regret(y, fmin), 1e-6)
    frames.append((X.copy(), y.copy(), mean, std, ei, xn, reg_hist, float(ei.max())))

    fig = plt.figure(figsize=(9.8, 4.3), dpi=105)
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.48, 1.0], height_ratios=[2.1, 1.0], hspace=0.14, wspace=0.28)
    ax_gp = fig.add_subplot(gs[0, 0])
    ax_ei = fig.add_subplot(gs[1, 0], sharex=ax_gp)
    ax_reg = fig.add_subplot(gs[:, 1])

    eval_axis = np.arange(1, 15)

    def update(k):
        idx = min(k, len(frames) - 1)
        Xk, yk, mean, std, ei, xn, reg_hist, max_ei = frames[idx]
        is_final = idx == len(frames) - 1
        ax_gp.clear()
        ax_ei.clear()
        ax_reg.clear()

        # Left top: GP posterior
        ax_gp.plot(xx[:, 0], truth, "--", color="#444444", lw=1.1, label="true $f(x)$")
        ax_gp.plot(xx[:, 0], mean, color=C["cobalt"], lw=2.0, label="GP mean")
        ax_gp.fill_between(xx[:, 0], mean - 2 * std, mean + 2 * std, color=C["sky"], alpha=0.45, label="95% band")
        ax_gp.axhline(yk.min(), ls=":", color=C["plum"], lw=1.0, alpha=0.8)
        ax_gp.scatter(Xk[:n_init, 0], yk[:n_init], color="#333333", s=34, zorder=4, label="initial (4)")
        if len(Xk) > n_init:
            ax_gp.scatter(Xk[n_init:, 0], yk[n_init:], color=C["crimson"], s=40, zorder=5, label="BO queries")
        if not is_final:
            ax_gp.axvline(xn[0], color=C["crimson"], ls="--", lw=1.1, alpha=0.85)
        ax_gp.set_xlim(0.0, 1.0)
        ax_gp.set_ylim(-9.5, 18.0)
        ax_gp.set_ylabel("$f(x)$")
        plt.setp(ax_gp.get_xticklabels(), visible=False)
        stage = f"Iteration {idx + 1} / {n_steps} — next query $x = {xn[0]:.3f}$" if not is_final else f"Converged after {n_steps} iterations ($n = {len(yk)}$)"
        ax_gp.set_title(stage, fontsize=10.5, fontweight="bold")
        ax_gp.legend(loc="upper left", ncol=2, fontsize=8.0, frameon=True, facecolor="white", framealpha=0.85, edgecolor="none")

        # Left bottom: Expected Improvement
        ax_ei.plot(xx[:, 0], ei, color=C["crimson"], lw=1.7)
        ax_ei.fill_between(xx[:, 0], 0.0, ei, color=C["coral"], alpha=0.35)
        if not is_final:
            ax_ei.axvline(xn[0], color=C["crimson"], ls="--", lw=1.1, alpha=0.85)
            ax_ei.scatter([xn[0]], [max_ei], color=C["carmine"], s=48, marker="*", zorder=5)
        ax_ei.set_xlim(0.0, 1.0)
        ax_ei.set_ylim(0.0, max(max_ei * 1.25, 0.05))
        ax_ei.set_xlabel("input $x$")
        ax_ei.set_ylabel("EI$(x)$")
        ax_ei.text(
            0.98,
            0.80,
            f"max EI = {max_ei:.3g}",
            transform=ax_ei.transAxes,
            ha="right",
            va="top",
            fontsize=8.5,
            color=C["carmine"],
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": C["coral"], "alpha": 0.9},
        )

        # Right: Simple regret vs random search
        ax_reg.semilogy(eval_axis, np.maximum(rs_sum["median"], 1e-6), "--", color=C["cerulean"], lw=1.5, label="random (median, 30 seeds)")
        ax_reg.fill_between(
            eval_axis,
            np.maximum(rs_sum["q25"], 1e-6),
            np.maximum(rs_sum["q75"], 1e-6),
            color=C["sky"],
            alpha=0.28,
        )
        n_cur = len(reg_hist)
        ax_reg.semilogy(np.arange(1, n_cur + 1), reg_hist, "o-", color=C["crimson"], lw=2.0, ms=4.5, label="BO (EI)")
        ax_reg.axvline(n_init, color="#777777", ls=":", lw=1.0)
        ax_reg.text(n_init + 0.2, 6.0, "init", fontsize=8.0, color="#666666")
        ax_reg.set_xlim(1, 14.3)
        ax_reg.set_ylim(1e-6, 15.0)
        ax_reg.set_xlabel("evaluations $n$")
        ax_reg.set_ylabel("simple regret $f_{\\mathrm{best}} - f^*$")
        ax_reg.set_title("Simple regret (Forrester 1-D)", fontsize=10.5, fontweight="bold")
        ax_reg.legend(loc="lower left", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.85, edgecolor="none")
        cur_reg = float(yk.min() - fmin)
        ax_reg.text(
            0.97,
            0.96,
            f"regret = {cur_reg:.2e}",
            transform=ax_reg.transAxes,
            ha="right",
            va="top",
            fontsize=8.5,
            color=C["carmine"],
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": C["crimson"], "alpha": 0.9},
        )
        return []

    fig.subplots_adjust(left=0.075, right=0.975, top=0.91, bottom=0.12)
    anim = FuncAnimation(fig, update, frames=len(frames) + 4)
    anim.save(OUT / "hero.gif", writer=PillowWriter(fps=1.2))
    plt.close(fig)


def posterior():
    X = np.array([[0.1], [0.35], [0.6], [0.9]])
    y = np.sin(2 * np.pi * X[:, 0]) + 0.5 * X[:, 0]
    xx = np.linspace(0, 1, 300)[:, None]
    m = gpm.GP(kn.RBF(0.25), noise=1e-6, mean="zero", fit_noise=False).fit(X, y, optimize=False)
    p = m.predict(xx)
    draws = m.sample(xx, 4, R(1))
    fig, ax = plt.subplots(figsize=(5.6, 3.5))
    ax.plot(xx[:, 0], p["mean"], color=C["cobalt"], lw=2.1, label="posterior mean")
    ax.fill_between(xx[:, 0], p["mean"] - 2 * p["std"], p["mean"] + 2 * p["std"], color=C["sky"], alpha=0.45, label="95% band")
    for idx, (row, col) in enumerate(zip(draws, plotting.palette(4))):
        ax.plot(xx[:, 0], row, color=col, lw=0.95, alpha=0.82, label="posterior draws" if idx == 0 else None)
    ax.scatter(X[:, 0], y, color="#222222", s=34, zorder=4, label="observations")
    ax.set_xlabel("$x$")
    ax.set_ylabel("$f(x)$")
    ax.set_title("GP posterior: mean, 95% band, four draws")
    ax.legend(loc="lower left", ncol=2, fontsize=8)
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
    fig, ax = plt.subplots(2, 1, figsize=(5.6, 4.4), sharex=True, gridspec_kw={"height_ratios": [1.25, 1.0]})
    ax[0].plot(xx[:, 0], p["mean"], color=C["cobalt"], lw=2.0, label="posterior mean")
    ax[0].fill_between(xx[:, 0], p["mean"] - 2 * p["std"], p["mean"] + 2 * p["std"], color=C["sky"], alpha=0.45, label="95% band")
    ax[0].scatter(X[:, 0], y, color="#222222", s=32, zorder=4, label="observations")
    ax[0].axhline(best, ls=":", color=C["plum"], lw=1.1, label="incumbent $f^*$")
    ax[0].set_ylim(-6.4, 2.4)
    ax[0].set_ylabel("$f(x)$")
    ax[0].set_title("GP posterior and incumbent")
    ax[0].legend(loc="lower left", ncol=2, fontsize=7.8)
    ax[1].plot(xx[:, 0], ei / ei.max(), color=C["crimson"], lw=1.9, label="EI (scaled)")
    ax[1].plot(xx[:, 0], pi, color=C["cobalt"], lw=1.7, label="PI")
    ax[1].plot(xx[:, 0], (lcb.max() - lcb) / np.ptp(lcb), color=C["plum"], lw=1.7, ls="--", label="$-\\mathrm{LCB}$ (scaled)")
    for arr, col in ((ei, C["crimson"]), (pi, C["cobalt"]), (-lcb, C["plum"])):
        ax[1].axvline(xx[int(np.argmax(arr)), 0], color=col, ls=":", lw=1.0, alpha=0.8)
    ax[1].set_xlabel("$x$")
    ax[1].set_ylabel("score")
    ax[1].set_title("Acquisition functions (scaled)")
    ax[1].legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "acquisitions.png")
    plt.close(fig)


def regret():
    b = bm.CATALOG["hartmann6"]
    runs = {
        "BO (EI, ARD)": [bayesopt.optimize(b["f"], b["bounds"], n_init=10, n_iter=40, rng=R(k))["y"] for k in range(3)],
        "CMA-ES": [baselines.cma_es(b["f"], b["bounds"], 50, R(200 + k))["y"] for k in range(5)],
        "random": [baselines.random_search(b["f"], b["bounds"], 50, R(100 + k))["y"] for k in range(10)],
    }
    styles = {
        "BO (EI, ARD)": (C["crimson"], "-"),
        "CMA-ES": (C["cobalt"], "--"),
        "random": (C["cerulean"], ":"),
    }
    fig, ax = plt.subplots(figsize=(5.6, 3.5))
    for nm, ys in runs.items():
        s = diagnostics.regret_summary(ys, b["fmin"])
        col, ls = styles[nm]
        ax.plot(np.arange(1, 51), s["median"], color=col, ls=ls, lw=2.0, label=nm)
        ax.fill_between(np.arange(1, 51), s["q25"], s["q75"], color=col, alpha=0.16)
    ax.set_yscale("log")
    ax.set_xlabel("evaluations")
    ax.set_ylabel("simple regret")
    ax.set_title("Hartmann-6: median and IQR over seeds")
    ax.legend(loc="lower left", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(OUT / "regret.png")
    plt.close(fig)


def pareto():
    r = multiobjective.ehvi_loop(
        lambda x: multiobjective.zdt1(x), [(0, 1)] * 2, 2, n_init=6, n_iter=12, rng=R(2), n_cand=120
    )
    front = multiobjective.zdt1_front()
    fig, ax = plt.subplots(figsize=(5.6, 3.5))
    ax.plot(*front.T, "--", color="#444444", lw=1.2, label="true front")
    ax.scatter(*r["Y"][:6].T, color="#888888", s=26, label="initial (6)")
    sc = ax.scatter(*r["Y"][6:].T, c=np.arange(1, 13), cmap="josey2024", s=44, zorder=3, label="EHVI choices")
    ax.scatter(
        *r["Y"][r["pareto"]].T,
        facecolors="none",
        edgecolors=C["carmine"],
        linewidths=1.4,
        s=95,
        zorder=4,
        label="Pareto set",
    )
    cb = fig.colorbar(sc, ax=ax, pad=0.02)
    cb.set_label("iteration", fontsize=8.5)
    ax.set_xlabel("$f_1$ (minimise)")
    ax.set_ylabel("$f_2$ (minimise)")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title("ZDT1: expected hypervolume improvement")
    fig.tight_layout()
    fig.savefig(OUT / "pareto.png")
    plt.close(fig)


def batch():
    b = bm.CATALOG["branin"]
    g = R(1)
    U = bayesopt.initial_design(10, 2, g)
    y = np.array([b["f"](bm.from_unit(u, b["bounds"])) for u in U])
    m, mu, sd = bayesopt.fit_model(U, y, rng=g)
    best_s = float((y.min() - mu) / sd)
    chosen = []
    for _ in range(4):
        res = bayesopt.maximize_acquisition(
            m, 2, g, "ei", best_s, n_random=400, n_starts=4, pending=np.array(chosen) if chosen else None
        )
        chosen.append(res["x"])
    chosen_arr = np.array(chosen)
    xx, yy = np.meshgrid(np.linspace(0, 1, 120), np.linspace(0, 1, 120))
    grid = np.column_stack([xx.ravel(), yy.ravel()])
    q = m.predict(grid)
    ei = acq.expected_improvement(q["mean"], q["std"], best_s).reshape(xx.shape)
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    cf = ax.contourf(xx, yy, np.log10(ei + 1e-12), 22, cmap="josey2024")
    cb = fig.colorbar(cf, ax=ax, pad=0.02)
    cb.set_label("$\\log_{10}\\,\\mathrm{EI}$", fontsize=8.5)
    ax.scatter(*U.T, color="white", s=26, edgecolor="#222222", lw=0.9, zorder=3, label="observed (10)")
    ax.scatter(*chosen_arr.T, color=C["carmine"], edgecolor="white", lw=0.9, s=68, zorder=4, label="batch of 4")
    for idx, (cx, cy) in enumerate(chosen_arr, 1):
        ax.annotate(str(idx), (cx, cy), xytext=(5, 4), textcoords="offset points", color="white", fontsize=8.5, fontweight="bold")
    ax.set_xlabel("$u_1$ (normalised $x_1$)")
    ax.set_ylabel("$u_2$ (normalised $x_2$)")
    ax.set_title("Branin $\\log_{10}\\,\\mathrm{EI}$ with a batch of four (local penalisation)", pad=26)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=8.2, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "batch.png")
    plt.close(fig)


def multifidelity_panel():
    """6th gallery panel: two-fidelity autoregressive GP vs high-fidelity-only GP on Forrester."""
    xx = np.linspace(0.0, 1.0, 300)[:, None]
    truth = np.array([bm.forrester(x) for x in xx])
    Xl = np.linspace(0.0, 1.0, 11)[:, None]
    Xh = np.array([[0.1], [0.4], [0.7], [0.9]])
    yl = np.array([bm.forrester_low(x) for x in Xl])
    yh = np.array([bm.forrester(x) for x in Xh])

    m_mf = multifidelity.TwoFidelityGP().fit(Xl, yl, Xh, yh, R(0))
    m_sf, mu_s, sd_s = bayesopt.fit_model(Xh, yh, noise=1e-6, fit_noise=False, rng=R(1))
    ph = m_mf.predict(xx, "high")
    ps_raw = m_sf.predict(xx)
    ps = {"mean": mu_s + sd_s * ps_raw["mean"], "std": sd_s * ps_raw["std"]}

    rmse_sf = float(np.sqrt(np.mean((ps["mean"] - truth) ** 2)))
    rmse_mf = float(np.sqrt(np.mean((ph["mean"] - truth) ** 2)))

    fig, axes = plt.subplots(1, 2, figsize=(5.8, 3.8), sharey=True)
    panels = [
        (axes[0], "Single-fidelity GP (4 high)", ps, rmse_sf, False),
        (axes[1], f"Two-fidelity GP (11 low + 4 high, $\\hat\\rho={m_mf.rho:.2f}$)", ph, rmse_mf, True),
    ]
    for ax, title, pred, rmse, show_low in panels:
        ax.plot(xx[:, 0], truth, "--", color="#444444", lw=1.1, label="true $f_{\\mathrm{high}}$")
        ax.plot(xx[:, 0], pred["mean"], color=C["cobalt"], lw=1.9, label="posterior mean")
        ax.fill_between(
            xx[:, 0],
            pred["mean"] - 2 * pred["std"],
            pred["mean"] + 2 * pred["std"],
            color=C["sky"],
            alpha=0.45,
            label="95% band",
        )
        if show_low:
            ax.scatter(Xl[:, 0], yl, color=C["cerulean"], s=16, alpha=0.8, marker="^", zorder=3, label="low-fidelity (11)")
        ax.scatter(Xh[:, 0], yh, color=C["crimson"], s=36, zorder=4, label="high-fidelity (4)")
        ax.set_xlabel("$x$")
        ax.set_ylim(-12.0, 18.0)
        ax.set_title(title, fontsize=8.6)
        ax.text(
            0.04,
            0.94,
            f"RMSE = {rmse:.2f}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8.2,
            color=C["carmine"] if show_low else C["indigo"],
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": C["cobalt"], "alpha": 0.9},
        )
    axes[0].set_ylabel("$f(x)$")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=7.6, frameon=False, bbox_to_anchor=(0.5, 0.01))
    fig.tight_layout(rect=(0.0, 0.13, 1.0, 1.0))
    fig.savefig(OUT / "multifidelity.png")
    plt.close(fig)


if __name__ == "__main__":
    hero()
    posterior()
    acquisitions()
    regret()
    pareto()
    batch()
    multifidelity_panel()
    for f in sorted(OUT.iterdir()):
        print(f"{f.name:<18} {f.stat().st_size / 1024:7.1f} kB")
