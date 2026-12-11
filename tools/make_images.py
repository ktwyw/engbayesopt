"""Generate publication-quality README and book landing visuals in docs/images/ using engbayesopt.plotting.

Run:
    python tools/make_images.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from engbayesopt import acquisition as acq
from engbayesopt import (
    baselines,
    bayesopt,
    constraints,
    datasets,
    diagnostics,
    models,
    multifidelity,
    multiobjective,
)
from engbayesopt import benchmarks as bm
from engbayesopt import gp as gpm
from engbayesopt import kernels as kn
from engbayesopt.plotting import COLORS, JOSEY_CMAP, figure, palette, panel_label, use_style

OUT = ROOT / "docs" / "images"
OUT.mkdir(parents=True, exist_ok=True)
use_style()
R = np.random.default_rng


def make_hero() -> None:
    f = bm.forrester
    xx = np.linspace(0.0, 1.0, 320)[:, None]
    x1 = xx[:, 0]
    truth = np.array([f(x) for x in xx])
    X = np.array([[0.04], [0.34], [0.64], [0.96]])
    y = np.array([f(x) for x in X])
    frames = []
    for it in range(8):
        m, mu, sd = bayesopt.fit_model(X, y, rng=R(it))
        p = m.predict(xx)
        mean, std = mu + sd * p["mean"], sd * p["std"]
        ei = acq.expected_improvement(p["mean"], p["std"], float((y.min() - mu) / sd)) * sd
        xn = xx[int(np.argmax(ei))]
        frames.append((X.copy(), y.copy(), mean, std, ei, xn, float(y.min())))
        X = np.vstack([X, xn])
        y = np.r_[y, f(xn)]

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(6.4, 4.3), dpi=110, sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]}
    )

    def update(frame_idx: int):
        ax1.clear()
        ax2.clear()
        k = min(frame_idx, len(frames) - 1)
        Xk, yk, mean, std, ei, xn, best_y = frames[k]

        ax1.plot(x1, truth, "--", color="#444444", lw=1.2, label="True $f(x)$")
        ax1.plot(x1, mean, color=COLORS["cobalt"], lw=1.8, label="GP posterior $\\mu(x)$")
        ax1.fill_between(x1, mean - 1.96 * std, mean + 1.96 * std, color=COLORS["ice"], alpha=0.9, label="95% credible band")
        ax1.scatter(Xk[:4, 0], yk[:4], color="#555555", s=30, zorder=4, label="Initial 4 runs")
        if len(Xk) > 4:
            ax1.scatter(Xk[4:, 0], yk[4:], color=COLORS["crimson"], s=36, zorder=5, label="Sequential BO runs")
        ax1.axvline(xn[0], color=COLORS["crimson"], ls=":", lw=1.2)
        ax1.set_ylim(-8.5, 22.0)
        ax1.set_xlim(-0.01, 1.01)
        ax1.set_ylabel("Objective $f(x)$")
        ax1.legend(loc="upper left", bbox_to_anchor=(0.09, 0.99), ncol=2, fontsize=7.8)
        ax1.set_title(f"Sequential Step {k + 1}/8 — Incumbent $f_{{\\min}} = {best_y:.3f}$ ($f^{{\\ast}} = -6.021$)", fontsize=9.5)
        panel_label(ax1, "(a)")

        ei_max = max(float(ei.max()), 1e-9)
        ax2.fill_between(x1, 0.0, ei / ei_max, color=COLORS["peach"], alpha=0.9)
        ax2.plot(x1, ei / ei_max, color=COLORS["crimson"], lw=1.6, label="Normalized $\\mathrm{EI}(x)$")
        ax2.axvline(xn[0], color=COLORS["crimson"], ls=":", lw=1.2)
        ax2.scatter([xn[0]], [1.0], color=COLORS["crimson"], marker="v", s=45, zorder=5, label=f"Next $x_{{n+1}} = {xn[0]:.3f}$")
        ax2.set_ylim(0.0, 1.32)
        ax2.set_xlabel("Design coordinate $x$")
        ax2.set_ylabel("$\\mathrm{EI} / \\mathrm{EI}_{\\max}$")
        ax2.legend(loc="upper left", bbox_to_anchor=(0.09, 0.99), ncol=2, fontsize=7.8)
        panel_label(ax2, "(b)")
        return []

    anim = FuncAnimation(fig, update, frames=len(frames) + 3)
    anim.save(OUT / "hero.gif", writer=PillowWriter(fps=1.1))
    plt.close(fig)


def make_checks_overview() -> None:
    fig, (ax1, ax2) = figure(1, 2, width=6.8, height=2.9)

    # Panel (a): Analytic vs Central-Difference gradient residual & sklearn posterior residual log10 bars
    g = R(1)
    X = g.uniform(0.0, 1.0, (12, 2))
    y = np.sin(3.0 * X[:, 0]) + X[:, 1] ** 2 + 0.05 * g.normal(size=12)
    k_ard = kn.Matern([0.35, 0.55], 1.2, 2.5)
    err_k = kn.check_gradients(k_ard, X)

    m = gpm.GP(kn.RBF([0.4, 0.6], 1.3), noise=0.01, mean="zero").fit(X, y, optimize=False)
    p0 = np.r_[m.kernel.params, [m.log_noise]]
    _, gr = m.lml_and_grad(p0)
    from engbayesopt import optim

    err_lml = float(np.max(np.abs(gr - optim.finite_difference_grad(lambda q: m.lml_and_grad(q)[0], p0))))
    loo_closed = m.loo()["mean"]
    loo_refit = np.array(
        [
            gpm.GP(m.kernel.copy(), noise=m.noise, mean="zero", fit_noise=False)
            .fit(np.delete(X, i, 0), np.delete(y, i), optimize=False)
            .predict(X[i : i + 1])["mean"][0]
            for i in range(len(X))
        ]
    )
    err_loo = float(np.max(np.abs(loo_closed - loo_refit)))
    Xl = np.linspace(0.0, 1.0, 9)[:, None]
    Xh = np.array([[0.08], [0.37], [0.64], [0.91]])
    mf = multifidelity.TwoFidelityGP(noise=1e-12, fit_noise=False).fit(
        Xl, [bm.forrester_low(x) for x in Xl], Xh, [bm.forrester(x) for x in Xh], R(2)
    )
    err_mf = float(np.max(np.abs(mf.predict(Xh, "high")["mean"] - np.array([bm.forrester(x) for x in Xh]))))

    labels = ["Kernel $\\nabla_{\\theta} K$", "LML $\\nabla_{\\theta} \\log p$", "Closed-form LOO", "Co-kriging $X_H$"]
    vals = [max(err_k, 1e-16), max(err_lml, 1e-16), max(err_loo, 1e-16), max(err_mf, 1e-16)]
    cols = palette(4)
    ypos = np.arange(len(labels))
    ax1.barh(ypos, np.log10(vals), color=cols, height=0.52)
    ax1.axvline(-6.0, color="#555555", ls="--", lw=1.0, zorder=1, label="Tolerance $10^{-6}$")
    ax1.set_yticks(ypos, labels)
    ax1.set_ylim(-0.6, 4.25)
    ax1.set_xlim(-16.0, 0.0)
    ax1.set_xlabel("$\\log_{10}(\\mathrm{max\\ absolute\\ residual})$")
    ax1.legend(loc="upper right", fontsize=8, frameon=True, facecolor="white", framealpha=0.94, edgecolor="none")
    panel_label(ax1, "(a)", x=0.03, y=0.96)

    # Panel (b): GP predictive interval calibration curve across nominal levels
    g2 = R(26)
    Xc = g2.random((90, 2))
    yc = np.sin(5.0 * Xc[:, 0]) + Xc[:, 1] + 0.1 * g2.normal(size=90)
    mcal = gpm.GP(kn.Matern([0.3, 0.3], 1.0, 2.5), noise=0.01).fit(Xc, yc, rng=g2)
    Xtt = g2.random((500, 2))
    ytt = np.sin(5.0 * Xtt[:, 0]) + Xtt[:, 1] + 0.1 * g2.normal(size=500)
    pc = mcal.predict(Xtt, include_noise=True)
    levels = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
    cal = diagnostics.calibration(pc["mean"], pc["std"], ytt, levels=levels)
    emp = [cal["coverage"][lv] for lv in levels]
    ax2.plot([0, 1], [0, 1], "--", color="#666666", lw=1.1, label="Ideal 1:1 calibration")
    ax2.plot(levels, emp, "o-", color=COLORS["crimson"], lw=1.7, label=f"GP coverage ($s_z = {cal['z_sd']:.2f}$)")
    ax2.set_xlim(0.0, 1.02)
    ax2.set_ylim(0.0, 1.02)
    ax2.set_xlabel("Nominal central interval probability")
    ax2.set_ylabel("Empirical test coverage (500 pts)")
    ax2.legend(loc="lower right", fontsize=8)
    panel_label(ax2, "(b)")

    fig.savefig(OUT / "checks_overview.png", dpi=200)
    plt.close(fig)


def make_posterior() -> None:
    X = np.array([[0.08], [0.34], [0.62], [0.91]])
    y = np.sin(2.0 * np.pi * X[:, 0]) + 0.4 * X[:, 0]
    xx = np.linspace(0.0, 1.0, 300)[:, None]
    x1 = xx[:, 0]
    truth = np.sin(2.0 * np.pi * x1) + 0.4 * x1
    m = gpm.GP(kn.Matern(0.24, 1.0, 2.5), noise=1e-8, mean="zero", fit_noise=False).fit(X, y, optimize=False)
    p = m.predict(xx)
    draws = m.sample(xx, 3, R(4))

    fig, (ax1, ax2) = figure(1, 2, width=6.8, height=2.8)
    prior_draws = gpm.GP(kn.Matern(0.24, 1.0, 2.5)).sample(xx, 3, R(2))
    cols = palette(3)
    ax1.fill_between(x1, -1.96, 1.96, color=COLORS["ice"], alpha=0.85, label="Prior 95% band")
    for k in range(3):
        ax1.plot(x1, prior_draws[k], color=cols[k], lw=1.3, label="Prior draws (3)" if k == 0 else None)
    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(-2.6, 2.6)
    ax1.set_xlabel("Input $x$")
    ax1.set_ylabel("Function value $f(x)$")
    ax1.legend(loc="lower left", fontsize=8)
    panel_label(ax1, "(a)")

    ax2.fill_between(x1, p["mean"] - 1.96 * p["std"], p["mean"] + 1.96 * p["std"], color=COLORS["ice"], alpha=0.9, label="Posterior 95% band")
    ax2.plot(x1, truth, "--", color="#555555", lw=1.1, label="True $f(x)$")
    ax2.plot(x1, p["mean"], color=COLORS["cobalt"], lw=1.8, label="Posterior $\\mu(x)$")
    for k in range(3):
        ax2.plot(x1, draws[k], color=COLORS["coral"], lw=0.95, alpha=0.85, label="Posterior draws (3)" if k == 0 else None)
    ax2.scatter(X[:, 0], y, color=COLORS["carmine"], s=32, zorder=5, label="Observations")
    ax2.set_xlim(0.0, 1.0)
    ax2.set_ylim(-2.8, 2.6)
    ax2.set_xlabel("Input $x$")
    ax2.set_ylabel("Posterior $f(x) \\mid \\mathcal{D}_4$")
    ax2.legend(loc="lower left", fontsize=7.4, ncol=2)
    panel_label(ax2, "(b)")

    fig.savefig(OUT / "posterior.png", dpi=200)
    plt.close(fig)


def make_acquisitions() -> None:
    X = np.array([[0.06], [0.30], [0.54], [0.88]])
    y = np.array([bm.forrester(x) for x in X])
    xx = np.linspace(0.0, 1.0, 400)[:, None]
    x1 = xx[:, 0]
    m = gpm.GP(kn.Matern(0.20, 16.0, 2.5), noise=1e-6, fit_noise=False).fit(X, y, optimize=False)
    p = m.predict(xx)
    best = float(y.min())
    ei = acq.expected_improvement(p["mean"], p["std"], best)
    pi = acq.probability_of_improvement(p["mean"], p["std"], best)
    kappa = acq.ucb_kappa(5, 1, 0.1)
    lcb = acq.lower_confidence_bound(p["mean"], p["std"], kappa)
    neg_lcb_norm = (lcb.max() - lcb) / max(float(np.ptp(lcb)), 1e-12)

    fig, (ax1, ax2) = figure(1, 2, width=6.8, height=2.8)
    ax1.plot(x1, [bm.forrester(x) for x in xx], "--", color="#555555", lw=1.1, label="True Forrester")
    ax1.fill_between(x1, p["mean"] - 1.96 * p["std"], p["mean"] + 1.96 * p["std"], color=COLORS["ice"], alpha=0.9, label="95% band")
    ax1.plot(x1, p["mean"], color=COLORS["cobalt"], lw=1.7, label="Posterior $\\mu(x)$")
    ax1.axhline(best, ls=":", color=COLORS["carmine"], lw=1.1, label=f"Incumbent $f_{{\\min}} = {best:.2f}$")
    ax1.scatter(X[:, 0], y, color=COLORS["carmine"], s=32, zorder=5)
    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(-7.5, 23.0)
    ax1.set_xlabel("Input $x$")
    ax1.set_ylabel("Objective $f(x)$")
    ax1.legend(loc="upper left", bbox_to_anchor=(0.13, 0.99), fontsize=7.6)
    panel_label(ax1, "(a)")

    cols = palette(3)
    ax2.plot(x1, ei / max(float(ei.max()), 1e-12), color=cols[2], lw=1.7, label="Expected Improvement")
    ax2.plot(x1, pi / max(float(pi.max()), 1e-12), color=cols[1], lw=1.5, ls="--", label="Prob. of Improvement")
    ax2.plot(x1, neg_lcb_norm, color=cols[0], lw=1.5, ls="-.", label=f"$-\\mathrm{{LCB}}$ ($\\kappa_5 = {kappa:.2f}$)")
    ax2.set_xlim(0.0, 1.0)
    ax2.set_ylim(-0.04, 1.38)
    ax2.set_xlabel("Input $x$")
    ax2.set_ylabel("Normalized acquisition score")
    ax2.legend(loc="upper left", bbox_to_anchor=(0.13, 0.99), fontsize=7.6)
    panel_label(ax2, "(b)")

    fig.savefig(OUT / "acquisitions.png", dpi=200)
    plt.close(fig)


def make_regret() -> None:
    b = bm.CATALOG["hartmann6"]
    runs = {
        "GP-BO (EI + ARD)": [
            bayesopt.optimize(b["f"], b["bounds"], n_init=10, n_iter=40, rng=R(k), refit_every=2)["y"] for k in range(5)
        ],
        "CMA-ES-lite": [baselines.cma_es(b["f"], b["bounds"], 50, R(200 + k))["y"] for k in range(6)],
        "Random search": [baselines.random_search(b["f"], b["bounds"], 50, R(100 + k))["y"] for k in range(12)],
    }
    fig, (ax1, ax2) = figure(1, 2, width=6.8, height=2.85)
    cols = [COLORS["crimson"], COLORS["cobalt"], COLORS["cerulean"]]
    evals = np.arange(1, 51)
    for (nm, ys), col in zip(runs.items(), cols):
        s = diagnostics.regret_summary(ys, b["fmin"])
        ax1.plot(evals, np.maximum(s["median"], 1e-4), color=col, lw=1.7, label=nm)
        ax1.fill_between(evals, np.maximum(s["q25"], 1e-4), np.maximum(s["q75"], 1e-4), color=col, alpha=0.16)
    ax1.set_yscale("log")
    ax1.set_xlim(1, 50)
    ax1.set_ylim(4e-3, 12.0)
    ax1.set_xlabel("Function evaluations $t$")
    ax1.set_ylabel("Simple regret $r_t = f_{\\min,t} - f^{\\ast}$")
    ax1.legend(loc="lower left", fontsize=7.8)
    panel_label(ax1, "(a)")

    # Panel (b): ARD inverse lengthscales learned on 6-D Hartmann-6
    r_demo = bayesopt.optimize(b["f"], b["bounds"], n_init=10, n_iter=40, rng=R(0), refit_every=2)
    hp = r_demo["model"].hyperparameters()
    inv_ls = [1.0 / hp[f"lengthscale_{j}"] for j in range(6)]
    ax2.bar([f"$x_{j + 1}$" for j in range(6)], inv_ls, color=COLORS["cobalt"], width=0.58)
    ax2.set_ylim(0.0, max(inv_ls) * 1.18)
    ax2.set_xlabel("Hartmann-6 coordinate")
    ax2.set_ylabel("Learned ARD relevance $1 / \\ell_j$")
    panel_label(ax2, "(b)")

    fig.savefig(OUT / "regret.png", dpi=200)
    plt.close(fig)


def make_batch() -> None:
    b = bm.CATALOG["branin"]
    g = R(4)
    U = bayesopt.initial_design(12, 2, g)
    y = np.array([b["f"](bm.from_unit(u, b["bounds"])) for u in U])
    m, mu, sd = bayesopt.fit_model(U, y, rng=g)
    best_s = float((y.min() - mu) / sd)
    chosen = []
    for _ in range(4):
        res = bayesopt.maximize_acquisition(
            m, 2, g, "ei", best_s, n_random=600, n_starts=5, pending=np.array(chosen) if chosen else None
        )
        chosen.append(res["x"])
    chosen_u = np.array(chosen)
    chosen_x = bm.from_unit(chosen_u, b["bounds"])
    obs_x = bm.from_unit(U, b["bounds"])

    u1, u2 = np.meshgrid(np.linspace(0.0, 1.0, 90), np.linspace(0.0, 1.0, 90))
    grid_u = np.column_stack([u1.ravel(), u2.ravel()])
    x1 = b["bounds"][0][0] + u1 * (b["bounds"][0][1] - b["bounds"][0][0])
    x2 = b["bounds"][1][0] + u2 * (b["bounds"][1][1] - b["bounds"][1][0])

    q = m.predict(grid_u)
    ei_raw = acq.expected_improvement(q["mean"], q["std"], best_s)
    L_est = acq.estimate_lipschitz(m, [(0.0, 1.0)] * 2, R(9), n=400)
    pens = np.array([acq.local_penalizer(chosen_u, pt, L_est, m) for pt in grid_u])
    ei_pen = ei_raw * pens

    z1 = np.log10(ei_raw.reshape(u1.shape) + 1e-8)
    z2 = np.log10(ei_pen.reshape(u1.shape) + 1e-8)
    vmin, vmax = -8.0, 0.0
    levels = np.linspace(vmin, vmax, 17)
    pill = {"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "none", "alpha": 0.86}

    fig, (ax1, ax2) = figure(1, 2, width=6.9, height=2.95)
    ax1.contourf(x1, x2, np.clip(z1, vmin, vmax), levels=levels, cmap=JOSEY_CMAP)
    ax1.scatter(obs_x[:, 0], obs_x[:, 1], color="white", edgecolor="#222222", s=24, zorder=4, clip_on=False, label="12 observations")
    ax1.scatter(
        chosen_x[:1, 0], chosen_x[:1, 1], color=COLORS["carmine"], marker="^", edgecolor="white", s=62, zorder=5, clip_on=False, label="1st batch choice"
    )
    ax1.set_xlabel("Branin $x_1$")
    ax1.set_ylabel("Branin $x_2$")
    ax1.legend(loc="upper right", fontsize=7.4, frameon=True, facecolor="white", framealpha=0.86, edgecolor="none")
    panel_label(ax1, "(a)", bbox=pill)

    cf2 = ax2.contourf(x1, x2, np.clip(z2, vmin, vmax), levels=levels, cmap=JOSEY_CMAP)
    ax2.scatter(obs_x[:, 0], obs_x[:, 1], color="white", edgecolor="#222222", s=24, zorder=4, clip_on=False)
    ax2.scatter(
        chosen_x[:, 0], chosen_x[:, 1], color=COLORS["carmine"], marker="^", edgecolor="white", s=62, zorder=5, clip_on=False, label="Batch $q = 4$"
    )
    for idx, (cx, cy) in enumerate(chosen_x, start=1):
        dx = 5 if cx < 9.0 else -9
        dy = 4 if cy < 13.5 else -10
        ax2.annotate(str(idx), (cx, cy), xytext=(dx, dy), textcoords="offset points", fontsize=8, fontweight="bold", color="white")
    ax2.set_xlabel("Branin $x_1$")
    ax2.set_ylabel("Branin $x_2$")
    ax2.legend(loc="upper right", fontsize=7.4, frameon=True, facecolor="white", framealpha=0.86, edgecolor="none")
    panel_label(ax2, "(b)", bbox=pill)
    cbar = fig.colorbar(cf2, ax=[ax1, ax2], label="$\\log_{10}\\,\\mathrm{EI}(x_1, x_2)$", shrink=0.92, ticks=[-8, -6, -4, -2, 0])
    cbar.ax.tick_params(labelsize=8.5)

    fig.savefig(OUT / "batch.png", dpi=200)
    plt.close(fig)


def make_pareto() -> None:
    df = pd.read_csv(datasets.path("catalyst_pareto.csv"), comment="#")
    X0 = df[["loading", "temperature", "residence"]].to_numpy(float)
    Y0 = np.column_stack([-df["conversion"].to_numpy(float), df["cost"].to_numpy(float)])
    res = multiobjective.ehvi_loop(
        lambda x: models.catalyst(x, rng=None),
        models.CATALYST_BOUNDS,
        2,
        X0=X0,
        Y0=Y0,
        n_iter=15,
        rng=R(5),
        n_cand=180,
    )
    fig, (ax1, ax2) = figure(1, 2, width=6.8, height=2.85)
    Y_all = res["Y"]
    p_init = multiobjective.pareto_mask(Y0)
    p_final = res["pareto"]

    ax1.scatter(-Y0[:, 0], Y0[:, 1], color="#888888", s=24, alpha=0.8, label="Logged 25 runs")
    ax1.scatter(-Y_all[25:, 0], Y_all[25:, 1], color=COLORS["cobalt"], s=32, zorder=4, label="15 EHVI runs")
    front = Y_all[p_final]
    order = np.argsort(-front[:, 0])
    ax1.plot(-front[order, 0], front[order, 1], "o-", color=COLORS["crimson"], lw=1.6, ms=4.5, zorder=5, label=f"Pareto front ({p_final.sum()} pts)")
    ax1.set_ylim(0.16, 1.08)
    ax1.set_xlabel("Catalyst conversion")
    ax1.set_ylabel("Normalized catalyst cost")
    ax1.legend(loc="upper left", bbox_to_anchor=(0.13, 0.99), fontsize=7.6)
    panel_label(ax1, "(a)")

    ref = np.array([0.0, 1.25])
    hv_init = multiobjective.hypervolume_2d(Y0, ref)
    hv_curve = [hv_init] + [multiobjective.hypervolume_2d(Y_all[: 25 + k], ref) for k in range(1, 16)]
    ax2.plot(np.arange(25, 41), hv_curve, "o-", color=COLORS["crimson"], lw=1.7, ms=4, label=f"Init front ({p_init.sum()} pts) $\\to$ 40 runs")
    ax2.set_xlabel("Cumulative catalyst evaluations")
    ax2.set_ylabel("Dominated hypervolume $\\mathrm{HV}(\\mathcal{P}_t; \\mathbf{r})$")
    ax2.legend(loc="lower right", fontsize=7.8)
    panel_label(ax2, "(b)")

    fig.savefig(OUT / "pareto.png", dpi=200)
    plt.close(fig)


def make_multifidelity() -> None:
    Xl = np.linspace(0.0, 1.0, 11)[:, None]
    Xh = np.array([[0.08], [0.37], [0.55], [0.71], [0.95]])  # strictly non-nested (disjoint from Xl)
    yl = np.array([bm.forrester_low(x) for x in Xl])
    yh = np.array([bm.forrester(x) for x in Xh])

    mf = multifidelity.TwoFidelityGP(noise=1e-8, fit_noise=False).fit(Xl, yl, Xh, yh, rng=R(3))
    single = gpm.GP(kn.Matern(0.25, 1.0, 2.5), noise=1e-8, fit_noise=False).fit(
        Xh, yh, rng=R(3), bounds=[(-2.2, 1.5), (-1.0, 6.0)]
    )
    xx = np.linspace(0.0, 1.0, 300)[:, None]
    x1 = xx[:, 0]
    pmf = mf.predict(xx, "high")
    psg = single.predict(xx)
    truth = np.array([bm.forrester(x) for x in xx])

    fig, (ax1, ax2) = figure(1, 2, width=6.8, height=2.85)
    ax1.plot(x1, truth, "--", color="#555555", lw=1.1, label="True $f_H(x)$")
    ax1.fill_between(x1, psg["mean"] - 1.96 * psg["std"], psg["mean"] + 1.96 * psg["std"], color=COLORS["ice"], alpha=0.85)
    ax1.plot(x1, psg["mean"], color=COLORS["cobalt"], lw=1.6, label="High-only GP (5 pts)")
    ax1.scatter(Xh[:, 0], yh, color=COLORS["carmine"], s=32, zorder=5, clip_on=False)
    ax1.set_xlim(-0.02, 1.02)
    ax1.set_ylim(-10.0, 24.0)
    ax1.set_xlabel("Input $x$")
    ax1.set_ylabel("High-fidelity response $f_H(x)$")
    ax1.legend(loc="upper left", bbox_to_anchor=(0.13, 0.99), fontsize=7.6)
    panel_label(ax1, "(a)")

    ax2.plot(x1, truth, "--", color="#555555", lw=1.1, label="True $f_H(x)$")
    ax2.fill_between(x1, pmf["mean"] - 1.96 * pmf["std"], pmf["mean"] + 1.96 * pmf["std"], color=COLORS["peach"], alpha=0.9)
    ax2.plot(x1, pmf["mean"], color=COLORS["crimson"], lw=1.7, label=f"Co-kriging ($\\hat{{\\rho}} = {mf.rho:.2f}$)")
    ax2.scatter(Xl[:, 0], yl, marker="s", color=COLORS["cerulean"], s=20, alpha=0.85, clip_on=False, label="11 low-fidelity $y_L$")
    ax2.scatter(Xh[:, 0], yh, color=COLORS["carmine"], s=32, zorder=5, clip_on=False, label="5 non-nested $y_H$")
    ax2.set_xlim(-0.02, 1.02)
    ax2.set_ylim(-16.0, 26.0)
    ax2.set_xlabel("Input $x$")
    ax2.set_ylabel("Co-kriging posterior")
    ax2.legend(loc="upper left", bbox_to_anchor=(0.13, 0.99), fontsize=7.2)
    panel_label(ax2, "(b)")

    fig.savefig(OUT / "multifidelity.png", dpi=200)
    plt.close(fig)


def make_constraints_and_reactor() -> None:
    # 1) constraints.png
    df_m = pd.read_csv(datasets.path("materials_initial.csv"), comment="#")
    X0 = df_m[["x1", "x2", "x3", "x4"]].to_numpy(float)
    y0 = -df_m["yield"].to_numpy(float)
    C0 = np.array([[models.materials_feasible(x)] for x in X0], float)
    rc = constraints.optimize_constrained(
        lambda x: -models.materials_yield(x, rng=R(int(abs(sum(x)) * 1e4) % 10000)),
        [models.materials_feasible],
        models.MATERIALS_BOUNDS,
        X0=X0,
        y0=y0,
        C0=C0,
        n_iter=20,
        rng=R(8),
    )

    fig, (ax1, ax2) = figure(1, 2, width=6.8, height=2.85)
    t_grid = np.linspace(0.0, 1.0, 120)
    x2_g, x3_g = np.meshgrid(t_grid, t_grid)
    c_surf = x2_g + 0.8 * x3_g - 1.15
    pill = {"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "none", "alpha": 0.86}
    cf = ax1.contourf(x2_g, x3_g, c_surf, levels=np.linspace(-1.15, 0.65, 19), cmap=JOSEY_CMAP)
    ax1.contour(x2_g, x3_g, c_surf, levels=[0.0], colors=["#111111"], linewidths=1.5)
    feas = rc["feasible"]
    ax1.scatter(rc["X"][~feas, 1], rc["X"][~feas, 2], marker="x", color="#333333", s=30, clip_on=False, label="Infeasible runs")
    ax1.scatter(rc["X"][feas, 1], rc["X"][feas, 2], color="white", edgecolor="#111111", s=28, clip_on=False, label="Feasible runs")
    ax1.scatter([rc["recommend_x"][1]], [rc["recommend_x"][2]], color=COLORS["crimson"], marker="*", edgecolor="white", lw=0.5, s=105, zorder=6, clip_on=False, label="Denoised recommendation")
    ax1.set_xlabel("Normalized temperature $x_2$")
    ax1.set_ylabel("Normalized synthesis time $x_3$")
    ax1.legend(loc="upper right", fontsize=7.1, frameon=True, facecolor="white", framealpha=0.88, edgecolor="none")
    fig.colorbar(cf, ax=ax1, label="$c(\\mathbf{x}) = x_2 + 0.8 x_3 - 1.15$", shrink=0.9)
    panel_label(ax1, "(a)", x=0.04, y=0.94, bbox=pill)

    best_feas = []
    cur = 0.0
    for yi, fi in zip(-rc["y"], rc["feasible"]):
        if fi and yi > cur:
            cur = float(yi)
        best_feas.append(cur)
    ax2.plot(np.arange(1, len(best_feas) + 1), best_feas, "o-", color=COLORS["cobalt"], ms=3.5, lw=1.6, label="Best observed feasible yield")
    ax2.axvline(15.5, ls="--", color="#666666", lw=1.0, label="Warm-start boundary (15 runs)")
    ax2.axhline(models.materials_yield(rc["recommend_x"]), ls=":", color=COLORS["crimson"], lw=1.4, label="True yield at recommendation")
    ax2.set_xlabel("Synthesis evaluation")
    ax2.set_ylabel("Phase-pure materials yield")
    ax2.legend(loc="lower right", fontsize=7.5)
    panel_label(ax2, "(b)")
    fig.savefig(OUT / "constraints.png", dpi=200)
    plt.close(fig)

    # 2) reactor_capstone.png
    df_r = pd.read_csv(datasets.path("reactor_initial.csv"), comment="#")
    Xr0 = df_r[["temperature", "time", "catalyst", "stirring"]].to_numpy(float)
    yr0 = -df_r["yield"].to_numpy(float)
    opt_true = models.reactor_optimum()["y"]
    bo_true_curves = []
    rnd_true_curves = []
    for s in range(6):
        rng_run = R(500 + s)
        res_r = bayesopt.optimize(
            lambda x, rg=rng_run: -models.reactor(x, rng=rg),
            models.REACTOR_BOUNDS,
            X0=Xr0,
            y0=yr0,
            n_iter=28,
            rng=R(50 + s),
            noisy=True,
            refit_every=2,
        )
        true_vals = [models.reactor(x) for x in res_r["X"]]
        bo_true_curves.append(np.maximum.accumulate(true_vals))

        U_rnd = R(800 + s).random((28, 4))
        X_rnd = np.vstack([Xr0, bm.from_unit(U_rnd, models.REACTOR_BOUNDS)])
        rnd_true_curves.append(np.maximum.accumulate([models.reactor(x) for x in X_rnd]))

    bo_arr = np.array(bo_true_curves)
    rnd_arr = np.array(rnd_true_curves)
    steps = np.arange(1, 41)

    fig, (ax1, ax2) = figure(1, 2, width=6.8, height=2.85)
    ax1.axhline(opt_true, ls="--", color="#333333", lw=1.2, label=f"Noise-free optimum ({opt_true:.2f}%)")
    ax1.axvline(12.5, ls=":", color="#777777", lw=1.0)
    ax1.plot(steps, np.median(bo_arr, axis=0), color=COLORS["crimson"], lw=1.8, label="Noisy GP-BO (12 + 28 runs)")
    ax1.fill_between(steps, np.quantile(bo_arr, 0.25, axis=0), np.quantile(bo_arr, 0.75, axis=0), color=COLORS["crimson"], alpha=0.18)
    ax1.plot(steps, np.median(rnd_arr, axis=0), color=COLORS["cobalt"], lw=1.6, ls="-.", label="Warm-started random (40 runs)")
    ax1.fill_between(steps, np.quantile(rnd_arr, 0.25, axis=0), np.quantile(rnd_arr, 0.75, axis=0), color=COLORS["cobalt"], alpha=0.15)
    ax1.set_xlim(1, 40)
    ax1.set_ylim(69.5, 84.2)
    ax1.set_xlabel("Batch reactor run")
    ax1.set_ylabel("Best noise-free yield (%)")
    ax1.legend(loc="lower right", fontsize=7.5)
    panel_label(ax1, "(a)")

    # 2-D temperature-time slice of noise-free reactor surface at optimal catalyst=2.5, stirring=400
    T_g, t_g = np.meshgrid(np.linspace(140.0, 200.0, 90), np.linspace(30.0, 90.0, 90))
    Z = np.vectorize(lambda T_, t_: models.reactor([T_, t_, 2.5, 400.0]))(T_g, t_g)
    cf2 = ax2.contourf(T_g, t_g, Z, levels=16, cmap=JOSEY_CMAP)
    ax2.scatter(Xr0[:, 0], Xr0[:, 1], color="white", edgecolor="#222222", s=22, clip_on=False, label="Initial 12 LHS")
    x_star = models.reactor_optimum()["x"]
    ax2.scatter([x_star[0]], [x_star[1]], color=COLORS["crimson"], marker="*", edgecolor="white", s=115, zorder=6, clip_on=False, label="True optimum")
    ax2.set_xlim(140.0, 200.0)
    ax2.set_ylim(30.0, 90.0)
    ax2.set_xlabel("Temperature ($^\\circ$C)")
    ax2.set_ylabel("Reaction time (min)")
    ax2.legend(loc="lower left", fontsize=7.3, frameon=True, facecolor="white", framealpha=0.88, edgecolor="none")
    fig.colorbar(cf2, ax=ax2, label="Yield (%) at $c=2.5,\\,s=400$", shrink=0.9)
    panel_label(ax2, "(b)", bbox=pill)
    fig.savefig(OUT / "reactor_capstone.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    tasks = {
        "hero": make_hero,
        "checks_overview": make_checks_overview,
        "posterior": make_posterior,
        "acquisitions": make_acquisitions,
        "regret": make_regret,
        "batch": make_batch,
        "pareto": make_pareto,
        "multifidelity": make_multifidelity,
        "constraints_and_reactor": make_constraints_and_reactor,
    }
    selected = sys.argv[1:] if len(sys.argv) > 1 else list(tasks)
    for name in selected:
        tasks[name]()
    for path in sorted(OUT.iterdir()):
        print(f"{path.name:<24} {path.stat().st_size / 1024:7.1f} kB")
