# %% [markdown]
# # Solutions · 15 — When Bayesian Optimisation Fails
#
# Worked quantitative solutions to the three exercises in [Chapter 15](../notebooks/15_when_bayesian_optimisation_fails.ipynb). Every exercise includes self-verifying numerical assertions and feeds into the summary mitigation figure `sol15_mitigations`.

# %%
from engbayesopt import (
    acquisition as acq,
    baselines,
    bayesopt as bo,
    benchmarks as bm,
    gp,
    kernels as kn,
    optim,
)

b_br = bm.CATALOG["branin"]
fmin_br = b_br["fmin"]

# %% [markdown]
# ## Exercise 1
#
# We evaluate $g(x_1, x_2) = f_{\text{Branin}}(-5 + 15 x_1, 15 x_2 / 1000)$ on $[0, 1] \times [0, 1000]$ across five seeds (`0..4`) with 5 initial points and 25 sequential acquisitions (total budget $B = 30$ evaluations). Raw isotropic GP-BO fits a single scalar lengthscale across both unscaled coordinates, raw ARD GP-BO fits separate log-lengthscales in $[-8, 10]^2$, and `bo.optimize` maps $[0, 1] \times [0, 1000]$ to $[0, 1]^2$ automatically.

# %%
bounds_aniso = [(0.0, 1.0), (0.0, 1000.0)]


def g_scaled_branin(x) -> float:
    return b_br["f"]([-5.0 + 15.0 * float(x[0]), 15.0 * float(x[1]) / 1000.0])


def run_raw_scale_bo(seed: int, use_ard: bool) -> float:
    rng = R(seed)
    X = np.column_stack([rng.random(5), 1000.0 * rng.random(5)])
    y = np.array([g_scaled_branin(x) for x in X], float)
    m = None
    for it in range(25):
        ys, mu_y, sd_y = gp.standardize_y(y)
        if m is None or it % 3 == 0:
            if use_ard:
                kern = kn.Matern(np.array([0.3, 300.0]), 1.0, 2.5)
                hp_bounds = [(-8.0, 10.0), (-8.0, 10.0), (-6.0, 6.0), (math.log(1e-10), 2.0)]
            else:
                kern = kn.Matern(1.0, 1.0, 2.5)
                hp_bounds = [(-8.0, 10.0), (-6.0, 6.0), (math.log(1e-10), 2.0)]
            m = gp.GP(kern, noise=1e-4, fit_noise=True).fit(X, ys, n_starts=3, rng=rng, bounds=hp_bounds)
        else:
            m.fit(X, ys, optimize=False)
        cand = np.column_stack([rng.random(2500), 1000.0 * rng.random(2500)])
        p = m.predict(cand)
        ei = acq.expected_improvement(p["mean"], p["std"], float(np.min(ys)))
        x_next = cand[int(np.argmax(ei))]
        X = np.vstack([X, x_next])
        y = np.r_[y, g_scaled_branin(x_next)]
    return float(np.min(y) - fmin_br)


reg_raw_iso = np.array([run_raw_scale_bo(s, use_ard=False) for s in range(5)])
reg_raw_ard = np.array([run_raw_scale_bo(s, use_ard=True) for s in range(5)])
reg_unit_bo = np.array(
    [bo.optimize(g_scaled_branin, bounds_aniso, n_init=5, n_iter=25, rng=R(s), refit_every=2)["best_y"] - fmin_br for s in range(5)]
)

ex1_rows = [
    ("Raw inputs, isotropic Matern 5/2", float(np.median(reg_raw_iso)), float(np.max(reg_raw_iso))),
    ("Raw inputs, ARD Matern 5/2", float(np.median(reg_raw_ard)), float(np.max(reg_raw_ard))),
    ("Unit-cube normalised bo.optimize", float(np.median(reg_unit_bo)), float(np.max(reg_unit_bo))),
]
table(ex1_rows, ["coordinate treatment", "median simple regret", "worst simple regret"], "%.4f")

assert np.median(reg_unit_bo) < 0.05 * np.median(reg_raw_iso)
assert np.median(reg_raw_ard) < 0.25 * np.median(reg_raw_iso)

# %% [markdown]
# Raw isotropic GP-BO suffers a median simple regret of `0.8741` (worst `1.6789`) because a single lengthscale tuned to the $[0, 1000]$ range of $x_2$ treats all variations in $x_1 \in [0, 1]$ as nearly identical points. Allowing raw ARD lengthscales cuts median simple regret to `0.0098` (worst `0.0517`), while full unit-cube normalisation with L-BFGS inner refinement (`bo.optimize`) drives median simple regret down to `0.0016` (worst `0.0039`).

# %% [markdown]
# ## Exercise 2
#
# Next we study the 2-D bowl $f_{\text{bowl}}(\mathbf{u}) = 3.0\bigl((u_1 - 0.25)^2 + (u_2 - 0.25)^2\bigr)$ on $[0, 1]^2$ (exact minimum $0$ at $\mathbf{u}^{\ast} = (0.25, 0.25)$ in the quiet quadrant) corrupted by heteroscedastic Student-$t_3$ noise of scale $\sigma_\varepsilon(\mathbf{u}) = 0.02$ for $u_1 < 0.55$ and $2.40$ for $u_1 \ge 0.55$. Across six seeds (`0..5`) at an identical total budget of $B = 36$ noisy oracle calls, we compare (a) 36 single-shot homoscedastic BO evaluations reporting `best_x`, (b) 36 single-shot noisy-EI evaluations reporting `bo.recommend`, and (c) 12 replicated states (`3` oracle calls per state = `36` total calls) optimising the local variance-penalised statistic $\bar{y}_i + 0.5 s_i$.

# %%
bounds_2d = [(0.0, 1.0), (0.0, 1.0)]


def f_bowl_2d(u) -> float:
    uv = np.asarray(u, float)
    return float(3.0 * ((uv[0] - 0.25) ** 2 + (uv[1] - 0.25) ** 2))


ex2_records = []
for s in range(6):
    g_a, g_b, g_c = R(500 + s), R(500 + s), R(500 + s)

    def f_het_a(u, _g=g_a):
        sd_u = 0.02 if float(u[0]) < 0.55 else 2.40
        return float(f_bowl_2d(u) + sd_u * _g.standard_t(3))

    def f_het_b(u, _g=g_b):
        sd_u = 0.02 if float(u[0]) < 0.55 else 2.40
        return float(f_bowl_2d(u) + sd_u * _g.standard_t(3))

    calls_c = [0]

    def f_het_rep3(u, _g=g_c):
        sd_u = 0.02 if float(u[0]) < 0.55 else 2.40
        draws = []
        for _ in range(3):
            calls_c[0] += 1
            draws.append(float(f_bowl_2d(u) + sd_u * _g.standard_t(3)))
        return float(np.mean(draws) + 0.5 * np.std(draws))

    r_a = bo.optimize(f_het_a, bounds_2d, n_init=6, n_iter=30, rng=R(s), noisy=False, refit_every=4)
    r_b = bo.optimize(f_het_b, bounds_2d, n_init=6, n_iter=30, rng=R(s), noisy=True, refit_every=4)
    r_c = bo.optimize(f_het_rep3, bounds_2d, n_init=5, n_iter=7, rng=R(s), noisy=True, refit_every=2)
    assert calls_c[0] == 36

    ex2_records.append(
        (
            s,
            f_bowl_2d(r_a["best_x"]),
            f_bowl_2d(bo.recommend(r_b)["x"]),
            f_bowl_2d(bo.recommend(r_c)["x"]),
        )
    )

table(
    ex2_records,
    ["seed", "single-shot best_x regret", "single-shot post-mean regret", "12x3 replicated regret"],
    "%.4f",
)
med_naive = float(np.median([row[1] for row in ex2_records]))
med_post = float(np.median([row[2] for row in ex2_records]))
med_trim = float(np.median([row[3] for row in ex2_records]))
print(
    f"Medians over 6 seeds -> naive best_x: {med_naive:.4f}, single-shot post-mean: {med_post:.4f}, 12x3 replicated: {med_trim:.4f}"
)

assert med_trim < 0.15 * med_naive, "Matched-budget 3-replicate variance penalty defeats heteroscedastic heavy-tail mirages"
assert med_trim < 0.10, "Replicated local-variance strategy converges cleanly into the quiet true basin"

# %% [markdown]
# Across seeds `0..5` under an identical budget of 36 noisy oracle calls, single-shot homoscedastic `best_x` selection incurs a median true regret of `0.8370` and single-shot noisy posterior-mean recommendation incurs `0.8263`, because a homoscedastic GP trained partly on the quiet $u_1 < 0.55$ domain under-regularises large negative Student-$t_3$ spikes in the noisy $u_1 \ge 0.55$ half-space. Spending the same 36 calls as `12` triplicated operating states optimising $\bar{y}_i + 0.5 s_i$ directly penalises high local sample dispersion and reduces median true simple regret to `0.0120`.

# %% [markdown]
# ## Exercise 3
#
# Finally, we embed 2-D Branin into $[0, 1]^{20}$ with 18 inert inputs under a total budget of $B = 40$ evaluations across four seeds (`0..3`). We compare isotropic 20-D GP-BO, 20-D Random Search, and a two-stage Morris elementary-effects screened GP-BO that spends $1 + 20 = 21$ evaluations on a random base point $\mathbf{u}^{(0)}$ plus 20 one-at-a-time step perturbations of size $\Delta = 0.25$ to measure $\lvert \Delta_j f \rvert / \Delta$, retains the active coordinates with $\lvert \Delta_j f \rvert > 10^{-8}$ (at least 2 axes), and runs the remaining 19 evaluations of GP-BO in the active subspace.

# %%
bounds_20d = [(0.0, 1.0)] * 20


def f_branin_embedded_20d(u) -> float:
    uv = np.asarray(u, float)
    return b_br["f"]([-5.0 + 15.0 * uv[0], 15.0 * uv[1]])


def run_iso_20d_bo(seed: int, budget: int = 40) -> float:
    rng = R(seed)
    U = bo.initial_design(12, 20, rng)
    y = np.array([f_branin_embedded_20d(u) for u in U], float)
    k_iso = kn.Matern(0.8, 1.0, 2.5)
    model = None
    for it in range(budget - 12):
        if model is None or it % 6 == 0:
            model, mu_y, sd_y = bo.fit_model(U, y, kernel=k_iso, rng=rng, n_starts=2)
        else:
            ys, mu_y, sd_y = gp.standardize_y(y)
            model.fit(U, ys, optimize=False)
        best_s = float(np.min((y - mu_y) / sd_y))
        cand = rng.random((2500, 20))
        p_c = model.predict(cand)
        u0 = cand[int(np.argmax(acq.expected_improvement(p_c["mean"], p_c["std"], best_s)))]

        def neg_ei(u_vec):
            pr = model.predict(u_vec[None, :])
            return -float(acq.expected_improvement(pr["mean"], pr["std"], best_s)[0])

        u_next = optim.lbfgs(
            lambda u_v: (neg_ei(u_v), optim.finite_difference_grad(neg_ei, u_v, 1e-5)),
            u0,
            [(0.0, 1.0)] * 20,
            max_iter=10,
        )["x"]
        U = np.vstack([U, u_next])
        y = np.r_[y, f_branin_embedded_20d(u_next)]
    return float(np.min(y) - fmin_br)


def run_screened_20d_bo(seed: int, budget: int = 40) -> tuple[float, list[int]]:
    rng = R(seed)
    u_base = 0.2 + 0.5 * rng.random(20)
    y_base = f_branin_embedded_20d(u_base)
    U_scr = [u_base.copy()]
    y_scr = [y_base]
    elem_effects = np.zeros(20, float)
    step = 0.25
    for j in range(20):
        u_pert = u_base.copy()
        u_pert[j] = u_base[j] + step if u_base[j] + step <= 1.0 else u_base[j] - step
        y_p = f_branin_embedded_20d(u_pert)
        U_scr.append(u_pert)
        y_scr.append(y_p)
        elem_effects[j] = abs(y_p - y_base) / step

    U_scr_arr = np.array(U_scr, float)
    y_scr_arr = np.array(y_scr, float)
    n_used = len(y_scr_arr)
    assert n_used == 21

    active_idx = [j for j in range(20) if elem_effects[j] > 1e-8]
    if len(active_idx) < 2:
        active_idx = sorted(int(i) for i in np.argsort(elem_effects)[-2:])

    def f_subspace(u_sub) -> float:
        u_full = u_base.copy()
        u_full[active_idx] = u_sub
        return f_branin_embedded_20d(u_full)

    # Reuse distinct projected Morris evaluations (baseline + active perturbations) + 3 LHS points + remaining BO steps
    keep_rows = [0] + [1 + j for j in active_idx]
    U_extra = bo.initial_design(3, len(active_idx), rng)
    y_extra = np.array([f_subspace(u_e) for u_e in U_extra], float)
    U_sub_init = np.vstack([U_scr_arr[keep_rows][:, active_idx], U_extra])
    y_sub_init = np.r_[y_scr_arr[keep_rows], y_extra]
    rem = budget - n_used - len(y_extra)
    assert n_used + len(y_extra) + rem == budget
    r_sub = bo.optimize(
        f_subspace,
        [(0.0, 1.0)] * len(active_idx),
        X0=U_sub_init,
        y0=y_sub_init,
        n_iter=rem,
        rng=rng,
        refit_every=1,
    )
    best_total = min(float(np.min(y_scr_arr)), r_sub["best_y"])
    return float(best_total - fmin_br), active_idx


iso20_reg = np.array([run_iso_20d_bo(s, 40) for s in range(4)])
rnd20_reg = np.array([baselines.random_search(f_branin_embedded_20d, bounds_20d, 40, R(s))["best_y"] - fmin_br for s in range(4)])
scr20_out = [run_screened_20d_bo(s, 40) for s in range(4)]
scr20_reg = np.array([o[0] for o in scr20_out])

ex3_rows = [
    ("20-D Isotropic GP-BO (40 evals)", float(np.median(iso20_reg)), float(np.max(iso20_reg))),
    ("20-D Random Search (40 evals)", float(np.median(rnd20_reg)), float(np.max(rnd20_reg))),
    ("Morris-Screened Subspace GP-BO (21 + 19)", float(np.median(scr20_reg)), float(np.max(scr20_reg))),
]
table(ex3_rows, ["20-D method", "median simple regret", "worst simple regret"], "%.4f")
print("Active axes detected per seed (true active axes are 0 and 1):", [o[1] for o in scr20_out])

assert np.median(scr20_reg) < 0.25 * np.median(iso20_reg)
assert np.median(scr20_reg) < 0.20 * np.median(rnd20_reg)

fig, axes = figure(1, 2, width=10.0, height=3.5)
labels_p1 = ["Raw\nisotropic", "Raw\nARD", "Unit-cube\nBO"]
meds_p1 = [float(np.median(reg_raw_iso)), float(np.median(reg_raw_ard)), float(np.median(reg_unit_bo))]
worsts_p1 = [float(np.max(reg_raw_iso)), float(np.max(reg_raw_ard)), float(np.max(reg_unit_bo))]
x_p1 = np.arange(len(labels_p1))
axes[0].bar(x_p1 - 0.17, meds_p1, width=0.32, color=COLORS["cobalt"], label="Median simple regret")
axes[0].bar(x_p1 + 0.17, worsts_p1, width=0.32, color=COLORS["coral"], label="Worst-seed regret")
axes[0].set_yscale("log")
axes[0].set_xticks(x_p1)
axes[0].set_xticklabels(labels_p1)
axes[0].set_ylabel("Simple regret on scaled Branin [-]")
axes[0].legend(loc="upper right", fontsize=8.0)
panel_label(axes[0], "(a)", x=0.03, y=0.95)

labels_p2 = ["Hetero\nsingle-shot", "Hetero\n12x3 rep", "20-D\nisotropic", "20-D\nscreened"]
meds_p2 = [med_naive, med_trim, float(np.median(iso20_reg)), float(np.median(scr20_reg))]
cols_p2 = [COLORS["crimson"], COLORS["cobalt"], COLORS["coral"], COLORS["indigo"]]
x_p2 = np.arange(len(labels_p2))
axes[1].bar(x_p2, meds_p2, width=0.52, color=cols_p2)
axes[1].set_yscale("log")
axes[1].set_xticks(x_p2)
axes[1].set_xticklabels(labels_p2)
axes[1].set_ylabel("Median true simple regret [-]")
panel_label(axes[1], "(b)", x=0.03, y=0.95)

show_figure(fig, "sol15_mitigations")

# %% [markdown]
# In 20 ambient dimensions, isotropic GP-BO incurs a median simple regret of `1.8092` (worst `2.0921`), performing worse than 20-D Random Search at `1.2380` (worst `2.2607`) because variance maximisation pins sequential queries to 20-cube boundaries. Spending 21 evaluations on one-at-a-time Morris elementary effects detects the exact active pair `[0, 1]` on all four seeds (`[[0, 1], [0, 1], [0, 1], [0, 1]]`), allowing the remaining 19 active-subspace GP-BO evaluations to reach a median simple regret of `0.0492` (worst `0.1843`). Figure `sol15_mitigations` summarises how coordinate normalisation (panel **(a)**) and matched-budget local replication plus elementary-effects subspace screening (panel **(b)**) restore orders-of-magnitude sample efficiency.
