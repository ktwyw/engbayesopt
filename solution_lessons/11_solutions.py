# %% [markdown]
# # Solutions · 11 — Unknown Constraints
#
# **Companion Chapter:** [Chapter 11](../notebooks/11_unknown_constraints.ipynb)  
# **Scope:** Quantitative solutions for Exercises 1–3 with self-verifying assertions and publication visuals.
#
# ---
#
# ## Exercise 1: Hard Feasibility Threshold vs. Smooth EFI on Boundary-Active Branin
#
# ### Mathematical Strategy
# On the tight circle-constrained Branin benchmark $c(\mathbf{x}) = x_1^2 + x_2^2 - 12 \le 0$, all three unconstrained global minima lie outside the feasible disk, so the true constrained optimum sits directly on the active boundary $x_1^2 + x_2^2 = 12$. At any point on the true zero contour $c(\mathbf{x}^{\ast}) = 0$, an unbiased constraint GP with $\mu_c(\mathbf{x}^{\ast}) = 0$ and $\sigma_c(\mathbf{x}^{\ast}) > 0$ assigns $P(c(\mathbf{x}^{\ast}) \le 0) = \Phi(0) = 0.50$. A hard-threshold rule $\alpha_{\text{hard}}(\mathbf{x}) = \operatorname{EI}(\mathbf{x}) \mathbb{I}[P(c(\mathbf{x}) \le 0) \ge 0.50]$ abruptly cuts off candidates whenever posterior mean bias places $\mu_c(\mathbf{x}^{\ast})$ slightly above zero, whereas smooth $\operatorname{EFI}(\mathbf{x}) = \operatorname{EI}(\mathbf{x}) P(c(\mathbf{x}) \le 0)$ continuously trades objective gain against boundary uncertainty.

# %%
from engbayesopt import acquisition as acq, bayesopt as bo, benchmarks as bm, constraints as cn, datasets, models, optim

branin = bm.CATALOG["branin"]
con_tight = lambda x: float(x[0] ** 2 + x[1] ** 2 - 12.0)

# Exact constrained optimum on the circle x1^2 + x2^2 = 12
thetas = np.linspace(0.0, math.pi, 10000)
x_circ = np.column_stack([math.sqrt(12.0) * np.cos(thetas), math.sqrt(12.0) * np.sin(thetas)])
in_box = (x_circ[:, 0] >= -5.0) & (x_circ[:, 0] <= 10.0) & (x_circ[:, 1] >= 0.0)
f_circ = np.array([branin["f"](x) for x in x_circ[in_box]])
f_star_12 = float(f_circ.min())
x_star_12 = x_circ[in_box][int(np.argmin(f_circ))]


def run_hard_threshold(seed: int, n_init: int = 6, n_iter: int = 18):
    """Constrained BO zeroing out EI wherever P(c(x) <= 0) < 0.50 (with PoF fallback)."""
    rng = R(seed)
    U = bo.initial_design(n_init, 2, rng)
    X = bm.from_unit(U, branin["bounds"])
    y = np.array([branin["f"](x) for x in X])
    C = np.array([[con_tight(x)] for x in X])
    for _ in range(n_iter):
        feas = C[:, 0] <= 0.0
        om, mu, sd = bo.fit_model(U, y, rng=rng)
        cm, cmu, csd = bo.fit_model(U, C[:, 0], rng=rng)
        cand = rng.random((2500, 2))
        pf = cn.joint_probability_feasible([cm], cand, con_scales=[(cmu, csd)])
        if feas.any():
            p = om.predict(cand)
            bs = float(np.min((y[feas] - mu) / sd))
            ei = acq.expected_improvement(p["mean"], p["std"], bs)
            score = np.where(pf >= 0.50, ei, 0.0)
            if float(np.max(score)) <= 0.0:
                score = pf
        else:
            score = pf
        u_next = cand[int(np.argmax(score))]
        x_next = bm.from_unit(u_next, branin["bounds"])
        U = np.vstack([U, u_next])
        X = np.vstack([X, x_next])
        y = np.r_[y, branin["f"](x_next)]
        C = np.vstack([C, [con_tight(x_next)]])
    feas = C[:, 0] <= 0.0
    best_feas = float(np.min(y[feas])) if feas.any() else float("nan")
    return best_feas, int((~feas).sum())


hard_runs = np.array([run_hard_threshold(k, n_init=6, n_iter=14) for k in range(3)])
efi_runs = [cn.optimize_constrained(branin["f"], [con_tight], branin["bounds"], n_init=6, n_iter=14, rng=R(k)) for k in range(3)]
efi_arr = np.array([(r["best_y"], int((~r["feasible"]).sum())) for r in efi_runs])

ex1_rows = [
    ("Hard threshold (PoF >= 0.50)", float(np.median(hard_runs[:, 0])), float(np.median(hard_runs[:, 0]) - f_star_12), float(np.median(hard_runs[:, 1]))),
    ("Smooth EFI (EI * PoF)", float(np.median(efi_arr[:, 0])), float(np.median(efi_arr[:, 0]) - f_star_12), float(np.median(efi_arr[:, 1]))),
]
table(ex1_rows, ["acquisition rule", "median best feasible", "median constrained regret", "median infeasible evals"], fmt="%.4f")

assert np.all(np.isfinite(hard_runs[:, 0])) and np.all(np.isfinite(efi_arr[:, 0]))
assert float(np.median(efi_arr[:, 0])) <= float(np.median(hard_runs[:, 0])) + 1e-3
assert float(np.median(efi_arr[:, 0]) - f_star_12) < 0.05

# %% [markdown]
# ### Interpretation of Exercise 1
# Across the 3 seeds (`R(0)`–`R(2)`), smooth EFI achieves a substantially lower median best feasible value (reaching $0.9306$, with constrained regret $0.0071$ above the boundary minimum) than the hard $P \ge 0.50$ cutoff (reaching $1.0061$, with constrained regret $0.0827$ above the boundary minimum), while incurring the exact same median number of infeasible evaluations $(9.0)$. Because the constrained optimum sits directly on $x_1^2 + x_2^2 = 12$, smooth EFI places its boundary-straddling probes right at the high-reward arc of $c(\mathbf{x}) = 0$, whereas the hard $0.50$ cutoff backs away whenever the GP constraint mean slightly overestimates $c(\mathbf{x})$ near the active boundary.
#
# ---
#
# ## Exercise 2: Multi-Constraint Warm-Started Materials Synthesis
#
# ### Mathematical Strategy
# In single-constraint materials synthesis $(c_1(\mathbf{x}) = x_2 + 0.8x_3 - 1.15 \le 0)$, yield increases monotonically with pH $(x_4 \in [0, 1])$ and peaks around precursor ratio $x_1 \approx 0.65$, so the single-constraint optimum sits near $(x_1, x_4) \approx (0.65, 1.00)$ where $x_1 + x_4 \approx 1.65 > 1.30$. Adding the second operational inequality $c_2(\mathbf{x}) = x_1 + x_4 - 1.30 \le 0$ makes *both* constraints active at the constrained optimum, requiring `constraints.optimize_constrained` to fit two independent constraint GPs and evaluate $\operatorname{PoF}(\mathbf{x}) = P(c_1(\mathbf{x}) \le 0) P(c_2(\mathbf{x}) \le 0)$ starting from the 15 historical runs in `materials_initial.csv`.

# %%
mi_df = pd.read_csv(datasets.path("materials_initial.csv"), comment="#")
X0_m = mi_df[["x1", "x2", "x3", "x4"]].to_numpy()
y0_m = -mi_df["yield"].to_numpy()
con_c2 = lambda x: float(x[0] + x[3] - 1.30)

C0_1con = np.array([[models.materials_feasible(x)] for x in X0_m])
C0_2con = np.column_stack([[models.materials_feasible(x) for x in X0_m], [con_c2(x) for x in X0_m]])
init_feas_2 = np.all(C0_2con <= 0.0, axis=1)
init_best_2 = float(mi_df.loc[init_feas_2, "yield"].max())

# Exact noise-free 2-constraint optimum via dense 4-D feasible grid check on active faces
g21 = np.linspace(0.0, 1.0, 41)
X_4d = np.array([[a, b_, c_, min(1.0, 1.30 - a)] for a in g21 for b_ in g21 for c_ in g21 if (b_ + 0.8 * c_ <= 1.150001 and 1.30 - a >= 0.0)])
vals_2con_grid = np.array([models.materials_yield(x) for x in X_4d])
true_opt_2con = float(vals_2con_grid.max())
x_opt_2con = X_4d[int(np.argmax(vals_2con_grid))]

sb_1, sb_2 = [100], [100]
res_1con = cn.optimize_constrained(
    lambda x: (sb_1.__setitem__(0, sb_1[0] + 1) or -models.materials_yield(x, R(sb_1[0]))),
    [models.materials_feasible],
    models.MATERIALS_BOUNDS,
    n_iter=15,
    rng=R(7),
    X0=X0_m,
    y0=y0_m,
    C0=C0_1con,
)
res_2con = cn.optimize_constrained(
    lambda x: (sb_2.__setitem__(0, sb_2[0] + 1) or -models.materials_yield(x, R(sb_2[0]))),
    [models.materials_feasible, con_c2],
    models.MATERIALS_BOUNDS,
    n_iter=15,
    rng=R(7),
    X0=X0_m,
    y0=y0_m,
    C0=C0_2con,
)

true_y_1con = models.materials_yield(res_1con["recommend_x"])
true_y_2con = models.materials_yield(res_2con["recommend_x"])

ex2_rows = [
    ("1 constraint (c1 <= 0)", int(res_1con["feasible"][:15].sum()), -res_1con["best_y"], -res_1con["recommend_mean"], true_y_1con, float(res_1con["recommend_x"][0] + res_1con["recommend_x"][3]), int((~res_1con["feasible"][15:]).sum())),
    ("2 constraints (c1, c2 <= 0)", int(init_feas_2.sum()), -res_2con["best_y"], -res_2con["recommend_mean"], true_y_2con, float(res_2con["recommend_x"][0] + res_2con["recommend_x"][3]), int((~res_2con["feasible"][15:]).sum())),
]
table(
    ex2_rows,
    ["case", "init feas/15", "raw best", "recommend_mean", "true yield at rec", "rec x1+x4", "new infeas/15"],
    fmt="%.4f",
)

assert res_2con["recommend_x"][0] + res_2con["recommend_x"][3] <= 1.300001
assert models.materials_feasible(res_2con["recommend_x"]) <= 1e-9
assert true_y_2con > init_best_2 + 0.15
assert true_y_2con < true_y_1con  # tightening the feasible set lowers the attainable noise-free yield

# %% [markdown]
# ### Interpretation of Exercise 2
# Imposing $c_2(\mathbf{x}) = x_1 + x_4 - 1.30 \le 0$ reduces the number of initially feasible logged runs in `materials_initial.csv` from $11$ to $9$ and cuts off the high-pH corner where the single-constraint recommendation sits (where $x_1 + x_4 = 1.6825 > 1.30$ violates the second limit, with unconstrained noise-free yield $0.9424$ there). Warm-started two-constraint EFI shifts `recommend_x` directly onto the active boundary $(x_1 + x_4 = 1.2998 \le 1.30)$, achieving denoised posterior mean $0.8747$ and exact noise-free yield $0.8560$ with zero new infeasible trials across all $15$ sequential syntheses.
#
# ---
#
# ## Exercise 3: Implement a Standalone Constrained EFI Loop From Scratch
#
# ### Mathematical Strategy
# We assemble the complete two-GP constrained Bayesian optimisation loop directly from `bayesopt.fit_model`, `acquisition.expected_improvement`, and `constraints.probability_feasible` (plus L-BFGS local refinement on $[0, 1]^2$ unit coordinates) without calling `constraints.optimize_constrained`, and verify convergence onto the active boundary $x_1^2 + x_2^2 = 12$ across 3 random seeds (`R(10)` through `R(12)`).

# %%
def standalone_efi_loop(f_obj, c_fun, bounds, n_init: int = 6, n_iter: int = 16, seed: int = 0) -> dict:
    """Two-GP constrained BO loop written from scratch without constraints.optimize_constrained."""
    rng = R(seed)
    d = len(bounds)
    U = bo.initial_design(n_init, d, rng)
    X = bm.from_unit(U, bounds)
    y = np.array([f_obj(x) for x in X], float)
    c = np.array([c_fun(x) for x in X], float)

    for _ in range(n_iter):
        feas = c <= 0.0
        om, y_mu, y_sd = bo.fit_model(U, y, rng=rng, n_starts=2)
        cm, c_mu, c_sd = bo.fit_model(U, c, rng=rng, n_starts=2)
        has_f = bool(feas.any())
        bs = float(np.min((y[feas] - y_mu) / y_sd)) if has_f else 0.0

        def acq_eval(U_pts, om=om, cm=cm, c_mu=c_mu, c_sd=c_sd, bs=bs, has_f=has_f):
            Ua = np.atleast_2d(U_pts)
            qc = cm.predict(Ua)
            pof = cn.probability_feasible(c_mu + c_sd * qc["mean"], c_sd * qc["std"])
            if not has_f:
                return pof
            po = om.predict(Ua)
            return acq.expected_improvement(po["mean"], po["std"], bs) * pof

        cand = rng.random((3000, d))
        scores = acq_eval(cand)
        idx_top = int(np.argmax(scores))
        best_opt = optim.lbfgs(
            lambda u: (
                -float(acq_eval(u[None, :])[0]),
                optim.finite_difference_grad(lambda v: -float(acq_eval(v[None, :])[0]), u, 1e-5),
            ),
            cand[idx_top],
            [(0.0, 1.0)] * d,
            max_iter=20,
        )

        u_new = best_opt["x"]
        x_new = bm.from_unit(u_new, bounds)
        U = np.vstack([U, u_new])
        X = np.vstack([X, x_new])
        y = np.r_[y, f_obj(x_new)]
        c = np.r_[c, c_fun(x_new)]

    feas = c <= 0.0
    i_best = int(np.argmin(np.where(feas, y, np.inf)))
    return {"X": X, "y": y, "c": c, "feasible": feas, "best_x": X[i_best], "best_y": float(y[i_best])}


scratch_runs = [standalone_efi_loop(branin["f"], con_tight, branin["bounds"], n_init=6, n_iter=16, seed=10 + k) for k in range(3)]
ex3_rows = [
    (10 + k, r["best_y"], r["best_y"] - f_star_12, float(np.sum(r["best_x"] ** 2)), int((~r["feasible"]).sum()))
    for k, r in enumerate(scratch_runs)
]
table(ex3_rows, ["seed", "best feasible y", "regret vs circle opt", "best r^2 (limit 12)", "infeasible evals"], fmt="%.4f")

for r in scratch_runs:
    assert r["best_y"] - f_star_12 < 0.08
    assert 10.6 < float(np.sum(r["best_x"] ** 2)) <= 12.0001

fig, axes = figure(1, 2, width=7.1, height=3.0)

# Panel (a): Exercise 2 (x1, x4) projection showing c2: x1 + x4 <= 1.30 shift
s_grid = np.linspace(0.0, 1.0, 100)
axes[0].fill_between(s_grid, np.minimum(1.30 - s_grid, 1.0), 1.0, color="#e8dede", alpha=0.7, label=r"$x_1 + x_4 > 1.30$")
axes[0].plot(s_grid, 1.30 - s_grid, color=COLORS["carmine"], lw=1.8, label=r"$x_1 + x_4 = 1.30$")
axes[0].scatter(X0_m[:, 0], X0_m[:, 3], c="#888888", s=24, alpha=0.75, label="15 logged runs")
axes[0].scatter(
    res_1con["recommend_x"][0], res_1con["recommend_x"][3],
    marker="s", c=COLORS["cerulean"], edgecolor="black", s=75, zorder=4, label="1-con. rec.",
)
axes[0].scatter(
    res_2con["recommend_x"][0], res_2con["recommend_x"][3],
    marker="*", c="#ffcc00", edgecolor="black", s=140, zorder=5, label="2-con. rec.",
)
axes[0].set_xlim(0.0, 1.0)
axes[0].set_ylim(0.0, 1.05)
axes[0].set_xlabel(r"Precursor ratio $x_1$")
axes[0].set_ylabel(r"Normalized pH $x_4$")
axes[0].set_title("Ex. 2: Active Second Constraint Shift")
axes[0].legend(loc="lower left", fontsize=7.4)
panel_label(axes[0], "(a)")

# Panel (b): Exercise 3 standalone loop convergence onto x1^2 + x2^2 = 12 across 3 seeds
ang = np.linspace(0.0, 0.5 * math.pi, 200)
axes[1].plot(math.sqrt(12.0) * np.cos(ang), math.sqrt(12.0) * np.sin(ang), color=COLORS["carmine"], lw=1.8, label=r"$x_1^2 + x_2^2 = 12$")
r0 = scratch_runs[0]
axes[1].scatter(r0["X"][r0["feasible"], 0], r0["X"][r0["feasible"], 1], c=COLORS["cobalt"], s=24, alpha=0.8, label="Seed 10 feas.")
axes[1].scatter(r0["X"][~r0["feasible"], 0], r0["X"][~r0["feasible"], 1], marker="x", c=COLORS["carmine"], s=26, label="Seed 10 infeas.")
for k_s, rs in enumerate(scratch_runs):
    axes[1].scatter(
        rs["best_x"][0], rs["best_x"][1], marker="D", c=COLORS["indigo"], edgecolor="white", s=45, zorder=4,
        label="Seeds 10–12 best" if k_s == 0 else None,
    )
axes[1].scatter(x_star_12[0], x_star_12[1], marker="*", c="#ffcc00", edgecolor="black", s=140, zorder=5, label="Exact boundary opt.")
axes[1].set_xlim(-1.0, 5.5)
axes[1].set_ylim(0.0, 5.5)
axes[1].set_xlabel(r"$x_1$")
axes[1].set_ylabel(r"$x_2$")
axes[1].set_title("Ex. 3: Boundary Convergence")
axes[1].legend(loc="upper right", fontsize=7.2)
panel_label(axes[1], "(b)")

show_figure(fig, "sol11_constrained_diagnostics")

# %% [markdown]
# ### Interpretation of Exercise 3
# Every seed (`10` through `12`) of the standalone two-GP loop converges directly onto the active boundary arc $x_1^2 + x_2^2 = 12$ near the exact KKT optimum (yellow star in Panel **(b)**), achieving constrained regret well below $0.08$ with squared radii $r^2 \in (10.6, 12.0]$. Panel **(a)** confirms how adding $c_2(\mathbf{x}) = x_1 + x_4 - 1.30 \le 0$ in Exercise 2 pulls the warm-started materials recommendation from the infeasible upper-right corner back onto the active diagonal $x_1 + x_4 \le 1.30$.
